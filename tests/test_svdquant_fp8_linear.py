# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
test_svdquant_fp8_linear.py - tests for SVDQuant + FP8 block-scale Linear.

Covers:
  - svdquant_decompose() algebraic exactness (smoothing + low-rank + residual).
  - SVDQuantFP8BlockScaleLinear matches nn.Linear within FP8 tolerance.
  - The key value-prop: on an outlier-heavy weight, SVDQuant FP8 has strictly
    lower error than plain FP8BlockScaleDynamicLinear.
  - 2-D / 3-D inputs, backend coverage, auto==explicit, state-dict roundtrip,
    numerical stability, and input-shape rejection.

Run with:
    pytest tests/test_svdquant_fp8_linear.py -v
"""

from __future__ import annotations

import io

import pytest
import torch
import torch.nn as nn

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.svdquant import compute_smoothing, svdquant_decompose
from tllm_linear_lite.svdquant_fp8_linear import (
    SVDQuantFP8BlockScaleLinear,
    act_scale_calibration,
    collect_act_scales,
    convert_to_svdquant_fp8,
)
from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def _sm_version() -> int:
    p = torch.cuda.get_device_properties(0)
    return p.major * 10 + p.minor


def _make_linear(in_f, out_f, bias, dtype, device, weight=None) -> nn.Linear:
    torch.manual_seed(7)
    linear = nn.Linear(in_f, out_f, bias=bias, device=device, dtype=dtype)
    with torch.no_grad():
        if weight is not None:
            linear.weight.copy_(weight.to(device=device, dtype=dtype))
        else:
            linear.weight.copy_(torch.randn_like(linear.weight) * (in_f ** -0.5))
        if bias:
            linear.bias.copy_(torch.randn_like(linear.bias) * 0.1)
    return linear


def _rel_err(out, ref) -> float:
    return (out.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )


# ----------------------------------------------------------------------
# Functional core: svdquant_decompose
# ----------------------------------------------------------------------

def test_decompose_full_rank_residual_is_zero(device):
    """Full-rank SVD -> low-rank reconstructs W_hat, residual ~ 0."""
    N, K = 256, 384
    w = torch.randn(N, K, device=device, dtype=torch.float32)
    smooth, lora_down, lora_up, residual = svdquant_decompose(
        w, rank=min(N, K),
    )
    recon = lora_up @ lora_down + residual
    w_hat = w * smooth.unsqueeze(0)
    torch.testing.assert_close(recon, w_hat, rtol=1e-4, atol=1e-4)
    assert residual.abs().max().item() < 1e-2  # top-min(N,K) SVD ~ exact


@pytest.mark.parametrize("rank", [0, 1, 8, 32])
def test_decompose_reconstructs_w_hat_any_rank(device, rank):
    """For any rank, low-rank + residual == smoothed weight (exact identity)."""
    N, K = 256, 256
    w = torch.randn(N, K, device=device, dtype=torch.float32)
    smooth, lora_down, lora_up, residual = svdquant_decompose(w, rank=rank)
    if rank > 0:
        recon = lora_up @ lora_down + residual
    else:
        recon = residual
    w_hat = w * smooth.unsqueeze(0)
    torch.testing.assert_close(recon, w_hat, rtol=1e-4, atol=1e-4)


def test_smoothing_is_exact_transform(device):
    """(X / s) @ W_hat^T == X @ W^T for the smoothing factor s."""
    N, K = 128, 256
    w = torch.randn(N, K, device=device, dtype=torch.float32)
    act_scales = torch.rand(K, device=device) * 5 + 0.1
    s = compute_smoothing(w, act_scales, alpha=0.5)
    w_hat = w * s.unsqueeze(0)

    x = torch.randn(16, K, device=device, dtype=torch.float32)
    # Compare in float64 to avoid TF32 fp32-matmul rounding (the two matmuls
    # round differently because their operands differ by the s scaling).
    lhs = (x.double() / s.double().unsqueeze(0)) @ w_hat.double().T
    rhs = x.double() @ w.double().T
    torch.testing.assert_close(lhs, rhs, rtol=1e-6, atol=1e-6)

    # Per-channel axis sanity: scaling column j of W by s_j.
    torch.testing.assert_close(w_hat[:, 3], w[:, 3] * s[3], rtol=1e-5, atol=1e-6)


def test_smoothing_identity_when_no_act_scales(device):
    w = torch.randn(64, 128, device=device)
    s = compute_smoothing(w, None)
    assert torch.all(s == 1.0)


# ----------------------------------------------------------------------
# End-to-end module correctness
# ----------------------------------------------------------------------

@pytest.mark.parametrize("in_features, out_features", [(128, 128), (4096, 4096), (512, 256)])
@pytest.mark.parametrize("bias", [True, False])
def test_from_linear_matches_within_fp8_tolerance(in_features, out_features, bias, device):
    if in_features % 128 != 0 or out_features % 16 != 0:
        pytest.skip("requires in_features%128==0 and out_features%16==0")

    dtype = torch.bfloat16
    linear = _make_linear(in_features, out_features, bias, dtype, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, gemm_backend="auto")

    torch.manual_seed(0)
    x = torch.randn(32, in_features, dtype=dtype, device=device)

    ref = linear(x)
    out = svd(x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert _rel_err(out, ref) < 0.1


def test_forward_handles_3d_input(device):
    in_f, out_f = 256, 128
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16)

    x = torch.randn(2, 4, in_f, dtype=torch.bfloat16, device=device)
    out = svd(x)
    assert out.shape == (2, 4, out_f)


# ----------------------------------------------------------------------
# The key value-prop: lower error than plain FP8 on outlier-heavy weights
# ----------------------------------------------------------------------

def _spiked_weight(N, K, device, dtype, outlier_scale=50.0, seed=11):
    """A weight whose dominant singular directions inflate every block's amax.

    base ~ randn * K^-0.5 (quantizes cleanly), plus a few rank-1 spikes whose
    magnitude dominates the per-block dynamic range.  Plain FP8 loses the small
    residual entries; SVDQuant pulls the spikes into the exact low-rank branch.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(N, K, generator=g, device=device, dtype=torch.float32) * (K ** -0.5)
    spike = torch.zeros(N, K, device=device, dtype=torch.float32)
    base_rms = base.pow(2).mean().sqrt().item()
    for _ in range(3):
        u = torch.randn(N, 1, generator=g, device=device)
        v = torch.randn(1, K, generator=g, device=device)
        spike += (u @ v) * (outlier_scale * base_rms)
    return (base + spike).to(dtype)


def test_svdquant_beats_plain_fp8_on_outliers(device):
    """On a spiked weight, SVDQuant FP8 error < plain FP8 error."""
    N, K = 512, 512
    dtype = torch.bfloat16
    w = _spiked_weight(N, K, device, dtype)
    linear = _make_linear(K, N, False, dtype, device, weight=w)

    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, gemm_backend="auto")
    plain = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

    torch.manual_seed(1)
    x = torch.randn(64, K, dtype=dtype, device=device)
    ref = linear(x)

    svd_err = _rel_err(svd(x), ref)
    plain_err = _rel_err(plain(x), ref)

    # SVDQuant should clearly win on the outlier-heavy weight.
    assert svd_err < plain_err, f"svd={svd_err:.4f} plain={plain_err:.4f}"
    assert svd_err < 0.5 * plain_err, (
        f"expected >2x improvement, svd={svd_err:.4f} plain={plain_err:.4f}"
    )


def test_error_decreases_with_rank(device):
    """Higher rank should not increase error on an outlier-heavy weight."""
    N, K = 512, 512
    dtype = torch.bfloat16
    w = _spiked_weight(N, K, device, dtype)
    linear = _make_linear(K, N, False, dtype, device, weight=w)

    torch.manual_seed(2)
    x = torch.randn(64, K, dtype=dtype, device=device)
    ref = linear(x)

    errs = []
    for rank in (0, 4, 16, 64):
        m = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=rank, gemm_backend="auto")
        errs.append(_rel_err(m(x), ref))

    # Monotone non-increasing (allow tiny FP8 noise wiggle).
    for lo, hi in zip(errs[1:], errs[:-1]):
        assert lo <= hi + 1e-3, f"error increased with rank: {errs}"
    # rank=0 (plain FP8 on smoothed weight) should be the worst.
    assert errs[-1] < errs[0]


def test_smoothing_helps_with_act_outliers(device):
    """Calibrated act_scales smoothing reduces error when activations have
    per-channel outliers."""
    N, K = 512, 512
    dtype = torch.bfloat16
    torch.manual_seed(5)
    # Weight with a few large-magnitude input channels.
    w = (torch.randn(N, K, device=device) * (K ** -0.5)).to(dtype)
    linear = _make_linear(K, N, False, dtype, device, weight=w)

    # Activations with strong per-channel outliers in a subset of channels.
    x = torch.randn(128, K, dtype=dtype, device=device)
    chan = torch.zeros(K, device=device)
    chan[::32] = 1.0
    x = x * (1.0 + 20.0 * chan).to(dtype)
    ref = linear(x)

    act_scales = x.float().abs().amax(dim=0)  # [K]

    no_smooth = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16)
    smoothed = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=16, act_scales=act_scales,
    )
    err_no = _rel_err(no_smooth(x), ref)
    err_sm = _rel_err(smoothed(x), ref)
    assert err_sm <= err_no + 1e-3, f"smoothing hurt: no={err_no:.4f} sm={err_sm:.4f}"


# ----------------------------------------------------------------------
# Backend coverage + dispatch
# ----------------------------------------------------------------------

def test_large_m_uses_resolved_backend(device):
    """Large M on SM90 exercises deep_gemm; small M exercises cuBLASLt.

    Just assert both run and stay within tolerance; the resolver decides which
    backend is used.
    """
    in_f, out_f = 512, 512
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, gemm_backend="auto")

    for M in (16, 512):
        x = torch.randn(M, in_f, dtype=torch.bfloat16, device=device)
        ref = linear(x)
        assert _rel_err(svd(x), ref) < 0.1


def test_explicit_resolved_matches_auto(device):
    """`auto` produces the same output as the explicitly-resolved backend."""
    from tllm_linear_lite.fp8_blockscale_gemm import resolve_backend

    in_f, out_f = 256, 256
    linear = _make_linear(in_f, out_f, False, torch.bfloat16, device)
    resolved = resolve_backend(
        "auto", M=16, N=out_f, K=in_f, output_dtype=torch.bfloat16,
    )
    auto = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16, gemm_backend="auto")
    explicit = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16, gemm_backend=resolved)

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(auto(x), explicit(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "deep_gemm",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or _sm_version() != 90,
                reason="deep_gemm backend requires Hopper (SM90)",
            ),
        ),
        pytest.param(
            "sm89",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or _sm_version() != 89,
                reason="sm89 backend requires Ada (SM89)",
            ),
        ),
        pytest.param(
            "cublaslt",
            marks=pytest.mark.skipif(
                torch.cuda.is_available() and _sm_version() in (100, 103),
                reason="cuBLASLt FP8 blockscale is not supported on Blackwell",
            ),
        ),
    ],
)
def test_per_backend(backend, device):
    in_f, out_f = 512, 512
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, gemm_backend=backend)

    # deep_gemm is only chosen for large M; give it a large-M input.
    M = 512 if backend == "deep_gemm" else 16
    x = torch.randn(M, in_f, dtype=torch.bfloat16, device=device)
    ref = linear(x)
    assert _rel_err(svd(x), ref) < 0.1


def test_fp16_falls_back_to_cublaslt(device):
    in_f, out_f = 256, 256
    linear = _make_linear(in_f, out_f, True, torch.float16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16, gemm_backend="auto")

    x = torch.randn(16, in_f, dtype=torch.float16, device=device)
    if _sm_version() in (100, 103):
        with pytest.raises(ValueError, match="No FP8 blockscale GEMM backend"):
            svd(x)
        return

    out = svd(x)
    assert out.shape == (16, out_f)
    assert out.dtype == torch.float16
    assert _rel_err(out, linear(x)) < 0.1


# ----------------------------------------------------------------------
# Serialization + stability + rejection
# ----------------------------------------------------------------------

def test_state_dict_roundtrip(device):
    in_f, out_f = 128, 128
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=24)

    x = torch.randn(8, in_f, dtype=torch.bfloat16, device=device)
    out_before = svd(x)

    buf = io.BytesIO()
    torch.save(svd.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)

    # Fresh module constructed with the SAME rank.
    fresh = SVDQuantFP8BlockScaleLinear(
        in_features=in_f, out_features=out_f, rank=24, bias=True,
        dtype=torch.bfloat16,
    ).to(device)
    fresh.load_state_dict(sd)
    torch.testing.assert_close(fresh(x), out_before, rtol=0, atol=0)


def test_state_dict_load_syncs_rank(device):
    """Loading a checkpoint into a module built with a different rank works."""
    in_f, out_f = 128, 128
    linear = _make_linear(in_f, out_f, False, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=24)
    x = torch.randn(8, in_f, dtype=torch.bfloat16, device=device)
    out_before = svd(x)

    sd = svd.state_dict()
    fresh = SVDQuantFP8BlockScaleLinear(
        in_features=in_f, out_features=out_f, rank=8, bias=False,
        dtype=torch.bfloat16,
    ).to(device)
    fresh.load_state_dict(sd)
    assert fresh.rank == 24
    torch.testing.assert_close(fresh(x), out_before, rtol=0, atol=0)


def test_stability_with_dead_channel(device):
    """A zero weight column + nonzero act_scales must not produce NaN/Inf."""
    in_f, out_f = 256, 256
    torch.manual_seed(9)
    w = (torch.randn(out_f, in_f, device=device) * (in_f ** -0.5)).to(torch.bfloat16)
    w[:, 5] = 0.0  # dead input channel
    linear = _make_linear(in_f, out_f, False, torch.bfloat16, device, weight=w)

    act_scales = torch.rand(in_f, device=device) * 3
    act_scales[5] = 0.0
    svd = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=16, act_scales=act_scales,
    )
    for t in (svd.weight_fp8.float(), svd.weight_sf, svd.lora_down.float(),
              svd.lora_up.float(), svd.inv_smooth):
        assert torch.isfinite(t).all()

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    out = svd(x)
    assert torch.isfinite(out.float()).all()


def test_rejects_unaligned_in_features(device):
    with pytest.raises(ValueError):
        SVDQuantFP8BlockScaleLinear(in_features=127, out_features=128)


def test_rank_zero_degenerates_to_plain_fp8(device):
    """rank=0 (no smoothing) should match plain FP8 bit-for-bit."""
    in_f, out_f = 256, 256
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd0 = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=0, gemm_backend="auto")
    plain = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(svd0(x), plain(x), rtol=0, atol=0)


# ----------------------------------------------------------------------
# One-shot model conversion + calibration
# ----------------------------------------------------------------------

class _MLP(nn.Module):
    def __init__(self, dims=(512, 1024, 512)):
        super().__init__()
        self.fc1 = nn.Linear(dims[0], dims[1])
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dims[1], dims[2])
        self.head = nn.Linear(dims[2], 130)  # 130 % 16 != 0 -> not convertible

    def forward(self, x):
        return self.head(self.fc2(self.act(self.fc1(x))))


def test_convert_to_svdquant_fp8_replaces_eligible_linears(device):
    torch.manual_seed(3)
    model = _MLP().to(device).to(torch.bfloat16)

    # Load a plain (non-quantized) checkpoint, then SVDQuant in place.
    plain_ckpt = {k: v.clone() for k, v in model.state_dict().items()}
    ref = _MLP().to(device).to(torch.bfloat16)
    ref.load_state_dict(plain_ckpt)

    convert_to_svdquant_fp8(model, rank=32)

    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.fc2, SVDQuantFP8BlockScaleLinear)
    # head has out_features=130 (not %16) -> left as nn.Linear.
    assert isinstance(model.head, nn.Linear)
    assert model.fc1.rank == 32

    x = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    out, ref_out = model(x), ref(x)
    assert out.shape == ref_out.shape
    assert _rel_err(out, ref_out) < 0.1


def test_convert_respects_skip_and_filter(device):
    model = _MLP().to(device).to(torch.bfloat16)
    convert_to_svdquant_fp8(model, rank=16, skip_modules={"fc2"})
    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.fc2, nn.Linear)  # skipped

    model2 = _MLP().to(device).to(torch.bfloat16)
    convert_to_svdquant_fp8(
        model2, rank=16, filter_fn=lambda name, mod: name == "fc1",
    )
    assert isinstance(model2.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model2.fc2, nn.Linear)


def test_collect_act_scales_shapes_and_keys(device):
    model = _MLP().to(device).to(torch.bfloat16)
    calib = [torch.randn(32, 512, dtype=torch.bfloat16, device=device) for _ in range(3)]
    scales = collect_act_scales(model, calib)

    assert "fc1" in scales and "fc2" in scales
    assert scales["fc1"].shape == (512,)
    assert scales["fc2"].shape == (1024,)
    assert torch.isfinite(scales["fc1"]).all()
    # Running max is >= the max of a single batch.
    single = calib[0].float().abs().amax(dim=0)
    assert torch.all(scales["fc1"] >= single - 1e-3)


def test_calibrate_then_convert_end_to_end(device):
    """The full 'plain ckpt -> calibrate -> SVDQuant with smoothing' flow."""
    torch.manual_seed(4)
    model = _MLP().to(device).to(torch.bfloat16)
    ref = _MLP().to(device).to(torch.bfloat16)
    ref.load_state_dict(model.state_dict())

    calib = [torch.randn(32, 512, dtype=torch.bfloat16, device=device) for _ in range(4)]
    scales = collect_act_scales(model, calib)

    convert_to_svdquant_fp8(model, rank=32, act_scales=scales, alpha=0.5)
    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)

    x = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    assert _rel_err(model(x), ref(x)) < 0.1


def test_act_scale_calibration_context_manager(device):
    """The context-manager form is signature-agnostic and removes hooks."""
    model = _MLP().to(device).to(torch.bfloat16)
    n_before = sum(len(m._forward_pre_hooks) for m in model.modules())

    with act_scale_calibration(model) as scales:
        model(torch.randn(8, 512, dtype=torch.bfloat16, device=device))
        assert "fc1" in scales
    # Hooks removed on exit.
    n_after = sum(len(m._forward_pre_hooks) for m in model.modules())
    assert n_after == n_before


# ----------------------------------------------------------------------
# __main__ : quick benefit demo
# ----------------------------------------------------------------------

def _demo():
    if not torch.cuda.is_available():
        print("CUDA not available; skipping demo")
        return
    dev = torch.device("cuda")
    N = K = 1024
    dtype = torch.bfloat16
    w = _spiked_weight(N, K, dev, dtype)
    linear = nn.Linear(K, N, bias=False, device=dev, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(w)

    x = torch.randn(256, K, dtype=dtype, device=dev)
    ref = linear(x)

    plain = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")
    plain_err = _rel_err(plain(x), ref)
    print(f"plain FP8 block-scale rel_err = {plain_err:.4f}")
    for rank in (0, 8, 16, 32, 64):
        m = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=rank, gemm_backend="auto")
        print(f"SVDQuant+FP8 rank={rank:3d} rel_err = {_rel_err(m(x), ref):.4f}")


if __name__ == "__main__":
    _demo()
    pytest.main([__file__, "-v"])
