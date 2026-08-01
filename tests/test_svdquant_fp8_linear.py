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

Covers decomposition algebra, module correctness, serialization, stability,
and input-shape rejection. Accuracy, backend, and conversion responsibilities
live in their correspondingly named test modules.

Run with:
    pytest tests/test_svdquant_fp8_linear.py -v
"""

from __future__ import annotations

import io

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from svdquant_fp8_test_helpers import device, make_linear, relative_error
from tllm_linear_lite.ops.decomposition.svdquant import compute_smoothing, svdquant_decompose
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import (
    SVDQuantFP8BlockScaleLinear,
)
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear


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
    # Compare in float64 to avoid TF32 matmul rounding. The smoothed weight was
    # already formed in float32, so retain a small allowance for that product.
    lhs = (x.double() / s.double().unsqueeze(0)) @ w_hat.double().T
    rhs = x.double() @ w.double().T
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=2e-6)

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
    linear = make_linear(in_features, out_features, bias, dtype, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, gemm_backend="auto")

    torch.manual_seed(0)
    x = torch.randn(32, in_features, dtype=dtype, device=device)

    ref = linear(x)
    out = svd(x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert relative_error(out, ref) < 0.1


def test_forward_handles_3d_input(device):
    in_f, out_f = 256, 128
    linear = make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16)

    x = torch.randn(2, 4, in_f, dtype=torch.bfloat16, device=device)
    out = svd(x)
    assert out.shape == (2, 4, out_f)


# ----------------------------------------------------------------------
# Serialization + stability + rejection
# ----------------------------------------------------------------------

def test_state_dict_roundtrip(device):
    in_f, out_f = 128, 128
    linear = make_linear(in_f, out_f, True, torch.bfloat16, device)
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
    linear = make_linear(in_f, out_f, False, torch.bfloat16, device)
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
    linear = make_linear(in_f, out_f, False, torch.bfloat16, device, weight=w)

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
    linear = make_linear(in_f, out_f, True, torch.bfloat16, device)
    svd0 = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=0, gemm_backend="auto")
    plain = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(svd0(x), plain(x), rtol=0, atol=0)
