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
test_fp8_blackwell_trtllm_gen.py - correctness/contract tests for the Blackwell
trtllm-gen FP8 block-scale GEMM op (SM100/SM103).

The op consumes:
  - act_fp8    [M, K]          FP8 E4M3
  - weight_fp8 [N, K]          FP8 E4M3
  - act_sf     [ceil(K/128), M]   FP32 row-major, contiguous (NOT [M, K/128])
  - weight_sf  [ceil(N/128), K/128] FP32 row-major
and returns BF16 [M, N].

All hardware-dependent tests are guarded so collection never touches CUDA on a
CUDA-less / non-Blackwell node.

Run on a B200/SM100 node (extension built with TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1):
    pytest tests/test_fp8_blackwell_trtllm_gen.py -q -s
"""

from __future__ import annotations

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.ops.gemm.fp8_blockscale import fp8_blockscale_gemm, required_sf_layout
from tllm_linear_lite.ops.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)

_OP_NAME = "trtllm_gen_fp8_blockscale_gemm"


def _sm_version() -> int:
    """SM version, or -1 when CUDA is unavailable (safe at import / collection)."""
    if not torch.cuda.is_available():
        return -1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


_SM = _sm_version()
_OP_BUILT = hasattr(torch.ops.tllm_linear_lite, _OP_NAME)

requires_trtllm_gen = pytest.mark.skipif(
    not (_SM in (100, 103) and _OP_BUILT),
    reason="requires Blackwell SM100/SM103 and the trtllm_gen op (built with "
    "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1)",
)

# TRT-LLM unit-test (K, N) shape matrix + M sweep.
_KN_SHAPES = [
    (7168, 2112),
    (1536, 24576),
    (512, 32768),
    (16384, 7168),
    (7168, 4096),
    (2048, 7168),
    (1024, 1024),
]
_M_VALUES = [7, 64, 128, 4096]


# --------------------------------------------------------------------------- #
# Reference dequantization
# --------------------------------------------------------------------------- #
def _dequant_act_trtllm_gen(fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp8 [M, K] + sf [ceil(K/128), M] -> FP32 [M, K]."""
    m, k = fp8.shape
    k_blocks = sf.shape[0]
    f = fp8.to(torch.float32)
    # scale of element (mi, ki) is sf[ki // 128, mi]; build an [M, K] scale map.
    s = sf.transpose(0, 1)[:, :, None].expand(m, k_blocks, 128).reshape(m, k_blocks * 128)
    return f * s[:, :k]


def _dequant_weight(fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp8 [N, K] + sf [ceil(N/128), ceil(K/128)] -> FP32 [N, K]."""
    n, k = fp8.shape
    n_blocks, k_blocks = sf.shape
    f = fp8.to(torch.float32)
    expanded = (
        sf[:, None, :, None]
        .expand(n_blocks, 128, k_blocks, 128)
        .reshape(n_blocks * 128, k_blocks * 128)
    )
    return f * expanded[:n, :k]


def _make_inputs(m, n, k, device, dtype=torch.bfloat16):
    torch.manual_seed(1234)
    a = torch.randn(m, k, dtype=dtype, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=dtype, device=device) / (k ** 0.5)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout="trtllm_gen")
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)
    return a_fp8, a_sf, b_fp8, b_sf


# --------------------------------------------------------------------------- #
# The activation scale layout the quantizer emits for "trtllm_gen".
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
@pytest.mark.parametrize("m", [7, 64, 128])
def test_trtllm_gen_layout_shape(m):
    device = torch.device("cuda")
    k, n = 7168, 2112
    a_fp8, a_sf, _b_fp8, b_sf = _make_inputs(m, n, k, device)
    assert required_sf_layout("trtllm_gen") == "trtllm_gen"
    assert tuple(a_sf.shape) == (k // 128, m), "act_sf must be [ceil(K/128), M]"
    assert a_sf.is_contiguous()
    assert tuple(b_sf.shape) == ((n + 127) // 128, k // 128)


# --------------------------------------------------------------------------- #
# Direct-op correctness across the TRT-LLM shape matrix.
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
@pytest.mark.parametrize("kn", _KN_SHAPES)
@pytest.mark.parametrize("m", _M_VALUES)
def test_trtllm_gen_matches_dequant_reference(kn, m):
    device = torch.device("cuda")
    k, n = kn
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(m, n, k, device)

    out = fp8_blockscale_gemm(
        a_fp8, b_fp8, a_sf, b_sf, output_dtype=torch.bfloat16, backend="trtllm_gen"
    )
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16

    a_ref = _dequant_act_trtllm_gen(a_fp8, a_sf)
    b_ref = _dequant_weight(b_fp8, b_sf)
    ref = (a_ref @ b_ref.t()).to(torch.float32)

    diff = (out.float() - ref).abs()
    rel = diff.max().item() / (ref.abs().max().item() + 1e-6)
    # Directional tolerance: dequant-reference relative error < 5%.
    assert rel < 0.05, f"max relative error {rel:.4f} too high (M={m}, K={k}, N={n})"


# --------------------------------------------------------------------------- #
# Workspace / module-cache stress (repeats, multiple shapes, two streams).
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
def test_trtllm_gen_stress_repeat_multishape_multistream():
    device = torch.device("cuda")
    shapes = [(7, 2112, 7168), (64, 4096, 7168), (128, 1024, 1024)]
    inputs = [_make_inputs(m, n, k, device) for (m, n, k) in shapes]

    # Repeated calls on the default stream.
    for _ in range(3):
        for (a_fp8, a_sf, b_fp8, b_sf) in inputs:
            out = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="trtllm_gen")
            assert out.isfinite().all()

    # Two non-default streams.
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    a_fp8, a_sf, b_fp8, b_sf = inputs[1]
    with torch.cuda.stream(s1):
        o1 = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="trtllm_gen")
    with torch.cuda.stream(s2):
        o2 = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="trtllm_gen")
    torch.cuda.synchronize()
    torch.testing.assert_close(o1, o2, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Negative: unsupported dtype / shape / non-contiguous raise clearly.
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
def test_trtllm_gen_rejects_non_bf16_output():
    device = torch.device("cuda")
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(64, 2112, 7168, device)
    with pytest.raises((RuntimeError, ValueError)):
        torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm(
            a_fp8, b_fp8, a_sf, b_sf, torch.float16
        )


@requires_trtllm_gen
def test_trtllm_gen_rejects_bad_n():
    device = torch.device("cuda")
    # N % 16 != 0
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(64, 2120, 7168, device)
    with pytest.raises((RuntimeError, ValueError)):
        torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, None)


# --------------------------------------------------------------------------- #
# Negative: shape-incompatible wrong layout MUST raise;
# shape-compatible-but-wrong layout MUST fail the correctness check.
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
def test_trtllm_gen_wrong_layout_shape_raises():
    device = torch.device("cuda")
    m, n, k = 64, 2112, 7168
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(m, n, k, device)
    # Transpose act_sf to [M, K/128] (the cuBLASLt row-major layout) -> wrong shape.
    a_sf_wrong = a_sf.transpose(0, 1).contiguous()  # [M, K/128]
    assert tuple(a_sf_wrong.shape) == (m, k // 128)
    with pytest.raises((RuntimeError, ValueError)):
        torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm(
            a_fp8, b_fp8, a_sf_wrong, b_sf, None
        )


@requires_trtllm_gen
def test_trtllm_gen_layout_sensitive():
    # A shape-compatible but semantically-scrambled activation scale (here: M=K/128
    # square-ish case made compatible by permuting rows) must change the result,
    # i.e. the backend is sensitive to scale-factor content/layout.
    device = torch.device("cuda")
    m, n, k = 56, 2112, 7168  # k//128 = 56 == m so a transpose stays shape-compatible
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(m, n, k, device)
    assert a_sf.shape[0] == a_sf.shape[1] == m

    out_correct = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="trtllm_gen")
    out_scrambled = fp8_blockscale_gemm(
        a_fp8, b_fp8, a_sf.transpose(0, 1).contiguous(), b_sf, backend="trtllm_gen"
    )
    # Different scale layout -> materially different output (not silently equal).
    assert not torch.allclose(out_correct.float(), out_scrambled.float(), rtol=1e-2, atol=1e-2)


# --------------------------------------------------------------------------- #
# Explicit dispatch through the public API works on supported hardware.
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
def test_trtllm_gen_explicit_dispatch():
    device = torch.device("cuda")
    a_fp8, a_sf, b_fp8, b_sf = _make_inputs(7, 2112, 7168, device)
    out = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="trtllm_gen")
    assert out.shape == (7, 2112) and out.dtype == torch.bfloat16


# --------------------------------------------------------------------------- #
# Negative: when the op is NOT built, explicit backend raises a clear error.
# (Runs on any node — exercises the dispatcher guard, not the kernel.)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(_OP_BUILT, reason="op is built; the not-built guard cannot be exercised")
def test_trtllm_gen_clear_error_when_not_built():
    # Minimal CPU-side stand-ins; dispatch must fail before touching the kernel.
    a = torch.zeros(8, 256, dtype=torch.float8_e4m3fn)
    b = torch.zeros(16, 256, dtype=torch.float8_e4m3fn)
    asf = torch.zeros(2, 8, dtype=torch.float32)
    bsf = torch.zeros(1, 2, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="trtllm_gen"):
        fp8_blockscale_gemm(a, b, asf, bsf, backend="trtllm_gen")


# --------------------------------------------------------------------------- #
# Further op-level rejection coverage: K%128, non-contiguous, unsupported SM,
# mixed device. These build shape-valid FP8 tensors directly (no quantizer) so
# the op's own validation is exercised before any kernel launch.
# --------------------------------------------------------------------------- #
_OP = torch.ops.tllm_linear_lite


def _valid_fp8_inputs(m, n, k, device):
    a = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device=device)
    b = torch.zeros(n, k, dtype=torch.float8_e4m3fn, device=device)
    a_sf = torch.ones(k // 128, m, dtype=torch.float32, device=device)
    b_sf = torch.ones((n + 127) // 128, k // 128, dtype=torch.float32, device=device)
    return a, b, a_sf, b_sf


def _noncontig_like(t):
    """A non-contiguous tensor with the same shape/dtype/device as `t`."""
    wide = torch.zeros(t.shape[0], t.shape[1] * 2, dtype=t.dtype, device=t.device)
    nc = wide[:, ::2]
    assert not nc.is_contiguous() and tuple(nc.shape) == tuple(t.shape)
    return nc


@requires_trtllm_gen
def test_trtllm_gen_rejects_bad_k():
    device = torch.device("cuda")
    # K=64 is not a multiple of 128 -> rejected before the runner launches.
    a = torch.zeros(16, 64, dtype=torch.float8_e4m3fn, device=device)
    b = torch.zeros(128, 64, dtype=torch.float8_e4m3fn, device=device)
    a_sf = torch.ones(1, 16, dtype=torch.float32, device=device)
    b_sf = torch.ones(1, 1, dtype=torch.float32, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        _OP.trtllm_gen_fp8_blockscale_gemm(a, b, a_sf, b_sf, None)


@requires_trtllm_gen
@pytest.mark.parametrize("which", ["act", "weight", "act_sf", "weight_sf"])
def test_trtllm_gen_rejects_noncontiguous(which):
    device = torch.device("cuda")
    a, b, a_sf, b_sf = _valid_fp8_inputs(64, 2112, 7168, device)
    if which == "act":
        a = _noncontig_like(a)
    elif which == "weight":
        b = _noncontig_like(b)
    elif which == "act_sf":
        a_sf = _noncontig_like(a_sf)
    else:
        b_sf = _noncontig_like(b_sf)
    with pytest.raises((RuntimeError, ValueError)):
        _OP.trtllm_gen_fp8_blockscale_gemm(a, b, a_sf, b_sf, None)


@pytest.mark.skipif(
    _SM in (100, 103) or not _OP_BUILT,
    reason="exercises the non-SM100/103 rejection path; runs on a non-Blackwell node "
    "with the op built (e.g. H100). On SM100/103 the op is supported, so nothing to reject.",
)
def test_trtllm_gen_rejects_unsupported_sm():
    device = torch.device("cuda")
    a, b, a_sf, b_sf = _valid_fp8_inputs(64, 2112, 7168, device)
    with pytest.raises((RuntimeError, ValueError)):
        _OP.trtllm_gen_fp8_blockscale_gemm(a, b, a_sf, b_sf, None)


@pytest.mark.skipif(
    not (_SM in (100, 103) and _OP_BUILT) or torch.cuda.device_count() < 2,
    reason="mixed-device guard needs >= 2 CUDA devices",
)
def test_trtllm_gen_rejects_mixed_device():
    a, b, a_sf, b_sf = _valid_fp8_inputs(64, 2112, 7168, torch.device("cuda:0"))
    b_other = b.to("cuda:1")  # weight on a different device
    with pytest.raises((RuntimeError, ValueError)):
        _OP.trtllm_gen_fp8_blockscale_gemm(a, b_other, a_sf, b_sf, None)
