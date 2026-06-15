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
test_fp8_blockscale_gemm.py - correctness tests for the cuBLASLt FP8
block-scale GEMM op.

Strategy:
  - Generate bf16 A and B.
  - Quantize both with the lite quantize ops (1x128 for A, 128x128 for B).
  - Run cuBLASLt FP8 BlockScale GEMM.
  - Reference: dequantize A, B back to FP32 and run a plain FP32 matmul.
  - Compare with a tolerance proportional to amax of the result.

Run with:
    pytest tests/test_fp8_blockscale_gemm.py -v
"""

from __future__ import annotations

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.fp8_blockscale_gemm import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)


def _sm_version() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


requires_cublaslt_blockscale = pytest.mark.skipif(
    torch.cuda.is_available() and _sm_version() in (100, 103),
    reason="cuBLASLt VEC128/BLK128x128 block-scale is not supported on Blackwell",
)


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def _dequant_row_major_act(fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    m, k = fp8.shape
    k_blocks = sf.shape[1]
    fp32 = fp8.to(torch.float32)
    expanded = sf[:, :, None].expand(m, k_blocks, 128).reshape(m, k_blocks * 128)
    return fp32 * expanded[:, :k]


def _dequant_weight(fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    n, k = fp8.shape
    n_blocks, k_blocks = sf.shape
    fp32 = fp8.to(torch.float32)
    expanded = (
        sf[:, None, :, None]
        .expand(n_blocks, 128, k_blocks, 128)
        .reshape(n_blocks * 128, k_blocks * 128)
    )
    return fp32 * expanded[:n, :k]


def _dequant_deepgemm_act(fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Reconstruct from FP8 + deepgemm-layout [K/128, pad4(M)] scales."""
    m, k = fp8.shape
    k_blocks = sf.shape[0]
    # [K/128, pad4(M)] -> [M, K/128] row-major equivalent
    sf_row_major = sf[:, :m].transpose(0, 1).contiguous()
    return _dequant_row_major_act(fp8, sf_row_major)


def _run_one_for_backend(m, n, k, dtype, device, backend):
    """Quantize bf16 inputs with the right SF layout for `backend` and run."""
    torch.manual_seed(42)
    a = torch.randn(m, k, dtype=dtype, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=dtype, device=device) / (k ** 0.5)

    sf_layout = required_sf_layout(backend)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout=sf_layout)
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)

    out = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, output_dtype=dtype, backend=backend)
    assert out.shape == (m, n)
    assert out.dtype == dtype

    # Reference: dequantize -> FP32 matmul.
    if sf_layout == "row_major":
        a_ref = _dequant_row_major_act(a_fp8, a_sf)
    else:
        a_ref = _dequant_deepgemm_act(a_fp8, a_sf)
    b_ref = _dequant_weight(b_fp8, b_sf)
    ref = (a_ref @ b_ref.t()).to(dtype)

    return out, ref


def _run_one(m, n, k, dtype, device):
    """Backward-compatible helper used by older cublaslt-only tests."""
    return _run_one_for_backend(m, n, k, dtype, device, "cublaslt")


@pytest.mark.parametrize(
    "shape",
    [
        (16, 128, 128),
        (64, 256, 256),
        (128, 1024, 4096),
        (1024, 4096, 4096),
        (37, 128, 512),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@requires_cublaslt_blockscale
def test_cublaslt_fp8_blockscale_gemm_matches_reference(shape, dtype, device):
    m, n, k = shape
    if k % 128 != 0:
        pytest.skip("cuBLASLt FP8 BlockScale requires K%128==0")
    if m % 4 != 0:
        pytest.skip("cuBLASLt FP8 BlockScale requires M%4==0")
    if n % 16 != 0:
        pytest.skip("cuBLASLt FP8 BlockScale requires N%16==0")

    out, ref = _run_one(m, n, k, dtype, device)

    diff = (out.float() - ref.float()).abs()
    rel = diff.max().item() / (ref.float().abs().max().item() + 1e-6)
    # Two-stage FP8 (input quant + matmul rounding) usually keeps relative error
    # below a few percent; allow 5% for safety on the smallest shapes.
    assert rel < 0.05, f"max relative error {rel:.4f} too high (shape {shape})"


def _quant_for(m, n, k, dtype, device):
    torch.manual_seed(42)
    a = torch.randn(m, k, dtype=dtype, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=dtype, device=device) / (k ** 0.5)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout="row_major")
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)
    return a_fp8, b_fp8, a_sf, b_sf


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
@requires_cublaslt_blockscale
def test_cublaslt_fp8_blockscale_gemm_output_dtype(out_dtype, device):
    a_fp8, b_fp8, a_sf, b_sf = _quant_for(64, 256, 256, torch.bfloat16, device)
    out = fp8_blockscale_gemm(
        a_fp8, b_fp8, a_sf, b_sf, output_dtype=out_dtype, backend="cublaslt",
    )
    assert out.dtype == out_dtype
    assert out.shape == (64, 256)


def test_dispatch_auto_matches_resolved_backend(device):
    """`auto` and the resolved explicit backend should produce identical output."""
    m, n, k = 32, 128, 128
    resolved = resolve_backend(
        "auto", M=m, N=n, K=k, output_dtype=torch.bfloat16,
    )
    sf_layout = required_sf_layout(resolved)

    a = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout=sf_layout)
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)

    out_auto = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="auto")
    out_explicit = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend=resolved)
    torch.testing.assert_close(out_auto, out_explicit, rtol=0, atol=0)


def test_dispatch_rejects_unknown_backend(device):
    """An unknown backend name is rejected with a clear ValueError."""
    m, n, k = 16, 128, 128
    a = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout="row_major")
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)
    with pytest.raises(ValueError):
        fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="definitely_not_a_backend")


@pytest.mark.skipif(_sm_version() != 89, reason="sm89 backend requires Ada (SM89)")
@pytest.mark.parametrize("shape", [(16, 128, 128), (64, 256, 256), (128, 1024, 1024)])
def test_sm89_backend_matches_reference(shape, device):
    m, n, k = shape
    out, ref = _run_one_for_backend(m, n, k, torch.bfloat16, device, "sm89")
    rel = (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)
    assert rel < 0.05, f"sm89 max rel err {rel:.4f} too high (shape {shape})"


@pytest.mark.skipif(_sm_version() != 90, reason="deep_gemm backend requires Hopper (SM90)")
@pytest.mark.parametrize("shape", [(16, 128, 128), (128, 1024, 1024), (1024, 4096, 4096)])
def test_deep_gemm_backend_matches_reference(shape, device):
    m, n, k = shape
    out, ref = _run_one_for_backend(m, n, k, torch.bfloat16, device, "deep_gemm")
    rel = (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)
    assert rel < 0.05, f"deep_gemm max rel err {rel:.4f} too high (shape {shape})"


def test_resolve_backend_follows_sm_version(device):
    sm = _sm_version()
    resolved = resolve_backend(
        "auto", M=1024, N=5120, K=5120, output_dtype=torch.bfloat16,
    )
    if sm == 89:
        assert resolved == "sm89"
    elif sm == 90:
        assert resolved == "deep_gemm"
    elif sm in (100, 103) and hasattr(
        torch.ops.tllm_linear_lite, "trtllm_gen_fp8_blockscale_gemm"
    ):
        # Blackwell with the trtllm_gen op built: BF16 + N%16 + K%128 -> trtllm_gen.
        assert resolved == "trtllm_gen"
    else:
        assert resolved == "cublaslt"


def test_resolve_backend_auto_policy_without_cuda():
    """Shape/dtype-aware policy should be testable without a real target GPU."""
    assert (
        resolve_backend(
            "auto", M=128, N=5120, K=5120,
            output_dtype=torch.bfloat16, sm=90,
        )
        == "cublaslt"
    )
    assert (
        resolve_backend("auto", M=128, N=5120, K=5120, sm=90)
        == "cublaslt"
    )
    assert (
        resolve_backend(
            "auto", M=8192, N=5120, K=5120,
            output_dtype=torch.bfloat16, sm=90,
        )
        == "deep_gemm"
    )
    assert (
        resolve_backend(
            "auto", M=128, N=5120, K=5120,
            output_dtype=torch.float16, sm=90,
        )
        == "cublaslt"
    )
    assert (
        resolve_backend(
            "auto", M=128, N=256, K=512,
            output_dtype=torch.bfloat16, sm=89,
        )
        == "sm89"
    )
    assert (
        resolve_backend(
            "auto", M=128, N=144, K=512,
            output_dtype=torch.bfloat16, sm=89,
        )
        == "cublaslt"
    )
    if hasattr(torch.ops.tllm_linear_lite, "trtllm_gen_fp8_blockscale_gemm"):
        assert (
            resolve_backend(
                "auto", M=128, N=5120, K=5120,
                output_dtype=torch.bfloat16, sm=100,
            )
            == "trtllm_gen"
        )
    with pytest.raises(ValueError, match="No FP8 blockscale GEMM backend"):
        resolve_backend(
            "auto", M=128, N=5120, K=5120,
            output_dtype=torch.float16, sm=100,
        )

    with pytest.raises(ValueError, match="No FP8 blockscale GEMM backend"):
        resolve_backend(
            "auto", M=2, N=144, K=512,
            output_dtype=torch.float16, sm=90,
        )


@requires_cublaslt_blockscale
def test_gemm_with_bias(device):
    m, n, k = 32, 128, 128
    a = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    bias = torch.randn(n, dtype=torch.bfloat16, device=device)
    a_fp8, a_sf = fp8_blockscale_quantize_act(a, sf_layout="row_major")
    b_fp8, b_sf = fp8_blockscale_quantize_weight(b)

    out = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, bias=bias, backend="cublaslt")
    out_no_bias = fp8_blockscale_gemm(a_fp8, b_fp8, a_sf, b_sf, backend="cublaslt")
    torch.testing.assert_close(out, out_no_bias + bias, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
