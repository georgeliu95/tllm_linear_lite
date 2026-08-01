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
test_fp8_blockscale_quantize.py - correctness tests for the FP8 1x128 / 128x128
block-scale quantize ops.

Strategy:
  - Dequantize the kernel output (fp8 * scale_fp32) and compare to the original
    bf16 input. FP8 E4M3 has non-uniform spacing; near max magnitude the half-ULP
    is 16 scaled values, so amax(block)/28 is a realistic worst-case bound.
  - Verify that scales returned for the row-major / deepgemm layouts agree
    (i.e., the two layouts only differ in storage order, not the values).
  - Verify the UE8M0 path: scale values are powers of two.

Run with:
    pytest tests/test_fp8_blockscale_quantize.py -v
"""

from __future__ import annotations

import math

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.ops.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)


# FP8 E4M3 max magnitude.
_FP8_E4M3_MAX = 448.0


def _dequant_act_row_major(fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct a [M, K] FP32 tensor from FP8 + row-major [M, K/128] scales."""
    m, k = fp8.shape
    k_blocks = scales.shape[1]
    assert scales.shape[0] == m and k_blocks * 128 == k or k_blocks * 128 >= k
    fp32 = fp8.to(torch.float32)
    # Broadcast scale across each 128-element block in K.
    scales_expanded = scales[:, :, None].expand(m, k_blocks, 128).reshape(m, k_blocks * 128)
    return fp32 * scales_expanded[:, :k]


def _dequant_weight(fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct [N, K] from FP8 + [N/128, K/128] block scales."""
    n, k = fp8.shape
    n_blocks, k_blocks = scales.shape
    fp32 = fp8.to(torch.float32)
    scales_expanded = (
        scales[:, None, :, None]
        .expand(n_blocks, 128, k_blocks, 128)
        .reshape(n_blocks * 128, k_blocks * 128)
    )
    return fp32 * scales_expanded[:n, :k]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# 1x128 quantize tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(128, 128), (256, 4096), (1024, 7168), (33, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_1x128_row_major_reconstructs(shape, dtype, device):
    """FP8 + row-major scale should reconstruct the input within FP8 precision."""
    m, k = shape
    if k % 16 != 0:
        pytest.skip("K must be a multiple of 16")
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=dtype, device=device) * 8.0

    fp8, sf = fp8_blockscale_quantize_act(x, sf_layout="row_major")
    assert fp8.shape == (m, k)
    assert fp8.dtype == torch.float8_e4m3fn
    expected_k_blocks = (k + 127) // 128
    assert sf.shape == (m, expected_k_blocks)
    assert sf.dtype == torch.float32

    recon = _dequant_act_row_major(fp8, sf)

    # FP8 E4M3 spacing grows with exponent. Near max magnitude, half-ULP is 16
    # scaled values, i.e. about amax/28; use amax/20 to include input rounding.
    x_f32 = x.to(torch.float32)
    abs_err = (recon - x_f32).abs()
    rel_tol = x_f32.abs().max().item() / 20.0
    assert abs_err.max().item() <= rel_tol, (
        f"max abs err {abs_err.max().item():.4f} > tol {rel_tol:.4f}")


@pytest.mark.parametrize("shape", [(64, 256), (200, 512)])
def test_quantize_1x128_layouts_agree(shape, device):
    """Row-major scales and deepgemm scales should encode the same values."""
    m, k = shape
    torch.manual_seed(1)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 4.0

    _, sf_row = fp8_blockscale_quantize_act(x, sf_layout="row_major")
    _, sf_dg = fp8_blockscale_quantize_act(x, sf_layout="deepgemm")

    k_blocks = sf_row.shape[1]
    # deepgemm: [k_blocks, pad4(m)], only the first m rows are meaningful.
    sf_dg_as_row = sf_dg[:, :m].transpose(0, 1).contiguous()
    torch.testing.assert_close(sf_row, sf_dg_as_row, rtol=0, atol=0)


def test_quantize_1x128_ue8m0(device):
    """UE8M0 dequant scales must be exact powers of two."""
    m, k = 64, 512
    torch.manual_seed(2)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 4.0

    _, sf = fp8_blockscale_quantize_act(x, sf_layout="row_major", use_ue8m0=True)

    # Every nonzero scale must be 2^k for some integer k (across the full FP32 range).
    sf_cpu = sf.float().cpu().numpy()
    nonzero = sf_cpu[sf_cpu > 0]
    log2 = torch.log2(torch.from_numpy(nonzero))
    err = (log2 - log2.round()).abs().max().item()
    assert err < 1e-5, f"UE8M0 scales not power-of-two (max log2 err {err})"


# ---------------------------------------------------------------------------
# 128x128 quantize tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(128, 128), (256, 4096), (1024, 7168), (300, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_128x128_reconstructs(shape, dtype, device):
    n, k = shape
    if k % 16 != 0:
        pytest.skip("K must be a multiple of 16")
    torch.manual_seed(3)
    x = torch.randn(n, k, dtype=dtype, device=device) * 8.0

    fp8, sf = fp8_blockscale_quantize_weight(x)
    assert fp8.shape == (n, k)
    assert fp8.dtype == torch.float8_e4m3fn
    expected_n_blocks = (n + 127) // 128
    expected_k_blocks = (k + 127) // 128
    assert sf.shape == (expected_n_blocks, expected_k_blocks)

    recon = _dequant_weight(fp8, sf)

    x_f32 = x.to(torch.float32)
    abs_err = (recon - x_f32).abs()
    # Same FP8 E4M3 spacing bound as the 1x128 activation path.
    tol = x_f32.abs().max().item() / 20.0
    assert abs_err.max().item() <= tol, (
        f"max abs err {abs_err.max().item():.4f} > tol {tol:.4f}")


# ---------------------------------------------------------------------------
# Shape / dtype validation
# ---------------------------------------------------------------------------


def test_quantize_rejects_fp32_input(device):
    x = torch.randn(64, 128, dtype=torch.float32, device=device)
    with pytest.raises(Exception):
        fp8_blockscale_quantize_act(x)


def test_quantize_rejects_cpu_input():
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    with pytest.raises(Exception):
        fp8_blockscale_quantize_act(x)


def test_quantize_rejects_bad_sf_layout(device):
    x = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError):
        fp8_blockscale_quantize_act(x, sf_layout="bogus")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
