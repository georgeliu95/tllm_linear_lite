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
test_fp8_blackwell_trtllm_gen_linear.py - FP8BlockScaleDynamicLinear and
SVDQuantFP8BlockScaleLinear coverage for the Blackwell trtllm-gen backend.

The Linear modules need no new API: they resolve the backend, then quantize the
activation with that backend's required scale layout before the GEMM. These tests
confirm the trtllm-gen path produces correct output (vs a bf16 reference and vs the
cuBLASLt backend), and that bias is added exactly once.

Run on a B200/SM100 node (extension built with TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1):
    pytest tests/test_fp8_blackwell_trtllm_gen_linear.py -q -s
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import SVDQuantFP8BlockScaleLinear

_OP_NAME = "trtllm_gen_fp8_blockscale_gemm"


def _sm_version() -> int:
    if not torch.cuda.is_available():
        return -1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


_SM = _sm_version()
_OP_BUILT = hasattr(torch.ops.tllm_linear_lite, _OP_NAME)

requires_trtllm_gen = pytest.mark.skipif(
    not (_SM in (100, 103) and _OP_BUILT),
    reason="requires Blackwell SM100/SM103 and the trtllm_gen op",
)


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)


@requires_trtllm_gen
@pytest.mark.parametrize("bias", [False, True])
def test_dynamic_linear_trtllm_gen_matches_bf16_reference(bias):
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512  # K%128==0, N%16==0
    torch.manual_seed(0)
    lin = nn.Linear(k, n, bias=bias, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)

    mod = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="trtllm_gen")
    out = mod(x)
    ref = lin(x)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert _rel_err(out, ref) < 0.1


@requires_trtllm_gen
def test_dynamic_linear_trtllm_gen_matches_cublaslt():
    # Same weights + activation, different GEMM backend -> outputs agree within
    # FP8/accumulation rounding. M%4==0 so cuBLASLt is also valid.
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(1)
    lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)

    out_tg = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="trtllm_gen")(x)
    try:
        out_cb = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="cublaslt")(x)
    except RuntimeError as exc:
        pytest.skip(f"cuBLASLt FP8 blockscale unsupported on this platform: {exc}")
    assert _rel_err(out_tg, out_cb) < 0.02


@requires_trtllm_gen
def test_dynamic_linear_trtllm_gen_bias_added_once():
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(2)
    lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)

    mod_bias = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="trtllm_gen")
    out_bias = mod_bias(x)

    lin_nobias = nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device=device)
    lin_nobias.weight.data.copy_(lin.weight.data)
    out_nobias = FP8BlockScaleDynamicLinear.from_linear(lin_nobias, gemm_backend="trtllm_gen")(x)

    # out_bias should equal out_nobias + bias (added exactly once).
    torch.testing.assert_close(out_bias, out_nobias + lin.bias, rtol=2e-2, atol=2e-2)


@requires_trtllm_gen
@pytest.mark.parametrize("bias", [False, True])
def test_svdquant_linear_trtllm_gen_matches_reference(bias):
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(3)
    lin = nn.Linear(k, n, bias=bias, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)

    svd = SVDQuantFP8BlockScaleLinear.from_linear(lin, rank=32, gemm_backend="trtllm_gen")
    out = svd(x)
    ref = lin(x)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert out.isfinite().all()
    # SVDQuant (low-rank + FP8 residual) is at least as accurate as plain FP8.
    assert _rel_err(out, ref) < 0.1


@requires_trtllm_gen
def test_svdquant_linear_trtllm_gen_matches_cublaslt():
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(4)
    lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)

    out_tg = SVDQuantFP8BlockScaleLinear.from_linear(lin, rank=32, gemm_backend="trtllm_gen")(x)
    try:
        out_cb = SVDQuantFP8BlockScaleLinear.from_linear(lin, rank=32, gemm_backend="cublaslt")(x)
    except RuntimeError as exc:
        pytest.skip(f"cuBLASLt FP8 blockscale unsupported on this platform: {exc}")
    assert _rel_err(out_tg, out_cb) < 0.02


# --------------------------------------------------------------------------- #
# gemm_backend="auto" must select trtllm_gen on SM100/103 and match explicit.
# --------------------------------------------------------------------------- #
@requires_trtllm_gen
def test_dynamic_linear_auto_matches_explicit_trtllm_gen():
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(5)
    lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    out_auto = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="auto")(x)
    out_explicit = FP8BlockScaleDynamicLinear.from_linear(lin, gemm_backend="trtllm_gen")(x)
    torch.testing.assert_close(out_auto, out_explicit, rtol=0, atol=0)


@requires_trtllm_gen
def test_svdquant_linear_auto_matches_explicit_trtllm_gen():
    device = torch.device("cuda")
    m, k, n = 64, 2048, 512
    torch.manual_seed(6)
    lin = nn.Linear(k, n, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) / (k ** 0.5)
    out_auto = SVDQuantFP8BlockScaleLinear.from_linear(lin, rank=32, gemm_backend="auto")(x)
    out_explicit = SVDQuantFP8BlockScaleLinear.from_linear(lin, rank=32, gemm_backend="trtllm_gen")(x)
    torch.testing.assert_close(out_auto, out_explicit, rtol=0, atol=0)
