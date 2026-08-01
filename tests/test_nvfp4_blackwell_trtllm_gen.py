# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Blackwell contract tests for the explicit TRTLLMGen NVFP4 backend."""

from __future__ import annotations

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads the extension
from tllm_linear_lite.ops.gemm.nvfp4 import nvfp4_gemm
from tllm_linear_lite.layers.linear.nvfp4_dynamic_linear import NVFP4DynamicLinear

_OP_NAME = "trtllm_gen_fp4_gemm"


def _sm_version() -> int:
    if not torch.cuda.is_available():
        return -1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


_SM = _sm_version()
_OP_BUILT = hasattr(torch.ops.tllm_linear_lite, _OP_NAME)
requires_trtllm_gen = pytest.mark.skipif(
    not (_SM in (100, 103) and _OP_BUILT),
    reason="requires SM100/SM103 and a full build with TRTLLMGen enabled",
)


def _make_inputs(m: int, n: int, k: int):
    torch.manual_seed(1234)
    device = torch.device("cuda")
    act = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=device)
    act_scale = 2688.0 / act.abs().amax().float()
    weight_scale = 2688.0 / weight.abs().amax().float()
    act_fp4, act_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        act, act_scale, 16, False, True
    )
    weight_fp4, weight_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        weight, weight_scale, 16, False, True
    )
    alpha = (act_scale * weight_scale).reciprocal().reshape(1)
    return act_fp4, weight_fp4, act_sf, weight_sf, alpha


@requires_trtllm_gen
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 256), (64, 128, 256), (128, 128, 256), (256, 128, 512)],
)
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_trtllm_gen_matches_supported_reference(shape, out_dtype):
    operands = _make_inputs(*shape)
    actual = nvfp4_gemm(*operands, output_dtype=out_dtype, backend="trtllm_gen")
    reference_backend = (
        "cublaslt"
        if out_dtype == torch.float32
        else "cutlass"
    )
    expected = nvfp4_gemm(
        *operands,
        output_dtype=out_dtype,
        backend=reference_backend,
    )

    assert actual.shape == expected.shape
    assert actual.dtype == out_dtype
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.05, atol=0.05)


@requires_trtllm_gen
def test_trtllm_gen_bias_is_applied_once():
    operands = _make_inputs(128, 128, 256)
    bias = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    without_bias = nvfp4_gemm(*operands, backend="trtllm_gen")
    with_bias = nvfp4_gemm(*operands, bias=bias, backend="trtllm_gen")
    torch.testing.assert_close(with_bias, without_bias + bias)


@requires_trtllm_gen
@pytest.mark.parametrize("shape", [(128, 64, 256), (128, 128, 224)])
def test_trtllm_gen_rejects_unsafe_shape(shape):
    m, n, k = shape
    packed_k = k // 2
    device = torch.device("cuda")
    act = torch.zeros(m, packed_k, dtype=torch.uint8, device=device)
    weight = torch.zeros(n, packed_k, dtype=torch.uint8, device=device)
    sf_cols = (k // 16 + 3) // 4 * 4
    act_sf = torch.zeros(((m + 127) // 128) * 128 * sf_cols, dtype=torch.uint8, device=device)
    weight_sf = torch.zeros(((n + 127) // 128) * 128 * sf_cols, dtype=torch.uint8, device=device)
    alpha = torch.ones(1, dtype=torch.float32, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        torch.ops.tllm_linear_lite.trtllm_gen_fp4_gemm(
            act, weight, act_sf, weight_sf, alpha, torch.bfloat16
        )


@requires_trtllm_gen
def test_trtllm_gen_rejects_bad_scale_payload():
    act, weight, act_sf, weight_sf, alpha = _make_inputs(128, 128, 256)
    with pytest.raises((RuntimeError, ValueError), match="act_sf"):
        torch.ops.tllm_linear_lite.trtllm_gen_fp4_gemm(
            act, weight, act_sf[:-1], weight_sf, alpha, torch.bfloat16
        )


@requires_trtllm_gen
def test_trtllm_gen_multistream_is_deterministic():
    operands = _make_inputs(256, 128, 512)
    stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(stream_a):
        out_a = nvfp4_gemm(*operands, backend="trtllm_gen")
    with torch.cuda.stream(stream_b):
        out_b = nvfp4_gemm(*operands, backend="trtllm_gen")
    torch.cuda.synchronize()
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)


@requires_trtllm_gen
def test_trtllm_gen_dynamic_linear_matches_cutlass():
    torch.manual_seed(1234)
    linear = torch.nn.Linear(
        256,
        128,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    trtllm_gen = NVFP4DynamicLinear.from_linear(
        linear,
        gemm_backend="trtllm_gen",
    )
    cutlass = NVFP4DynamicLinear.from_linear(
        linear,
        gemm_backend="cutlass",
    )

    with torch.no_grad():
        actual = trtllm_gen(x)
        expected = cutlass(x)

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=0.05,
        atol=0.05,
    )
