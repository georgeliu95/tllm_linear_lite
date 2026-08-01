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

"""Blackwell integration coverage for empirical NVFP4 backend selection."""

from __future__ import annotations

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads the extension
from tllm_linear_lite.ops.gemm.nvfp4.autotune import (
    clear_nvfp4_autotune_cache,
    get_nvfp4_autotune_selections,
)
from tllm_linear_lite.ops.gemm.nvfp4 import nvfp4_gemm
from tllm_linear_lite.layers.linear.nvfp4_dynamic_linear import NVFP4DynamicLinear


def _sm_version() -> int:
    if not torch.cuda.is_available():
        return -1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


requires_blackwell = pytest.mark.skipif(
    _sm_version() not in (100, 103, 110, 120, 121),
    reason="requires a Blackwell NVFP4 GPU",
)


def _make_inputs(
    m: int,
    n: int,
    k: int,
) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(1234)
    act = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    act_scale = 2688.0 / act.abs().amax().float()
    weight_scale = 2688.0 / weight.abs().amax().float()
    act_fp4, act_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        act,
        act_scale,
        16,
        False,
        True,
    )
    weight_fp4, weight_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        weight,
        weight_scale,
        16,
        False,
        True,
    )
    alpha = (act_scale * weight_scale).reciprocal().reshape(1)
    return act_fp4, weight_fp4, act_sf, weight_sf, alpha


@requires_blackwell
def test_autotune_matches_reference_and_reuses_shape_selection() -> None:
    # Given
    operands = _make_inputs(64, 128, 256)
    expected = nvfp4_gemm(*operands, backend="cublaslt")
    clear_nvfp4_autotune_cache()

    # When
    first = nvfp4_gemm(*operands, backend="autotune")
    first_selections = get_nvfp4_autotune_selections()
    second = nvfp4_gemm(*operands, backend="autotune")
    second_selections = get_nvfp4_autotune_selections()

    # Then
    torch.testing.assert_close(
        first.float(),
        expected.float(),
        rtol=0.05,
        atol=0.05,
    )
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    assert len(first_selections) == 1
    assert second_selections == first_selections
    assert first_selections[0].backend in {
        measurement.backend
        for measurement in first_selections[0].measurements
    }


@requires_blackwell
def test_dynamic_linear_runs_with_autotune_backend() -> None:
    # Given
    torch.manual_seed(1234)
    linear = torch.nn.Linear(
        256,
        128,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    tuned = NVFP4DynamicLinear.from_linear(
        linear,
        gemm_backend="autotune",
    )
    reference = NVFP4DynamicLinear.from_linear(
        linear,
        gemm_backend="cublaslt",
    )

    # When
    actual = tuned(x)
    expected = reference(x)

    # Then
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=0.05,
        atol=0.05,
    )
