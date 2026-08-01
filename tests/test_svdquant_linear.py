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

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import SVDQuantFP8BlockScaleLinear
from tllm_linear_lite.layers.linear.svdquant_linear import (
    SVDQuantLinear,
    convert_to_svdquant,
    normalize_svdquant_implementation,
)


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def test_implementation_aliases():
    assert normalize_svdquant_implementation("fp8") == "fp8_blockscale"
    assert normalize_svdquant_implementation("fp8-blockscale") == "fp8_blockscale"
    assert normalize_svdquant_implementation("nvfp4") == "nvfp4_fused"
    assert normalize_svdquant_implementation("nvfp4-fused") == "nvfp4_fused"
    with pytest.raises(ValueError, match="implementation must be one of"):
        normalize_svdquant_implementation("unknown")


def test_factory_default_backend_preserves_fp8_path(device):
    linear = nn.Linear(128, 128, bias=True, device=device, dtype=torch.bfloat16)
    svd = SVDQuantLinear.from_linear(linear, rank=16)
    assert isinstance(svd, SVDQuantFP8BlockScaleLinear)
    assert svd.gemm_backend == "auto"


class _TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, 130)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_convert_to_svdquant_default_backend_preserves_fp8_path(device):
    model = _TinyMLP().to(device).to(torch.bfloat16)
    convert_to_svdquant(model, rank=16)
    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.fc2, nn.Linear)


def test_nvfp4_backend_requires_static_activation_scale(device):
    linear = nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a static activation scale"):
        SVDQuantLinear.from_linear(
            linear,
            implementation="nvfp4_fused",
            rank=32,
        )
