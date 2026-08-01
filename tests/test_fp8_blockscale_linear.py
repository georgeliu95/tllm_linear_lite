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
test_fp8_blockscale_linear.py - end-to-end tests for FP8BlockScaleDynamicLinear.

Verifies:
  - from_linear() builds the FP8 module and reproduces the original nn.Linear
    outputs within FP8 precision.
  - forward() handles 2-D and 3-D inputs.
  - state_dict round-trip (save/load) restores the same outputs.
  - Bias is correctly applied.

Run with:
    pytest tests/test_fp8_blockscale_linear.py -v
"""

from __future__ import annotations

import io

import pytest
import torch
import torch.nn as nn

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear


def _sm_version() -> int:
    if not torch.cuda.is_available():
        return -1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def _make_linear(in_f: int, out_f: int, bias: bool, dtype, device) -> nn.Linear:
    torch.manual_seed(7)
    linear = nn.Linear(in_f, out_f, bias=bias, device=device, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(torch.randn_like(linear.weight) * (in_f ** -0.5))
        if bias:
            linear.bias.copy_(torch.randn_like(linear.bias) * 0.1)
    return linear


@pytest.mark.parametrize("in_features, out_features", [(128, 128), (4096, 4096), (512, 256)])
@pytest.mark.parametrize("bias", [True, False])
def test_from_linear_matches_within_fp8_tolerance(in_features, out_features, bias, device):
    if in_features % 128 != 0:
        pytest.skip("FP8 BlockScale Linear requires in_features%128==0")
    if out_features % 16 != 0:
        pytest.skip("FP8 BlockScale Linear requires out_features%16==0")

    dtype = torch.bfloat16
    linear = _make_linear(in_features, out_features, bias, dtype, device)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

    torch.manual_seed(0)
    x = torch.randn(32, in_features, dtype=dtype, device=device)

    ref = linear(x)
    out = fp8(x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype

    rel = (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)
    assert rel < 0.1, f"FP8 vs ref relative error {rel:.4f} too high"


def test_forward_handles_3d_input(device):
    in_f, out_f = 256, 128
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear)

    x = torch.randn(2, 4, in_f, dtype=torch.bfloat16, device=device)
    out = fp8(x)
    assert out.shape == (2, 4, out_f)


def test_state_dict_roundtrip(device):
    in_f, out_f = 128, 128
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear)

    x = torch.randn(8, in_f, dtype=torch.bfloat16, device=device)
    out_before = fp8(x)

    # Save and reload via state_dict + a fresh module.
    buf = io.BytesIO()
    torch.save(fp8.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)

    fp8_new = FP8BlockScaleDynamicLinear(
        in_features=in_f, out_features=out_f, bias=True, dtype=torch.bfloat16,
    ).to(device)
    fp8_new.load_state_dict(sd)
    out_after = fp8_new(x)
    torch.testing.assert_close(out_before, out_after, rtol=0, atol=0)


def test_rejects_unaligned_in_features(device):
    with pytest.raises(ValueError):
        FP8BlockScaleDynamicLinear(in_features=127, out_features=128)


def test_explicit_resolved_matches_auto(device):
    """`auto` should produce the same output as the explicitly-resolved backend."""
    from tllm_linear_lite.ops.gemm.fp8_blockscale import resolve_backend

    in_f, out_f = 128, 256
    linear = _make_linear(in_f, out_f, False, torch.bfloat16, device)
    resolved = resolve_backend(
        "auto", M=16, N=out_f, K=in_f, output_dtype=torch.bfloat16,
    )
    fp8_auto = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")
    fp8_explicit = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend=resolved)

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(fp8_auto(x), fp8_explicit(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "sm89",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).major * 10
                + torch.cuda.get_device_properties(0).minor != 89,
                reason="sm89 backend requires Ada (SM89)",
            ),
        ),
        pytest.param(
            "deep_gemm",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).major * 10
                + torch.cuda.get_device_properties(0).minor != 90,
                reason="deep_gemm backend requires Hopper (SM90)",
            ),
        ),
        pytest.param(
            "cublaslt",
            marks=pytest.mark.skipif(
                torch.cuda.is_available() and _sm_version() != 90,
                reason="cuBLASLt FP8 blockscale requires Hopper (SM90)",
            ),
        ),
    ],
)
def test_linear_per_backend(backend, device):
    """Each explicitly-named backend should match the original nn.Linear within FP8 tolerance."""
    in_f, out_f = 256, 256
    linear = _make_linear(in_f, out_f, True, torch.bfloat16, device)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend=backend)

    x = torch.randn(16, in_f, dtype=torch.bfloat16, device=device)
    ref = linear(x)
    out = fp8(x)

    rel = (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)
    assert rel < 0.1, f"backend={backend!r} relative error {rel:.4f} too high"


def test_auto_fp16_linear_uses_supported_backend(device):
    """FP16 Linear with auto falls back to cuBLASLt where that backend exists."""
    in_f, out_f = 256, 256
    linear = _make_linear(in_f, out_f, True, torch.float16, device)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

    x = torch.randn(16, in_f, dtype=torch.float16, device=device)
    if _sm_version() != 90:
        with pytest.raises(ValueError, match="No FP8 blockscale GEMM backend"):
            fp8(x)
        return

    out = fp8(x)
    assert out.shape == (16, out_f)
    assert out.dtype == torch.float16


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
