"""SVDQuant FP8 GEMM backend selection and execution tests."""

from __future__ import annotations

import pytest
import torch

from svdquant_fp8_test_helpers import device, make_linear, relative_error, sm_version
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import (
    SVDQuantFP8BlockScaleLinear,
)
from tllm_linear_lite.ops.gemm.fp8_blockscale import resolve_backend


def test_large_m_uses_resolved_backend(device):
    in_features = out_features = 512
    linear = make_linear(
        in_features, out_features, True, torch.bfloat16, device,
    )
    layer = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=32, gemm_backend="auto",
    )

    for rows in (16, 512):
        inputs = torch.randn(
            rows, in_features, dtype=torch.bfloat16, device=device,
        )
        assert relative_error(layer(inputs), linear(inputs)) < 0.1


def test_explicit_resolved_matches_auto(device):
    in_features = out_features = 256
    linear = make_linear(
        in_features, out_features, False, torch.bfloat16, device,
    )
    resolved = resolve_backend(
        "auto",
        M=16,
        N=out_features,
        K=in_features,
        output_dtype=torch.bfloat16,
    )
    auto = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=16, gemm_backend="auto",
    )
    explicit = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=16, gemm_backend=resolved,
    )

    inputs = torch.randn(16, in_features, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(auto(inputs), explicit(inputs), rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "deep_gemm",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or sm_version() != 90,
                reason="deep_gemm backend requires Hopper (SM90)",
            ),
        ),
        pytest.param(
            "sm89",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or sm_version() != 89,
                reason="sm89 backend requires Ada (SM89)",
            ),
        ),
        pytest.param(
            "cublaslt",
            marks=pytest.mark.skipif(
                torch.cuda.is_available() and sm_version() != 90,
                reason="cuBLASLt FP8 blockscale requires Hopper (SM90)",
            ),
        ),
    ],
)
def test_per_backend(backend, device):
    in_features = out_features = 512
    linear = make_linear(
        in_features, out_features, True, torch.bfloat16, device,
    )
    layer = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=32, gemm_backend=backend,
    )

    rows = 512 if backend == "deep_gemm" else 16
    inputs = torch.randn(rows, in_features, dtype=torch.bfloat16, device=device)
    assert relative_error(layer(inputs), linear(inputs)) < 0.1


def test_fp16_falls_back_to_cublaslt(device):
    in_features = out_features = 256
    linear = make_linear(
        in_features, out_features, True, torch.float16, device,
    )
    layer = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=16, gemm_backend="auto",
    )
    inputs = torch.randn(16, in_features, dtype=torch.float16, device=device)

    if sm_version() != 90:
        with pytest.raises(ValueError, match="No FP8 blockscale GEMM backend"):
            layer(inputs)
        return

    output = layer(inputs)
    assert output.shape == (16, out_features)
    assert output.dtype == torch.float16
    assert relative_error(output, linear(inputs)) < 0.1
