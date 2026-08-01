"""FP8 block-scale GEMM backend-resolution policy tests."""

from __future__ import annotations

import pytest
import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so
from tllm_linear_lite.ops.gemm.fp8_blockscale import resolve_backend
from tllm_linear_lite.ops.gemm.fp8_blockscale_errors import (
    FP8BlockScaleBackendConstraintError,
    FP8BlockScaleBackendSelectionError,
)


def _sm_version() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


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
        assert resolved == "trtllm_gen"
    else:
        assert resolved == "cublaslt"


def test_resolve_backend_auto_policy_without_cuda():
    assert resolve_backend(
        "auto", M=128, N=5120, K=5120,
        output_dtype=torch.bfloat16, sm=90,
    ) == "cublaslt"
    assert resolve_backend(
        "auto", M=8192, N=5120, K=5120,
        output_dtype=torch.bfloat16, sm=90,
    ) == "deep_gemm"
    assert resolve_backend(
        "auto", M=128, N=5120, K=5120,
        output_dtype=torch.float16, sm=90,
    ) == "cublaslt"
    assert resolve_backend(
        "auto", M=128, N=256, K=512,
        output_dtype=torch.bfloat16, sm=89,
    ) == "sm89"

    with pytest.raises(
        FP8BlockScaleBackendConstraintError,
        match="No FP8 blockscale GEMM backend",
    ):
        resolve_backend(
            "auto", M=128, N=144, K=512,
            output_dtype=torch.bfloat16, sm=89,
        )

    if hasattr(torch.ops.tllm_linear_lite, "trtllm_gen_fp8_blockscale_gemm"):
        assert resolve_backend(
            "auto", M=128, N=5120, K=5120,
            output_dtype=torch.bfloat16, sm=100,
        ) == "trtllm_gen"

    for kwargs in (
        dict(M=128, N=5120, K=5120, output_dtype=torch.float16, sm=100),
        dict(M=2, N=144, K=512, output_dtype=torch.float16, sm=90),
    ):
        with pytest.raises(
            FP8BlockScaleBackendConstraintError,
            match="No FP8 blockscale GEMM backend",
        ):
            resolve_backend("auto", **kwargs)


def test_resolve_backend_rejects_unknown_name():
    with pytest.raises(FP8BlockScaleBackendSelectionError):
        resolve_backend("unknown", sm=90)
