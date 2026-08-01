"""CuTe DSL adapter for NVFP4 GEMM."""

import torch

from tllm_linear_lite.ops._cutedsl import IS_CUTLASS_DSL_AVAILABLE
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runtime import (
    Nvfp4CuteDslRequest,
    get_sm_version,
    run_cutedsl,
)
from tllm_linear_lite.ops.gemm.nvfp4.errors import Nvfp4BackendConstraintError
from tllm_linear_lite.ops.gemm.types import Nvfp4GemmRequest, Nvfp4GemmShape

_SUPPORTED_SMS = frozenset({100, 103, 120, 121})


def supports(
    shape: Nvfp4GemmShape,
    output_dtype: torch.dtype,
    sm_version: int | None,
    *,
    available: bool = IS_CUTLASS_DSL_AVAILABLE,
) -> bool:
    """Return whether CuTe DSL can implement the requested GEMM."""
    return (
        available
        and shape.k % 32 == 0
        and output_dtype == torch.bfloat16
        and sm_version in _SUPPORTED_SMS
    )


def run(
    request: Nvfp4GemmRequest,
    *,
    sm_version: int | None = None,
) -> torch.Tensor:
    """Run the device-local CuTe DSL runtime and apply bias once."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        raise Nvfp4BackendConstraintError(
            backend="cutedsl",
            detail=(
                "cutedsl backend requires nvidia-cutlass-dsl. Install with: "
                "pip install 'nvidia-cutlass-dsl[cu13]>=4.6.1' "
                "cuda-core apache-tvm-ffi==0.1.12"
            ),
        )
    resolved_sm = get_sm_version() if sm_version is None else sm_version
    if not supports(
        request.shape,
        request.output_dtype,
        resolved_sm,
        available=IS_CUTLASS_DSL_AVAILABLE,
    ):
        raise Nvfp4BackendConstraintError(
            backend="cutedsl",
            detail=(
                "cutedsl backend requires SM100/103/120/121, bfloat16 "
                f"output, and K%32==0; got SM{resolved_sm}, "
                f"output={request.output_dtype}, K={request.shape.k}"
            ),
        )
    out = run_cutedsl(
        Nvfp4CuteDslRequest(
            operands=request.operands,
            shape=request.shape,
            sm_version=resolved_sm,
        ),
    )
    return out if request.bias is None else out + request.bias


__all__ = ["IS_CUTLASS_DSL_AVAILABLE", "run", "supports"]
