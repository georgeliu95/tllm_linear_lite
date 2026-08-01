"""CUDA-core adapter for small-M NVFP4 GEMM."""

from __future__ import annotations

from typing import Final

import torch

from tllm_linear_lite.ops.gemm.nvfp4.errors import Nvfp4BackendConstraintError
from tllm_linear_lite.ops.gemm.types import Nvfp4GemmRequest, Nvfp4GemmShape

MAX_M: Final = 16


def supports(shape: Nvfp4GemmShape) -> bool:
    """Return whether the CUDA-core kernel accepts the logical shape."""
    return shape.m <= MAX_M and shape.n % 2 == 0 and shape.k % 16 == 0


def run(request: Nvfp4GemmRequest) -> torch.Tensor:
    """Run the CUDA-core kernel with LINEAR activation scale layout."""
    if not supports(request.shape):
        raise Nvfp4BackendConstraintError(
            backend="cuda_core",
            detail=(
                f"cuda_core backend requires M <= {MAX_M}, N%2==0, and "
                f"K%16==0; got M={request.shape.m}, N={request.shape.n}, "
                f"K={request.shape.k}"
            ),
        )
    operands = request.operands
    out = torch.ops.tllm_linear_lite.cuda_core_nvfp4_gemm(
        operands.act_fp4,
        operands.weight_fp4,
        operands.act_sf,
        operands.weight_sf,
        operands.alpha,
        request.output_dtype,
    )
    return out if request.bias is None else out + request.bias


__all__ = ["MAX_M", "run", "supports"]
