"""CUTLASS adapter for NVFP4 GEMM."""

from __future__ import annotations

import torch

from tllm_linear_lite.ops.gemm.nvfp4.errors import Nvfp4BackendConstraintError
from tllm_linear_lite.ops.gemm.types import Nvfp4GemmRequest, Nvfp4GemmShape


def supports(shape: Nvfp4GemmShape) -> bool:
    """Return whether CUTLASS accepts the logical GEMM shape."""
    return shape.aligned(k=32, n=32)


def run(request: Nvfp4GemmRequest) -> torch.Tensor:
    """Run CUTLASS with swizzled activation and weight scale factors."""
    if not supports(request.shape):
        raise Nvfp4BackendConstraintError(
            backend="cutlass",
            detail=(
                "cutlass backend requires K%32==0 and N%32==0, "
                f"got K={request.shape.k}, N={request.shape.n}"
            ),
        )
    operands = request.operands
    out = torch.ops.tllm_linear_lite.cutlass_fp4_gemm(
        operands.act_fp4,
        operands.weight_fp4,
        operands.act_sf,
        operands.weight_sf,
        operands.alpha,
        request.output_dtype,
    )
    return out if request.bias is None else out + request.bias


__all__ = ["run", "supports"]
