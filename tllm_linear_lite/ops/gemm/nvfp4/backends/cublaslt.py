"""cuBLASLt adapter for NVFP4 GEMM."""

from __future__ import annotations

import torch

from tllm_linear_lite.ops.gemm.types import Nvfp4GemmRequest


def run(request: Nvfp4GemmRequest) -> torch.Tensor:
    """Run cuBLASLt and fuse the optional bias in its epilogue."""
    operands = request.operands
    return torch.ops.tllm_linear_lite.cublaslt_fp4_gemm(
        operands.act_fp4,
        operands.weight_fp4,
        operands.act_sf,
        operands.weight_sf,
        operands.alpha,
        request.bias,
        request.output_dtype,
    )


__all__ = ["run"]
