from __future__ import annotations

import torch

from tllm_linear_lite.ops.gemm.types import Nvfp4GemmRequest

_NVFP4_OP_NAME = "trtllm_gen_fp4_gemm"


class TrtllmGenUnavailableError(RuntimeError):
    """The optional vendored TRTLLMGen op was not compiled into the extension."""

    def __init__(self) -> None:
        super().__init__(
            "backend='trtllm_gen' is not available in this build. Rebuild with "
            "TLLM_LINEAR_LITE_BUILD_MODE=full and "
            "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
        )


def run(request: Nvfp4GemmRequest) -> torch.Tensor:
    """Run the explicit vendored TRTLLMGen NVFP4 op and apply bias once."""
    namespace = torch.ops.tllm_linear_lite
    if not hasattr(namespace, _NVFP4_OP_NAME):
        raise TrtllmGenUnavailableError()
    operands = request.operands
    out = namespace.trtllm_gen_fp4_gemm(
        operands.act_fp4,
        operands.weight_fp4,
        operands.act_sf,
        operands.weight_sf,
        operands.alpha,
        request.output_dtype,
    )
    return out if request.bias is None else out + request.bias


__all__ = [
    "TrtllmGenUnavailableError",
    "run",
]
