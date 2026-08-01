"""Hardware and shape capabilities for FP8 block-scale GEMM backends."""

from __future__ import annotations

from typing import Optional

import torch

from tllm_linear_lite.ops.gemm.fp8_blockscale_errors import (
    FP8BlockScaleBackendSelectionError,
)

BACKENDS = ("cublaslt", "sm89", "deep_gemm", "trtllm_gen")
CUBLASLT_SMS = (90,)
CUBLASLT_OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DEEP_GEMM_MIN_M = 512

_BACKEND_SF_LAYOUT = {
    "cublaslt": "row_major",
    "sm89": "deepgemm",
    "deep_gemm": "deepgemm",
    "trtllm_gen": "trtllm_gen",
}


def required_sf_layout(backend: str) -> str:
    """Return the activation-scale layout required by ``backend``."""
    if backend not in _BACKEND_SF_LAYOUT:
        raise FP8BlockScaleBackendSelectionError(
            backend,
            tuple(_BACKEND_SF_LAYOUT),
        )
    return _BACKEND_SF_LAYOUT[backend]


def get_sm_version() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


def op_is_built(op_name: str) -> bool:
    """Return whether an optional extension op is registered."""
    return hasattr(torch.ops.tllm_linear_lite, op_name)


def cublaslt_supported(
    sm: int,
    rows: int,
    columns: int,
    reduction: int,
    output_dtype: torch.dtype,
) -> bool:
    return (
        sm in CUBLASLT_SMS
        and output_dtype in CUBLASLT_OUTPUT_DTYPES
        and rows % 4 == 0
        and columns % 16 == 0
        and reduction % 128 == 0
    )


def sm89_supported(
    sm: int,
    columns: int,
    reduction: int,
    output_dtype: torch.dtype,
) -> bool:
    return (
        sm == 89
        and output_dtype == torch.bfloat16
        and columns % 128 == 0
        and reduction % 128 == 0
    )


def deep_gemm_supported(
    sm: int,
    columns: int,
    reduction: int,
    output_dtype: torch.dtype,
) -> bool:
    return (
        sm == 90
        and output_dtype == torch.bfloat16
        and columns % 16 == 0
        and reduction % 128 == 0
    )


def trtllm_gen_supported(
    sm: int,
    columns: int,
    reduction: int,
    output_dtype: torch.dtype,
) -> bool:
    return (
        sm in (100, 103)
        and output_dtype == torch.bfloat16
        and columns % 16 == 0
        and reduction % 128 == 0
        and op_is_built("trtllm_gen_fp8_blockscale_gemm")
    )


def format_backend_error(
    backend: str,
    sm: int,
    rows: Optional[int],
    columns: Optional[int],
    reduction: Optional[int],
    output_dtype: Optional[torch.dtype],
) -> str:
    return (
        "No FP8 blockscale GEMM backend is available for "
        f"backend={backend!r}, sm={sm}, M={rows}, N={columns}, K={reduction}, "
        f"output_dtype={output_dtype}. Constraints: cublaslt requires SM90, "
        "output dtype in {float16,bfloat16,float32}, M%4==0, N%16==0, "
        "K%128==0; sm89 requires SM89, bfloat16 output, N%128==0, K%128==0; "
        "deep_gemm requires SM90, bfloat16 output, N%16==0, K%128==0; "
        "trtllm_gen requires SM100/SM103, bfloat16 output, N%16==0, K%128==0, "
        "and TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
    )


__all__ = [
    "BACKENDS",
    "CUBLASLT_SMS",
    "DEEP_GEMM_MIN_M",
    "cublaslt_supported",
    "deep_gemm_supported",
    "format_backend_error",
    "get_sm_version",
    "op_is_built",
    "required_sf_layout",
    "sm89_supported",
    "trtllm_gen_supported",
]
