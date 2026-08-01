"""Static selection policy for NVFP4 GEMM backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, assert_never

import torch

from tllm_linear_lite.ops.gemm.nvfp4.backends.cuda_core import (
    supports as cuda_core_supports,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl import (
    supports as cutedsl_supports,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutlass import (
    supports as cutlass_supports,
)
from tllm_linear_lite.ops.gemm.types import Nvfp4GemmShape

Nvfp4ConcreteGemmBackend = Literal[
    "cutedsl",
    "cutlass",
    "cublaslt",
    "cuda_core",
    "trtllm_gen",
    "flashinfer",
]
Nvfp4GemmBackend = Literal[
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "cuda_core",
    "trtllm_gen",
    "flashinfer",
]

NVFP4_GEMM_BACKENDS: Final[tuple[Nvfp4GemmBackend, ...]] = (
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "cuda_core",
    "trtllm_gen",
    "flashinfer",
)


@dataclass(frozen=True, slots=True)
class Nvfp4GemmSelectionRequest:
    """Facts needed by the zero-benchmark selection policy."""

    requested_backend: Nvfp4GemmBackend
    shape: Nvfp4GemmShape
    output_dtype: torch.dtype
    cutedsl_available: bool
    cutedsl_automatic: bool
    sm_version: int | None
    allow_cuda_core: bool = True


def resolve_nvfp4_gemm_backend(
    request: Nvfp4GemmSelectionRequest,
) -> Nvfp4GemmBackend:
    """Resolve ``heuristic`` while preserving explicit and autotune requests."""
    match request.requested_backend:
        case "heuristic":
            if request.allow_cuda_core and cuda_core_supports(request.shape):
                return "cuda_core"
            if (
                request.cutedsl_available
                and request.cutedsl_automatic
                and cutedsl_supports(
                    request.shape,
                    request.output_dtype,
                    request.sm_version,
                    available=request.cutedsl_available,
                )
            ):
                return "cutedsl"
            if cutlass_supports(request.shape):
                return "cutlass"
            return "cublaslt"
        case (
            "autotune"
            | "cutedsl"
            | "cutlass"
            | "cublaslt"
            | "cuda_core"
            | "trtllm_gen"
            | "flashinfer"
        ) as explicit_backend:
            return explicit_backend
        case unreachable:
            assert_never(unreachable)


__all__ = [
    "NVFP4_GEMM_BACKENDS",
    "Nvfp4ConcreteGemmBackend",
    "Nvfp4GemmBackend",
    "Nvfp4GemmSelectionRequest",
    "resolve_nvfp4_gemm_backend",
]
