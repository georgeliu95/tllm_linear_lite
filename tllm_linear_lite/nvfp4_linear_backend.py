from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, assert_never

Nvfp4LinearGemmBackend = Literal[
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "trtllm_gen",
    "flashinfer",
]

VALID_NVFP4_LINEAR_GEMM_BACKENDS: Final[
    tuple[Nvfp4LinearGemmBackend, ...]
] = (
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "trtllm_gen",
    "flashinfer",
)


@dataclass(frozen=True, slots=True)
class Nvfp4LinearBackendRequest:
    """Inputs that determine NVFP4 Linear GEMM backend selection."""

    requested_backend: Nvfp4LinearGemmBackend
    n: int
    k: int
    bfloat16_output: bool


def resolve_nvfp4_linear_backend(
    request: Nvfp4LinearBackendRequest,
    cutedsl_available: bool,
    blackwell_sm: bool,
) -> Nvfp4LinearGemmBackend:
    """Resolve heuristic policy while preserving explicit backend requests."""
    match request.requested_backend:
        case "heuristic":
            cutedsl_eligible = (
                cutedsl_available
                and request.k % 32 == 0
                and request.bfloat16_output
                and blackwell_sm
            )
            if cutedsl_eligible:
                return "cutedsl"
            if request.k % 32 == 0 and request.n % 32 == 0:
                return "cutlass"
            return "cublaslt"
        case (
            "cutedsl"
            | "cutlass"
            | "cublaslt"
            | "trtllm_gen"
            | "flashinfer"
            | "autotune"
        ) as explicit_backend:
            return explicit_backend
        case unreachable:
            assert_never(unreachable)


__all__ = [
    "VALID_NVFP4_LINEAR_GEMM_BACKENDS",
    "Nvfp4LinearBackendRequest",
    "Nvfp4LinearGemmBackend",
    "resolve_nvfp4_linear_backend",
]
