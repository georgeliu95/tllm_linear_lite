"""Typed failures exposed by the NVFP4 GEMM API."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4OutputDtypeError(ValueError):
    """NVFP4 GEMM received an unsupported output dtype."""

    output_dtype: torch.dtype

    def __str__(self) -> str:
        return f"Unsupported output_dtype: {self.output_dtype}"


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4BackendConstraintError(ValueError):
    """A concrete backend cannot implement the requested invocation."""

    backend: str
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4BackendSelectionError(ValueError):
    """The caller requested an unknown NVFP4 backend."""

    backend: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"Unknown backend '{self.backend}'. "
            f"Available: {list(self.available)}"
        )


__all__ = [
    "Nvfp4BackendConstraintError",
    "Nvfp4BackendSelectionError",
    "Nvfp4OutputDtypeError",
]
