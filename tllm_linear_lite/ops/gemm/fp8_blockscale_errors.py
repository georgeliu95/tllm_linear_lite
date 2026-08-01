"""Typed failures exposed by the FP8 block-scale GEMM API."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class FP8BlockScaleBackendConstraintError(ValueError):
    """No backend can implement the requested invocation."""

    backend: str
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class FP8BlockScaleBackendSelectionError(ValueError):
    """The caller requested an unknown FP8 block-scale backend."""

    backend: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return f"Unknown backend {self.backend!r}. Available: {self.available}"


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class FP8BlockScaleBackendUnavailableError(RuntimeError):
    """A known backend is unavailable on this build or GPU."""

    backend: str
    detail: str

    def __str__(self) -> str:
        return self.detail


__all__ = [
    "FP8BlockScaleBackendConstraintError",
    "FP8BlockScaleBackendSelectionError",
    "FP8BlockScaleBackendUnavailableError",
]
