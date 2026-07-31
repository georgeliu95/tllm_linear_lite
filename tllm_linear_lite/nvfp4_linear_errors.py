from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearBackendError(ValueError):
    """A DynamicLinear caller requested an unknown GEMM backend."""

    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"gemm_backend must be one of {self.available}, "
            f"got '{self.requested}'"
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearQuantBackendError(ValueError):
    """A DynamicLinear caller requested an unknown quantization backend."""

    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"quant_backend must be one of {self.available}, "
            f"got '{self.requested}'"
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearScaleRuleError(ValueError):
    """A native quantization caller requested an unknown scale rule."""

    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"scale_rule must be one of {list(self.available)}, "
            f"got '{self.requested}'"
        )


__all__ = [
    "Nvfp4LinearBackendError",
    "Nvfp4LinearQuantBackendError",
    "Nvfp4LinearScaleRuleError",
]
