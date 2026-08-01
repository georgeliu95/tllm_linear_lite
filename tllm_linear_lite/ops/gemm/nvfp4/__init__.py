"""Public NVFP4 GEMM operator API."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .api import nvfp4_gemm
    from .selection import Nvfp4GemmBackend

__all__ = ["Nvfp4GemmBackend", "nvfp4_gemm"]


def __getattr__(name: str):
    if name == "nvfp4_gemm":
        from .api import nvfp4_gemm

        return nvfp4_gemm
    if name == "Nvfp4GemmBackend":
        from .selection import Nvfp4GemmBackend

        return Nvfp4GemmBackend
    raise AttributeError(name)
