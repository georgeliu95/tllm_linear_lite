"""Cute DSL fused SVDQuant + NVFP4 runtime.

The public symbols in this package require the optional Cutlass DSL
dependencies and Blackwell hardware. Importing this package is intentionally
lightweight so the rest of tllm_linear_lite remains usable without Cutlass DSL.
"""

from __future__ import annotations

from tllm_linear_lite.ops._cutedsl import IS_CUTLASS_DSL_AVAILABLE

__all__ = [
    "IS_CUTLASS_DSL_AVAILABLE",
    "mm_fp4_svdquant",
    "prepare_svdquant_state",
]


def __getattr__(name: str):
    if name in {"prepare_svdquant_state", "mm_fp4_svdquant"}:
        if not IS_CUTLASS_DSL_AVAILABLE:
            raise ImportError(
                "SVDQuant NVFP4 fused implementation requires the optional "
                "Cutlass DSL "
                "dependencies. Install tllm_linear_lite[cutedsl] on Blackwell."
            )
        from .runtime import mm_fp4_svdquant, prepare_svdquant_state

        exports = {
            "prepare_svdquant_state": prepare_svdquant_state,
            "mm_fp4_svdquant": mm_fp4_svdquant,
        }
        return exports[name]
    raise AttributeError(name)
