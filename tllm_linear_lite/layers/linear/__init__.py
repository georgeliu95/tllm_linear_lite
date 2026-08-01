"""Concrete quantized Linear layer classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear
    from .nvfp4_dynamic_linear import NVFP4DynamicLinear
    from .svdquant_fp8_blockscale_linear import SVDQuantFP8BlockScaleLinear
    from .svdquant_linear import SVDQuantLinear
    from .svdquant_nvfp4_linear import SVDQuantNVFP4Linear

__all__ = [
    "FP8BlockScaleDynamicLinear",
    "NVFP4DynamicLinear",
    "SVDQuantFP8BlockScaleLinear",
    "SVDQuantLinear",
    "SVDQuantNVFP4Linear",
]


def __getattr__(name: str):
    if name == "FP8BlockScaleDynamicLinear":
        from .fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear

        return FP8BlockScaleDynamicLinear
    if name == "NVFP4DynamicLinear":
        from .nvfp4_dynamic_linear import NVFP4DynamicLinear

        return NVFP4DynamicLinear
    if name == "SVDQuantFP8BlockScaleLinear":
        from .svdquant_fp8_blockscale_linear import SVDQuantFP8BlockScaleLinear

        return SVDQuantFP8BlockScaleLinear
    if name == "SVDQuantLinear":
        from .svdquant_linear import SVDQuantLinear

        return SVDQuantLinear
    if name == "SVDQuantNVFP4Linear":
        from .svdquant_nvfp4_linear import SVDQuantNVFP4Linear

        return SVDQuantNVFP4Linear
    raise AttributeError(name)
