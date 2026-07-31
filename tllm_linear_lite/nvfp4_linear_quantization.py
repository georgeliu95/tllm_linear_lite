from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, assert_never

import torch

from tllm_linear_lite.amax import cuda_prologue
from tllm_linear_lite.quantize import (
    _FOUROVERSIX_QUANT_RANGE,
    _SCALE_RULE_MAP,
    _TLLM_QUANT_RANGE,
    fp4_quantize,
)

Nvfp4QuantBackend = Literal["tllm", "fouroversix"]
_EPS = 1e-12


class FourOverSixScaleRule(Protocol):
    """Scale-rule capabilities consumed by NVFP4 Linear."""

    def max_allowed_e2m1_value(self) -> float: ...

    def max_allowed_e4m3_value(self) -> float: ...


class FourOverSixConfig(Protocol):
    """Minimal fouroversix configuration contract used by this package."""

    scale_rule: FourOverSixScaleRule


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class QuantizationConfigMissingError(ValueError):
    """A fouroversix operation was requested without a resolved config."""

    backend: Nvfp4QuantBackend

    def __str__(self) -> str:
        return (
            "quant_config must be resolved before NVFP4 quantization "
            f"with backend={self.backend!r}."
        )


@dataclass(frozen=True, slots=True)
class Nvfp4QuantizationSettings:
    """Immutable settings shared by weight and activation quantization."""

    backend: Nvfp4QuantBackend
    config: FourOverSixConfig | None
    scale_rule: str
    quant_range: float


@dataclass(frozen=True, slots=True)
class QuantizedNvfp4Weight:
    """Packed NVFP4 weight buffers and their output scale multiplier."""

    values: torch.Tensor
    scale_factors: torch.Tensor
    alpha_multiplier: torch.Tensor


@dataclass(frozen=True, slots=True)
class QuantizedNvfp4Activation:
    """Packed NVFP4 activation buffers and the source absolute maximum."""

    values: torch.Tensor
    scale_factors: torch.Tensor
    absolute_maximum: torch.Tensor


def compute_nvfp4_quant_range(
    backend: Nvfp4QuantBackend,
    config: FourOverSixConfig | None,
    scale_rule: str = "static_6",
) -> float:
    """Derive the product of the E2M1 and E4M3 quantization ranges."""
    match backend:
        case "tllm":
            adaptive = _SCALE_RULE_MAP.get(scale_rule, 0) != 0
            return (
                _FOUROVERSIX_QUANT_RANGE
                if adaptive
                else _TLLM_QUANT_RANGE
            )
        case "fouroversix":
            if config is None:
                raise QuantizationConfigMissingError(backend=backend)
            max_e2m1 = float(
                config.scale_rule.max_allowed_e2m1_value()
            )
            max_e4m3 = float(
                config.scale_rule.max_allowed_e4m3_value()
            )
            return max_e2m1 * max_e4m3
        case unreachable:
            assert_never(unreachable)


def quantize_nvfp4_weight(
    weight: torch.Tensor,
    settings: Nvfp4QuantizationSettings,
) -> QuantizedNvfp4Weight:
    """Quantize one Linear weight tensor using the configured backend."""
    match settings.backend:
        case "tllm":
            weight_amax = weight.abs().amax().float().clamp_min(_EPS)
            global_scale = settings.quant_range / weight_amax
            values, scale_factors = fp4_quantize(
                weight,
                global_scale=global_scale,
                swizzled=True,
                scale_rule=settings.scale_rule,
            )
        case "fouroversix":
            if settings.config is None:
                raise QuantizationConfigMissingError(
                    backend=settings.backend,
                )
            from fouroversix import quantize_to_fp4

            quantized = quantize_to_fp4(
                weight,
                config=settings.config,
            )
            values = quantized.values
            scale_factors = quantized.scale_factors.view(torch.uint8)
            weight_amax = quantized.amax.float().clamp_min(_EPS)
        case unreachable:
            assert_never(unreachable)

    alpha_multiplier = (
        weight_amax / (settings.quant_range**2)
    ).to(torch.float32).reshape(1)
    return QuantizedNvfp4Weight(
        values=values,
        scale_factors=scale_factors,
        alpha_multiplier=alpha_multiplier,
    )


def quantize_nvfp4_activation(
    activation: torch.Tensor,
    settings: Nvfp4QuantizationSettings,
) -> QuantizedNvfp4Activation:
    """Quantize one flattened activation tensor using the configured backend."""
    match settings.backend:
        case "tllm":
            absolute_maximum, global_scale = cuda_prologue(
                activation,
                quant_range=settings.quant_range,
                eps=_EPS,
            )
            values, scale_factors = fp4_quantize(
                activation,
                global_scale=global_scale,
                swizzled=True,
                scale_rule=settings.scale_rule,
            )
        case "fouroversix":
            if settings.config is None:
                raise QuantizationConfigMissingError(
                    backend=settings.backend,
                )
            from fouroversix import quantize_to_fp4

            quantized = quantize_to_fp4(
                activation,
                config=settings.config,
            )
            values = quantized.values
            scale_factors = quantized.scale_factors.view(torch.uint8)
            absolute_maximum = quantized.amax.float()
        case unreachable:
            assert_never(unreachable)

    return QuantizedNvfp4Activation(
        values=values,
        scale_factors=scale_factors,
        absolute_maximum=absolute_maximum,
    )


__all__ = [
    "FourOverSixConfig",
    "Nvfp4QuantBackend",
    "Nvfp4QuantizationSettings",
    "QuantizationConfigMissingError",
    "QuantizedNvfp4Activation",
    "QuantizedNvfp4Weight",
    "compute_nvfp4_quant_range",
    "quantize_nvfp4_activation",
    "quantize_nvfp4_weight",
]
