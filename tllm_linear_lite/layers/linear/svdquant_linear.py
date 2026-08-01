# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implementation-selecting SVDQuant Linear factory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Literal, Optional, assert_never

import torch
import torch.nn as nn

from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import (
    SVDQuantFP8BlockScaleLinear,
    convert_to_svdquant_fp8,
)

SVDQuantImplementation = Literal["fp8_blockscale", "nvfp4_fused"]
SVDQUANT_IMPLEMENTATIONS: tuple[SVDQuantImplementation, ...] = (
    "fp8_blockscale",
    "nvfp4_fused",
)
_IMPLEMENTATION_ALIASES: dict[str, SVDQuantImplementation] = {
    "fp8": "fp8_blockscale",
    "fp8_blockscale": "fp8_blockscale",
    "fp8-blockscale": "fp8_blockscale",
    "nvfp4": "nvfp4_fused",
    "nvfp4_fused": "nvfp4_fused",
    "nvfp4-fused": "nvfp4_fused",
}


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class SVDQuantImplementationOptionError(ValueError):
    """A factory option does not apply to the selected implementation."""

    implementation: SVDQuantImplementation
    options: tuple[str, ...]

    def __post_init__(self) -> None:
        ValueError.__init__(self, str(self))

    def __str__(self) -> str:
        joined = ", ".join(self.options)
        return (
            f"implementation={self.implementation!r} does not support "
            f"option(s): {joined}"
        )


def normalize_svdquant_implementation(
    implementation: str,
) -> SVDQuantImplementation:
    try:
        return _IMPLEMENTATION_ALIASES[implementation]
    except KeyError as exc:
        raise ValueError(
            "implementation must be one of "
            f"{SVDQUANT_IMPLEMENTATIONS}, got {implementation!r}"
        ) from exc


def _validate_implementation_options(
    implementation: SVDQuantImplementation,
    fp8_only_options: tuple[str, ...],
    nvfp4_only_options: tuple[str, ...],
) -> None:
    match implementation:
        case "fp8_blockscale":
            incompatible = nvfp4_only_options
        case "nvfp4_fused":
            incompatible = fp8_only_options
        case unreachable:
            assert_never(unreachable)
    if incompatible:
        raise SVDQuantImplementationOptionError(
            implementation=implementation,
            options=incompatible,
        )


class SVDQuantLinear:
    """Factory for SVDQuant Linear modules.

    ``implementation="fp8_blockscale"`` returns
    :class:`SVDQuantFP8BlockScaleLinear`. ``implementation="nvfp4_fused"``
    lazily imports and returns ``SVDQuantNVFP4Linear`` so the existing FP8
    path does not import optional NVFP4/CuTe DSL glue.
    """

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        implementation: str = "fp8_blockscale",
        rank: int = 32,
        act_scales: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
        method: str = "svd",
        gemm_backend: str = "auto",
        use_ue8m0: bool = False,
        activation_amax: Optional[torch.Tensor | float] = None,
        gscale_x: Optional[torch.Tensor | float] = None,
        clone_output: bool = True,
        max_cached_states: int = 4,
    ) -> nn.Module:
        resolved = normalize_svdquant_implementation(implementation)
        _validate_implementation_options(
            resolved,
            tuple(
                name
                for name, used in (
                    ("gemm_backend", gemm_backend != "auto"),
                    ("use_ue8m0", use_ue8m0),
                )
                if used
            ),
            tuple(
                name
                for name, used in (
                    ("activation_amax", activation_amax is not None),
                    ("gscale_x", gscale_x is not None),
                    ("clone_output", not clone_output),
                    ("max_cached_states", max_cached_states != 4),
                )
                if used
            ),
        )
        if resolved == "fp8_blockscale":
            return SVDQuantFP8BlockScaleLinear.from_linear(
                linear,
                rank=rank,
                act_scales=act_scales,
                alpha=alpha,
                method=method,
                gemm_backend=gemm_backend,
                use_ue8m0=use_ue8m0,
            )
        from tllm_linear_lite.layers.linear.svdquant_nvfp4_linear import (
            SVDQuantNVFP4Linear,
        )

        return SVDQuantNVFP4Linear.from_linear(
            linear,
            rank=rank,
            act_scales=act_scales,
            activation_amax=activation_amax,
            gscale_x=gscale_x,
            alpha=alpha,
            method=method,
            clone_output=clone_output,
            max_cached_states=max_cached_states,
        )


def convert_to_svdquant(
    model: nn.Module,
    *,
    implementation: str = "fp8_blockscale",
    rank: int = 32,
    act_scales: Optional[dict[str, torch.Tensor]] = None,
    alpha: float = 0.5,
    method: str = "svd",
    gemm_backend: str = "auto",
    use_ue8m0: bool = False,
    activation_amaxes: Optional[dict[str, torch.Tensor | float]] = None,
    gscale_x: Optional[dict[str, torch.Tensor | float] | torch.Tensor | float] = None,
    clone_output: bool = True,
    max_cached_states: int = 4,
    filter_fn: Optional[Callable[[str, nn.Linear], bool]] = None,
    skip_modules: Optional[Iterable[str]] = None,
) -> nn.Module:
    """In-place SVDQuant model conversion with implementation selection."""
    resolved = normalize_svdquant_implementation(implementation)
    _validate_implementation_options(
        resolved,
        tuple(
            name
            for name, used in (
                ("gemm_backend", gemm_backend != "auto"),
                ("use_ue8m0", use_ue8m0),
            )
            if used
        ),
        tuple(
            name
            for name, used in (
                ("activation_amaxes", activation_amaxes is not None),
                ("gscale_x", gscale_x is not None),
                ("clone_output", not clone_output),
                ("max_cached_states", max_cached_states != 4),
            )
            if used
        ),
    )
    if resolved == "fp8_blockscale":
        return convert_to_svdquant_fp8(
            model,
            rank=rank,
            act_scales=act_scales,
            alpha=alpha,
            method=method,
            gemm_backend=gemm_backend,
            use_ue8m0=use_ue8m0,
            filter_fn=filter_fn,
            skip_modules=skip_modules,
        )
    from tllm_linear_lite.layers.linear.svdquant_nvfp4_linear import (
        convert_to_svdquant_nvfp4,
    )

    return convert_to_svdquant_nvfp4(
        model,
        rank=rank,
        act_scales=act_scales,
        activation_amaxes=activation_amaxes,
        gscale_x=gscale_x,
        alpha=alpha,
        method=method,
        clone_output=clone_output,
        max_cached_states=max_cached_states,
        filter_fn=filter_fn,
        skip_modules=skip_modules,
    )


__all__ = [
    "SVDQUANT_IMPLEMENTATIONS",
    "SVDQuantImplementationOptionError",
    "SVDQuantLinear",
    "convert_to_svdquant",
    "normalize_svdquant_implementation",
]
