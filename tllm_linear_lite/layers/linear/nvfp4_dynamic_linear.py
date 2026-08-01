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

"""Dynamic NVFP4 Linear with packed weights and pluggable GEMM backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, cast

import torch
from torch import nn

from tllm_linear_lite.ops.gemm.nvfp4 import nvfp4_gemm
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl import IS_CUTLASS_DSL_AVAILABLE
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runtime import (
    get_sm_version,
    is_blackwell_sm,
)
from tllm_linear_lite.ops.gemm.nvfp4.selection import (
    Nvfp4GemmSelectionRequest,
    resolve_nvfp4_gemm_backend,
)
from tllm_linear_lite.ops.gemm.types import Nvfp4GemmShape
from tllm_linear_lite.ops.quantize.nvfp4 import (
    FourOverSixConfig,
    Nvfp4QuantBackend,
    Nvfp4QuantizationSettings,
    compute_nvfp4_quant_range,
    quantize_nvfp4_activation,
    quantize_nvfp4_weight,
)
from tllm_linear_lite.ops.quantize import _SCALE_RULE_MAP, FOUROVERSIX_AVAILABLE

# Use the native CUDA prologue for all activation sizes.  The previous Triton
# autotuned amax path can hit illegal memory accesses on B200/SM100 for large
# Wan2.1 activation tensors, while cuda_prologue computes the same amax/scale
# pair in one kernel and is already required by the NVFP4 extension.

Nvfp4LinearGemmBackend = Literal[
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "trtllm_gen",
    "flashinfer",
]

# cuda_core remains excluded because this layer produces SWIZZLED scales.
_VALID_GEMM_BACKENDS: Final[tuple[Nvfp4LinearGemmBackend, ...]] = (
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "trtllm_gen",
    "flashinfer",
)
_VALID_QUANT_BACKENDS = ("tllm", "fouroversix")
_compute_quant_range = compute_nvfp4_quant_range


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearBackendError(ValueError):
    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return f"gemm_backend must be one of {self.available}, got '{self.requested}'"


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearQuantBackendError(ValueError):
    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return f"quant_backend must be one of {self.available}, got '{self.requested}'"


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4LinearScaleRuleError(ValueError):
    requested: str
    available: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"scale_rule must be one of {list(self.available)}, got '{self.requested}'"
        )


class NVFP4DynamicLinear(nn.Module):
    """NVFP4 W4A4 dynamic-quantized linear layer.

    ``heuristic`` uses the built-in static policy; ``autotune`` benchmarks
    compatible SWIZZLED-scale backends once per problem key. Concrete backend
    names force one implementation. Quantization uses native ``tllm`` or
    ``fouroversix``.
    """

    _version: int = 1

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        gemm_backend: Nvfp4LinearGemmBackend = "heuristic",
        quant_backend: Nvfp4QuantBackend = "tllm",
        scale_rule: str = "static_6",
        quant_config: FourOverSixConfig | None = None,
    ) -> None:
        super().__init__()

        if gemm_backend not in _VALID_GEMM_BACKENDS:
            raise Nvfp4LinearBackendError(
                requested=gemm_backend,
                available=_VALID_GEMM_BACKENDS,
            )
        if quant_backend not in _VALID_QUANT_BACKENDS:
            raise Nvfp4LinearQuantBackendError(
                requested=quant_backend,
                available=_VALID_QUANT_BACKENDS,
            )
        if quant_backend == "tllm" and scale_rule not in _SCALE_RULE_MAP:
            raise Nvfp4LinearScaleRuleError(
                requested=scale_rule,
                available=tuple(_SCALE_RULE_MAP),
            )
        if quant_backend == "fouroversix" and not FOUROVERSIX_AVAILABLE:
            raise ImportError(
                "fouroversix is not installed. "
                "Install it to use quant_backend='fouroversix'."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.gemm_backend = gemm_backend
        self.quant_backend = quant_backend
        self.scale_rule = scale_rule

        # Resolve fouroversix config BEFORE computing quant_range, since QR
        # depends on the scale_rule (e.g. MSE uses max_e4m3=256, not 448).
        if quant_backend == "fouroversix" and quant_config is None:
            from fouroversix import QuantizationConfig as _QC

            quant_config = _QC()

        self.quant_config = quant_config
        self.quant_range = _compute_quant_range(quant_backend, quant_config, scale_rule)
        self._quantization_settings = Nvfp4QuantizationSettings(
            backend=quant_backend,
            config=quant_config,
            scale_rule=scale_rule,
            quant_range=self.quant_range,
        )

        # Weight buffers — correct shapes for strict load_state_dict
        self.register_buffer(
            "weight_fp4",
            torch.zeros(out_features, in_features // 2, dtype=torch.uint8),
        )
        # Scale factor shape depends on swizzle pattern; allocate a flat
        # placeholder that _quantize_weight will resize on first call.
        # For load_state_dict, _load_from_state_dict handles shape mismatches.
        self.register_buffer(
            "weight_sf",
            torch.zeros(0, dtype=torch.uint8),
        )
        self.register_buffer(
            "alpha_multiplier",
            torch.zeros(1, dtype=torch.float32),
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.bias = None

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        gemm_backend: Nvfp4LinearGemmBackend = "heuristic",
        quant_backend: Nvfp4QuantBackend = "tllm",
        scale_rule: str = "static_6",
        quant_config: FourOverSixConfig | None = None,
    ) -> NVFP4DynamicLinear:
        """Quantize a CUDA ``nn.Linear`` into an NVFP4 module."""
        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            dtype=linear.weight.dtype,
            gemm_backend=gemm_backend,
            quant_backend=quant_backend,
            scale_rule=scale_rule,
            quant_config=quant_config,
        )
        device = linear.weight.device
        module = module.to(device)

        module._quantize_weight(linear.weight.data)

        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.data.clone())

        return module

    def _quantize_weight(self, weight: torch.Tensor) -> None:
        """Quantize a float weight tensor and replace internal buffers."""
        quantized = quantize_nvfp4_weight(
            weight,
            self._quantization_settings,
        )
        self.weight_fp4 = quantized.values
        self.weight_sf = quantized.scale_factors
        self.alpha_multiplier = quantized.alpha_multiplier

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize ``x``, run FP4 GEMM, and restore leading dimensions."""
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        M = x_2d.shape[0]
        act_fp4, act_sf, act_amax = self._quantize_activation(x_2d)

        # alpha = act_amax * alpha_multiplier  (single scalar multiply)
        alpha = (act_amax * self.alpha_multiplier).to(torch.float32)

        # fouroversix pads activation rows to multiples of 128 and weight
        # rows/cols to Blackwell alignment boundaries, so the actual GEMM
        # operand dimensions may exceed the logical (M, N, K).  Use the
        # real padded shapes for backend constraint checks (K%32, N%32);
        # tllm never pads, so the original dimensions are used directly.
        if self.quant_backend == "fouroversix":
            gemm_M = act_fp4.shape[0]
            gemm_N = self.weight_fp4.shape[0]
            gemm_K = act_fp4.shape[1] * 2
        else:
            gemm_M = M
            gemm_N = self.out_features
            gemm_K = self.in_features

        backend = self._resolve_gemm_backend(gemm_M, gemm_N, gemm_K)
        out = nvfp4_gemm(
            act_fp4,
            self.weight_fp4,
            act_sf,
            self.weight_sf,
            alpha,
            output_dtype=self.dtype,
            bias=self.bias,
            backend=backend,
        )

        # Trim padded rows/cols produced by fouroversix back to the
        # original unpadded (M, N) before reshaping to the caller's
        # expected output shape.
        if self.quant_backend == "fouroversix":
            out = out[:M, : self.out_features]

        return out.reshape(*orig_shape[:-1], self.out_features)

    # ------------------------------------------------------------------
    # Activation quantization (dispatched by quant_backend)
    # ------------------------------------------------------------------

    def _quantize_activation(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return packed values, scale factors, and amax for a 2-D input."""
        quantized = quantize_nvfp4_activation(
            x,
            self._quantization_settings,
        )
        return (
            quantized.values,
            quantized.scale_factors,
            quantized.absolute_maximum,
        )

    # ------------------------------------------------------------------
    # GEMM backend resolution (excludes cuda_core)
    # ------------------------------------------------------------------

    def _resolve_gemm_backend(
        self,
        M: int,
        N: int,
        K: int,
    ) -> Nvfp4LinearGemmBackend:
        """Resolve built-in heuristic policy or preserve an explicit backend."""
        sm_version = (
            get_sm_version()
            if self.gemm_backend == "heuristic" and IS_CUTLASS_DSL_AVAILABLE
            else None
        )
        request = Nvfp4GemmSelectionRequest(
            requested_backend=self.gemm_backend,
            shape=Nvfp4GemmShape(m=M, n=N, k=K),
            output_dtype=self.dtype,
            cutedsl_available=IS_CUTLASS_DSL_AVAILABLE,
            cutedsl_automatic=(
                is_blackwell_sm(sm_version) if sm_version is not None else False
            ),
            sm_version=sm_version,
            allow_cuda_core=False,
        )
        return cast(
            Nvfp4LinearGemmBackend,
            resolve_nvfp4_gemm_backend(request),
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Resize the layout-dependent scale buffer before loading it."""
        sf_key = prefix + "weight_sf"
        if sf_key in state_dict:
            stored = state_dict[sf_key]
            if self.weight_sf.shape != stored.shape:
                self.weight_sf = torch.zeros_like(stored)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        parts = [
            f"in_features={self.in_features}",
            f"out_features={self.out_features}",
            f"bias={self.bias is not None}",
            f"dtype={self.dtype}",
            f"quant_backend='{self.quant_backend}'",
            f"gemm_backend='{self.gemm_backend}'",
            f"quant_range={self.quant_range}",
        ]
        if self.quant_backend == "tllm" and self.scale_rule != "static_6":
            parts.append(f"scale_rule='{self.scale_rule}'")
        return ", ".join(parts)
