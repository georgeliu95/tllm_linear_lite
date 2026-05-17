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

"""
fp8_blockscale_linear.py - End-to-end FP8 block-scale Dynamic Linear module.

Drop-in replacement for ``nn.Linear`` that uses DeepSeek-style FP8 block
scaling (per-row 1x128 for activations, 128x128 for weights, FP32 scale).

The module quantizes weights once at construction (128x128 block scale,
row-major scale layout) and dynamically quantizes activations per
``forward()`` call (1x128 block scale).

Compared to ``NVFP4DynamicLinear``, the data flow is simpler:
  - No alpha multiplier: the FP32 block scales are already the de-quant
    factors that the GEMM kernel multiplies in.
  - No swizzle: scales are plain FP32 tensors. Activation scale storage layout
    is selected per backend before the dynamic quantize step.

Usage:
    from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear

    linear = nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear)
    output = fp8(x)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from tllm_linear_lite.fp8_blockscale_gemm import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)

# Backends valid for this module. The forward path resolves a concrete backend
# before activation quantization so it can produce the required scale layout.
_VALID_BACKENDS = ("auto", "cublaslt", "sm89", "deep_gemm", "trtllm_gen")


class FP8BlockScaleDynamicLinear(nn.Module):
    """FP8 1x128 / 128x128 block-scale dynamic-quantized linear layer.

    Weights are stored as FP8 E4M3 [N, K] with FP32 block scales of shape
    [N/128, K/128]. Activations are quantized on-the-fly to FP8 with
    [M, K/128] FP32 per-row block scales.

    Args:
        in_features:  Input dim (K). Must satisfy ``K % 128 == 0``.
        out_features: Output dim (N). Should satisfy ``N % 16 == 0``;
                      ``N % 128 == 0`` is recommended to avoid scale padding
                      in the weight scale tensor.
        bias:         Whether to use a bias term.
        dtype:        Logical dtype of the original weight (bf16 or fp16).
                      Controls the GEMM output dtype.
        gemm_backend: Backend dispatch policy. "auto" selects a concrete
                      backend from hardware, shape, and output dtype.
        use_ue8m0:    If True, activation scales are rounded to UE8M0
                      (power-of-two) before re-encoding to FP32. Affects
                      activation quantization only; weight quantization
                      is unchanged. Default: False.

    Example:
        >>> linear = nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
        >>> fp8 = FP8BlockScaleDynamicLinear.from_linear(linear)
        >>> x = torch.randn(2, 128, 4096, device="cuda", dtype=torch.bfloat16)
        >>> out = fp8(x)
    """

    _version: int = 1

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        gemm_backend: str = "auto",
        use_ue8m0: bool = False,
    ) -> None:
        super().__init__()
        if gemm_backend not in _VALID_BACKENDS:
            raise ValueError(
                f"gemm_backend must be one of {_VALID_BACKENDS}, got '{gemm_backend}'"
            )
        if in_features % 128 != 0:
            raise ValueError(
                f"in_features must be a multiple of 128 (FP8 block scale), got {in_features}"
            )
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"dtype must be bfloat16 or float16, got {dtype}")

        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.gemm_backend = gemm_backend
        self.use_ue8m0 = use_ue8m0

        n_blocks = (out_features + 127) // 128
        k_blocks = in_features // 128

        # FP8 weight: [N, K], scale: [N/128, K/128] row-major FP32.
        self.register_buffer(
            "weight_fp8",
            torch.zeros(out_features, in_features, dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "weight_sf",
            torch.zeros(n_blocks, k_blocks, dtype=torch.float32),
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.bias = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        gemm_backend: str = "auto",
        use_ue8m0: bool = False,
    ) -> "FP8BlockScaleDynamicLinear":
        """Create an FP8BlockScaleDynamicLinear from a pretrained nn.Linear.

        The original float weight is quantized to FP8 and discarded. If the
        source linear has a bias, it is copied over.
        """
        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            dtype=linear.weight.dtype,
            gemm_backend=gemm_backend,
            use_ue8m0=use_ue8m0,
        )
        device = linear.weight.device
        module = module.to(device)

        module._quantize_weight(linear.weight.data)

        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.data.clone())

        return module

    def _quantize_weight(self, weight: torch.Tensor) -> None:
        """Quantize a [N, K] bf16/fp16 weight to FP8 128x128 block-scale."""
        if weight.dtype != self.dtype:
            weight = weight.to(self.dtype)
        if not weight.is_contiguous():
            weight = weight.contiguous()

        fp8, sf = fp8_blockscale_quantize_weight(weight)
        self.weight_fp8 = fp8
        self.weight_sf = sf

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: quantize activation, run FP8 GEMM, reshape back.

        Args:
            x: Input tensor of shape [..., in_features].

        Returns:
            Output tensor of shape [..., out_features].
        """
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        if x_2d.dtype != self.dtype:
            x_2d = x_2d.to(self.dtype)

        # Pick activation scale layout based on the backend that will run.
        resolved = resolve_backend(
            self.gemm_backend,
            M=x_2d.shape[0],
            N=self.out_features,
            K=self.in_features,
            output_dtype=self.dtype,
        )
        sf_layout = required_sf_layout(resolved)
        act_fp8, act_sf = fp8_blockscale_quantize_act(
            x_2d, sf_layout=sf_layout, use_ue8m0=self.use_ue8m0,
        )

        out = fp8_blockscale_gemm(
            act_fp8, self.weight_fp8,
            act_sf, self.weight_sf,
            output_dtype=self.dtype,
            bias=self.bias,
            backend=resolved,  # pass concrete backend (avoid re-resolving)
        )

        return out.reshape(*orig_shape[:-1], self.out_features)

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
        """Handle weight buffer shape mismatch during load_state_dict."""
        for key in ("weight_fp8", "weight_sf"):
            sd_key = prefix + key
            if sd_key in state_dict:
                stored = state_dict[sd_key]
                buf = getattr(self, key)
                if buf.shape != stored.shape or buf.dtype != stored.dtype:
                    new_buf = torch.zeros_like(stored)
                    setattr(self, key, new_buf)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"dtype={self.dtype}, "
            f"gemm_backend='{self.gemm_backend}', "
            f"use_ue8m0={self.use_ue8m0}"
        )
