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
SVDQuant + fused NVFP4 Linear module.

This backend uses the validated Cute DSL SVDQuant/NVFP4 runtime:

    Y[M, N] = NVFP4(X_hat[M, K] @ R[N, K]^T)
            + BF16((X_hat[M, K] @ L2[r, K]^T) @ L1[N, r]^T)

where ``X_hat = X * inv_smooth`` and ``R + L1 @ L2`` approximates the smoothed
weight. The runtime prepares a reusable state for one static ``M`` and reuses
it on later forwards, so this module caches states by ``M``.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Iterable, Optional

import torch
import torch.nn as nn

from tllm_linear_lite.svdquant import svdquant_decompose

_DEFAULT_RANK = 32
_VALID_METHODS = ("svd", "lowrank")
_VALID_RANKS = (0, 32, 64)
_NVFP4_QUANT_RANGE = 6.0 * 448.0
_SCALE_EPS = 1.0e-12
_NVFP4_SCALE_RULE_STATIC_6 = 0


def _as_float(value: torch.Tensor | float | int, *, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar, got shape {tuple(value.shape)}")
        return float(value.detach().to(torch.float32).cpu().item())
    return float(value)


def _gscale_from_amax(amax: torch.Tensor | float | int, *, name: str) -> float:
    value = abs(_as_float(amax, name=name))
    if value <= 0.0:
        value = 1.0
    return max(value / _NVFP4_QUANT_RANGE, _SCALE_EPS)


def _activation_gscale(
    *,
    act_scales: Optional[torch.Tensor],
    activation_amax: Optional[torch.Tensor | float],
    gscale_x: Optional[torch.Tensor | float],
) -> float:
    if gscale_x is not None:
        value = _as_float(gscale_x, name="gscale_x")
        if value <= 0.0:
            raise ValueError(f"gscale_x must be positive, got {value}")
        return max(value, _SCALE_EPS)
    if activation_amax is not None:
        return _gscale_from_amax(activation_amax, name="activation_amax")
    if act_scales is not None:
        return _gscale_from_amax(
            act_scales.detach().abs().amax(), name="act_scales.amax()"
        )
    raise ValueError(
        "backend='nvfp4_fused' requires a static activation scale. Pass "
        "act_scales from calibration, activation_amax, or gscale_x."
    )


def _is_convertible_nvfp4(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and module.in_features % 16 == 0
        and module.weight.dtype == torch.bfloat16
        and module.weight.is_cuda
    )


def _fp4_quantize_static_6(
    x: torch.Tensor,
    *,
    global_scale: float,
    swizzled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    global_scale_t = torch.tensor(
        global_scale, dtype=torch.float32, device=x.device
    )
    return torch.ops.tllm_linear_lite.fp4_quantize(
        x,
        global_scale_t,
        16,      # scaling_vector_size
        False,   # sfUseUE8M0
        swizzled,
        1,       # kernelVersion (AUTO production dispatch)
        _NVFP4_SCALE_RULE_STATIC_6,
    )


class SVDQuantNVFP4Linear(nn.Module):
    """SVDQuant Linear using the fused NVFP4 Cute DSL backend.

    Args:
        in_features: Input dim ``K``. Must satisfy ``K % 16 == 0``.
        out_features: Output dim ``N``.
        rank: Low-rank dimension. The validated fused backend currently
              supports ``32`` and ``64``; ``0`` disables the low-rank branch and
              uses the runtime's plain NVFP4 variant.
        bias: Whether to use a bias.
        dtype: Must be ``torch.bfloat16``.
        gscale_x: Static activation global scale, ``amax(X_hat) / 2688``.
        clone_output: Clone the runtime's state-owned output buffer before
                      returning. Keep this True for normal PyTorch module use.
        max_cached_states: Maximum distinct ``M`` states cached per layer.
    """

    _version: int = 1

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = _DEFAULT_RANK,
        bias: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        *,
        gscale_x: torch.Tensor | float = 1.0,
        clone_output: bool = True,
        max_cached_states: int = 4,
    ) -> None:
        super().__init__()
        if in_features % 16 != 0:
            raise ValueError(
                f"in_features must be a multiple of 16 for NVFP4, got {in_features}"
            )
        if dtype != torch.bfloat16:
            raise ValueError("SVDQuantNVFP4Linear currently supports bf16 only")

        rank = min(int(rank), in_features, out_features)
        rank = max(rank, 0)
        if rank not in _VALID_RANKS:
            raise ValueError(
                f"SVDQuantNVFP4Linear rank must be one of {_VALID_RANKS}, got {rank}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.dtype = dtype
        self.clone_output = bool(clone_output)
        self.max_cached_states = max(int(max_cached_states), 1)
        self._state_cache: OrderedDict[tuple, object] = OrderedDict()
        self._use_pre_quant_scale = False
        self._gscale_x_float = _as_float(gscale_x, name="gscale_x")
        if self._gscale_x_float <= 0.0:
            raise ValueError(f"gscale_x must be positive, got {self._gscale_x_float}")
        self._gscale_w_float = 1.0

        self.register_buffer(
            "weight_fp4",
            torch.zeros(out_features, in_features // 2, dtype=torch.uint8),
        )
        self.register_buffer(
            "weight_sf",
            torch.zeros(out_features, in_features // 16, dtype=torch.uint8),
        )
        self.register_buffer(
            "lora_down", torch.zeros(rank, in_features, dtype=dtype)
        )
        self.register_buffer(
            "lora_up", torch.zeros(out_features, rank, dtype=dtype)
        )
        self.register_buffer(
            "inv_smooth", torch.ones(in_features, dtype=torch.float32)
        )
        self.register_buffer(
            "gscale_x", torch.tensor(self._gscale_x_float, dtype=torch.float32)
        )
        self.register_buffer(
            "gscale_w", torch.tensor(self._gscale_w_float, dtype=torch.float32)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        rank: int = _DEFAULT_RANK,
        act_scales: Optional[torch.Tensor] = None,
        activation_amax: Optional[torch.Tensor | float] = None,
        gscale_x: Optional[torch.Tensor | float] = None,
        alpha: float = 0.5,
        method: str = "svd",
        clone_output: bool = True,
        max_cached_states: int = 4,
    ) -> "SVDQuantNVFP4Linear":
        """Create a fused NVFP4 SVDQuant module from a pretrained Linear."""
        if method not in _VALID_METHODS:
            raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")
        if linear.weight.dtype != torch.bfloat16:
            raise ValueError(
                "SVDQuantNVFP4Linear.from_linear requires a bf16 source Linear"
            )
        if not linear.weight.is_cuda:
            raise ValueError(
                "SVDQuantNVFP4Linear.from_linear requires a CUDA source Linear"
            )

        device = linear.weight.device
        if act_scales is not None:
            act_scales = act_scales.to(device=device, dtype=torch.float32)
        derive_gscale_x = gscale_x is None and activation_amax is None
        if derive_gscale_x and act_scales is None:
            _activation_gscale(
                act_scales=None, activation_amax=None, gscale_x=None
            )
        gx = 1.0 if derive_gscale_x else _activation_gscale(
            act_scales=None,
            activation_amax=activation_amax,
            gscale_x=gscale_x,
        )

        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            bias=linear.bias is not None,
            dtype=linear.weight.dtype,
            gscale_x=gx,
            clone_output=clone_output,
            max_cached_states=max_cached_states,
        ).to(device)

        module._quantize_weight(
            linear.weight.data,
            act_scales=act_scales,
            alpha=alpha,
            method=method,
            derive_gscale_x_from_act_scales=derive_gscale_x,
        )
        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.data.clone())
        return module

    def _quantize_weight(
        self,
        weight: torch.Tensor,
        *,
        act_scales: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
        method: str = "svd",
        derive_gscale_x_from_act_scales: bool = False,
    ) -> None:
        if not weight.is_cuda:
            raise ValueError("SVDQuantNVFP4Linear weight quantization requires CUDA")
        if weight.dtype != torch.bfloat16:
            weight = weight.to(torch.bfloat16)
        if not weight.is_contiguous():
            weight = weight.contiguous()

        smooth, lora_down, lora_up, residual = svdquant_decompose(
            weight,
            act_scales=act_scales,
            rank=self.rank,
            alpha=alpha,
            method=method,
        )

        residual = residual.contiguous().to(torch.bfloat16)
        gscale_w = _gscale_from_amax(
            residual.detach().abs().amax(), name="residual.amax()"
        )
        encode_scale = 1.0 / gscale_w
        fp4, sf = _fp4_quantize_static_6(
            residual,
            global_scale=encode_scale,
            swizzled=False,
        )
        expected_fp4_shape = (self.out_features, self.in_features // 2)
        expected_sf_shape = (self.out_features, self.in_features // 16)
        if tuple(fp4.shape) != expected_fp4_shape:
            raise RuntimeError(
                "fp4_quantize returned packed weight shape "
                f"{tuple(fp4.shape)}, expected {expected_fp4_shape}"
            )
        if sf.numel() != self.out_features * (self.in_features // 16):
            raise RuntimeError(
                "fp4_quantize returned scale-factor shape "
                f"{tuple(sf.shape)} with {sf.numel()} elements, expected "
                f"{self.out_features * (self.in_features // 16)} elements"
            )
        sf = sf.reshape(expected_sf_shape)

        self.weight_fp4 = fp4.contiguous()
        self.weight_sf = sf.contiguous()
        self.lora_down = lora_down.to(torch.bfloat16).contiguous()
        self.lora_up = lora_up.to(torch.bfloat16).contiguous()
        self.inv_smooth = (1.0 / smooth).to(torch.float32).contiguous()
        self._use_pre_quant_scale = act_scales is not None
        if derive_gscale_x_from_act_scales:
            if act_scales is None:
                raise ValueError(
                    "act_scales are required to derive the static NVFP4 activation scale"
                )
            xhat_amax = (
                act_scales.reshape(-1).to(device=smooth.device, dtype=torch.float32)
                * self.inv_smooth.to(device=smooth.device)
            ).abs().amax()
            self._gscale_x_float = _gscale_from_amax(
                xhat_amax, name="max(act_scales * inv_smooth)"
            )
            self.gscale_x = torch.tensor(
                self._gscale_x_float,
                dtype=torch.float32,
                device=self.weight_fp4.device,
            )
        self._gscale_w_float = gscale_w
        self.gscale_w = torch.tensor(
            gscale_w, dtype=torch.float32, device=self.weight_fp4.device
        )
        self.clear_state_cache()

    def clear_state_cache(self) -> None:
        self._state_cache.clear()

    def _apply(self, fn):  # type: ignore[override]
        out = super()._apply(fn)
        self.clear_state_cache()
        return out

    def _cache_key(self, M: int) -> tuple:
        device = self.weight_fp4.device
        return (
            int(M),
            device.type,
            device.index,
            self.in_features,
            self.out_features,
            self.rank,
            self._gscale_x_float,
            self._gscale_w_float,
            self.clone_output,
            self._use_pre_quant_scale,
        )

    def _get_state(self, M: int):
        if not self.weight_fp4.is_cuda:
            raise ValueError("SVDQuantNVFP4Linear must be on CUDA before forward")
        key = self._cache_key(M)
        state = self._state_cache.get(key)
        if state is not None:
            self._state_cache.move_to_end(key)
            return state

        from tllm_linear_lite.cutedsl.svdquant import prepare_svdquant_state

        enable_lora = self.rank > 0
        runtime_rank = self.rank if enable_lora else _DEFAULT_RANK
        lora_up = self.lora_up if enable_lora else None
        lora_down = self.lora_down if enable_lora else None
        state = prepare_svdquant_state(
            M,
            self.weight_fp4,
            self.weight_sf,
            lora_up,
            lora_down,
            self._gscale_x_float,
            self._gscale_w_float,
            runtime_rank,
            enable_lora=enable_lora,
            pre_quant_scale=self.inv_smooth if self._use_pre_quant_scale else None,
        )
        self._state_cache[key] = state
        while len(self._state_cache) > self.max_cached_states:
            self._state_cache.popitem(last=False)
        return state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input last dim {self.in_features}, got {x.shape[-1]}"
            )
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_cuda:
            raise ValueError("SVDQuantNVFP4Linear input must be a CUDA tensor")

        from tllm_linear_lite.cutedsl.svdquant import mm_fp4_svdquant

        state = self._get_state(x_2d.shape[0])
        out = mm_fp4_svdquant(x_2d, state)
        if self.clone_output:
            out = out.clone()
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)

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
        for key in ("weight_fp4", "weight_sf", "lora_down", "lora_up", "inv_smooth"):
            sd_key = prefix + key
            if sd_key in state_dict:
                stored = state_dict[sd_key]
                current = getattr(self, key)
                if current.shape != stored.shape or current.dtype != stored.dtype:
                    setattr(self, key, torch.zeros_like(stored))
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._gscale_x_float = _as_float(self.gscale_x, name="gscale_x")
        self._gscale_w_float = _as_float(self.gscale_w, name="gscale_w")
        self._use_pre_quant_scale = True
        self.clear_state_cache()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}, "
            f"bias={self.bias is not None}, "
            f"dtype={self.dtype}, "
            f"clone_output={self.clone_output}, "
            f"max_cached_states={self.max_cached_states}"
        )


def convert_to_svdquant_nvfp4(
    model: nn.Module,
    *,
    rank: int = _DEFAULT_RANK,
    act_scales: Optional[dict[str, torch.Tensor]] = None,
    activation_amaxes: Optional[dict[str, torch.Tensor | float]] = None,
    gscale_x: Optional[dict[str, torch.Tensor | float] | torch.Tensor | float] = None,
    alpha: float = 0.5,
    method: str = "svd",
    clone_output: bool = True,
    max_cached_states: int = 4,
    filter_fn: Optional[Callable[[str, nn.Linear], bool]] = None,
    skip_modules: Optional[Iterable[str]] = None,
) -> nn.Module:
    """In-place replace eligible ``nn.Linear`` layers with fused NVFP4 SVDQuant."""
    skip = set(skip_modules or ())
    act_scales = act_scales or {}
    activation_amaxes = activation_amaxes or {}

    def _gscale_for(name: str):
        if isinstance(gscale_x, dict):
            return gscale_x.get(name)
        return gscale_x

    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name in skip:
            continue
        if filter_fn is not None and not filter_fn(name, module):
            continue
        if not _is_convertible_nvfp4(module):
            continue
        targets.append((name, module))

    for name, linear in targets:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        new = SVDQuantNVFP4Linear.from_linear(
            linear,
            rank=rank,
            act_scales=act_scales.get(name),
            activation_amax=activation_amaxes.get(name),
            gscale_x=_gscale_for(name),
            alpha=alpha,
            method=method,
            clone_output=clone_output,
            max_cached_states=max_cached_states,
        )
        setattr(parent, leaf, new)
    return model


__all__ = [
    "SVDQuantNVFP4Linear",
    "convert_to_svdquant_nvfp4",
]
