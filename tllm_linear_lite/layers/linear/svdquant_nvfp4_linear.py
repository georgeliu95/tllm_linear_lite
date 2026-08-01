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

This implementation uses the validated Cute DSL SVDQuant/NVFP4 runtime:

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

from tllm_linear_lite.ops.fused.svdquant_nvfp4.errors import (
    SVDQUANT_NVFP4_LORA_RANKS,
    InputFeatureAlignmentError,
    OutputFeatureAlignmentError,
    UnsupportedRankError,
    validate_svdquant_nvfp4_shape,
)
from tllm_linear_lite.ops.decomposition.svdquant import svdquant_decompose
from tllm_linear_lite.ops.quantize import fp4_quantize

_DEFAULT_RANK = 32
_VALID_METHODS = ("svd", "lowrank")
_VALID_RANKS = (0, *SVDQUANT_NVFP4_LORA_RANKS)
_NVFP4_QUANT_RANGE = 6.0 * 448.0
_SCALE_EPS = 1.0e-12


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
        "implementation='nvfp4_fused' requires a static activation scale. Pass "
        "act_scales from calibration, activation_amax, or gscale_x."
    )


def _is_convertible_nvfp4(module: nn.Module, *, rank: int) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    if module.weight.dtype != torch.bfloat16 or not module.weight.is_cuda:
        return False
    runtime_rank = _DEFAULT_RANK if rank == 0 else rank
    try:
        validate_svdquant_nvfp4_shape(
            module.in_features,
            module.out_features,
            runtime_rank,
        )
    except (
        InputFeatureAlignmentError,
        OutputFeatureAlignmentError,
        UnsupportedRankError,
    ):
        return False
    return True


class SVDQuantNVFP4Linear(nn.Module):
    """SVDQuant Linear using the fused NVFP4 Cute DSL implementation.

    Args:
        in_features: Input dim ``K``. Must satisfy ``K % 256 == 0``.
        out_features: Output dim ``N``. Must satisfy ``N % 128 == 0``.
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

    _version: int = 2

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
        if dtype != torch.bfloat16:
            raise ValueError("SVDQuantNVFP4Linear currently supports bf16 only")

        rank = min(int(rank), in_features, out_features)
        rank = max(rank, 0)
        runtime_rank = _DEFAULT_RANK if rank == 0 else rank
        validate_svdquant_nvfp4_shape(
            in_features,
            out_features,
            runtime_rank,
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
        self.register_buffer("lora_down", torch.zeros(rank, in_features, dtype=dtype))
        self.register_buffer("lora_up", torch.zeros(out_features, rank, dtype=dtype))
        self.register_buffer("inv_smooth", torch.ones(in_features, dtype=torch.float32))
        self.register_buffer(
            "gscale_x", torch.tensor(self._gscale_x_float, dtype=torch.float32)
        )
        self.register_buffer(
            "gscale_w", torch.tensor(self._gscale_w_float, dtype=torch.float32)
        )
        self.register_buffer(
            "pre_quant_scale_enabled",
            torch.tensor(False, dtype=torch.bool),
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
            _activation_gscale(act_scales=None, activation_amax=None, gscale_x=None)
        gx = (
            1.0
            if derive_gscale_x
            else _activation_gscale(
                act_scales=None,
                activation_amax=activation_amax,
                gscale_x=gscale_x,
            )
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
        fp4, sf = fp4_quantize(
            residual,
            global_scale=encode_scale,
            swizzled=False,
            scale_rule="static_6",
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
        self.pre_quant_scale_enabled.fill_(self._use_pre_quant_scale)
        if derive_gscale_x_from_act_scales:
            if act_scales is None:
                raise ValueError(
                    "act_scales are required to derive the static NVFP4 activation scale"
                )
            xhat_amax = (
                (
                    act_scales.reshape(-1).to(device=smooth.device, dtype=torch.float32)
                    * self.inv_smooth.to(device=smooth.device)
                )
                .abs()
                .amax()
            )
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

        from tllm_linear_lite.ops.fused.svdquant_nvfp4.cutedsl import (
            prepare_svdquant_state,
        )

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

        from tllm_linear_lite.ops.fused.svdquant_nvfp4.cutedsl import mm_fp4_svdquant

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
        fixed_shapes = {
            "weight_fp4": (self.out_features, self.in_features // 2),
            "weight_sf": (self.out_features, self.in_features // 16),
            "inv_smooth": (self.in_features,),
        }
        feature_shapes_match = True
        for key, expected_shape in fixed_shapes.items():
            sd_key = prefix + key
            if sd_key not in state_dict:
                continue
            stored_shape = tuple(state_dict[sd_key].shape)
            if stored_shape != expected_shape:
                feature_shapes_match = False
                error_msgs.append(
                    f"{sd_key} has shape {stored_shape}, expected {expected_shape} "
                    f"for in_features={self.in_features} and "
                    f"out_features={self.out_features}"
                )

        checkpoint_rank = self.rank
        lora_down_key = prefix + "lora_down"
        lora_up_key = prefix + "lora_up"
        has_lora_down = lora_down_key in state_dict
        has_lora_up = lora_up_key in state_dict
        if has_lora_down != has_lora_up:
            feature_shapes_match = False
            error_msgs.append(
                f"{prefix}checkpoint must contain lora_down and lora_up together"
            )
        if has_lora_down:
            lora_down_shape = tuple(state_dict[lora_down_key].shape)
            if len(lora_down_shape) != 2 or lora_down_shape[1] != self.in_features:
                feature_shapes_match = False
                error_msgs.append(
                    f"{lora_down_key} has shape {lora_down_shape}, expected "
                    f"(rank, {self.in_features}) for in_features={self.in_features}"
                )
            else:
                checkpoint_rank = lora_down_shape[0]

        runtime_rank = _DEFAULT_RANK if checkpoint_rank == 0 else checkpoint_rank
        try:
            validate_svdquant_nvfp4_shape(
                self.in_features,
                self.out_features,
                runtime_rank,
            )
        except UnsupportedRankError as error:
            feature_shapes_match = False
            error_msgs.append(str(error))

        if has_lora_up:
            lora_up_shape = tuple(state_dict[lora_up_key].shape)
            expected_lora_up_shape = (self.out_features, checkpoint_rank)
            if lora_up_shape != expected_lora_up_shape:
                feature_shapes_match = False
                error_msgs.append(
                    f"{lora_up_key} has shape {lora_up_shape}, expected "
                    f"{expected_lora_up_shape} for out_features={self.out_features}"
                )

        if feature_shapes_match:
            for key in ("lora_down", "lora_up"):
                sd_key = prefix + key
                if sd_key in state_dict:
                    stored = state_dict[sd_key]
                    current = getattr(self, key)
                    if current.shape != stored.shape or current.dtype != stored.dtype:
                        setattr(self, key, torch.zeros_like(stored))
            self.rank = checkpoint_rank

        pre_quant_key = prefix + "pre_quant_scale_enabled"
        has_pre_quant_metadata = pre_quant_key in state_dict
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if not has_pre_quant_metadata:
            if pre_quant_key in missing_keys:
                missing_keys.remove(pre_quant_key)
            inv_smooth_key = prefix + "inv_smooth"
            stored_inv_smooth = state_dict.get(inv_smooth_key)
            enabled = stored_inv_smooth is not None and bool(
                stored_inv_smooth.ne(1.0).any().item()
            )
            self.pre_quant_scale_enabled.fill_(enabled)
        self._gscale_x_float = _as_float(self.gscale_x, name="gscale_x")
        self._gscale_w_float = _as_float(self.gscale_w, name="gscale_w")
        self._use_pre_quant_scale = bool(self.pre_quant_scale_enabled.item())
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
    if rank not in _VALID_RANKS:
        raise UnsupportedRankError(
            rank=rank,
            supported_ranks=SVDQUANT_NVFP4_LORA_RANKS,
        )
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
        if not _is_convertible_nvfp4(module, rank=rank):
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
