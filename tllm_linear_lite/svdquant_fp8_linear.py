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
svdquant_fp8_linear.py - SVDQuant + FP8 block-scale Dynamic Linear module.

Drop-in replacement for ``nn.Linear`` that combines SVDQuant low-rank outlier
absorption with the package's FP8 block-scale GEMM:

    Y = X @ W^T
      = (X / s) @ W_hat^T                       (smoothing, exact)
      = (X / s) @ L^T            +  (X / s) @ R^T
        └── 16-bit low-rank ──┘     └── FP8 block-scale residual GEMM ──┘

where ``W_hat = W * s`` is the smoothed weight, ``L = lora_up @ lora_down`` is
its rank-``r`` truncated SVD (kept in bf16/fp16), and ``R = W_hat - L`` is the
residual quantized to FP8 (128x128 weight scale, 1x128 activation scale).

Pulling the dominant singular directions into the exact low-rank branch shrinks
the dynamic range of every 128x128 residual block, so FP8 quantization of ``R``
loses far less than quantizing ``W`` directly. On a clean weight the result
matches plain :class:`FP8BlockScaleDynamicLinear`; on outlier-heavy weights it
is markedly more accurate.

This module adds no CUDA kernels: the residual branch reuses the existing FP8
quantize / GEMM ops, and the low-rank branch is a skinny ``F.linear`` pair.

Usage:
    from tllm_linear_lite.svdquant_fp8_linear import SVDQuantFP8BlockScaleLinear

    linear = nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32)
    out = svd(x)

    # With calibrated per-channel activation magnitudes (SmoothQuant smoothing):
    svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, act_scales=act_amax)
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Callable, Dict, Iterable, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from tllm_linear_lite.fp8_blockscale_gemm import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)
from tllm_linear_lite.svdquant import svdquant_decompose

# Same valid backend set as FP8BlockScaleDynamicLinear.  The forward path
# resolves a concrete backend before activation quantization so it can produce
# the activation-scale layout that backend needs.
_VALID_BACKENDS = ("auto", "cublaslt", "sm89", "deep_gemm", "trtllm_gen")
_VALID_METHODS = ("svd", "lowrank")

_DEFAULT_RANK = 32


class SVDQuantFP8BlockScaleLinear(nn.Module):
    """SVDQuant + FP8 block-scale dynamic-quantized linear layer.

    The weight is decomposed once at construction into a smoothing vector
    ``s`` ``[K]``, a low-rank pair ``lora_down`` ``[r, K]`` / ``lora_up``
    ``[N, r]`` (logical dtype), and an FP8 residual ``weight_fp8`` ``[N, K]``
    with FP32 block scales ``weight_sf`` ``[ceil(N/128), ceil(K/128)]``.
    Activations are smoothed and dynamically FP8-quantized per ``forward``.

    Args:
        in_features:  Input dim (K). Must satisfy ``K % 128 == 0``.
        out_features: Output dim (N). Should satisfy ``N % 16 == 0``;
                      ``N % 128 == 0`` is recommended to avoid scale padding.
        rank:         Low-rank dimension ``r`` (default 32). Clamped to
                      ``min(N, K)``. ``rank <= 0`` disables the low-rank branch
                      (the module degenerates to plain FP8 on the smoothed
                      weight).
        bias:         Whether to use a bias term.
        dtype:        Logical dtype of the original weight (bf16 or fp16);
                      controls GEMM output dtype and the low-rank branch dtype.
        gemm_backend: Residual GEMM dispatch policy. "auto" selects a concrete
                      backend from hardware, shape, and output dtype.
        use_ue8m0:    Round activation scales to UE8M0 (power-of-two). Affects
                      activation quantization only. Default: False.

    Notes:
        - bf16 is recommended. The specialized ``sm89`` / ``deep_gemm`` backends
          are bf16-only; fp16 falls back to cuBLASLt automatically.
        - cuBLASLt requires ``M % 4 == 0`` (along with ``N % 16``, ``K % 128``).
          When the resolved backend is cuBLASLt and ``M`` is not a multiple of 4
          the residual GEMM raises — same limitation as
          :class:`FP8BlockScaleDynamicLinear`. The ``deep_gemm`` path (SM90,
          ``M >= 512``) has no ``M % 4`` constraint.

    Example:
        >>> linear = nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
        >>> svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32)
        >>> x = torch.randn(2, 128, 4096, device="cuda", dtype=torch.bfloat16)
        >>> out = svd(x)  # [2, 128, 4096]
    """

    _version: int = 1

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = _DEFAULT_RANK,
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

        # Clamp rank to the maximum representable for this shape; <= 0 disables
        # the low-rank branch.
        rank = min(int(rank), in_features, out_features)
        rank = max(rank, 0)

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.dtype = dtype
        self.gemm_backend = gemm_backend
        self.use_ue8m0 = use_ue8m0

        n_blocks = (out_features + 127) // 128
        k_blocks = in_features // 128

        # FP8 residual weight: [N, K], scale: [N/128, K/128] row-major FP32.
        self.register_buffer(
            "weight_fp8",
            torch.zeros(out_features, in_features, dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "weight_sf",
            torch.zeros(n_blocks, k_blocks, dtype=torch.float32),
        )
        # Low-rank branch (logical dtype) and reciprocal smoothing vector.
        self.register_buffer(
            "lora_down", torch.zeros(rank, in_features, dtype=dtype)
        )
        self.register_buffer(
            "lora_up", torch.zeros(out_features, rank, dtype=dtype)
        )
        self.register_buffer(
            "inv_smooth", torch.ones(in_features, dtype=torch.float32)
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
        *,
        rank: int = _DEFAULT_RANK,
        act_scales: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
        method: str = "svd",
        gemm_backend: str = "auto",
        use_ue8m0: bool = False,
    ) -> "SVDQuantFP8BlockScaleLinear":
        """Create an SVDQuantFP8BlockScaleLinear from a pretrained nn.Linear.

        The original float weight is decomposed (smoothing + low-rank SVD) and
        the FP8 residual is quantized; the original weight is discarded. If the
        source linear has a bias, it is copied over.

        Args:
            linear:     Source ``nn.Linear`` (must be on CUDA).
            rank:       Low-rank dimension (default 32).
            act_scales: Optional ``[in_features]`` per-channel activation
                        magnitudes for SmoothQuant smoothing. ``None`` ⇒ pure
                        SVD (zero-calibration drop-in).
            alpha:      Smoothing migration strength (default 0.5).
            method:     ``"svd"`` (exact, default) or ``"lowrank"`` (fast,
                        randomized).
            gemm_backend: Residual GEMM dispatch policy.
            use_ue8m0:  Round activation scales to UE8M0.
        """
        if method not in _VALID_METHODS:
            raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")

        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            bias=linear.bias is not None,
            dtype=linear.weight.dtype,
            gemm_backend=gemm_backend,
            use_ue8m0=use_ue8m0,
        )
        device = linear.weight.device
        module = module.to(device)

        module._quantize_weight(
            linear.weight.data, act_scales=act_scales, alpha=alpha, method=method,
        )

        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.data.clone())

        return module

    def _quantize_weight(
        self,
        weight: torch.Tensor,
        act_scales: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
        method: str = "svd",
    ) -> None:
        """Decompose a [N, K] weight and fill the SVDQuant + FP8 buffers."""
        if weight.dtype != self.dtype:
            weight = weight.to(self.dtype)
        if not weight.is_contiguous():
            weight = weight.contiguous()

        smooth, lora_down, lora_up, residual = svdquant_decompose(
            weight, act_scales=act_scales, rank=self.rank,
            alpha=alpha, method=method,
        )

        # FP8 quantize the residual (128x128 block scale, layout shared by all
        # backends).  Quantize op needs a contiguous bf16/fp16 CUDA tensor.
        fp8, sf = fp8_blockscale_quantize_weight(
            residual.contiguous().to(self.dtype)
        )

        self.weight_fp8 = fp8
        self.weight_sf = sf
        self.lora_down = lora_down.to(self.dtype)
        self.lora_up = lora_up.to(self.dtype)
        self.inv_smooth = (1.0 / smooth).to(torch.float32)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: smooth, low-rank branch + FP8 residual GEMM, reshape.

        Args:
            x: Input tensor of shape ``[..., in_features]``.

        Returns:
            Output tensor of shape ``[..., out_features]``.
        """
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.dtype != self.dtype:
            x_2d = x_2d.to(self.dtype)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        M = x_2d.shape[0]

        # Smooth activations (migrate outliers out before FP8 quantization).
        # inv_smooth is FP32; keep the smoothed activation in the logical dtype.
        x_hat = (x_2d * self.inv_smooth.to(x_2d.dtype)).contiguous()

        # Low-rank branch (full-precision activation, 16-bit GEMM).
        if self.rank > 0:
            h = F.linear(x_hat, self.lora_down)   # [M, r]
            y_lr = F.linear(h, self.lora_up)      # [M, N]
        else:
            y_lr = None

        # Resolve backend first so we can produce the right activation-scale
        # layout, then run the FP8 residual GEMM.
        resolved = resolve_backend(
            self.gemm_backend,
            M=M,
            N=self.out_features,
            K=self.in_features,
            output_dtype=self.dtype,
        )
        sf_layout = required_sf_layout(resolved)
        act_fp8, act_sf = fp8_blockscale_quantize_act(
            x_hat, sf_layout=sf_layout, use_ue8m0=self.use_ue8m0,
        )
        out = fp8_blockscale_gemm(
            act_fp8, self.weight_fp8,
            act_sf, self.weight_sf,
            output_dtype=self.dtype,
            bias=None,            # bias added once below (avoid double-add)
            backend=resolved,
        )

        if y_lr is not None:
            out = out + y_lr
        if self.bias is not None:
            out = out + self.bias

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
        """Resize buffers whose shape depends on rank / N / K before loading.

        All buffer shapes are deterministic from the constructor args, so this
        only matters when a checkpoint was produced with a different ``rank``
        (or N/K) than this module was constructed with.  Matching the
        defensive pattern from FP8BlockScaleDynamicLinear, we resize to the
        stored shape so the default load can copy in cleanly.
        """
        for key in ("weight_fp8", "weight_sf", "lora_down", "lora_up", "inv_smooth"):
            sd_key = prefix + key
            if sd_key in state_dict:
                stored = state_dict[sd_key]
                buf = getattr(self, key)
                if buf.shape != stored.shape or buf.dtype != stored.dtype:
                    setattr(self, key, torch.zeros_like(stored))
        # Keep the low-rank gate consistent with the loaded factors: the
        # checkpoint's rank (lora_down rows) is authoritative over the value
        # this module was constructed with.
        ld_key = prefix + "lora_down"
        if ld_key in state_dict:
            self.rank = int(state_dict[ld_key].shape[0])
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}, "
            f"bias={self.bias is not None}, "
            f"dtype={self.dtype}, "
            f"gemm_backend='{self.gemm_backend}', "
            f"use_ue8m0={self.use_ue8m0}"
        )


# ----------------------------------------------------------------------
# One-shot model conversion
# ----------------------------------------------------------------------

# A target ``nn.Linear`` must satisfy these to be quantized:
#   - in_features % 128 == 0   (FP8 block scale; enforced in __init__)
#   - out_features % 16 == 0   (every FP8 GEMM backend needs N % 16 == 0)
#   - weight dtype in {bf16, fp16}
def _is_convertible(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and module.in_features % 128 == 0
        and module.out_features % 16 == 0
        and module.weight.dtype in (torch.bfloat16, torch.float16)
    )


def convert_to_svdquant_fp8(
    model: nn.Module,
    *,
    rank: int = _DEFAULT_RANK,
    act_scales: Optional[Dict[str, torch.Tensor]] = None,
    alpha: float = 0.5,
    method: str = "svd",
    gemm_backend: str = "auto",
    use_ue8m0: bool = False,
    filter_fn: Optional[Callable[[str, nn.Linear], bool]] = None,
    skip_modules: Optional[Iterable[str]] = None,
) -> nn.Module:
    """In-place replace eligible ``nn.Linear`` layers with SVDQuant + FP8.

    Walks ``model`` and swaps every convertible ``nn.Linear`` (see
    :func:`_is_convertible`) for a :class:`SVDQuantFP8BlockScaleLinear` built
    via :meth:`SVDQuantFP8BlockScaleLinear.from_linear`. The SVD decomposition
    runs once per layer at conversion time on the layer's (already loaded)
    float weights, so the intended flow is:

        model = build_model().cuda().to(torch.bfloat16)
        model.load_state_dict(plain_checkpoint)     # ordinary float weights
        convert_to_svdquant_fp8(model, rank=32)     # quantize in place

    Layers that are not ``nn.Linear``, not bf16/fp16, or whose shapes violate
    the FP8 constraints are left untouched (and logged at DEBUG level).

    Args:
        model:        Module to convert (modified in place; also returned).
        rank:         Low-rank dimension for every converted layer.
        act_scales:   Optional ``{qualified_name: [in_features] tensor}`` of
                      calibrated per-input-channel activation magnitudes for
                      SmoothQuant smoothing. Keys must match
                      ``model.named_modules()`` names (use the *pre-conversion*
                      model, e.g. the dict from :func:`collect_act_scales`).
                      Layers absent from the dict get pure SVD (no smoothing).
        alpha:        Smoothing migration strength (used when act_scales given).
        method:       ``"svd"`` (exact) or ``"lowrank"`` (fast, randomized).
        gemm_backend: Residual GEMM dispatch policy for every converted layer.
        use_ue8m0:    Round activation scales to UE8M0.
        filter_fn:    Optional ``(name, module) -> bool``. When given, only
                      ``nn.Linear`` layers for which it returns True are
                      considered (the shape/dtype constraints still apply).
        skip_modules: Iterable of qualified names to leave untouched.

    Returns:
        The same ``model`` instance, with layers replaced in place.
    """
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")
    skip = set(skip_modules or ())
    act_scales = act_scales or {}

    # Collect targets first; replacing during named_modules() traversal is
    # unsafe.  Each entry is (parent_module, leaf_attr, qualified_name, linear).
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name in skip:
            continue
        if filter_fn is not None and not filter_fn(name, module):
            continue
        if not _is_convertible(module):
            logger.debug("svdquant: skip %s (shape/dtype not eligible)", name)
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        targets.append((parent, leaf, name, module))

    for parent, leaf, name, linear in targets:
        new = SVDQuantFP8BlockScaleLinear.from_linear(
            linear,
            rank=rank,
            act_scales=act_scales.get(name),
            alpha=alpha,
            method=method,
            gemm_backend=gemm_backend,
            use_ue8m0=use_ue8m0,
        )
        setattr(parent, leaf, new)

    logger.info(
        "svdquant: converted %d nn.Linear layer(s) to SVDQuant+FP8 (rank=%d)",
        len(targets), rank,
    )
    return model


# ----------------------------------------------------------------------
# Activation-scale calibration (for optional SmoothQuant smoothing)
# ----------------------------------------------------------------------

def _make_act_scale_hook(name: str, scales: Dict[str, torch.Tensor]):
    """Build a forward-pre-hook accumulating per-input-channel max|x|."""

    def hook(module: nn.Module, args: Tuple) -> None:
        if not args:
            return
        x = args[0]
        if not isinstance(x, torch.Tensor):
            return
        # max over every dim except the last (the in_features / K dim).
        a = x.detach().float().abs().reshape(-1, x.shape[-1]).amax(dim=0)  # [K]
        prev = scales.get(name)
        scales[name] = a if prev is None else torch.maximum(prev, a)

    return hook


@contextmanager
def act_scale_calibration(
    model: nn.Module,
    *,
    target_modules: Tuple[type, ...] = (nn.Linear,),
    names: Optional[Iterable[str]] = None,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Context manager that records per-input-channel activation magnitudes.

    Registers forward-pre-hooks on the matching modules, yields a dict that is
    populated as you run forward passes inside the ``with`` block, and removes
    the hooks on exit. Signature-agnostic — you drive the forward passes:

        with act_scale_calibration(model) as scales:
            for batch in loader:
                model(batch)          # any forward signature you like
        convert_to_svdquant_fp8(model, act_scales=scales)

    Args:
        model:          Module to instrument.
        target_modules: Module types to hook (default: ``nn.Linear``).
        names:          Optional restriction to these qualified names.

    Yields:
        ``{qualified_name: [in_features] float32 tensor}`` (filled during the
        ``with`` block).
    """
    name_set = set(names) if names is not None else None
    scales: Dict[str, torch.Tensor] = {}
    handles = []
    for name, module in model.named_modules():
        if not isinstance(module, target_modules):
            continue
        if name_set is not None and name not in name_set:
            continue
        handles.append(
            module.register_forward_pre_hook(_make_act_scale_hook(name, scales))
        )
    try:
        yield scales
    finally:
        for h in handles:
            h.remove()


def collect_act_scales(
    model: nn.Module,
    calib_data: Iterable,
    *,
    target_modules: Tuple[type, ...] = (nn.Linear,),
    names: Optional[Iterable[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Run calibration data through ``model`` and return per-layer act scales.

    Convenience wrapper over :func:`act_scale_calibration` for the common case
    where each calibration item can be fed directly to the model. The model is
    put in ``eval()`` under ``torch.no_grad()`` during calibration and its
    original training mode restored afterwards.

    Args:
        model:      Module to calibrate (not modified).
        calib_data: Iterable of inputs. Each item is dispatched as
                    ``model(**item)`` (dict), ``model(*item)`` (tuple/list),
                    or ``model(item)`` (anything else, e.g. a tensor).
        target_modules: Module types to calibrate (default: ``nn.Linear``).
        names:      Optional restriction to these qualified names.

    Returns:
        ``{qualified_name: [in_features] float32 tensor}`` suitable to pass as
        ``act_scales`` to :func:`convert_to_svdquant_fp8`.
    """
    was_training = model.training
    model.eval()
    try:
        with act_scale_calibration(
            model, target_modules=target_modules, names=names,
        ) as scales:
            with torch.no_grad():
                for item in calib_data:
                    if isinstance(item, dict):
                        model(**item)
                    elif isinstance(item, (tuple, list)):
                        model(*item)
                    else:
                        model(item)
    finally:
        if was_training:
            model.train()
    return scales


__all__ = [
    "SVDQuantFP8BlockScaleLinear",
    "convert_to_svdquant_fp8",
    "act_scale_calibration",
    "collect_act_scales",
]
