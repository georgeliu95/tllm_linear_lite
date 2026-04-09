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
tllm_linear_lite.quantize: FP4 quantization with optional fouroversix backend.

- backend="tllm": uses torch.ops.tllm_linear_lite.fp4_quantize (native CUDA).
  Supports scale_rule="static_6" (default NVFP4) or "mse"/"mae"/"abs_max"
  for FourOverSix adaptive 4/6 block scaling (native CUDA, no fouroversix dependency).
- backend="fouroversix": uses fouroversix.quantize_to_fp4 (optional dependency).
  When fouroversix is used, returns a fouroversix QuantizedTensor; use .dequantize()
  for high-precision values. When backend="tllm", returns (packed_fp4, scale_factors).
"""

from __future__ import annotations

import logging
from typing import Any, Tuple, Union

import torch

logger = logging.getLogger(__name__)
_FOUROVERSIX_IMPORT_ERROR: Exception | None = None

# Optional fouroversix: defaults to MSE-based four-over-six scale selection.
try:
    import fouroversix
    from fouroversix import QuantizationConfig, quantize_to_fp4 as _fouroversix_quantize_to_fp4

    FOUROVERSIX_AVAILABLE = True
except Exception as exc:
    fouroversix = None  # type: ignore[assignment]
    _fouroversix_quantize_to_fp4 = None
    QuantizationConfig = None  # type: ignore[misc, assignment]
    FOUROVERSIX_AVAILABLE = False
    _FOUROVERSIX_IMPORT_ERROR = exc
    logger.warning(
        "fouroversix import failed (%s: %s). backend='fouroversix' disabled.",
        type(exc).__name__,
        exc,
    )


_SCALE_RULE_MAP = {
    "static_6": 0,
    "static_4": 0,
    "mse": 1,
    "mae": 2,
    "abs_max": 3,
}

# Standard NVFP4: max_e2m1=6, max_e4m3=448 → encode_scale = 2688/amax
_TLLM_QUANT_RANGE = 6.0 * 448.0  # 2688
# FourOverSix adaptive: max_e2m1=6, max_e4m3=256 → encode_scale = 1536/amax
_FOUROVERSIX_QUANT_RANGE = 6.0 * 256.0  # 1536

# Fused path element threshold: below this, barrier overhead > L2 reuse benefit.
# Static (v1): 25M=0.96x, 38M=~1.1x → breakeven ~30M on B200.
# Adaptive (v2, post-optimization benchmark with barrier opt + L2 policy):
#   31.5M (5120x6144): MSE 1.06x, MAE 1.06x, ABS_MAX 1.02x → all rules >= 1.00x
#   37.7M (6144x6144): MSE 1.06x, MAE 1.08x, ABS_MAX 1.05x → all rules >= 1.00x
#   50.3M (8192x6144): MSE 1.04x, MAE 0.96x, ABS_MAX 1.01x → MAE fails < 1.00x
# Conservative single threshold: must guarantee fused >= 1.00x for ALL adaptive rules.
# Set above 50.3M to exclude (8192x6144) MAE regression.
_FUSED_ELEM_THRESHOLD = 51 * 1024 * 1024


def resolve_quantize_path(
    x: torch.Tensor,
    *,
    global_scale: "torch.Tensor | float | None" = None,
    scale_rule: str = "static_6",
) -> str:
    """Return the quantization dispatch path ('fused' or 'split') for the given inputs.

    Mirrors the full eligibility logic used by the C++ launcher:
    - global_scale must be None (auto-compute)
    - scale_rule must be in _SCALE_RULE_MAP (static_6, mse, mae, abs_max)
    - Tensor must have >= _FUSED_ELEM_THRESHOLD elements (barrier overhead)
    - GPU must be SM100+ (fused kernel uses SM100-only PTX instructions)

    On SM100+, both static_6 and adaptive rules can use the fused path:
    - static_6 uses fused v1 (__launch_bounds__(512,4)); if v1 occupancy gate
      fails, cascades to v2 NONE
    - adaptive uses fused v2 (__launch_bounds__(512,3), ~43 regs/thread budget)
    Both v1 and v2 have runtime occupancy gates that fall back to split if
    full-grid residency cannot be guaranteed.
    """
    if global_scale is not None:
        return "split"
    if scale_rule not in _SCALE_RULE_MAP:
        return "split"
    if x.dtype not in (torch.float16, torch.bfloat16):
        return "split"
    if x.numel() < _FUSED_ELEM_THRESHOLD:
        return "split"
    if x.is_cuda:
        props = torch.cuda.get_device_properties(x.device)
        if props.major < 10:
            return "split"
    return "fused"


def fp4_quantize(
    x: torch.Tensor,
    *,
    backend: str = "tllm",
    global_scale: torch.Tensor | float | None = None,
    swizzled: bool = True,
    scale_rule: str = "static_6",
    **kwargs: Any,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Any]:
    """
    FP4 quantize with backend selection.

    Args:
        x: Input tensor (2D, bfloat16 or float16, CUDA).
        backend: "tllm" (native CUDA op) or "fouroversix" (optional).
        global_scale: For tllm backend only. If None, auto-computed from amax.
        swizzled: For tllm backend only. Scale factor layout.
        scale_rule: Block scale selection rule (tllm backend only).
            "static_6" (default) — standard NVFP4, all blocks use scale 6.
            "mse" / "mae" / "abs_max" — FourOverSix adaptive 4/6 selection,
            choosing per-block between scale 4 and 6 to minimize the given
            error metric. Uses encode_scale=1536/amax instead of 2688/amax.
        **kwargs: Passed to fouroversix when backend="fouroversix" (e.g. config=...).

    Returns:
        - If backend="tllm": (packed_fp4, scale_factors) as torch.Tensor.
        - If backend="fouroversix": fouroversix QuantizedTensor (has .dequantize()).
    """
    if backend == "tllm":
        scale_rule_int = _SCALE_RULE_MAP.get(scale_rule)
        if scale_rule_int is None:
            raise ValueError(
                f"Unknown scale_rule: {scale_rule!r}. "
                f"Choose from {list(_SCALE_RULE_MAP.keys())}."
            )

        is_adaptive = scale_rule_int != 0
        quant_range = _FOUROVERSIX_QUANT_RANGE if is_adaptive else _TLLM_QUANT_RANGE

        if resolve_quantize_path(x, global_scale=global_scale, scale_rule=scale_rule) == "fused":
            packed, sf, _amax_scale = torch.ops.tllm_linear_lite.fp4_quantize_fused(
                x, 16, False, swizzled, scale_rule_int, quant_range, 1e-12, 0,
            )
            return (packed, sf)

        if global_scale is None:
            global_scale = (quant_range / x.abs().amax().float()).item()
        if isinstance(global_scale, float):
            global_scale_t = torch.tensor(
                global_scale, dtype=torch.float32, device=x.device
            )
        else:
            global_scale_t = global_scale
        scaling_vector_size = 16
        packed, sf = torch.ops.tllm_linear_lite.fp4_quantize(
            x, global_scale_t, scaling_vector_size, False, swizzled,
            1,  # kernelVersion (v1 default)
            scale_rule_int,
        )
        return (packed, sf)

    if backend == "fouroversix":
        if not FOUROVERSIX_AVAILABLE:
            if _FOUROVERSIX_IMPORT_ERROR is not None:
                raise ImportError(
                    "fouroversix is installed but failed to import. "
                    f"Original error: {_FOUROVERSIX_IMPORT_ERROR}"
                ) from _FOUROVERSIX_IMPORT_ERROR
            raise ImportError("fouroversix is not installed. Install it to use backend='fouroversix'.")
        config = kwargs.get("config")
        if config is None:
            config = QuantizationConfig()
        return _fouroversix_quantize_to_fp4(x, config=config)

    raise ValueError(f"Unknown backend: {backend}. Use 'tllm' or 'fouroversix'.")


def calculate_nvfp4_global_scale(
    x: torch.Tensor,
    tokens_per_batch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-token or global NVFP4 scale (tllm op)."""
    return torch.ops.tllm_linear_lite.calculate_nvfp4_global_scale(x, tokens_per_batch)


def fp4_quantize_with_amax(
    x: torch.Tensor,
    *,
    scale_rule: str = "static_6",
    swizzled: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FP4 quantize with fused amax computation.

    Returns (packed_fp4, scale_factors, amax, global_scale).
    Uses a single fused CUDA kernel: v1 for static_6, v2 for adaptive rules.

    Args:
        x: Input tensor (2D, bfloat16 or float16, CUDA).
        scale_rule: Block scale selection rule. Supports "static_6", "mse",
            "mae", "abs_max". Adaptive rules use fused v2 kernel.
        swizzled: Scale factor layout.

    Returns:
        Tuple of (packed_fp4, scale_factors, amax, global_scale).
        amax and global_scale are scalar float32 CUDA tensors (no sync).
    """
    scale_rule_int = _SCALE_RULE_MAP.get(scale_rule)
    if scale_rule_int is None:
        raise ValueError(
            f"Unknown scale_rule: {scale_rule!r}. "
            f"Choose from {list(_SCALE_RULE_MAP.keys())}."
        )

    is_adaptive = scale_rule_int != 0
    quant_range = _FOUROVERSIX_QUANT_RANGE if is_adaptive else _TLLM_QUANT_RANGE

    packed, sf, amax_scale = torch.ops.tllm_linear_lite.fp4_quantize_fused(
        x, 16, False, swizzled, scale_rule_int, quant_range, 1e-12, 0,
    )
    return (packed, sf, amax_scale[0], amax_scale[1])


def query_actual_route(
    x: torch.Tensor,
    *,
    scale_rule: str = "static_6",
    test_max_active_blocks: int = 0,
) -> str:
    """Query the actual C++ fused-vs-fallback route by calling fp4_quantize_fused.

    This invokes the real C++ op and reads the route flag (amaxScale[2]):
    1.0 = fused kernel was launched, 0.0 = fell back to split path.

    Unlike resolve_quantize_path (a Python-side heuristic), this reflects
    the actual C++ occupancy gate and SM version check.
    """
    scale_rule_int = _SCALE_RULE_MAP.get(scale_rule, 0)
    is_adaptive = scale_rule_int != 0
    quant_range = _FOUROVERSIX_QUANT_RANGE if is_adaptive else _TLLM_QUANT_RANGE
    _packed, _sf, amax_scale = torch.ops.tllm_linear_lite.fp4_quantize_fused(
        x, 16, False, True, scale_rule_int, quant_range, 1e-12, test_max_active_blocks,
    )
    return "fused" if amax_scale[2].item() > 0.5 else "fallback"


__all__ = [
    "FOUROVERSIX_AVAILABLE",
    "fp4_quantize",
    "fp4_quantize_with_amax",
    "resolve_quantize_path",
    "query_actual_route",
    "calculate_nvfp4_global_scale",
]
