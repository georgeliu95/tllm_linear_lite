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
fp8_blockscale_gemm.py - Unified FP8 block-scale GEMM dispatch for tllm_linear_lite.

Dispatches FP8 1x128 (activation) / 128x128 (weight) block-scaled GEMM to the
best available backend.

  - cublaslt:  cuBLASLt BlockScaleGemm API (CUDA_R_8F_E4M3 +
               VEC128_32F / BLK128x128_32F). Supported where cuBLASLt exposes
               those Hopper-era block-scale modes (not SM100/SM103).
  - sm89:      SM89 (Ada) CUTLASS / CUTE blockwise kernel.
  - deep_gemm: SM90 (Hopper) DeepSeek deep_gemm NVRTC JIT kernel.
  - trtllm_gen: Blackwell SM100/SM103 trtllm-gen cubins (opt-in build).

Each backend has its own activation-scale layout requirement:
  - cublaslt   needs scale layout "row_major"  : [M, K/128] row-major
  - sm89       needs scale layout "deepgemm"   : [K/128, pad4(M)] row-major
  - deep_gemm  needs scale layout "deepgemm"   : [K/128, pad4(M)] row-major
  - trtllm_gen needs scale layout "trtllm_gen" : [K/128, M] row-major, unpadded

Weight scales are layout-stable across all backends:
  - [N/128, K/128] row-major FP32.

Use :func:`required_sf_layout` to know which activation-scale layout you need
for a chosen backend (useful from the Linear module).

Usage:
    from tllm_linear_lite.fp8_blockscale_gemm import fp8_blockscale_gemm

    output = fp8_blockscale_gemm(
        act_fp8, weight_fp8,
        act_sf, weight_sf,
        output_dtype=torch.bfloat16,
        backend="auto",
    )
"""

from __future__ import annotations

from typing import Optional

import torch

import tllm_linear_lite  # noqa: F401 -- loads _C.so

_BACKENDS = ("cublaslt", "sm89", "deep_gemm", "trtllm_gen")
_CUBLASLT_OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# H20 profiling shows the SM90 DeepGEMM wrapper has high end-to-end overhead for
# decode/small-M shapes even though the kernel itself is fast. Prefer cuBLASLt
# for those shapes when cuBLASLt can run them.
_DEEP_GEMM_MIN_M = 512
_BLACKWELL_SMS = (100, 103)

# Activation-scale layout required by each backend.
_BACKEND_SF_LAYOUT = {
    "cublaslt": "row_major",
    "sm89": "deepgemm",
    "deep_gemm": "deepgemm",
    "trtllm_gen": "trtllm_gen",  # [ceil(K/128), M] unpadded FP32 (SM100/103 DeepSeek-FP8)
}


def required_sf_layout(backend: str) -> str:
    """Return the activation-scale layout required by `backend`.

    Raises ValueError if backend is unknown. For "auto", call ``_resolve_backend``
    first or use this together with :func:`fp8_blockscale_gemm`.
    """
    if backend not in _BACKEND_SF_LAYOUT:
        raise ValueError(
            f"Unknown backend {backend!r}. Available: {tuple(_BACKEND_SF_LAYOUT)}"
        )
    return _BACKEND_SF_LAYOUT[backend]


def _get_sm_version() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


def _op_is_built(op_name: str) -> bool:
    """Return True if ``op_name`` is registered under ``torch.ops.tllm_linear_lite``.

    Optional, build-gated backends (e.g. ``trtllm_gen``) may be absent from a given
    build; their op simply is not registered while the rest of the extension loads.
    ``hasattr`` triggers torch's lazy op lookup and returns False when absent.
    """
    return hasattr(torch.ops.tllm_linear_lite, op_name)


def fp8_blockscale_gemm(
    act_fp8: torch.Tensor,
    weight_fp8: torch.Tensor,
    act_sf: torch.Tensor,
    weight_sf: torch.Tensor,
    output_dtype: Optional[torch.dtype] = None,
    bias: Optional[torch.Tensor] = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Unified FP8 block-scale GEMM dispatch.

    Computes: output[M, N] = (act_fp8[M, K] @ weight_fp8[N, K]^T) + bias
    with per-row 1x128 activation scales and 128x128 weight block scales,
    both stored as FP32.

    Args:
        act_fp8:      Activation FP8 E4M3 [M, K]
        weight_fp8:   Weight FP8 E4M3 [N, K]
        act_sf:       Activation scale factors, FP32. Layout depends on backend:
                       - cublaslt:   [M, K/128] row-major (CUBLASLT VEC128_32F)
                       - deep_gemm:  [K/128, pad4(M)] row-major  (TRT-LLM)
                       - trtllm_gen: [K/128, M] row-major, unpadded (Blackwell)
        weight_sf:    Weight scale factors, FP32 [N/128, K/128] row-major.
        output_dtype: Output dtype (default: bfloat16).
        bias:         Optional bias [N] in `output_dtype`. Added post-GEMM
                      (no epilogue fusion).
        backend:      "auto" or one of {cublaslt, sm89, deep_gemm, trtllm_gen}.

    Returns:
        Output tensor [M, N].

    Raises:
        ValueError: If the backend name is unknown or shape constraints are not met.
        RuntimeError: If a backend's op is not built into this extension, or the
            backend rejects the SM / dtype / shape at the op boundary.
    """
    if output_dtype is None:
        output_dtype = torch.bfloat16

    resolved = _resolve_backend(backend, act_fp8, weight_fp8, output_dtype)

    if resolved == "cublaslt":
        if _get_sm_version() in _BLACKWELL_SMS:
            raise RuntimeError(
                "backend='cublaslt' uses cuBLASLt VEC128/BLK128x128 block-scale "
                "modes, which are not supported on Blackwell SM100/SM103. Use "
                "backend='trtllm_gen' or backend='auto' with "
                "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
            )
        out = torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm(
            act_fp8, weight_fp8, act_sf, weight_sf, output_dtype,
        )
    elif resolved == "sm89":
        out = torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm(
            act_fp8, weight_fp8, act_sf, weight_sf, output_dtype,
        )
    elif resolved == "deep_gemm":
        out = torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm(
            act_fp8, weight_fp8, act_sf, weight_sf, output_dtype,
        )
    elif resolved == "trtllm_gen":
        if not _op_is_built("trtllm_gen_fp8_blockscale_gemm"):
            raise RuntimeError(
                "backend='trtllm_gen' is not available in this build. Rebuild with "
                "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1 on a Blackwell (SM100/SM103) "
                "CUDA 13.x toolchain to enable it."
            )
        out = torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm(
            act_fp8, weight_fp8, act_sf, weight_sf, output_dtype,
        )
    else:
        raise ValueError(
            f"Unknown backend {backend!r}. "
            f"Available: {('auto',) + _BACKENDS}"
        )

    if bias is not None:
        out = out + bias
    return out


def _resolve_backend(
    backend: str,
    act_fp8: torch.Tensor,
    weight_fp8: torch.Tensor,
    output_dtype: torch.dtype,
) -> str:
    """Resolve "auto" to a concrete backend name based on hardware, dtype and shape."""
    return resolve_backend(
        backend,
        M=act_fp8.shape[0],
        N=weight_fp8.shape[0],
        K=act_fp8.shape[1],
        output_dtype=output_dtype,
    )


def _cublaslt_supported(sm: int, M: int, N: int, K: int, output_dtype: torch.dtype) -> bool:
    return (
        sm not in _BLACKWELL_SMS
        and output_dtype in _CUBLASLT_OUTPUT_DTYPES
        and M % 4 == 0
        and N % 16 == 0
        and K % 128 == 0
    )


def _sm89_supported(sm: int, N: int, K: int, output_dtype: torch.dtype) -> bool:
    return sm == 89 and output_dtype == torch.bfloat16 and N % 128 == 0 and K % 128 == 0


def _deep_gemm_supported(sm: int, N: int, K: int, output_dtype: torch.dtype) -> bool:
    return sm == 90 and output_dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0


def _trtllm_gen_supported(sm: int, N: int, K: int, output_dtype: torch.dtype) -> bool:
    """Blackwell SM100/SM103 trtllm-gen FP8 path: BF16 output, N%16, K%128, op built.

    Unlike cuBLASLt there is no M%4 constraint, so this is the only Blackwell FP8
    block-scale path for odd / non-multiple-of-4 M (e.g. decode). Returns False when
    the build-gated op is absent, so ``auto`` falls back to cuBLASLt cleanly.
    """
    return (
        sm in (100, 103)
        and output_dtype == torch.bfloat16
        and N % 16 == 0
        and K % 128 == 0
        and _op_is_built("trtllm_gen_fp8_blockscale_gemm")
    )


def _format_backend_error(
    backend: str,
    sm: int,
    M: Optional[int],
    N: Optional[int],
    K: Optional[int],
    output_dtype: Optional[torch.dtype],
) -> str:
    return (
        "No FP8 blockscale GEMM backend is available for "
        f"backend={backend!r}, sm={sm}, M={M}, N={N}, K={K}, output_dtype={output_dtype}. "
        "Constraints: cublaslt requires output dtype in {float16,bfloat16,float32}, "
        "non-Blackwell SM, M%4==0, N%16==0, K%128==0; sm89 requires SM89, bfloat16 output, "
        "N%128==0, K%128==0; deep_gemm requires SM90, bfloat16 output, "
        "N%16==0, K%128==0; trtllm_gen requires SM100/SM103, bfloat16 output, "
        "N%16==0, K%128==0, and TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
    )


def resolve_backend(
    backend: str,
    *,
    M: Optional[int] = None,
    N: Optional[int] = None,
    K: Optional[int] = None,
    output_dtype: Optional[torch.dtype] = None,
    sm: Optional[int] = None,
) -> str:
    """Resolve "auto" to a concrete backend.

    Pass ``M/N/K`` whenever the result will be used for real work;
    ``output_dtype`` defaults to bfloat16, matching :func:`fp8_blockscale_gemm`.
    The Linear module needs this before quantizing activations so it can choose
    the activation-scale layout required by the concrete backend. A shape-less
    call is kept for compatibility and only reflects the coarse hardware default.
    """
    if sm is None:
        sm = _get_sm_version()

    if backend != "auto":
        if backend in _BACKENDS:
            return backend
        raise ValueError(
            f"Unknown backend {backend!r}. "
            f"Available: {('auto',) + _BACKENDS}"
        )

    if M is None or N is None or K is None:
        if sm == 89:
            return "sm89"
        if sm == 90:
            return "deep_gemm"
        return "cublaslt"

    M = int(M)
    N = int(N)
    K = int(K)
    if output_dtype is None:
        output_dtype = torch.bfloat16

    cublaslt_ok = _cublaslt_supported(sm, M, N, K, output_dtype)
    sm89_ok = _sm89_supported(sm, N, K, output_dtype)
    deep_gemm_ok = _deep_gemm_supported(sm, N, K, output_dtype)

    if sm == 89:
        if sm89_ok:
            return "sm89"
        if cublaslt_ok:
            return "cublaslt"
        raise ValueError(_format_backend_error(backend, sm, M, N, K, output_dtype))

    if sm == 90:
        if M < _DEEP_GEMM_MIN_M and cublaslt_ok:
            return "cublaslt"
        if deep_gemm_ok:
            return "deep_gemm"
        if cublaslt_ok:
            return "cublaslt"
        raise ValueError(_format_backend_error(backend, sm, M, N, K, output_dtype))

    if sm in (100, 103):
        # Prefer the Blackwell trtllm-gen FP8 path when built and the shape is
        # supported (BF16, N%16, K%128); otherwise fall back to cuBLASLt.
        if _trtllm_gen_supported(sm, N, K, output_dtype):
            return "trtllm_gen"
        if cublaslt_ok:
            return "cublaslt"
        raise ValueError(_format_backend_error(backend, sm, M, N, K, output_dtype))

    if cublaslt_ok:
        return "cublaslt"
    raise ValueError(_format_backend_error(backend, sm, M, N, K, output_dtype))


__all__ = [
    "fp8_blockscale_gemm",
    "required_sf_layout",
    "resolve_backend",
]
