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
SVDQuant low-rank weight decomposition operator.

Implements the offline decomposition from SVDQuant (Li et al., ICLR 2025,
"SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion
Models"). The decomposition is dtype/quantization agnostic — it produces a
16-bit low-rank pair plus a residual weight. The residual is what gets
quantized downstream (here: FP8 block-scale, see
``layers/linear/svdquant_fp8_blockscale_linear.py``).

Math (nn.Linear convention: ``W`` is ``[N, K]`` and ``Y = X @ W^T``):

  1. Smoothing.  Migrate per-input-channel outliers from the activation to
     the weight with a smoothing vector ``s in R^K``:

        W_hat = W * s[None, :]          # scale column j by s_j
        X_hat = X * (1 / s)[None, :]

     so that ``X_hat @ W_hat^T == X @ W^T`` exactly.  ``s`` is derived from
     calibrated per-channel activation magnitudes (SmoothQuant style); when no
     activation statistics are available ``s = 1`` (pure SVD).

  2. Low-rank decomposition.  Take the rank-``r`` truncated SVD of the smoothed
     weight ``W_hat = U @ diag(S) @ Vh``:

        lora_down = Vh[:r, :]           # [r, K]
        lora_up   = U[:, :r] * S[:r]    # [N, r]
        L         = lora_up @ lora_down # [N, K]  (rank-r approximation)

     The low-rank branch at inference time is
     ``(X_hat @ lora_down^T) @ lora_up^T == X_hat @ L^T`` and runs in 16-bit.

  3. Residual.  ``R = W_hat - L`` carries the remaining (well-conditioned)
     content and is the only part that gets low-bit quantized.

Because the top singular directions (which dominate each quantization block's
dynamic range) are pulled into the exact 16-bit branch, the residual ``R``
quantizes with far smaller error than ``W_hat`` itself.

This module has no CUDA dependency and is unit-testable on its own.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

# Matches nvfp4_linear._EPS: small enough to be negligible, large enough that
# reciprocals stay well within float32 range.
_EPS: float = 1e-12

_VALID_METHODS = ("svd", "lowrank")


def compute_smoothing(
    weight: torch.Tensor,
    act_scales: Optional[torch.Tensor] = None,
    *,
    alpha: float = 0.5,
    clip: float = 100.0,
    eps: float = _EPS,
) -> torch.Tensor:
    """Compute the per-input-channel smoothing vector ``s in R^K``.

    Args:
        weight:     ``[N, K]`` weight (nn.Linear convention).
        act_scales: Optional ``[K]`` per-input-channel activation magnitudes
                    (e.g. calibrated ``max |X[:, j]|``).  When ``None`` the
                    smoothing is the identity (pure SVD path).
        alpha:      Migration strength in ``[0, 1]``.  ``s_j = act_j**alpha /
                    wcol_j**(1-alpha)`` (SmoothQuant).  ``0.5`` balances
                    activation and weight ranges.
        clip:       Clamp ``s`` to ``[1/clip, clip]`` to keep ``X_hat = X / s``
                    from overflowing FP8 (E4M3 max 448) and to avoid degenerate
                    channels blowing up.
        eps:        Floor applied to ``act_scales`` / weight column amax before
                    forming the ratio, to avoid div-by-zero on dead channels.

    Returns:
        ``s`` as a 1-D float32 tensor of length ``K`` on ``weight.device``.
    """
    K = weight.shape[1]
    if act_scales is None:
        return torch.ones(K, dtype=torch.float32, device=weight.device)

    act_scales = act_scales.reshape(-1).to(torch.float32)
    if act_scales.numel() != K:
        raise ValueError(
            f"act_scales must have length in_features={K}, got {act_scales.numel()}"
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    wcol = weight.abs().amax(dim=0).to(torch.float32).clamp_min(eps)  # [K]
    act = act_scales.clamp_min(eps)
    s = act.pow(alpha) / wcol.pow(1.0 - alpha)
    if clip is not None and clip > 0:
        s = s.clamp(min=1.0 / clip, max=clip)
    return s


def svdquant_decompose(
    weight: torch.Tensor,
    act_scales: Optional[torch.Tensor] = None,
    *,
    rank: int = 32,
    alpha: float = 0.5,
    method: str = "svd",
    clip: float = 100.0,
    eps: float = _EPS,
    niter: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVDQuant decomposition of an nn.Linear weight.

    Args:
        weight:     ``[N, K]`` weight (nn.Linear convention), bf16/fp16/fp32.
        act_scales: Optional ``[K]`` per-channel activation magnitudes for
                    SmoothQuant-style smoothing.  ``None`` ⇒ pure SVD (s = 1).
        rank:       Low-rank dimension ``r``.  Clamped to ``min(N, K)``.
                    ``rank <= 0`` returns an empty low-rank pair (the module
                    then degenerates to plain FP8 on the smoothed weight).
        alpha:      Smoothing migration strength (see :func:`compute_smoothing`).
        method:     ``"svd"`` (exact ``torch.linalg.svd``, default) or
                    ``"lowrank"`` (``torch.svd_lowrank``, randomized, faster on
                    large layers but approximate and not bit-reproducible).
        clip:       Smoothing clamp range (see :func:`compute_smoothing`).
        eps:        Numerical floor (see :func:`compute_smoothing`).
        niter:      Subspace-iteration count for ``method="lowrank"``.

    Returns:
        Tuple ``(smooth, lora_down, lora_up, residual)``:
          - smooth:    ``[K]`` float32 smoothing vector ``s``.
          - lora_down: ``[r, K]`` in ``weight.dtype``.
          - lora_up:   ``[N, r]`` in ``weight.dtype``.
          - residual:  ``[N, K]`` in ``weight.dtype`` (``= W_hat - lora_up @ lora_down``).

        Invariant (before any quantization):
        ``lora_up @ lora_down + residual == weight * smooth[None, :]``  and
        ``(X / smooth) @ (lora_up @ lora_down + residual)^T == X @ weight^T``.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2-D [N, K], got shape {tuple(weight.shape)}")
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")

    N, K = weight.shape
    out_dtype = weight.dtype
    device = weight.device

    smooth = compute_smoothing(
        weight, act_scales, alpha=alpha, clip=clip, eps=eps
    )  # [K] float32

    # Smoothed weight in float32 for a numerically stable SVD.
    w_hat = weight.to(torch.float32) * smooth.unsqueeze(0)  # [N, K]

    r = min(int(rank), N, K)
    if r <= 0:
        # No low-rank branch: empty factors, residual is the smoothed weight.
        lora_down = torch.zeros(0, K, dtype=out_dtype, device=device)
        lora_up = torch.zeros(N, 0, dtype=out_dtype, device=device)
        residual = w_hat.to(out_dtype)
        return smooth, lora_down, lora_up, residual

    if method == "svd":
        # full_matrices=False -> U:[N,t], S:[t], Vh:[t,K], t=min(N,K).
        U, S, Vh = torch.linalg.svd(w_hat, full_matrices=False)
        U_r = U[:, :r]
        S_r = S[:r]
        Vh_r = Vh[:r, :]
    else:  # "lowrank"
        # torch.svd_lowrank returns U:[N,q], S:[q], V:[K,q]; Vh = V^T.
        U_r, S_r, V_r = torch.svd_lowrank(w_hat, q=r, niter=niter)
        Vh_r = V_r.transpose(-2, -1)

    lora_down_f = Vh_r                       # [r, K]
    lora_up_f = U_r * S_r.unsqueeze(0)       # [N, r]  (scale columns by S)

    # Downcast the factors to the storage dtype first, then form the residual
    # from the *stored* factors (matmul in fp32 for accuracy).  This makes the
    # residual absorb the factor-downcast rounding, so at inference
    # ``low_rank(bf16 factors) + R ≈ w_hat`` even though the low-rank branch
    # runs in bf16/fp16.
    lora_down = lora_down_f.contiguous().to(out_dtype)
    lora_up = lora_up_f.contiguous().to(out_dtype)
    low_rank = lora_up.to(torch.float32) @ lora_down.to(torch.float32)  # [N, K]
    residual = (w_hat - low_rank).contiguous().to(out_dtype)
    return smooth, lora_down, lora_up, residual


__all__ = ["compute_smoothing", "svdquant_decompose"]
