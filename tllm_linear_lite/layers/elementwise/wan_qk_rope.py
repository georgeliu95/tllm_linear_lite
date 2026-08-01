"""Standalone fused Q/K rotary embedding for Wan self-attention."""

from __future__ import annotations

from typing import NamedTuple

import torch

from tllm_linear_lite.ops.elementwise.wan_qk_rope import wan_qk_rope


class WanRotaryEmbedding(NamedTuple):
    """FP32 cosine/sine cache consumed by the fused CUDA op."""

    cos_sin_cache: torch.Tensor


class WanRotaryEmbeddingError(ValueError):
    """Raised when Wan rotary tensors violate the fused-op contract."""


class _WanRotaryCacheKey(NamedTuple):
    cosine_data_ptr: int
    sine_data_ptr: int
    shape: tuple[int, ...]
    cosine_stride: tuple[int, ...]
    sine_stride: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype


_cached_key: _WanRotaryCacheKey | None = None
_cached_embedding: WanRotaryEmbedding | None = None


def prepare_wan_rotary_embedding(
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> WanRotaryEmbedding:
    """Convert Wan's repeated cosine/sine tensors to the CUDA-op cache layout."""
    if freqs_cos.shape != freqs_sin.shape:
        raise WanRotaryEmbeddingError(
            "cosine and sine tensors must have identical shapes"
        )
    if freqs_cos.ndim != 4:
        raise WanRotaryEmbeddingError(
            "cosine and sine tensors must be rank-4 [1, sequence, 1, 128]"
        )
    if freqs_cos.shape[0] != 1 or freqs_cos.shape[2] != 1:
        raise WanRotaryEmbeddingError(
            "only Wan's [1, sequence, 1, 128] broadcast layout is supported"
        )
    if freqs_cos.shape[-1] != 128:
        raise WanRotaryEmbeddingError(
            f"Wan fused Q/K RoPE requires head size 128, got {freqs_cos.shape[-1]}"
        )
    if freqs_cos.device != freqs_sin.device:
        raise WanRotaryEmbeddingError(
            "cosine and sine tensors must be on the same device"
        )

    cosine = freqs_cos[0, :, 0, 0::2]
    sine = freqs_sin[0, :, 0, 1::2]
    cos_sin_cache = torch.cat((cosine, sine), dim=-1).to(
        dtype=torch.float32,
        memory_format=torch.contiguous_format,
    )
    return WanRotaryEmbedding(cos_sin_cache=cos_sin_cache)


def get_cached_wan_rotary_embedding(
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> WanRotaryEmbedding:
    """Prepare once and reuse across all Wan attention blocks in one NFE."""
    global _cached_key
    global _cached_embedding

    key = _WanRotaryCacheKey(
        cosine_data_ptr=freqs_cos.data_ptr(),
        sine_data_ptr=freqs_sin.data_ptr(),
        shape=tuple(freqs_cos.shape),
        cosine_stride=tuple(freqs_cos.stride()),
        sine_stride=tuple(freqs_sin.stride()),
        device=freqs_cos.device,
        dtype=freqs_cos.dtype,
    )
    if key == _cached_key and _cached_embedding is not None:
        return _cached_embedding

    embedding = prepare_wan_rotary_embedding(freqs_cos, freqs_sin)
    _cached_key = key
    _cached_embedding = embedding
    return embedding


@torch.compiler.disable
def apply_prepared_wan_qk_rotary_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    rotary_embedding: WanRotaryEmbedding,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a prepared Wan rotary embedding to Q and K in one CUDA kernel."""
    if query.shape != key.shape:
        raise WanRotaryEmbeddingError(
            "fused Q/K rotary embedding requires identical query and key shapes"
        )
    if query.ndim != 4:
        raise WanRotaryEmbeddingError(
            "query and key must be rank-4 [batch, sequence, heads, head_size]"
        )
    if query.shape[0] != 1:
        raise WanRotaryEmbeddingError(
            "the optimized Wan path currently requires batch size one"
        )
    if query.shape[-1] != 128:
        raise WanRotaryEmbeddingError(
            f"Wan fused Q/K RoPE requires head size 128, got {query.shape[-1]}"
        )
    if query.shape[1] != rotary_embedding.cos_sin_cache.shape[0]:
        raise WanRotaryEmbeddingError(
            "query sequence length must match the prepared rotary cache"
        )
    if query.device != key.device:
        raise WanRotaryEmbeddingError(
            "query and key tensors must be on the same device"
        )

    query_output, key_output = wan_qk_rope(
        query,
        key,
        rotary_embedding.cos_sin_cache,
    )
    return query_output, key_output


def apply_wan_qk_rotary_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare/cache Wan frequencies and invoke the standalone fused CUDA op."""
    rotary_embedding = get_cached_wan_rotary_embedding(freqs_cos, freqs_sin)
    return apply_prepared_wan_qk_rotary_embedding(
        query,
        key,
        rotary_embedding,
    )


__all__ = [
    "WanRotaryEmbedding",
    "WanRotaryEmbeddingError",
    "apply_prepared_wan_qk_rotary_embedding",
    "apply_wan_qk_rotary_embedding",
    "get_cached_wan_rotary_embedding",
    "prepare_wan_rotary_embedding",
]
