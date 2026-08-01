"""Native adapter for the fused Wan Q/K rotary-embedding operator."""

from __future__ import annotations

import torch


def wan_qk_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke the registered fused CUDA operator without layer orchestration."""
    return torch.ops.tllm_linear_lite.wan_qk_rope(
        query,
        key,
        cos_sin_cache,
    )


__all__ = ["wan_qk_rope"]
