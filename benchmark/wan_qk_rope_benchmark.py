"""Benchmark Wan eager Q/K RoPE against tllm_linear_lite's fused CUDA op."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import statistics

import torch

from tllm_linear_lite.layers.elementwise.wan_qk_rope import (
    apply_prepared_wan_qk_rotary_embedding,
    prepare_wan_rotary_embedding,
)


def _eager_wan_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def apply(hidden_states: torch.Tensor) -> torch.Tensor:
        first, second = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
        cosine = freqs_cos[..., 0::2]
        sine = freqs_sin[..., 1::2]
        output = torch.empty_like(hidden_states)
        output[..., 0::2] = first * cosine - second * sine
        output[..., 1::2] = first * sine + second * cosine
        return output

    return apply(query), apply(key)


def _measure(
    operation: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    label: str,
    warmup: int,
    iterations: int,
) -> list[float]:
    for _ in range(warmup):
        torch.cuda.nvtx.range_push(f"{label}.warmup")
        try:
            operation()
        finally:
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    durations: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(f"{label}.measure")
        start.record()
        try:
            operation()
            end.record()
        finally:
            torch.cuda.nvtx.range_pop()
        end.synchronize()
        durations.append(start.elapsed_time(end))
    return durations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-length", type=int, default=75_600)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.head_size != 128:
        raise ValueError("the fused Wan kernel requires --head-size=128")

    torch.manual_seed(20260726)
    query = torch.randn(
        1,
        args.sequence_length,
        args.heads,
        args.head_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    key = torch.randn_like(query)
    angles = torch.randn(
        1,
        args.sequence_length,
        1,
        args.head_size // 2,
        device="cuda",
        dtype=torch.float32,
    )
    freqs_cos = torch.repeat_interleave(angles.cos(), 2, dim=-1).to(
        torch.bfloat16
    )
    freqs_sin = torch.repeat_interleave(angles.sin(), 2, dim=-1).to(
        torch.bfloat16
    )
    prepared = prepare_wan_rotary_embedding(freqs_cos, freqs_sin)

    eager = _measure(
        lambda: _eager_wan_rope(query, key, freqs_cos, freqs_sin),
        "wan_rope.eager",
        args.warmup,
        args.iterations,
    )
    fused = _measure(
        lambda: apply_prepared_wan_qk_rotary_embedding(query, key, prepared),
        "wan_rope.tllm_fused",
        args.warmup,
        args.iterations,
    )
    eager_median = statistics.median(eager)
    fused_median = statistics.median(fused)
    print(f"shape=1x{args.sequence_length}x{args.heads}x{args.head_size}")
    print(f"eager_median_ms={eager_median:.6f}")
    print(f"fused_median_ms={fused_median:.6f}")
    print(f"speedup={eager_median / fused_median:.6f}")
    print(f"saved_ms_per_layer={eager_median - fused_median:.6f}")
    print(
        "projected_saved_ms_per_40_layer_nfe="
        f"{40 * (eager_median - fused_median):.6f}"
    )


if __name__ == "__main__":
    main()
