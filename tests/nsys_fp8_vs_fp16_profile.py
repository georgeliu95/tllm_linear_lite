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

"""NSYS driver for kernel-level FP8 blockscale vs FP16 Linear comparison.

The script is intentionally small and deterministic:

1. Allocate and initialize FP16 Linear inputs.
2. Build the FP8 blockscale module and warm up any JIT/cache path.
3. Start CUDA profiler capture after warmup.
4. Run one steady-state loop inside an NVTX range.

Run under NSYS with:

    nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi \
        --capture-range-end=stop --force-overwrite=true \
        -o out/fp8_deep_gemm python tests/nsys_fp8_vs_fp16_profile.py \
        --mode fp8_gemm --backend deep_gemm --m 8192 --n 5120 --k 5120
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from tllm_linear_lite.ops.gemm.fp8_blockscale import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear
from tllm_linear_lite.ops.quantize.fp8_blockscale import fp8_blockscale_quantize_act


@dataclass(frozen=True)
class ProfileConfig:
    """Configuration for one NSYS profiling run.

    Args:
        mode: Workload mode. `fp16` runs a normal FP16 Linear; `fp8_gemm` runs
            only the FP8 blockscale GEMM on pre-quantized tensors; `fp8_full`
            runs activation quantization plus FP8 GEMM through the module.
        backend: FP8 backend used for `fp8_gemm` and `fp8_full`.
        m: Matrix M dimension, also flattened token count.
        n: Matrix N dimension, also Linear output features.
        k: Matrix K dimension, also Linear input features.
        warmup: Number of warmup iterations before profiler capture.
        runs: Number of steady-state iterations captured by NSYS.
        seed: Torch random seed.
        dtype: Logical input/output dtype. `deep_gemm` currently requires
            `bfloat16`, while `cublaslt` supports both `float16` and `bfloat16`.
    """

    mode: str
    backend: str
    m: int
    n: int
    k: int
    warmup: int
    runs: int
    seed: int
    dtype: str


def _check_cuda_profiler_status(status: int, name: str) -> None:
    """Raise if CUDA profiler API returns a non-success status.

    Args:
        status: CUDA runtime status integer.
        name: CUDA profiler API name, used in the error message.

    Raises:
        RuntimeError: If the CUDA runtime API returned an error code.
    """

    if status != 0:
        raise RuntimeError(f"{name} failed with cudaError_t={status}")


def _time_cuda(fn: Callable[[], torch.Tensor], runs: int) -> float:
    """Measure average CUDA time for a callable.

    Args:
        fn: Function launching CUDA work and returning a tensor.
        runs: Number of iterations to measure.

    Returns:
        Average runtime in milliseconds.
    """

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(runs):
        out = fn()
    end.record()
    torch.cuda.synchronize()
    # Keep the last output alive until after synchronization.
    if out.numel() == 0:
        raise RuntimeError("unexpected empty output")
    return start.elapsed_time(end) / runs


def _profile_loop(name: str, fn: Callable[[], torch.Tensor], warmup: int, runs: int) -> float:
    """Warm up, capture one NVTX range, and return CUDA-event timing.

    Args:
        name: NVTX range name.
        fn: Function launching CUDA work and returning a tensor.
        warmup: Number of pre-capture warmup iterations.
        runs: Number of captured iterations.

    Returns:
        Average CUDA-event runtime in milliseconds for the captured loop.
    """

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    _check_cuda_profiler_status(torch.cuda.cudart().cudaProfilerStart(), "cudaProfilerStart")
    torch.cuda.nvtx.range_push(name)
    try:
        avg_ms = _time_cuda(fn, runs)
    finally:
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        _check_cuda_profiler_status(torch.cuda.cudart().cudaProfilerStop(), "cudaProfilerStop")
    return avg_ms


def _build_workload(config: ProfileConfig) -> Callable[[], torch.Tensor]:
    """Build one workload callable and pre-run expensive setup outside NSYS.

    Args:
        config: Profile configuration.

    Returns:
        Callable that launches the requested steady-state workload.

    Raises:
        ValueError: If the mode or shape is unsupported.
    """

    if config.k % 128 != 0:
        raise ValueError(f"k must be divisible by 128 for FP8 blockscale, got {config.k}")
    if config.n % 16 != 0:
        raise ValueError(f"n must be divisible by 16 for cuBLASLt fallback, got {config.n}")

    dtype_by_name = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_by_name[config.dtype]

    torch.manual_seed(config.seed)
    x = torch.randn(config.m, config.k, device="cuda", dtype=dtype) / math.sqrt(config.k)
    weight = torch.randn(config.n, config.k, device="cuda", dtype=dtype) / math.sqrt(config.k)

    if config.mode == "fp16":
        return lambda: F.linear(x, weight, None)

    linear = torch.nn.Linear(config.k, config.n, bias=False, device="cuda", dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(weight)
    fp8 = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend=config.backend)

    if config.mode == "fp8_full":
        return lambda: fp8(x)

    if config.mode == "fp8_gemm":
        backend = resolve_backend(
            config.backend,
            M=config.m,
            N=config.n,
            K=config.k,
            output_dtype=dtype,
        )
        sf_layout = required_sf_layout(backend)
        act_fp8, act_sf = fp8_blockscale_quantize_act(x, sf_layout=sf_layout)
        weight_fp8 = fp8.weight_fp8
        weight_sf = fp8.weight_sf
        return lambda: fp8_blockscale_gemm(
            act_fp8,
            weight_fp8,
            act_sf,
            weight_sf,
            output_dtype=dtype,
            bias=None,
            backend=backend,
        )

    raise ValueError(f"unsupported mode: {config.mode}")


def parse_args() -> ProfileConfig:
    """Parse command-line arguments.

    Returns:
        Profile configuration.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fp16", "fp8_gemm", "fp8_full"), required=True)
    parser.add_argument("--backend", default="deep_gemm")
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    return ProfileConfig(**vars(args))


def main() -> None:
    """Run one profiled workload and print a JSON summary."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    config = parse_args()
    workload = _build_workload(config)
    range_name = (
        f"{config.mode}:backend={config.backend}:"
        f"m={config.m}:n={config.n}:k={config.k}:runs={config.runs}"
    )
    avg_ms = _profile_loop(range_name, workload, config.warmup, config.runs)
    flops = 2 * config.m * config.n * config.k
    summary = {
        **asdict(config),
        "avg_ms": avg_ms,
        "tflops": flops / (avg_ms * 1e-3) / 1e12,
        "gpu": torch.cuda.get_device_name(),
        "sm": torch.cuda.get_device_capability(),
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
