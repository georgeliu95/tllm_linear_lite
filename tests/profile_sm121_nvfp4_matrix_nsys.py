"""NSYS/NVTX driver for the full SM121 NVFP4 production matrix.

The default run covers all 55 Wan2.2 production shapes and the four locked
benchmark backends.  Expensive JIT and library initialization runs before the
root NVTX capture range.  The captured section then gives every backend one
short warmup followed by a fixed number of measured invocations.

Run with Nsight Systems using the CUDA profiler API capture boundary:

    nsys profile --trace=cuda,nvtx --sample=none \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop --force-overwrite=true \
        --output=out/sm121_nvfp4_matrix \
        python3 tests/profile_sm121_nvfp4_matrix_nsys.py \
        --output-dir out/sm121_nvfp4_matrix_metrics

The script writes per-invocation CUDA-event samples, per-shape/backend
summaries, and a metadata manifest next to the NSYS report.

Install the annotation package before running:

    python3 -m pip install nvtx==0.2.15
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import nvtx

from benchmark_sm121_nvfp4_matrix import (
    Shape,
    _baseline_calls,
    make_benchmark_operands,
    production_shapes,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_config import (
    DEFAULT_SM121_TACTICS,
    SM121_NVFP4_CROSS_ATTENTION_TACTIC,
    SM121_NVFP4_SMALL_M_TACTIC,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner import Sm121NVFP4Runner
from tllm_linear_lite.sm121_version_lock import (
    collect_runtime_evidence,
    validate_lock,
    write_lock,
)


ROOT_NVTX_RANGE = "sm121_nvfp4_matrix"
NVTX_DOMAIN = "tllm_linear_lite.sm121_nvfp4_matrix"
NVTX_STYLE = {
    "root": (0xFF8A2BE2, "root"),
    "family": (0xFF008080, "family"),
    "shape": (0xFF1E90FF, "shape"),
    "backend": (0xFFFF8C00, "backend"),
    "phase": (0xFF32CD32, "phase"),
    "iteration": (0xFF00CED1, "iteration"),
}
PRODUCTION_TACTIC = DEFAULT_SM121_TACTICS[0]
CUTEDSL_BACKEND = "cutedsl_production_dispatch"
DEFAULT_BACKENDS = (
    "cutlass",
    "cublaslt",
    "vllm_cutlass",
    CUTEDSL_BACKEND,
)
BACKEND_ALIASES = {"cutedsl": CUTEDSL_BACKEND}
MAX_SAFE_PREPARE_ITERATIONS = 3
MAX_SAFE_WARMUP = 5
MAX_SAFE_ITERATIONS = 10


@contextmanager
def _nvtx_range(name: str) -> Iterator[None]:
    range_kind = "root" if name == ROOT_NVTX_RANGE else name.split("/", 1)[0]
    color, category = NVTX_STYLE[range_kind]
    with nvtx.annotate(
        message=name,
        color=color,
        domain=NVTX_DOMAIN,
        category=category,
    ):
        yield


def _check_cuda_profiler_status(status: int, name: str) -> None:
    if status != 0:
        raise RuntimeError(f"{name} failed with cudaError_t={status}")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_shape(raw_shape: str) -> tuple[int, int, int]:
    try:
        values = tuple(int(value) for value in raw_shape.split(","))
    except ValueError as error:
        raise ValueError(
            f"invalid --shape {raw_shape!r}; expected M,N,K"
        ) from error
    if len(values) != 3 or min(values) <= 0:
        raise ValueError(f"invalid --shape {raw_shape!r}; expected positive M,N,K")
    _, n, k = values
    if n % 32 or k % 32:
        raise ValueError(
            f"invalid --shape {raw_shape!r}; N and K must be multiples of 32"
        )
    return values


def _select_shapes(
    raw_shapes: Sequence[str],
    start_index: int,
    end_index: int | None,
) -> list[tuple[int, Shape]]:
    production = production_shapes()
    if raw_shapes:
        by_dimensions = {
            (shape.m, shape.n, shape.k): (index, shape)
            for index, shape in enumerate(production, start=1)
        }
        selected = []
        seen = set()
        for raw_shape in raw_shapes:
            dimensions = _parse_shape(raw_shape)
            if dimensions in seen:
                raise ValueError(f"duplicate --shape {raw_shape!r}")
            try:
                selected.append(by_dimensions[dimensions])
            except KeyError as error:
                raise ValueError(
                    f"--shape {raw_shape!r} is not one of the 55 "
                    "production shapes"
                ) from error
            seen.add(dimensions)
        return selected

    if start_index < 1:
        raise ValueError("--start-index must be at least 1")
    inclusive_end = len(production) if end_index is None else end_index
    if inclusive_end < start_index or inclusive_end > len(production):
        raise ValueError(
            f"invalid production shape range {start_index}..{inclusive_end}; "
            f"valid indices are 1..{len(production)}"
        )
    return list(enumerate(production, start=1))[start_index - 1 : inclusive_end]


def _normalize_backends(raw_backends: Sequence[str]) -> list[str]:
    requested = list(raw_backends) if raw_backends else list(DEFAULT_BACKENDS)
    normalized: list[str] = []
    for raw_backend in requested:
        backend = BACKEND_ALIASES.get(raw_backend, raw_backend)
        if backend not in DEFAULT_BACKENDS:
            choices = ", ".join((*DEFAULT_BACKENDS[:-1], "cutedsl"))
            raise ValueError(
                f"unsupported backend {raw_backend!r}; choose from {choices}"
            )
        if backend not in normalized:
            normalized.append(backend)
    return normalized


def _build_calls(
    operands: tuple[torch.Tensor, ...],
    shape: Shape,
    runner: Sm121NVFP4Runner,
    backends: Sequence[str],
) -> dict[str, Callable[[], torch.Tensor]]:
    include_vllm = "vllm_cutlass" in backends
    available = _baseline_calls(operands, shape, include_vllm=include_vllm)
    available[CUTEDSL_BACKEND] = lambda: runner.run(*operands)
    return {backend: available[backend] for backend in backends}


def _rotated_backend_order(
    backends: Sequence[str],
    shape_position: int,
    policy: str,
) -> list[str]:
    ordered = list(backends)
    if policy == "fixed" or len(ordered) < 2:
        return ordered
    offset = (shape_position - 1) % len(ordered)
    return ordered[offset:] + ordered[:offset]


def _validate_output(output: torch.Tensor, shape: Shape, backend: str) -> None:
    if output.shape != (shape.m, shape.n):
        raise RuntimeError(
            f"{backend} returned {tuple(output.shape)}, "
            f"expected {(shape.m, shape.n)}"
        )


def _prepare(
    selected_shapes: Sequence[tuple[int, Shape]],
    runner: Sm121NVFP4Runner,
    backends: Sequence[str],
    iterations: int,
) -> None:
    """Prime all shape/backend JIT and library paths outside NSYS capture."""
    total = len(selected_shapes)
    for position, (production_index, shape) in enumerate(selected_shapes, start=1):
        print(
            f"[prepare {position:02d}/{total:02d}] "
            f"shape={production_index:03d} "
            f"M={shape.m} N={shape.n} K={shape.k}",
            flush=True,
        )
        operands = make_benchmark_operands(shape)
        calls = _build_calls(operands, shape, runner, backends)
        for backend, run in calls.items():
            for _ in range(iterations):
                output = run()
                _validate_output(output, shape, backend)
            torch.cuda.synchronize()
            del output
        del backend, calls, operands, run
        torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _shape_range_name(production_index: int, shape: Shape) -> str:
    resolution = shape.resolution or "na"
    frames = "na" if shape.frames is None else str(shape.frames)
    return (
        f"shape/{production_index:03d}/family={shape.family}/"
        f"resolution={resolution}/frames={frames}/"
        f"m={shape.m}/n={shape.n}/k={shape.k}"
    )


def _run_warmup(
    run: Callable[[], torch.Tensor],
    shape: Shape,
    backend: str,
    iterations: int,
) -> None:
    with _nvtx_range("phase/warmup"):
        for iteration in range(iterations):
            with _nvtx_range(f"iteration/{iteration:03d}"):
                output = run()
                _validate_output(output, shape, backend)
                torch.cuda.synchronize()
            del output


def _run_measured(
    run: Callable[[], torch.Tensor],
    shape: Shape,
    backend: str,
    backend_order_position: int,
    production_index: int,
    iterations: int,
) -> list[dict[str, Any]]:
    samples = []
    with _nvtx_range("phase/measure"):
        for iteration in range(iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with _nvtx_range(f"iteration/{iteration:03d}"):
                start.record()
                output = run()
                end.record()
                end.synchronize()
                _validate_output(output, shape, backend)
            latency_us = start.elapsed_time(end) * 1000.0
            samples.append(
                {
                    "production_index": production_index,
                    **asdict(shape),
                    "backend": backend,
                    "backend_order_position": backend_order_position,
                    "iteration": iteration,
                    "latency_us": latency_us,
                }
            )
            del output, start, end
    return samples


def _capture(
    selected_shapes: Sequence[tuple[int, Shape]],
    runner: Sm121NVFP4Runner,
    backends: Sequence[str],
    backend_order_policy: str,
    warmup: int,
    iterations: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    total = len(selected_shapes)
    cudart = torch.cuda.cudart()
    _check_cuda_profiler_status(
        cudart.cudaProfilerStart(),
        "cudaProfilerStart",
    )
    try:
        with _nvtx_range(ROOT_NVTX_RANGE):
            for shape_position, (production_index, shape) in enumerate(
                selected_shapes,
                start=1,
            ):
                order = _rotated_backend_order(
                    backends,
                    shape_position,
                    backend_order_policy,
                )
                orders.append(
                    {
                        "production_index": production_index,
                        "order": order,
                    }
                )
                print(
                    f"[capture {shape_position:02d}/{total:02d}] "
                    f"shape={production_index:03d} "
                    f"M={shape.m} N={shape.n} K={shape.k} "
                    f"order={','.join(order)}",
                    flush=True,
                )
                with (
                    _nvtx_range(f"family/{shape.family}"),
                    _nvtx_range(_shape_range_name(production_index, shape)),
                ):
                    with _nvtx_range("phase/setup"):
                        operands = make_benchmark_operands(shape)
                        calls = _build_calls(operands, shape, runner, backends)
                        torch.cuda.synchronize()
                    for backend_order_position, backend in enumerate(order):
                        with _nvtx_range(
                            f"backend/{backend}"
                        ):
                            _run_warmup(
                                calls[backend],
                                shape,
                                backend,
                                warmup,
                            )
                            samples.extend(
                                _run_measured(
                                    calls[backend],
                                    shape,
                                    backend,
                                    backend_order_position,
                                    production_index,
                                    iterations,
                                )
                            )
                    with _nvtx_range("phase/cleanup"):
                        del calls, operands
                        torch.cuda.empty_cache()
            # Keep final kernels inside the root range and profiler boundary.
            torch.cuda.synchronize()
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            stop_status = cudart.cudaProfilerStop()
        _check_cuda_profiler_status(stop_status, "cudaProfilerStop")
    return samples, orders


def _summaries(
    samples: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for sample in samples:
        key = (sample["production_index"], sample["backend"])
        grouped.setdefault(key, []).append(sample)

    rows = []
    for group in grouped.values():
        first = group[0]
        latencies = [float(sample["latency_us"]) for sample in group]
        median_us = statistics.median(latencies)
        rows.append(
            {
                "production_index": first["production_index"],
                "family": first["family"],
                "resolution": first["resolution"],
                "frames": first["frames"],
                "m": first["m"],
                "n": first["n"],
                "k": first["k"],
                "backend": first["backend"],
                "iterations": len(latencies),
                "median_us": median_us,
                "mean_us": statistics.fmean(latencies),
                "min_us": min(latencies),
                "max_us": max(latencies),
                "tflops": (
                    2.0
                    * first["m"]
                    * first["n"]
                    * first["k"]
                    / median_us
                    / 1.0e6
                ),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prepare-iterations",
        type=int,
        default=1,
        help="Per-shape/backend pre-capture calls used to prime JIT and libraries.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Per-shape/backend warmup invocations visible inside the capture.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Fixed measured invocations per shape/backend inside the capture.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=2.0,
        help="Idle time between pre-capture preparation and the root NVTX range.",
    )
    parser.add_argument(
        "--backend-order",
        choices=("rotate", "fixed"),
        default="rotate",
        help="Rotate the first backend by shape to reduce clock/order bias.",
    )
    parser.add_argument(
        "--backend",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Profile only NAME; may be repeated. Defaults to all four. "
            "Use cutedsl as an alias for the production CuTeDSL tactic."
        ),
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="One-based first production shape; ignored when --shape is used.",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        help="One-based inclusive last production shape; defaults to 55.",
    )
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        metavar="M,N,K",
        help="Profile only one production M,N,K; may be repeated.",
    )
    parser.add_argument(
        "--environment-label",
        default="",
        help="Exact container/environment label recorded in metadata.",
    )
    parser.add_argument(
        "--version-lock",
        type=Path,
        help="Optional runtime-evidence lock to write or validate before profiling.",
    )
    parser.add_argument(
        "--write-version-lock",
        action="store_true",
        help="Create --version-lock from the current runtime evidence.",
    )
    parser.add_argument(
        "--allow-high-iterations",
        action="store_true",
        help="Allow counts above the conservative anti-throttling guardrails.",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.prepare_iterations < 1:
        raise ValueError("--prepare-iterations must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.cooldown_seconds < 0:
        raise ValueError("--cooldown-seconds cannot be negative")
    if args.write_version_lock and args.version_lock is None:
        raise ValueError("--write-version-lock requires --version-lock")
    if not args.allow_high_iterations:
        limits = (
            ("--prepare-iterations", args.prepare_iterations, MAX_SAFE_PREPARE_ITERATIONS),
            ("--warmup", args.warmup, MAX_SAFE_WARMUP),
            ("--iterations", args.iterations, MAX_SAFE_ITERATIONS),
        )
        for option, value, maximum in limits:
            if value > maximum:
                raise ValueError(
                    f"{option}={value} exceeds the conservative limit {maximum}; "
                    "pass --allow-high-iterations to override"
                )


def main() -> None:
    args = parse_args()
    _validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    compute_capability = torch.cuda.get_device_capability()
    if compute_capability not in ((12, 0), (12, 1)):
        raise RuntimeError(
            "SM121 NVFP4 profiling requires SM120/SM121, "
            f"got SM{compute_capability[0]}{compute_capability[1]}"
        )

    selected_shapes = _select_shapes(
        args.shape,
        args.start_index,
        args.end_index,
    )
    backends = _normalize_backends(args.backend)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    version_lock_sha256 = None
    version_lock_mode = None
    if args.version_lock is not None:
        repo_root = Path(__file__).resolve().parents[1]
        runtime_evidence = collect_runtime_evidence(
            repo_root,
            include_vllm="vllm_cutlass" in backends,
        )
        if args.write_version_lock:
            version_lock_sha256 = write_lock(args.version_lock, runtime_evidence)
            version_lock_mode = "write"
        else:
            version_lock_sha256 = validate_lock(
                args.version_lock,
                runtime_evidence,
            )
            version_lock_mode = "validate"

    runner = Sm121NVFP4Runner(output_dtype=torch.bfloat16, use_tvm_ffi=True)
    _prepare(
        selected_shapes,
        runner,
        backends,
        args.prepare_iterations,
    )
    if args.cooldown_seconds:
        print(
            f"[cooldown] sleeping {args.cooldown_seconds:.1f}s before capture",
            flush=True,
        )
        time.sleep(args.cooldown_seconds)

    samples, backend_orders = _capture(
        selected_shapes,
        runner,
        backends,
        args.backend_order,
        args.warmup,
        args.iterations,
    )
    summaries = _summaries(samples)
    _write_csv(args.output_dir / "samples.csv", samples)
    _write_csv(args.output_dir / "summary.csv", summaries)

    metadata = {
        "schema": "tllm-linear-lite.sm121-nsys-profile/v1",
        "device": torch.cuda.get_device_name(),
        "compute_capability": compute_capability,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "vllm": _distribution_version("vllm"),
        "cutedsl": _distribution_version("nvidia-cutlass-dsl"),
        "environment_label": args.environment_label,
        "root_nvtx_range": ROOT_NVTX_RANGE,
        "nvtx": {
            "package": _distribution_version("nvtx"),
            "domain": NVTX_DOMAIN,
            "api": "nvtx.annotate",
            "styles": NVTX_STYLE,
        },
        "nsys_capture_range": "cudaProfilerApi",
        "prepare_iterations": args.prepare_iterations,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "cooldown_seconds": args.cooldown_seconds,
        "backend_order_policy": args.backend_order,
        "backend_orders": backend_orders,
        "backends": backends,
        "shape_count": len(selected_shapes),
        "backend_count": len(backends),
        "measured_backend_invocations": len(samples),
        "shapes": [
            {
                "production_index": production_index,
                **asdict(shape),
            }
            for production_index, shape in selected_shapes
        ],
        "production_dispatch": {
            "backend_name": CUTEDSL_BACKEND,
            "compiler_opt_level": 3,
            "cross_attention_rule": {
                "predicate": "M=512 and N=K=5120",
                "tile_shape_mnk": (
                    SM121_NVFP4_CROSS_ATTENTION_TACTIC.tile_shape_mnk
                ),
                "epi_tile": SM121_NVFP4_CROSS_ATTENTION_TACTIC.epi_tile,
                "schedule": (
                    SM121_NVFP4_CROSS_ATTENTION_TACTIC.schedule.value
                ),
                "mainloop_stages": (
                    SM121_NVFP4_CROSS_ATTENTION_TACTIC.mainloop_stages
                ),
                "epilogue_stages": (
                    SM121_NVFP4_CROSS_ATTENTION_TACTIC.epilogue_stages
                ),
                "persistent_grid_clusters": (
                    SM121_NVFP4_CROSS_ATTENTION_TACTIC
                    .persistent_grid_clusters
                ),
                "mainloop_unroll": 20,
            },
            "small_m_rule": {
                "predicate": (
                    "M!=512 and ceil_div(M,128)<=4 and N=K=5120"
                ),
                "tile_shape_mnk": SM121_NVFP4_SMALL_M_TACTIC.tile_shape_mnk,
                "epi_tile": SM121_NVFP4_SMALL_M_TACTIC.epi_tile,
                "schedule": SM121_NVFP4_SMALL_M_TACTIC.schedule.value,
                "mainloop_stages": (
                    SM121_NVFP4_SMALL_M_TACTIC.mainloop_stages
                ),
                "epilogue_stages": (
                    SM121_NVFP4_SMALL_M_TACTIC.epilogue_stages
                ),
                "persistent_grid_clusters": (
                    SM121_NVFP4_SMALL_M_TACTIC.persistent_grid_clusters
                ),
                "mainloop_unroll": 1,
            },
            "default": {
                "tile_shape_mnk": PRODUCTION_TACTIC.tile_shape_mnk,
                "epi_tile": PRODUCTION_TACTIC.epi_tile,
                "schedule": PRODUCTION_TACTIC.schedule.value,
                "mainloop_stages": PRODUCTION_TACTIC.mainloop_stages,
                "epilogue_stages": PRODUCTION_TACTIC.epilogue_stages,
                "persistent_grid_clusters": (
                    PRODUCTION_TACTIC.persistent_grid_clusters
                ),
                "mainloop_unroll": 1,
            },
        },
        "version_lock": {
            "mode": version_lock_mode,
            "path": (
                str(args.version_lock)
                if args.version_lock is not None
                else None
            ),
            "sha256": version_lock_sha256,
        },
        "timing_protocol": {
            "boundary": "eager public operator call",
            "timer": "CUDA events, one synchronization per invocation",
            "cuda_graph": False,
            "output_allocation": "inside every backend call",
            "preparation": "all selected shape/backend JIT and library paths",
            "preparation_inside_capture": False,
            "nvtx_hierarchy": (
                "root > family > shape > phase(setup|cleanup) or "
                "backend > phase(warmup|measure) > iteration"
            ),
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "shape_count": len(selected_shapes),
                "backend_count": len(backends),
                "measured_backend_invocations": len(samples),
                "root_nvtx_range": ROOT_NVTX_RANGE,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
