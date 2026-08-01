"""Correctness and full Wan2.2 shape-matrix benchmark for SM121 NVFP4 GEMM."""

# allow: SIZE_OK — one reproducible matrix protocol owns operand reuse,
# correctness checks, timing, and immutable artifact emission.

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

import tllm_linear_lite  # noqa: F401
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_config import DEFAULT_SM121_TACTICS, Sm121Tactic
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner import Sm121NVFP4Runner
from tllm_linear_lite.sm121_version_lock import (
    collect_runtime_evidence,
    validate_lock,
    write_lock,
)


CORRECTNESS_COSINE_TOLERANCE = 0.99999
CORRECTNESS_RELATIVE_L2_TOLERANCE = 5.0e-3
CORRECTNESS_NORMALIZED_MAX_TOLERANCE = 1.0e-2


@dataclass(frozen=True, slots=True)
class Shape:
    family: str
    resolution: str
    frames: int | None
    m: int
    n: int
    k: int


def production_shapes() -> list[Shape]:
    """Return the 55 production GEMMs from the Wan2.2 480p/720p matrix."""
    shapes = [Shape("cross_attention_kv", "", None, 512, 5120, 5120)]
    m_values = {
        "480p": (14040, 20280, 26520, 32760, 39000, 45240, 51480, 57720, 63960),
        "720p": (
            32400,
            46800,
            61200,
            75600,
            90000,
            104400,
            118800,
            133200,
            147600,
        ),
    }
    frames = (33, 49, 65, 81, 97, 113, 129, 145, 161)
    families = (
        ("video_attention_projection", 5120, 5120),
        ("ffn_up", 13824, 5120),
        ("ffn_down", 5120, 13824),
    )
    for resolution, resolution_m in m_values.items():
        for frame_count, m in zip(frames, resolution_m, strict=True):
            for family, n, k in families:
                shapes.append(Shape(family, resolution, frame_count, m, n, k))
    return shapes


def _pad_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def make_benchmark_operands(
    shape: Shape,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate deterministic packed FP4 and valid E4M3 scale buffers."""
    generator = torch.Generator(device="cuda")
    generator.manual_seed(shape.m ^ shape.n ^ shape.k)
    act = torch.randint(
        0,
        256,
        (shape.m, shape.k // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    weight = torch.randint(
        0,
        256,
        (shape.n, shape.k // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    sf_k = _pad_up(shape.k // 16, 4)
    act_sf = torch.full(
        (_pad_up(shape.m, 128) * sf_k,),
        0x38,
        dtype=torch.uint8,
        device="cuda",
    )
    weight_sf = torch.full(
        (_pad_up(shape.n, 128) * sf_k,),
        0x38,
        dtype=torch.uint8,
        device="cuda",
    )
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    return act, weight, act_sf, weight_sf, alpha


def make_correctness_operands(
    shape: Shape,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize real BF16 operands so every backend sees identical NVFP4 data."""
    torch.manual_seed(1234)
    act_bf16 = torch.randn((shape.m, shape.k), dtype=torch.bfloat16, device="cuda")
    weight_bf16 = torch.randn((shape.n, shape.k), dtype=torch.bfloat16, device="cuda")
    act_scale = 2688.0 / act_bf16.abs().amax().float()
    weight_scale = 2688.0 / weight_bf16.abs().amax().float()
    act, act_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        act_bf16, act_scale, 16, False, True
    )
    weight, weight_sf = torch.ops.tllm_linear_lite.fp4_quantize(
        weight_bf16, weight_scale, 16, False, True
    )
    alpha = (1.0 / (act_scale * weight_scale)).reshape(1)
    return act, weight, act_sf, weight_sf, alpha


def _time_us(
    run: Callable[[], torch.Tensor],
    warmup: int,
    repeat: int,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        output = run()
    torch.cuda.synchronize()
    del output

    samples = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    del output
    return statistics.median(samples), min(samples), max(samples)


def _time_interleaved_us(
    calls: dict[str, Callable[[], torch.Tensor]],
    warmup: int,
    repeat: int,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, str]]:
    """Rotate backend order so unlocked SM121 clocks do not bias one backend."""
    samples: dict[str, list[float]] = {}
    errors: dict[str, str] = {}
    for backend, run in calls.items():
        try:
            for _ in range(warmup):
                output = run()
            torch.cuda.synchronize()
            del output
            samples[backend] = []
        except Exception as error:
            errors[backend] = repr(error)

    active = list(samples)
    if not active:
        return {}, errors
    if repeat % len(active) != 0:
        raise ValueError(
            f"--repeat={repeat} does not cover a whole {len(active)}-backend "
            "rotation cycle"
        )
    for iteration in range(repeat):
        offset = iteration % len(active)
        order = active[offset:] + active[:offset]
        for backend in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = calls[backend]()
            end.record()
            end.synchronize()
            samples[backend].append(start.elapsed_time(end) * 1000.0)
            del output

    timings = {
        backend: (
            statistics.median(backend_samples),
            min(backend_samples),
            max(backend_samples),
        )
        for backend, backend_samples in samples.items()
    }
    return timings, errors


def _tactic_name(tactic: Sm121Tactic) -> str:
    tile = "x".join(str(value) for value in tactic.tile_shape_mnk)
    epi = "x".join(str(value) for value in tactic.epi_tile)
    stages = f"main{tactic.mainloop_stages or 'auto'}_epi{tactic.epilogue_stages or 'auto'}"
    return f"cutedsl_{tactic.schedule.value}_tile_{tile}_epi_{epi}_{stages}"


def _baseline_calls(
    operands: tuple[torch.Tensor, ...],
    shape: Shape,
    include_vllm: bool = False,
) -> dict[str, Callable[[], torch.Tensor]]:
    act, weight, act_sf, weight_sf, alpha = operands
    calls = {
        "cutlass": lambda: torch.ops.tllm_linear_lite.cutlass_fp4_gemm(
            act, weight, act_sf, weight_sf, alpha, torch.bfloat16
        ),
        "cublaslt": lambda: torch.ops.tllm_linear_lite.cublaslt_fp4_gemm(
            act, weight, act_sf, weight_sf, alpha, None, torch.bfloat16
        ),
    }
    if include_vllm:
        from vllm import _custom_ops as vllm_ops

        sf_k = _pad_up(shape.k // 16, 4)
        vllm_act_sf = act_sf.view(torch.float8_e4m3fn).view(
            _pad_up(shape.m, 128),
            sf_k,
        )
        vllm_weight_sf = weight_sf.view(torch.float8_e4m3fn).view(
            _pad_up(shape.n, 128),
            sf_k,
        )

        def run_vllm_cutlass() -> torch.Tensor:
            return vllm_ops.cutlass_scaled_fp4_mm(
                act,
                weight,
                vllm_act_sf,
                vllm_weight_sf,
                alpha,
                torch.bfloat16,
            )

        calls["vllm_cutlass"] = run_vllm_cutlass
    return calls


def _correctness_row(
    tactic: str,
    output: torch.Tensor,
    reference: torch.Tensor,
) -> dict[str, Any]:
    output_float = output.float()
    reference_float = reference.float()
    delta = output_float - reference_float
    cosine = torch.nn.functional.cosine_similarity(
        output_float.flatten(),
        reference_float.flatten(),
        dim=0,
    ).item()
    relative_l2_error = (
        delta.norm() / reference_float.norm().clamp_min(1.0e-12)
    ).item()
    normalized_max_error = (
        delta.abs().max() / reference_float.abs().max().clamp_min(1.0e-12)
    ).item()
    passed = (
        cosine >= CORRECTNESS_COSINE_TOLERANCE
        and relative_l2_error <= CORRECTNESS_RELATIVE_L2_TOLERANCE
        and normalized_max_error <= CORRECTNESS_NORMALIZED_MAX_TOLERANCE
    )
    return {
        "tactic": tactic,
        "passed": passed,
        "cosine": cosine,
        "relative_l2_error": relative_l2_error,
        "normalized_max_error": normalized_max_error,
        "mean_abs_error": delta.abs().mean().item(),
        "max_abs_error": delta.abs().max().item(),
        "error": "",
    }


def verify(
    shape: Shape,
    runner: Sm121NVFP4Runner,
    include_vllm: bool = False,
) -> list[dict[str, Any]]:
    operands = make_correctness_operands(shape)
    baseline_calls = _baseline_calls(operands, shape, include_vllm)
    reference = baseline_calls["cublaslt"]().float()
    rows = []
    comparator_names = ["cutlass"]
    if include_vllm:
        comparator_names.append("vllm_cutlass")
    for comparator in comparator_names:
        try:
            rows.append(
                _correctness_row(
                    comparator,
                    baseline_calls[comparator](),
                    reference,
                )
            )
        except Exception as error:
            rows.append(
                {
                    "tactic": comparator,
                    "passed": False,
                    "cosine": "",
                    "relative_l2_error": "",
                    "normalized_max_error": "",
                    "mean_abs_error": "",
                    "max_abs_error": "",
                    "error": repr(error),
                }
            )
    rows.append(
        _correctness_row(
            "cutedsl_production_dispatch",
            runner.run(*operands),
            reference,
        )
    )
    for tactic in DEFAULT_SM121_TACTICS:
        rows.append(
            _correctness_row(
                _tactic_name(tactic),
                runner.run(*operands, tactic=tactic),
                reference,
            )
        )
    return rows


def benchmark_shape(
    shape: Shape,
    runner: Sm121NVFP4Runner,
    warmup: int,
    repeat: int,
    include_vllm: bool = False,
) -> list[dict[str, Any]]:
    operands = make_benchmark_operands(shape)
    calls = _baseline_calls(operands, shape, include_vllm)
    for tactic in DEFAULT_SM121_TACTICS:
        calls[_tactic_name(tactic)] = (
            lambda selected=tactic: runner.run(*operands, tactic=selected)
        )

    timings, errors = _time_interleaved_us(calls, warmup, repeat)
    if include_vllm and "vllm_cutlass" not in timings:
        raise RuntimeError(
            "vLLM CUTLASS was requested but was not measured: "
            f"{errors.get('vllm_cutlass', 'unknown error')}"
        )
    rows = []
    for backend in calls:
        if backend in timings:
            median_us, min_us, max_us = timings[backend]
            rows.append(
                {
                    **asdict(shape),
                    "backend": backend,
                    "median_us": median_us,
                    "min_us": min_us,
                    "max_us": max_us,
                    "tflops": 2.0 * shape.m * shape.n * shape.k / median_us / 1.0e6,
                    "error": "",
                }
            )
        else:
            rows.append(
                {
                    **asdict(shape),
                    "backend": backend,
                    "median_us": "",
                    "min_us": "",
                    "max_us": "",
                    "tflops": "",
                    "error": errors[backend],
                }
            )
    del operands
    torch.cuda.empty_cache()
    return rows


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--repeat",
        type=int,
        default=60,
        help="Samples per backend; must cover a whole backend-rotation cycle.",
    )
    parser.add_argument(
        "--environment-label",
        default="",
        help="Exact container or environment label recorded in metadata.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="One-based index of the first production shape to benchmark.",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        help="One-based inclusive index of the last production shape.",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--include-vllm",
        action="store_true",
        help=(
            "Include the native-SM121 vLLM CUTLASS path in the same eager, "
            "interleaved benchmark and correctness protocol."
        ),
    )
    parser.add_argument(
        "--version-lock",
        type=Path,
        help=(
            "Immutable runtime-evidence lock. Required with --include-vllm so "
            "all compared implementations use one fixed latest-version snapshot."
        ),
    )
    parser.add_argument(
        "--write-version-lock",
        action="store_true",
        help=(
            "Write the current latest-version snapshot to --version-lock; "
            "otherwise validate against the existing lock."
        ),
    )
    parser.add_argument(
        "--verify-all-selected",
        action="store_true",
        help="Verify every --shape in one process before benchmarking.",
    )
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        metavar="M,N,K",
        help="Benchmark only the specified shape; may be repeated.",
    )
    return parser.parse_args()


def _selected_shapes(raw_shapes: Sequence[str]) -> list[Shape]:
    if not raw_shapes:
        return production_shapes()
    selected = []
    for raw_shape in raw_shapes:
        try:
            m, n, k = (int(value) for value in raw_shape.split(","))
        except ValueError as error:
            raise ValueError(f"invalid --shape {raw_shape!r}; expected M,N,K") from error
        selected.append(Shape("custom", "", None, m, n, k))
    return selected


def main() -> None:
    args = parse_args()
    if args.write_version_lock and args.version_lock is None:
        raise ValueError("--write-version-lock requires --version-lock")
    if args.include_vllm and args.version_lock is None:
        raise ValueError("--include-vllm requires --version-lock")
    version_lock_sha256 = None
    version_lock_mode = None
    if args.version_lock is not None:
        repo_root = Path(__file__).resolve().parents[1]
        runtime_evidence = collect_runtime_evidence(repo_root, args.include_vllm)
        if args.write_version_lock:
            version_lock_sha256 = write_lock(args.version_lock, runtime_evidence)
            version_lock_mode = "write"
        else:
            version_lock_sha256 = validate_lock(
                args.version_lock,
                runtime_evidence,
            )
            version_lock_mode = "validate"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runner = Sm121NVFP4Runner(output_dtype=torch.bfloat16, use_tvm_ffi=True)
    if not args.skip_verify:
        if args.verify_all_selected:
            verify_shapes = _selected_shapes(args.shape)
            verification = [
                {
                    "m": shape.m,
                    "n": shape.n,
                    "k": shape.k,
                    **row,
                }
                for shape in verify_shapes
                for row in verify(shape, runner, args.include_vllm)
            ]
        else:
            verify_shape = (
                _selected_shapes(args.shape)[0]
                if args.verify_only and args.shape
                else Shape("correctness", "", None, 512, 5120, 5120)
            )
            verification = verify(verify_shape, runner, args.include_vllm)
        (args.output_dir / "correctness.json").write_text(
            json.dumps(verification, indent=2) + "\n"
        )
        if not all(row["passed"] for row in verification):
            raise RuntimeError("NVFP4 comparator correctness verification failed")
    if args.verify_only:
        return

    shapes = _selected_shapes(args.shape)
    if not args.shape:
        start = args.start_index - 1
        end = args.end_index
        if start < 0 or (end is not None and end < args.start_index):
            raise ValueError("invalid production shape index range")
        shapes = shapes[start:end]
    rows: list[dict[str, Any]] = []
    for index, shape in enumerate(shapes, start=1):
        print(f"[{index:02d}/{len(shapes):02d}] {shape}", flush=True)
        rows.extend(
            benchmark_shape(
                shape,
                runner,
                args.warmup,
                args.repeat,
                args.include_vllm,
            )
        )
        write_csv(args.output_dir / "raw_matrix.csv", rows)

    metadata = {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "environment_label": args.environment_label,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "shapes": len(shapes),
        "measured_backends": list(
            dict.fromkeys(
                row["backend"]
                for row in rows
                if row["median_us"] != ""
            )
        ),
        "vllm": {
            "requested": args.include_vllm,
            "measured": any(
                row["backend"] == "vllm_cutlass" and row["median_us"] != ""
                for row in rows
            ),
            "version": (
                importlib.metadata.version("vllm") if args.include_vllm else None
            ),
            "operator": (
                "torch.ops._C.cutlass_scaled_fp4_mm"
                if args.include_vllm
                else None
            ),
        },
        "version_lock": {
            "mode": version_lock_mode,
            "path": str(args.version_lock) if args.version_lock is not None else None,
            "sha256": version_lock_sha256,
        },
        "timing_protocol": {
            "boundary": "eager public operator call",
            "timer": "CUDA events",
            "cuda_graph": False,
            "output_allocation": "inside every backend call",
            "backend_order": "cyclic rotation",
            "order_cycle_balanced": True,
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
