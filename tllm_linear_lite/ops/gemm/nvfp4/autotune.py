from __future__ import annotations

import threading
from dataclasses import dataclass
from statistics import median
from typing import Final, Literal, Protocol, assert_never

import torch

from tllm_linear_lite.ops.gemm.types import Nvfp4GemmShape

Nvfp4AutotuneBackend = Literal[
    "cublaslt",
    "cutlass",
    "cutedsl",
    "trtllm_gen",
    "flashinfer",
]
Nvfp4AutotuneOutputDtype = Literal["float16", "bfloat16", "float32"]

_WARMUP_ITERATIONS: Final = 2
_TIMED_ITERATIONS: Final = 5
_CUTEDSL_SMS: Final[frozenset[int]] = frozenset({100, 103, 120, 121})
_TRTLLM_GEN_SMS: Final[frozenset[int]] = frozenset({100, 103})
_FLASHINFER_SMS: Final[frozenset[int]] = frozenset(
    {100, 103, 110, 120, 121},
)
_OUTPUT_DTYPE_NAMES: Final[
    dict[torch.dtype, Nvfp4AutotuneOutputDtype]
] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


class Nvfp4BackendRunner(Protocol):
    """Run one concrete NVFP4 backend for a fixed GEMM invocation."""

    def __call__(self, backend: Nvfp4AutotuneBackend) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class Nvfp4AutotuneKey:
    """Device and GEMM properties that determine one cached selection."""

    device_index: int
    sm_version: int
    shape: Nvfp4GemmShape
    output_dtype: Nvfp4AutotuneOutputDtype
    has_bias: bool
    cutedsl_available: bool


@dataclass(frozen=True, slots=True)
class Nvfp4AutotuneMeasurement:
    """One successful backend timing."""

    backend: Nvfp4AutotuneBackend
    median_ms: float


@dataclass(frozen=True, slots=True)
class Nvfp4AutotuneFailure:
    """One backend rejected while tuning a compatible problem class."""

    backend: Nvfp4AutotuneBackend
    detail: str


@dataclass(frozen=True, slots=True)
class Nvfp4AutotuneSelection:
    """Cached winner plus the evidence collected during first use."""

    key: Nvfp4AutotuneKey
    backend: Nvfp4AutotuneBackend
    measurements: tuple[Nvfp4AutotuneMeasurement, ...]
    failures: tuple[Nvfp4AutotuneFailure, ...]


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4AutotuneCaptureError(RuntimeError):
    """A CUDA Graph attempted to tune an uncached problem."""

    key: Nvfp4AutotuneKey

    def __str__(self) -> str:
        return (
            "backend='autotune' cannot benchmark during CUDA Graph capture; "
            f"warm up shape {self.key.shape} before capture."
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4AutotuneUnavailableError(RuntimeError):
    """Every eligible backend failed its first-use benchmark."""

    key: Nvfp4AutotuneKey
    failures: tuple[Nvfp4AutotuneFailure, ...]

    def __str__(self) -> str:
        details = "; ".join(
            f"{failure.backend}: {failure.detail}"
            for failure in self.failures
        )
        return (
            f"no NVFP4 autotune backend succeeded for {self.key.shape}; "
            f"{details}"
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4AutotuneOutputDtypeError(ValueError):
    """An unsupported output dtype crossed the autotune boundary."""

    output_dtype: torch.dtype

    def __str__(self) -> str:
        return f"unsupported NVFP4 autotune output dtype: {self.output_dtype}"


# Mutable by design: first-use selections live for the process lifetime.
_SELECTIONS: Final[dict[Nvfp4AutotuneKey, Nvfp4AutotuneSelection]] = {}
_SELECTIONS_LOCK: Final = threading.Lock()


def nvfp4_autotune_output_dtype(
    output_dtype: torch.dtype,
) -> Nvfp4AutotuneOutputDtype:
    """Parse a validated torch dtype into the closed autotune dtype set."""
    try:
        return _OUTPUT_DTYPE_NAMES[output_dtype]
    except KeyError as exc:
        raise Nvfp4AutotuneOutputDtypeError(output_dtype) from exc


def eligible_nvfp4_autotune_backends(
    key: Nvfp4AutotuneKey,
) -> tuple[Nvfp4AutotuneBackend, ...]:
    """Return shape-, dtype-, and architecture-compatible candidates."""
    match key.output_dtype:
        case "float16" | "bfloat16":
            reduced_precision_output = True
        case "float32":
            reduced_precision_output = False
        case unreachable:
            assert_never(unreachable)

    candidates: list[Nvfp4AutotuneBackend] = ["cublaslt"]
    if reduced_precision_output and key.shape.aligned(k=32, n=32):
        candidates.append("cutlass")
    if (
        key.cutedsl_available
        and key.output_dtype == "bfloat16"
        and key.shape.k % 32 == 0
        and key.sm_version in _CUTEDSL_SMS
    ):
        candidates.append("cutedsl")
    if (
        key.shape.aligned(k=64, n=128)
        and key.sm_version in _TRTLLM_GEN_SMS
    ):
        candidates.append("trtllm_gen")
    if (
        reduced_precision_output
        and key.shape.k % 32 == 0
        and key.sm_version in _FLASHINFER_SMS
    ):
        candidates.append("flashinfer")
    return tuple(candidates)


def _benchmark_nvfp4_backend(
    runner: Nvfp4BackendRunner,
    backend: Nvfp4AutotuneBackend,
) -> float:
    for _ in range(_WARMUP_ITERATIONS):
        runner(backend)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(_TIMED_ITERATIONS):
        start.record()
        runner(backend)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return median(samples)


def _select_nvfp4_backend(
    key: Nvfp4AutotuneKey,
    runner: Nvfp4BackendRunner,
) -> Nvfp4AutotuneSelection:
    measurements: list[Nvfp4AutotuneMeasurement] = []
    failures: list[Nvfp4AutotuneFailure] = []
    for backend in eligible_nvfp4_autotune_backends(key):
        try:
            latency_ms = _benchmark_nvfp4_backend(runner, backend)
        except (
            ImportError,
            RuntimeError,
            ValueError,
        ) as exc:
            failures.append(
                Nvfp4AutotuneFailure(
                    backend=backend,
                    detail=f"{type(exc).__name__}: {exc}",
                ),
            )
        else:
            measurements.append(
                Nvfp4AutotuneMeasurement(
                    backend=backend,
                    median_ms=latency_ms,
                ),
            )

    if not measurements:
        raise Nvfp4AutotuneUnavailableError(key, tuple(failures))
    fastest = min(measurements, key=lambda item: item.median_ms)
    return Nvfp4AutotuneSelection(
        key=key,
        backend=fastest.backend,
        measurements=tuple(measurements),
        failures=tuple(failures),
    )


def autotune_nvfp4_backend(
    key: Nvfp4AutotuneKey,
    runner: Nvfp4BackendRunner,
) -> Nvfp4AutotuneSelection:
    """Benchmark once per key and return the cached fastest backend."""
    with _SELECTIONS_LOCK:
        cached = _SELECTIONS.get(key)
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise Nvfp4AutotuneCaptureError(key)
        selected = _select_nvfp4_backend(key, runner)
        _SELECTIONS[key] = selected
        return selected


def clear_nvfp4_autotune_cache() -> None:
    """Forget all empirical backend selections."""
    with _SELECTIONS_LOCK:
        _SELECTIONS.clear()


def get_nvfp4_autotune_selections() -> tuple[Nvfp4AutotuneSelection, ...]:
    """Return immutable snapshots of all cached selections."""
    with _SELECTIONS_LOCK:
        return tuple(_SELECTIONS.values())


__all__ = [
    "Nvfp4AutotuneBackend",
    "Nvfp4AutotuneCaptureError",
    "Nvfp4AutotuneFailure",
    "Nvfp4AutotuneKey",
    "Nvfp4AutotuneMeasurement",
    "Nvfp4AutotuneOutputDtype",
    "Nvfp4AutotuneOutputDtypeError",
    "Nvfp4AutotuneSelection",
    "Nvfp4AutotuneUnavailableError",
    "autotune_nvfp4_backend",
    "clear_nvfp4_autotune_cache",
    "eligible_nvfp4_autotune_backends",
    "get_nvfp4_autotune_selections",
    "nvfp4_autotune_output_dtype",
]
