from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Final, Generic, Protocol, TypeVar

import torch

from tllm_linear_lite.ops.gemm.types import Nvfp4GemmOperands, Nvfp4GemmShape

CUTEDSL_AUTO_SMS: Final[frozenset[int]] = frozenset({100, 103, 121})
_DIRECT_SM: Final = 121

_Tactic = TypeVar("_Tactic")


class _CuteDslRunner(Protocol[_Tactic]):
    def get_valid_tactics(
        self,
        m: int,
        n: int,
        k: int,
    ) -> list[_Tactic]: ...

    def run(
        self,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        alpha: torch.Tensor,
        tactic: _Tactic | None = None,
    ) -> torch.Tensor: ...


class _CuteDslTuner(Protocol[_Tactic]):
    def choose_best(
        self,
        shape_key: tuple[int, int, int],
        tactics: list[_Tactic],
        run_fn: Callable[[_Tactic], torch.Tensor],
    ) -> _Tactic | None: ...


class _DirectCuteDslRunner(Protocol):
    def run(
        self,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor: ...


class _CuteDslRuntime(Protocol):
    def run(self, request: Nvfp4CuteDslRequest) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class Nvfp4CuteDslRequest:
    """One CuTe DSL launch with an already validated architecture."""

    operands: Nvfp4GemmOperands
    shape: Nvfp4GemmShape
    sm_version: int


@dataclass(slots=True)  # noqa: MUTABLE_OK -- exceptions own traceback state.
class Nvfp4CuteDslTacticError(ValueError):
    """No CuTe DSL tactic can implement a requested GEMM shape."""

    shape: Nvfp4GemmShape

    def __str__(self) -> str:
        return f"no valid CuTe DSL tactic for shape {self.shape}"


@dataclass(frozen=True, slots=True)
class _TunedRuntime(Generic[_Tactic]):
    runner: _CuteDslRunner[_Tactic]
    tuner: _CuteDslTuner[_Tactic]

    def run(self, request: Nvfp4CuteDslRequest) -> torch.Tensor:
        shape = request.shape
        tactics = self.runner.get_valid_tactics(shape.m, shape.n, shape.k)
        if not tactics:
            raise Nvfp4CuteDslTacticError(shape)

        def launch(tactic: _Tactic) -> torch.Tensor:
            operands = request.operands
            return self.runner.run(
                operands.act_fp4,
                operands.weight_fp4,
                operands.act_sf,
                operands.weight_sf,
                operands.alpha,
                tactic,
            )

        best = self.tuner.choose_best(
            (shape.m, shape.n, shape.k),
            tactics,
            launch,
        )
        if best is None:
            raise Nvfp4CuteDslTacticError(shape)
        return launch(best)


@dataclass(frozen=True, slots=True)
class _DirectRuntime:
    runner: _DirectCuteDslRunner

    def run(self, request: Nvfp4CuteDslRequest) -> torch.Tensor:
        operands = request.operands
        return self.runner.run(
            operands.act_fp4,
            operands.weight_fp4,
            operands.act_sf,
            operands.weight_sf,
            operands.alpha,
        )


# Mutable by design: JIT runtimes are isolated by CUDA device and SM target.
_CUTEDSL_RUNTIMES: Final[dict[tuple[int, int], _CuteDslRuntime]] = {}


def get_sm_version() -> int:
    """Return CUDA compute capability as ``major * 10 + minor``."""
    return get_device_sm_version(torch.cuda.current_device())


@cache
def get_device_sm_version(device: int) -> int:
    """Cache immutable device capability outside the hot dispatch path."""
    props = torch.cuda.get_device_properties(device)
    return props.major * 10 + props.minor


def is_blackwell_sm(sm_version: int | None = None) -> bool:
    """Return whether an SM target is enabled for automatic CuTe DSL dispatch."""
    resolved_sm = get_sm_version() if sm_version is None else sm_version
    return resolved_sm in CUTEDSL_AUTO_SMS


def _create_cutedsl_runtime(sm_version: int) -> _CuteDslRuntime:
    from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.tuner import SimpleTuner

    if sm_version in (120, 121):
        from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner import (
            Sm121NVFP4Runner,
        )

        runner = Sm121NVFP4Runner(output_dtype=torch.bfloat16)
        if sm_version == _DIRECT_SM:
            return _DirectRuntime(runner)
        return _TunedRuntime(
            runner=runner,
            tuner=SimpleTuner(warmup=3, repeat=5),
        )

    from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runner import (
        CuteDSLNVFP4Runner,
    )

    return _TunedRuntime(
        runner=CuteDSLNVFP4Runner(output_dtype=torch.bfloat16),
        tuner=SimpleTuner(warmup=3, repeat=5),
    )


def run_cutedsl(request: Nvfp4CuteDslRequest) -> torch.Tensor:
    """Run one NVFP4 GEMM through the device-local CuTe DSL runtime."""
    runtime_key = (torch.cuda.current_device(), request.sm_version)
    runtime = _CUTEDSL_RUNTIMES.get(runtime_key)
    if runtime is None:
        runtime = _create_cutedsl_runtime(request.sm_version)
        _CUTEDSL_RUNTIMES[runtime_key] = runtime
    return runtime.run(request)


__all__ = [
    "CUTEDSL_AUTO_SMS",
    "Nvfp4CuteDslRequest",
    "Nvfp4CuteDslTacticError",
    "get_device_sm_version",
    "get_sm_version",
    "is_blackwell_sm",
    "run_cutedsl",
]
