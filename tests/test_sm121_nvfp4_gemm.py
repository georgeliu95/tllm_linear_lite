"""Contracts for the pure CuTeDSL SM121 NVFP4 GEMM path."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


class ModuleLoadError(ImportError):
    """A source module could not be loaded for an isolated contract test."""


def _load_config_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "cutedsl"
        / "sm121_config.py"
    )
    spec = importlib.util.spec_from_file_location("sm121_config", module_path)
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_CONFIG = _load_config_module()
Sm121Tactic = _CONFIG.Sm121Tactic


class _FakeDtype:
    pass


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


def _load_nvfp4_gemm_module(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, list[str], _FakeDtype]:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    for name in tuple(sys.modules):
        if name == "tllm_linear_lite.ops" or name.startswith("tllm_linear_lite.ops."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    fake_bfloat16 = _FakeDtype()
    native_calls: list[str] = []

    def cutlass_fp4_gemm(
        *_args: _FakeTensor | _FakeDtype | None,
    ) -> _FakeTensor:
        native_calls.append("cutlass")
        return _FakeTensor((39_000, 5120))

    def cublaslt_fp4_gemm(
        *_args: _FakeTensor | _FakeDtype | None,
    ) -> _FakeTensor:
        native_calls.append("cublaslt")
        return _FakeTensor((39_000, 5120))

    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.dtype = _FakeDtype
    fake_torch.float16 = _FakeDtype()
    fake_torch.bfloat16 = fake_bfloat16
    fake_torch.float32 = _FakeDtype()
    fake_torch.cuda = SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda _device: SimpleNamespace(major=12, minor=1),
    )
    fake_torch.ops = SimpleNamespace(
        tllm_linear_lite=SimpleNamespace(
            cutlass_fp4_gemm=cutlass_fp4_gemm,
            cublaslt_fp4_gemm=cublaslt_fp4_gemm,
        ),
    )

    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_ops = ModuleType("tllm_linear_lite.ops")
    fake_ops.__path__ = [str(package_root / "ops")]
    fake_gemm = ModuleType("tllm_linear_lite.ops.gemm")
    fake_gemm.__path__ = [str(package_root / "ops" / "gemm")]
    fake_nvfp4 = ModuleType("tllm_linear_lite.ops.gemm.nvfp4")
    fake_nvfp4.__path__ = [str(package_root / "ops" / "gemm" / "nvfp4")]
    fake_backends = ModuleType("tllm_linear_lite.ops.gemm.nvfp4.backends")
    fake_backends.__path__ = [str(package_root / "ops" / "gemm" / "nvfp4" / "backends")]
    fake_cutedsl = ModuleType("tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl")
    fake_cutedsl.__path__ = [
        str(package_root / "ops" / "gemm" / "nvfp4" / "backends" / "cutedsl")
    ]
    fake_cutedsl.IS_CUTLASS_DSL_AVAILABLE = True
    fake_cutedsl.supports = lambda shape, dtype, sm_version, *, available=True: (
        available
        and dtype is fake_bfloat16
        and shape.k % 32 == 0
        and sm_version in {100, 103, 120, 121}
    )
    fake_cutedsl.run = lambda _request, *, sm_version=None: _FakeTensor((39_000, 5120))
    fake_package.ops = fake_ops
    fake_ops.gemm = fake_gemm
    fake_gemm.nvfp4 = fake_nvfp4
    fake_nvfp4.backends = fake_backends
    fake_backends.cutedsl = fake_cutedsl
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "tllm_linear_lite", fake_package)
    monkeypatch.setitem(sys.modules, "tllm_linear_lite.ops", fake_ops)
    monkeypatch.setitem(sys.modules, "tllm_linear_lite.ops.gemm", fake_gemm)
    monkeypatch.setitem(sys.modules, "tllm_linear_lite.ops.gemm.nvfp4", fake_nvfp4)
    monkeypatch.setitem(
        sys.modules,
        "tllm_linear_lite.ops.gemm.nvfp4.backends",
        fake_backends,
    )
    monkeypatch.setitem(
        sys.modules, "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl", fake_cutedsl
    )
    monkeypatch.delitem(
        sys.modules, "tllm_linear_lite.ops.gemm.nvfp4.autotune", raising=False
    )
    monkeypatch.delitem(
        sys.modules,
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runtime",
        raising=False,
    )

    module_path = package_root / "ops" / "gemm" / "nvfp4" / "api.py"
    spec = importlib.util.spec_from_file_location("nvfp4_gemm_under_test", module_path)
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, native_calls, fake_bfloat16


def test_sm121_config_has_no_native_backend_routing_policy() -> None:
    assert not hasattr(_CONFIG, "Sm121Backend")
    assert not hasattr(_CONFIG, "select_sm121_backend")
    assert not hasattr(_CONFIG, "SM121_CROSS_ATTENTION_TACTIC")


@pytest.mark.parametrize(
    ("sm_version", "expected"),
    [
        (90, False),
        (100, True),
        (103, True),
        (120, False),
        (121, True),
    ],
)
def test_cutedsl_heuristic_sm_policy(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected: bool,
) -> None:
    module, _, _ = _load_nvfp4_gemm_module(monkeypatch)

    assert module._is_blackwell_sm(sm_version) is expected


def test_sm121_production_tactic_is_single_k128_cooperative_kernel() -> None:
    tactic = _CONFIG.SM121_NVFP4_TACTIC

    assert _CONFIG.DEFAULT_SM121_TACTICS == (tactic,)
    assert tactic.tile_shape_mnk == (128, 128, 128)
    assert tactic.epi_tile == (64, 64)
    assert tactic.schedule is _CONFIG.Sm121Schedule.COOPERATIVE
    assert tactic.mainloop_stages == 5
    assert tactic.epilogue_stages == 1


def test_sm121_tactic_contract() -> None:
    tactic = Sm121Tactic(tile_shape_mnk=(128, 128, 128), epi_tile=(64, 32))

    assert tactic.tile_shape_mnk[0] % 128 == 0
    assert tactic.tile_shape_mnk[1] % 128 == 0
    assert tactic.tile_shape_mnk[2] % 64 == 0


def test_sm121_tactic_uses_cooperative_schedule_by_default() -> None:
    tactic = Sm121Tactic((128, 128, 128), (64, 64))

    assert tactic.schedule is _CONFIG.Sm121Schedule.COOPERATIVE


@pytest.mark.parametrize(
    ("tile_shape_mnk", "epi_tile"),
    [
        ((64, 128, 128), (64, 32)),
        ((128, 64, 128), (64, 32)),
        ((128, 128, 96), (64, 32)),
        ((128, 128, 128), (48, 32)),
    ],
)
def test_sm121_tactic_rejects_unsupported_tiles(
    tile_shape_mnk: tuple[int, int, int],
    epi_tile: tuple[int, int],
) -> None:
    with pytest.raises(ValueError):
        Sm121Tactic(tile_shape_mnk=tile_shape_mnk, epi_tile=epi_tile)


def test_sm121_tactic_rejects_invalid_stage_counts() -> None:
    with pytest.raises(ValueError, match="mainloop_stages"):
        Sm121Tactic((128, 128, 256), (64, 32), mainloop_stages=1)
    with pytest.raises(ValueError, match="epilogue_stages"):
        Sm121Tactic((128, 128, 256), (64, 32), epilogue_stages=0)


def test_forced_cutedsl_on_sm121_never_falls_back_to_native_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given an SM121 problem that the removed hybrid policy sent to cuBLASLt.
    module, native_calls, bfloat16 = _load_nvfp4_gemm_module(monkeypatch)
    expected = _FakeTensor((39_000, 5120))
    cutedsl_calls: list[tuple[int, int, int, int]] = []

    def run_cutedsl(request, *, sm_version=None) -> _FakeTensor:
        cutedsl_calls.append(
            (
                request.shape.m,
                request.shape.n,
                request.shape.k,
                sm_version,
            ),
        )
        return expected

    monkeypatch.setattr(module, "run_cutedsl", run_cutedsl)

    # When the caller explicitly requests the CuTe DSL backend.
    actual = module.nvfp4_gemm(
        _FakeTensor((39_000, 2560)),
        _FakeTensor((5120, 2560)),
        _FakeTensor((1,)),
        _FakeTensor((1,)),
        _FakeTensor((1,)),
        output_dtype=bfloat16,
        backend="cutedsl",
    )

    # Then the CuTe DSL runner receives the exact shape and no native op runs.
    assert actual is expected
    assert cutedsl_calls == [(39_000, 5120, 5120, 121)]
    assert native_calls == []


def test_cutedsl_runtime_cache_isolated_by_device_and_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _, _ = _load_nvfp4_gemm_module(monkeypatch)
    current_device = [0]
    created: list[tuple[str, int]] = []

    class FakeTuner:
        def __init__(self, warmup: int, repeat: int) -> None:
            assert (warmup, repeat) == (3, 5)

        def choose_best(
            self,
            _shape: tuple[int, int, int],
            tactics: list[str],
            _run_fn: Callable[[str], str],
        ) -> str:
            return tactics[0]

    class FakeDatacenterRunner:
        def __init__(self, output_dtype: _FakeDtype) -> None:
            assert output_dtype is module.torch.bfloat16
            created.append(("datacenter", current_device[0]))

        def get_valid_tactics(self, _m: int, _n: int, _k: int) -> list[str]:
            return ["datacenter"]

        def run(self, *_args: _FakeTensor | str) -> str:
            return "datacenter"

    class FakeSm121Runner:
        def __init__(self, output_dtype: _FakeDtype) -> None:
            assert output_dtype is module.torch.bfloat16
            created.append(("sm121", current_device[0]))

        def run(self, *_args: _FakeTensor) -> str:
            return "sm121"

    tuner_module = ModuleType("tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.tuner")
    tuner_module.SimpleTuner = FakeTuner
    datacenter_module = ModuleType(
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runner"
    )
    datacenter_module.CuteDSLNVFP4Runner = FakeDatacenterRunner
    sm121_module = ModuleType(
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner"
    )
    sm121_module.Sm121NVFP4Runner = FakeSm121Runner
    monkeypatch.setitem(
        sys.modules,
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.tuner",
        tuner_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runner",
        datacenter_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner",
        sm121_module,
    )
    monkeypatch.setattr(
        module.torch.cuda,
        "current_device",
        lambda: current_device[0],
    )

    runtime = module._cutedsl_runtime
    operands = runtime.Nvfp4GemmOperands(
        *tuple(_FakeTensor((1,)) for _ in range(5)),
    )
    shape = runtime.Nvfp4GemmShape(1, 32, 32)
    request_100 = runtime.Nvfp4CuteDslRequest(
        operands=operands,
        shape=shape,
        sm_version=100,
    )
    request_121 = runtime.Nvfp4CuteDslRequest(
        operands=operands,
        shape=shape,
        sm_version=121,
    )
    first = runtime.run_cutedsl(request_100)
    current_device[0] = 1
    second = runtime.run_cutedsl(request_121)
    current_device[0] = 0
    third = runtime.run_cutedsl(request_100)

    assert (first, second, third) == ("datacenter", "sm121", "datacenter")
    assert created == [("datacenter", 0), ("sm121", 1)]
    assert set(module._cutedsl_runtime._CUTEDSL_RUNTIMES) == {(0, 100), (1, 121)}
