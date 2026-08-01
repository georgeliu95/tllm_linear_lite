from __future__ import annotations

import importlib.util
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


@dataclass(frozen=True, slots=True)
class _FakeShape:
    m: int
    n: int
    k: int


@dataclass(frozen=True, slots=True)
class _FakeOperands:
    act_fp4: str = "act"
    weight_fp4: str = "weight"
    act_sf: str = "act_sf"
    weight_sf: str = "weight_sf"
    alpha: str = "alpha"


def _load_runtime_module() -> ModuleType:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.cuda = SimpleNamespace()
    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_gemm_types = ModuleType("tllm_linear_lite.ops.gemm.types")
    fake_gemm_types.Nvfp4GemmOperands = _FakeOperands
    fake_gemm_types.Nvfp4GemmShape = _FakeShape
    module_path = (
        package_root
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "cutedsl"
        / "runtime.py"
    )
    spec = importlib.util.spec_from_file_location(
        "nvfp4_cutedsl_runtime_contracts_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    injected = {
        "torch": fake_torch,
        "tllm_linear_lite": fake_package,
        "tllm_linear_lite.ops.gemm.types": fake_gemm_types,
        spec.name: module,
    }
    with patch.dict(sys.modules, injected):
        spec.loader.exec_module(module)
    return module


class Nvfp4CuteDSLRuntimeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_runtime_module()

    def test_all_failed_tactics_raise_the_public_typed_error(self) -> None:
        # Given a valid tactic list for which the tuner found no launchable tactic.
        runner = SimpleNamespace(
            get_valid_tactics=lambda *_shape: ["candidate"],
            run=lambda *_args: "unexpected launch",
        )
        tuner = SimpleNamespace(
            choose_best=lambda *_args: None,
        )
        runtime = self.module._TunedRuntime(runner=runner, tuner=tuner)
        shape = _FakeShape(128, 256, 512)
        request = self.module.Nvfp4CuteDslRequest(
            operands=_FakeOperands(),
            shape=shape,
            sm_version=100,
        )

        # When / Then the failure crosses the public runtime boundary explicitly.
        with self.assertRaises(self.module.Nvfp4CuteDslTacticError) as raised:
            runtime.run(request)
        self.assertEqual(raised.exception.shape, shape)


if __name__ == "__main__":
    unittest.main()
