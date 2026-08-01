from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class _LaunchFailure(RuntimeError):
    def __str__(self) -> str:
        return "launch failed"


def _load_tuner_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "cutedsl"
        / "tuner.py"
    )
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.cuda = SimpleNamespace()
    spec = importlib.util.spec_from_file_location(
        "cutedsl_tuner_contracts_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"torch": fake_torch, spec.name: module}):
        spec.loader.exec_module(module)
    return module


class CuteDSLTunerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_tuner_module()

    def test_empty_tactic_set_returns_no_selection(self) -> None:
        # Given an empty tactic set.
        tuner = self.module.SimpleTuner(warmup=1, repeat=1)

        # When selection runs.
        selected = tuner.choose_best((128, 256, 512), [], lambda _tactic: None)

        # Then no tactic is fabricated or cached.
        self.assertIsNone(selected)
        self.assertEqual(tuner._cache, {})

    def test_all_failed_tactics_return_no_selection(self) -> None:
        # Given tactics whose launches all fail.
        tuner = self.module.SimpleTuner(warmup=1, repeat=1)

        def fail(_tactic: str) -> None:
            raise _LaunchFailure

        # When selection runs.
        selected = tuner.choose_best(
            (128, 256, 512),
            ["first", "second"],
            fail,
        )

        # Then the first failed tactic is not cached as a winner.
        self.assertIsNone(selected)
        self.assertEqual(tuner._cache, {})


if __name__ == "__main__":
    unittest.main()
