from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


def _load_quantization_policy() -> ModuleType:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.uint8 = object()
    fake_torch.float32 = object()

    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_amax = ModuleType("tllm_linear_lite.ops.amax")
    fake_amax.cuda_prologue = lambda *args, **kwargs: None
    fake_quantize = ModuleType("tllm_linear_lite.ops.quantize")
    fake_quantize._FOUROVERSIX_QUANT_RANGE = 1536.0
    fake_quantize._SCALE_RULE_MAP = {
        "static_6": 0,
        "mse": 1,
        "mae": 2,
        "abs_max": 3,
    }
    fake_quantize._TLLM_QUANT_RANGE = 2688.0
    fake_quantize.fp4_quantize = lambda *args, **kwargs: None

    module_name = "nvfp4_linear_quantization_policy_under_test"
    module_path = package_root / "ops" / "quantize" / "nvfp4.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {module_path}")

    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "tllm_linear_lite": fake_package,
            "tllm_linear_lite.ops.amax": fake_amax,
            "tllm_linear_lite.ops.quantize": fake_quantize,
        },
    ):
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module


_POLICY = _load_quantization_policy()


class _ScaleRule:
    def max_allowed_e2m1_value(self) -> float:
        return 6.0

    def max_allowed_e4m3_value(self) -> float:
        return 256.0


class _Config:
    scale_rule = _ScaleRule()


class Nvfp4LinearQuantizationPolicyTests(unittest.TestCase):
    def test_tllm_static_rule_uses_full_nvfp4_range(self) -> None:
        actual = _POLICY.compute_nvfp4_quant_range(
            "tllm",
            None,
            "static_6",
        )

        self.assertEqual(actual, 2688.0)

    def test_tllm_adaptive_rule_uses_reduced_range(self) -> None:
        actual = _POLICY.compute_nvfp4_quant_range(
            "tllm",
            None,
            "mse",
        )

        self.assertEqual(actual, 1536.0)

    def test_fouroversix_range_comes_from_config(self) -> None:
        actual = _POLICY.compute_nvfp4_quant_range(
            "fouroversix",
            _Config(),
        )

        self.assertEqual(actual, 1536.0)

    def test_fouroversix_requires_resolved_config(self) -> None:
        with self.assertRaises(_POLICY.QuantizationConfigMissingError):
            _POLICY.compute_nvfp4_quant_range(
                "fouroversix",
                None,
            )


if __name__ == "__main__":
    unittest.main()
