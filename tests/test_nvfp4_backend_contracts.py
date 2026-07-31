from __future__ import annotations

import importlib.util
import inspect
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class ModuleLoadError(ImportError):
    """A source module could not be loaded for an isolated contract test."""


class _FakeDtype:
    pass


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.added: list[_FakeTensor] = []

    def __add__(self, other: _FakeTensor) -> _FakeTensor:
        self.added.append(other)
        return self

def _load_nvfp4_gemm_module() -> tuple[ModuleType, _FakeDtype]:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_bfloat16 = _FakeDtype()
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.dtype = _FakeDtype
    fake_torch.float16 = _FakeDtype()
    fake_torch.bfloat16 = fake_bfloat16
    fake_torch.float32 = _FakeDtype()
    fake_torch.cuda = SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda _device: SimpleNamespace(major=10, minor=0),
    )
    fake_torch.ops = SimpleNamespace(tllm_linear_lite=SimpleNamespace())

    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_cutedsl = ModuleType("tllm_linear_lite.cutedsl")
    fake_cutedsl.__path__ = [str(package_root / "cutedsl")]
    fake_cutedsl.IS_CUTLASS_DSL_AVAILABLE = False
    sys.modules["torch"] = fake_torch
    sys.modules["tllm_linear_lite"] = fake_package
    sys.modules["tllm_linear_lite.cutedsl"] = fake_cutedsl
    sys.modules.pop("tllm_linear_lite.nvfp4_autotune", None)
    sys.modules.pop("tllm_linear_lite.nvfp4_cutedsl_runtime", None)

    module_path = package_root / "nvfp4_gemm.py"
    spec = importlib.util.spec_from_file_location(
        "nvfp4_gemm_backend_contracts_under_test",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake_bfloat16


def _load_trtllm_gen_adapter() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "trtllm_gen_gemm.py"
    )
    spec = importlib.util.spec_from_file_location(
        "trtllm_gen_gemm_contracts_under_test",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Nvfp4BackendContractTests(unittest.TestCase):
    def test_heuristic_is_the_default_backend_name(self) -> None:
        # Given
        module, _bfloat16 = _load_nvfp4_gemm_module()

        # When
        default_backend = inspect.signature(
            module.nvfp4_gemm,
        ).parameters["backend"].default

        # Then
        self.assertEqual(default_backend, "heuristic")
        self.assertIn("heuristic", module._BACKENDS)

    def test_explicit_heuristic_runs_the_static_policy(self) -> None:
        # Given
        module, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((64, 128))
        weight = _FakeTensor((128, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))
        expected = _FakeTensor((64, 128))
        module.torch.ops.tllm_linear_lite.cutlass_fp4_gemm = (
            lambda *_args: expected
        )

        # When
        actual = module.nvfp4_gemm(
            act,
            weight,
            act_sf,
            weight_sf,
            alpha,
            output_dtype=bfloat16,
            backend="heuristic",
        )

        # Then
        self.assertIs(actual, expected)

    def test_auto_is_rejected(self) -> None:
        # Given
        module, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((64, 128))
        weight = _FakeTensor((128, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))

        # When
        with self.assertRaises(
            module.Nvfp4BackendSelectionError,
        ) as raised:
            module.nvfp4_gemm(
                act,
                weight,
                act_sf,
                weight_sf,
                alpha,
                output_dtype=bfloat16,
                backend="auto",
            )

        # Then
        self.assertEqual(raised.exception.backend, "auto")
        self.assertNotIn("auto", raised.exception.available)

    def test_autotune_delegates_to_the_selected_backend(self) -> None:
        # Given
        module, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((64, 128))
        weight = _FakeTensor((128, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))
        expected = _FakeTensor((64, 128))
        module.torch.ops.tllm_linear_lite.cublaslt_fp4_gemm = (
            lambda *_args: expected
        )
        selection = SimpleNamespace(backend="cublaslt")

        # When
        with patch.object(
            module,
            "autotune_nvfp4_backend",
            return_value=selection,
        ) as autotune:
            actual = module.nvfp4_gemm(
                act,
                weight,
                act_sf,
                weight_sf,
                alpha,
                output_dtype=bfloat16,
                backend="autotune",
            )

        # Then
        self.assertIs(actual, expected)
        autotune.assert_called_once()
        key, _runner = autotune.call_args.args
        self.assertEqual(
            (key.shape.m, key.shape.n, key.shape.k),
            (64, 128, 256),
        )
        self.assertEqual(key.output_dtype, "bfloat16")
        self.assertIn("autotune", module._BACKENDS)

    def test_explicit_trtllm_gen_delegates(self) -> None:
        module, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((128, 128))
        weight = _FakeTensor((256, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))
        bias = _FakeTensor((256,))
        expected = _FakeTensor((128, 256))

        with patch.object(
            module,
            "trtllm_gen_nvfp4_gemm",
            return_value=expected,
        ) as run_trtllm_gen:
            actual = module.nvfp4_gemm(
                act,
                weight,
                act_sf,
                weight_sf,
                alpha,
                output_dtype=bfloat16,
                bias=bias,
                backend="trtllm_gen",
            )

        self.assertIs(actual, expected)
        run_trtllm_gen.assert_called_once()
        operands, actual_dtype, actual_bias = (
            run_trtllm_gen.call_args.args
        )
        self.assertIs(operands.act_fp4, act)
        self.assertIs(operands.weight_fp4, weight)
        self.assertIs(operands.act_sf, act_sf)
        self.assertIs(operands.weight_sf, weight_sf)
        self.assertIs(operands.alpha, alpha)
        self.assertIs(actual_dtype, bfloat16)
        self.assertIs(actual_bias, bias)
        self.assertIn("trtllm_gen", module._BACKENDS)

    def test_trtllm_gen_adapter_calls_op_and_adds_bias_once(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        fake_torch = sys.modules["torch"]
        act = _FakeTensor((128, 128))
        weight = _FakeTensor((256, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))
        bias = _FakeTensor((256,))
        out = _FakeTensor((128, 256))
        calls: list[tuple[_FakeTensor | _FakeDtype, ...]] = []

        def trtllm_gen_fp4_gemm(
            *args: _FakeTensor | _FakeDtype,
        ) -> _FakeTensor:
            calls.append(args)
            return out

        fake_torch.ops.tllm_linear_lite.trtllm_gen_fp4_gemm = (
            trtllm_gen_fp4_gemm
        )
        adapter = _load_trtllm_gen_adapter()
        operands = adapter.Nvfp4GemmOperands(
            act_fp4=act,
            weight_fp4=weight,
            act_sf=act_sf,
            weight_sf=weight_sf,
            alpha=alpha,
        )

        actual = adapter.trtllm_gen_nvfp4_gemm(
            operands,
            bfloat16,
            bias,
        )

        self.assertIs(actual, out)
        self.assertEqual(
            calls,
            [(act, weight, act_sf, weight_sf, alpha, bfloat16)],
        )
        self.assertEqual(out.added, [bias])

if __name__ == "__main__":
    unittest.main()
