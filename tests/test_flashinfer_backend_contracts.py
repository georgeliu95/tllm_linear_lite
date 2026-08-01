# noqa: SIZE_OK -- one isolated optional-backend contract harness shares fakes.

from __future__ import annotations

import importlib.util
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
        self.transposed: _FakeTensor | None = None
        self.viewed: _FakeTensor | None = None

    def __add__(self, other: _FakeTensor) -> _FakeTensor:
        self.added.append(other)
        return self

    def numel(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result

    def view(self, shape: tuple[int, ...]) -> _FakeTensor:
        if self.viewed is None:
            self.viewed = _FakeTensor(shape)
        return self.viewed

    @property
    def T(self) -> _FakeTensor:
        if self.transposed is None:
            self.transposed = _FakeTensor(tuple(reversed(self.shape)))
        return self.transposed


def _load_nvfp4_gemm_module() -> tuple[ModuleType, _FakeDtype]:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    for name in tuple(sys.modules):
        if name.startswith("tllm_linear_lite.ops."):
            sys.modules.pop(name)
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
    sys.modules["torch"] = fake_torch
    sys.modules["tllm_linear_lite"] = fake_package

    module_path = package_root / "ops" / "gemm" / "nvfp4" / "api.py"
    spec = importlib.util.spec_from_file_location(
        "nvfp4_gemm_flashinfer_contracts_under_test",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake_bfloat16


def _load_flashinfer_adapter() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "flashinfer.py"
    )
    spec = importlib.util.spec_from_file_location(
        "flashinfer_gemm_contracts_under_test",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _request(
    operands: SimpleNamespace,
    output_dtype: _FakeDtype,
    bias: _FakeTensor | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        operands=operands,
        output_dtype=output_dtype,
        bias=bias,
    )


class FlashInferBackendContractTests(unittest.TestCase):
    def setUp(self) -> None:
        modules_patch = patch.dict(sys.modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)

    def test_explicit_flashinfer_delegates(self) -> None:
        module, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((64, 128))
        weight = _FakeTensor((256, 128))
        act_sf = _FakeTensor((512,))
        weight_sf = _FakeTensor((1024,))
        alpha = _FakeTensor((1,))
        bias = _FakeTensor((256,))
        expected = _FakeTensor((64, 256))

        with patch.object(
            module,
            "run_flashinfer",
            return_value=expected,
        ) as run_flashinfer:
            actual = module.nvfp4_gemm(
                act,
                weight,
                act_sf,
                weight_sf,
                alpha,
                output_dtype=bfloat16,
                bias=bias,
                backend="flashinfer",
            )

        self.assertIs(actual, expected)
        run_flashinfer.assert_called_once()
        request = run_flashinfer.call_args.args[0]
        operands = request.operands
        self.assertIs(operands.act_fp4, act)
        self.assertIs(operands.weight_fp4, weight)
        self.assertIs(operands.act_sf, act_sf)
        self.assertIs(operands.weight_sf, weight_sf)
        self.assertIs(operands.alpha, alpha)
        self.assertIs(request.output_dtype, bfloat16)
        self.assertIs(request.bias, bias)
        self.assertIn("flashinfer", module.NVFP4_GEMM_BACKENDS)

    def test_adapter_uses_compatible_nvfp4_layout(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        act = _FakeTensor((64, 128))
        weight = _FakeTensor((256, 128))
        act_sf = _FakeTensor((2048,))
        weight_sf = _FakeTensor((4096,))
        alpha = _FakeTensor((1,))
        bias = _FakeTensor((256,))
        out = _FakeTensor((64, 256))
        calls = []
        fake_flashinfer = ModuleType("flashinfer")

        def mm_fp4(*args, **kwargs):
            calls.append((args, kwargs))
            return out

        fake_flashinfer.mm_fp4 = mm_fp4
        with patch.dict(sys.modules, {"flashinfer": fake_flashinfer}):
            adapter = _load_flashinfer_adapter()
            operands = SimpleNamespace(
                act_fp4=act,
                weight_fp4=weight,
                act_sf=act_sf,
                weight_sf=weight_sf,
                alpha=alpha,
            )
            actual = adapter.run(_request(operands, bfloat16, bias))

        self.assertIs(actual, out)
        self.assertEqual(
            calls[0][0],
            (
                act,
                weight.T,
                act_sf.viewed,
                weight_sf.viewed.T,
                alpha,
            ),
        )
        self.assertEqual(act_sf.viewed.shape, (128, 16))
        self.assertEqual(weight_sf.viewed.shape, (256, 16))
        self.assertEqual(weight_sf.viewed.T.shape, (16, 256))
        self.assertEqual(
            calls[0][1],
            {
                "out_dtype": bfloat16,
                "block_size": 16,
                "use_8x4_sf_layout": False,
                "backend": "auto",
                "use_nvfp4": True,
            },
        )
        self.assertEqual(out.added, [bias])

    def test_adapter_rejects_invalid_scale_payload_before_launch(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        fake_flashinfer = ModuleType("flashinfer")
        launches = []

        def mm_fp4(*args, **kwargs):
            launches.append((args, kwargs))
            return _FakeTensor((64, 256))

        fake_flashinfer.mm_fp4 = mm_fp4
        with patch.dict(sys.modules, {"flashinfer": fake_flashinfer}):
            adapter = _load_flashinfer_adapter()
            operands = SimpleNamespace(
                act_fp4=_FakeTensor((64, 128)),
                weight_fp4=_FakeTensor((256, 128)),
                act_sf=_FakeTensor((2047,)),
                weight_sf=_FakeTensor((4096,)),
                alpha=_FakeTensor((1,)),
            )

            with self.assertRaisesRegex(
                adapter.FlashInferScaleLayoutError,
                r"act_sf has 2047 scale bytes",
            ):
                adapter.run(_request(operands, bfloat16))

        self.assertEqual(launches, [])

    def test_adapter_handles_padded_scale_columns(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        act_sf = _FakeTensor((2560,))
        weight_sf = _FakeTensor((2560,))
        fake_flashinfer = ModuleType("flashinfer")
        calls = []

        def mm_fp4(*args, **kwargs):
            calls.append((args, kwargs))
            return _FakeTensor((64, 128))

        fake_flashinfer.mm_fp4 = mm_fp4
        with patch.dict(sys.modules, {"flashinfer": fake_flashinfer}):
            adapter = _load_flashinfer_adapter()
            operands = SimpleNamespace(
                act_fp4=_FakeTensor((64, 144)),
                weight_fp4=_FakeTensor((128, 144)),
                act_sf=act_sf,
                weight_sf=weight_sf,
                alpha=_FakeTensor((1,)),
            )
            adapter.run(_request(operands, bfloat16))

        self.assertEqual(act_sf.viewed.shape, (128, 20))
        self.assertEqual(weight_sf.viewed.T.shape, (20, 128))
        self.assertEqual(len(calls), 1)

    def test_adapter_rejects_unaligned_k_before_launch(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        fake_flashinfer = ModuleType("flashinfer")
        launches = []

        def mm_fp4(*args, **kwargs):
            launches.append((args, kwargs))
            return _FakeTensor((64, 128))

        fake_flashinfer.mm_fp4 = mm_fp4
        with patch.dict(sys.modules, {"flashinfer": fake_flashinfer}):
            adapter = _load_flashinfer_adapter()
            operands = SimpleNamespace(
                act_fp4=_FakeTensor((64, 136)),
                weight_fp4=_FakeTensor((128, 136)),
                act_sf=_FakeTensor((2560,)),
                weight_sf=_FakeTensor((2560,)),
                alpha=_FakeTensor((1,)),
            )

            with self.assertRaisesRegex(
                adapter.FlashInferInputShapeError,
                r"K=272",
            ):
                adapter.run(_request(operands, bfloat16))

        self.assertEqual(launches, [])

    def test_adapter_rejects_float32_output_before_launch(self) -> None:
        _load_nvfp4_gemm_module()
        fake_torch = sys.modules["torch"]
        fake_flashinfer = ModuleType("flashinfer")
        launches = []

        def mm_fp4(*args, **kwargs):
            launches.append((args, kwargs))
            return _FakeTensor((64, 256))

        fake_flashinfer.mm_fp4 = mm_fp4
        with patch.dict(sys.modules, {"flashinfer": fake_flashinfer}):
            adapter = _load_flashinfer_adapter()
            operands = SimpleNamespace(
                act_fp4=_FakeTensor((64, 128)),
                weight_fp4=_FakeTensor((256, 128)),
                act_sf=_FakeTensor((512,)),
                weight_sf=_FakeTensor((1024,)),
                alpha=_FakeTensor((1,)),
            )

            with self.assertRaises(adapter.FlashInferOutputDtypeError):
                adapter.run(_request(operands, fake_torch.float32))

        self.assertEqual(launches, [])

    def test_adapter_reports_missing_optional_dependency(self) -> None:
        _, bfloat16 = _load_nvfp4_gemm_module()
        adapter = _load_flashinfer_adapter()
        operands = SimpleNamespace(
            act_fp4=_FakeTensor((64, 128)),
            weight_fp4=_FakeTensor((256, 128)),
            act_sf=_FakeTensor((512,)),
            weight_sf=_FakeTensor((1024,)),
            alpha=_FakeTensor((1,)),
        )

        with (
            patch.dict(sys.modules, {"flashinfer": None}),
            self.assertRaises(adapter.FlashInferUnavailableError),
        ):
            adapter.run(_request(operands, bfloat16))


if __name__ == "__main__":
    unittest.main()
