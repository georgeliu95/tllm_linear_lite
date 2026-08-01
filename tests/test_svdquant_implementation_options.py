from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


def _load_factory_module() -> ModuleType:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_nn = ModuleType("torch.nn")
    fake_nn.Module = type("Module", (), {})
    fake_nn.Linear = type("Linear", (), {})
    fake_torch.nn = fake_nn

    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_fp8 = ModuleType(
        "tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear"
    )
    fake_fp8.SVDQuantFP8BlockScaleLinear = type(
        "SVDQuantFP8BlockScaleLinear",
        (),
        {"from_linear": classmethod(lambda cls, *_args, **_kwargs: cls())},
    )
    fake_fp8.convert_to_svdquant_fp8 = lambda model, **_kwargs: model
    fake_nvfp4 = ModuleType("tllm_linear_lite.layers.linear.svdquant_nvfp4_linear")
    fake_nvfp4.SVDQuantNVFP4Linear = type(
        "SVDQuantNVFP4Linear",
        (),
        {"from_linear": classmethod(lambda cls, *_args, **_kwargs: cls())},
    )
    fake_nvfp4.convert_to_svdquant_nvfp4 = lambda model, **_kwargs: model

    module_path = package_root / "layers" / "linear" / "svdquant_linear.py"
    spec = importlib.util.spec_from_file_location(
        "svdquant_implementation_options_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    injected = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "tllm_linear_lite": fake_package,
        "tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear": fake_fp8,
        "tllm_linear_lite.layers.linear.svdquant_nvfp4_linear": fake_nvfp4,
        spec.name: module,
    }
    with patch.dict(sys.modules, injected):
        spec.loader.exec_module(module)
    return module


class SVDQuantImplementationOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_factory_module()

    def test_fp8_factory_rejects_nvfp4_only_option(self) -> None:
        # Given the FP8 implementation with a non-default NVFP4 option.
        with self.assertRaises(
            self.module.SVDQuantImplementationOptionError,
        ) as raised:
            # When factory dispatch occurs.
            self.module.SVDQuantLinear.from_linear(
                object(),
                implementation="fp8_blockscale",
                gscale_x=1.0,
            )

        # Then the ignored option is named explicitly.
        self.assertEqual(raised.exception.options, ("gscale_x",))

    def test_nvfp4_factory_rejects_fp8_only_option(self) -> None:
        # Given the NVFP4 implementation with a non-default FP8 option.
        with self.assertRaises(
            self.module.SVDQuantImplementationOptionError,
        ) as raised:
            # When factory dispatch occurs.
            self.module.SVDQuantLinear.from_linear(
                object(),
                implementation="nvfp4_fused",
                gemm_backend="cutlass",
            )

        # Then the ignored option is named explicitly.
        self.assertEqual(raised.exception.options, ("gemm_backend",))

    def test_fp8_conversion_rejects_nvfp4_only_option(self) -> None:
        # Given the FP8 conversion path with NVFP4 calibration metadata.
        with self.assertRaises(self.module.SVDQuantImplementationOptionError):
            # When conversion dispatch occurs.
            self.module.convert_to_svdquant(
                object(),
                implementation="fp8_blockscale",
                activation_amaxes={"layer": 1.0},
            )

        # Then conversion does not silently discard the metadata.

    def test_nvfp4_conversion_rejects_fp8_only_option(self) -> None:
        # Given the NVFP4 conversion path with an FP8 scaling flag.
        with self.assertRaises(self.module.SVDQuantImplementationOptionError):
            # When conversion dispatch occurs.
            self.module.convert_to_svdquant(
                object(),
                implementation="nvfp4_fused",
                use_ue8m0=True,
            )

        # Then conversion does not silently discard the flag.


if __name__ == "__main__":
    unittest.main()
