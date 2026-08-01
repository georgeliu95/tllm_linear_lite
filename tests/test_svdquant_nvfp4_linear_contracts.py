from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType

try:
    import torch as _torch  # noqa: F401
except ModuleNotFoundError as error:
    _TORCH_IMPORT_ERROR: ModuleNotFoundError | None = error
else:
    _TORCH_IMPORT_ERROR = None


def _load_linear_module() -> ModuleType:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    module_path = package_root / "layers" / "linear" / "svdquant_nvfp4_linear.py"
    spec = importlib.util.spec_from_file_location(
        "tllm_linear_lite.layers.linear.svdquant_nvfp4_linear_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module_names = ("tllm_linear_lite", spec.name)
    previous_modules = {name: sys.modules.get(name) for name in module_names}
    try:
        sys.modules["tllm_linear_lite"] = fake_package
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        for name, previous in previous_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


if _TORCH_IMPORT_ERROR is None:
    _MODULE = _load_linear_module()
    InputFeatureAlignmentError = _MODULE.InputFeatureAlignmentError
    OutputFeatureAlignmentError = _MODULE.OutputFeatureAlignmentError
    SVDQuantNVFP4Linear = _MODULE.SVDQuantNVFP4Linear
else:
    InputFeatureAlignmentError = None
    OutputFeatureAlignmentError = None
    SVDQuantNVFP4Linear = None


@unittest.skipIf(
    _TORCH_IMPORT_ERROR is not None,
    f"PyTorch is required for SVDQuant layer contracts: {_TORCH_IMPORT_ERROR}",
)
class SVDQuantNVFP4LinearContractTests(unittest.TestCase):
    def test_constructor_rejects_shape_with_partial_input_tile(self) -> None:
        # Given a shape accepted by the packer but not by the fused main loop.
        input_features = 272

        # When / Then construction fails before quantization or JIT.
        with self.assertRaises(InputFeatureAlignmentError):
            SVDQuantNVFP4Linear(input_features, 256, rank=32)

    def test_constructor_rejects_shape_with_partial_output_tile(self) -> None:
        # Given a shape whose output tail is unsupported by the fused main loop.
        output_features = 192

        # When / Then construction fails before quantization or JIT.
        with self.assertRaises(OutputFeatureAlignmentError):
            SVDQuantNVFP4Linear(512, output_features, rank=32)

    def test_state_dict_load_synchronizes_rank(self) -> None:
        # Given a rank-64 checkpoint and a rank-32 destination module.
        source = SVDQuantNVFP4Linear(512, 256, rank=64)
        destination = SVDQuantNVFP4Linear(512, 256, rank=32)

        # When the checkpoint is loaded.
        destination.load_state_dict(source.state_dict())

        # Then runtime metadata agrees with the loaded factors.
        self.assertEqual(destination.rank, 64)
        self.assertEqual(destination.lora_down.shape, (64, 512))
        self.assertEqual(destination.lora_up.shape, (256, 64))

    def test_state_dict_roundtrip_preserves_pre_quant_scale_mode(self) -> None:
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                # Given a checkpoint with an explicit pre-quantization mode.
                source = SVDQuantNVFP4Linear(512, 256, rank=32)
                source.pre_quant_scale_enabled.fill_(enabled)
                source._use_pre_quant_scale = enabled
                destination = SVDQuantNVFP4Linear(512, 256, rank=32)

                # When the checkpoint is loaded.
                destination.load_state_dict(source.state_dict())

                # Then the host runtime mode is restored exactly.
                self.assertIs(destination._use_pre_quant_scale, enabled)

    def test_legacy_state_dict_derives_pre_quant_scale_mode(self) -> None:
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                # Given a version-1 checkpoint with no explicit mode buffer.
                source = SVDQuantNVFP4Linear(512, 256, rank=32)
                if enabled:
                    source.inv_smooth[0] = 0.5
                state_dict = source.state_dict()
                del state_dict["pre_quant_scale_enabled"]
                destination = SVDQuantNVFP4Linear(512, 256, rank=32)

                # When the legacy checkpoint is loaded strictly.
                destination.load_state_dict(state_dict)

                # Then the mode is recovered from the smoothing tensor.
                self.assertIs(destination._use_pre_quant_scale, enabled)

    def test_state_dict_load_rejects_different_feature_shape(self) -> None:
        # Given checkpoints and modules with different contraction dimensions.
        source = SVDQuantNVFP4Linear(512, 256, rank=32)
        destination = SVDQuantNVFP4Linear(768, 256, rank=32)

        # When / Then loading rejects the incompatible functional shape.
        with self.assertRaisesRegex(RuntimeError, "in_features"):
            destination.load_state_dict(source.state_dict())

    def test_failed_partial_lora_load_does_not_change_runtime_rank(self) -> None:
        # Given an incomplete rank-64 checkpoint and a rank-32 destination.
        source = SVDQuantNVFP4Linear(512, 256, rank=64)
        state_dict = source.state_dict()
        del state_dict["lora_up"]
        destination = SVDQuantNVFP4Linear(512, 256, rank=32)

        # When the malformed checkpoint is rejected.
        with self.assertRaisesRegex(RuntimeError, "lora_down and lora_up"):
            destination.load_state_dict(state_dict)

        # Then the destination's runtime metadata and factors remain coherent.
        self.assertEqual(destination.rank, 32)
        self.assertEqual(destination.lora_down.shape, (32, 512))


if __name__ == "__main__":
    unittest.main()
