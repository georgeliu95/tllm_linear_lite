from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).parents[1]
    / "tllm_linear_lite"
    / "ops"
    / "fused"
    / "svdquant_nvfp4"
    / "errors.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "svdquant_nvfp4_errors_under_test",
    _MODULE_PATH,
)
assert _SPEC is not None
assert _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

ActivationShapeError = _MODULE.ActivationShapeError
InputFeatureAlignmentError = _MODULE.InputFeatureAlignmentError
OutputFeatureAlignmentError = _MODULE.OutputFeatureAlignmentError
UnsupportedRankError = _MODULE.UnsupportedRankError
UnsupportedTwoCtaShapeError = _MODULE.UnsupportedTwoCtaShapeError


class SVDQuantNVFP4ErrorTests(unittest.TestCase):
    def test_supported_shape_contract_accepts_the_runtime_tiles(self) -> None:
        # Given
        input_features = 512
        output_features = 256
        rank = 32

        # When
        _MODULE.validate_svdquant_nvfp4_shape(
            input_features,
            output_features,
            rank,
        )

        # Then no exception is raised.

    def test_supported_shape_contract_rejects_a_partial_input_tile(self) -> None:
        # Given
        input_features = 272

        # When
        with self.assertRaises(InputFeatureAlignmentError):
            _MODULE.validate_svdquant_nvfp4_shape(input_features, 256, 32)

        # Then the typed alignment error crosses the shared host boundary.

    def test_supported_shape_contract_rejects_a_partial_output_tile(self) -> None:
        # Given
        output_features = 192

        # When
        with self.assertRaises(OutputFeatureAlignmentError):
            _MODULE.validate_svdquant_nvfp4_shape(512, output_features, 32)

        # Then the typed alignment error crosses the shared host boundary.

    def test_two_cta_error_preserves_value_error_contract(self) -> None:
        # Given
        error = UnsupportedTwoCtaShapeError(
            tokens=7800,
            input_features=1536,
            output_features=1536,
        )

        # When
        message = str(error)

        # Then
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            message,
            "use_2cta=True requires the wide-O 2-CTA preconditions "
            "(O/I>=8 and M%%256==0); "
            "got M=7800 I=1536 O=1536 (O/I=1.00).",
        )
        self.assertEqual(error.args, (message,))

    def test_input_alignment_error_reports_the_required_tile(self) -> None:
        # Given
        error = InputFeatureAlignmentError(
            input_features=1600,
            tile_size=256,
        )

        # When
        message = str(error)

        # Then
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            message,
            "svdquant-nvfp4: I (contraction) must be a multiple of 256, "
            "got I=1600; the NVFP4 main K-loop has no K-tail predication "
            "(only the M-tail is handled).",
        )
        self.assertEqual(error.args, (message,))

    def test_output_alignment_error_reports_the_required_tile(self) -> None:
        # Given
        error = OutputFeatureAlignmentError(
            output_features=1500,
            tile_size=128,
        )

        # When
        message = str(error)

        # Then
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            message,
            "svdquant-nvfp4: O (output) must be a multiple of 128, "
            "got O=1500; an O-tail needs operand padding (out of scope) -- "
            "only the M-tail is handled.",
        )
        self.assertEqual(error.args, (message,))

    def test_rank_error_reports_the_supported_ranks(self) -> None:
        # Given
        error = UnsupportedRankError(
            rank=16,
            supported_ranks=(32, 64),
        )

        # When
        message = str(error)

        # Then
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            message,
            "svdquant-nvfp4: rank r must be one of (32, 64), got r=16 "
            "(r=0 disables the low-rank branch upstream).",
        )
        self.assertEqual(error.args, (message,))

    def test_activation_error_reports_shape_and_device(self) -> None:
        # Given
        error = ActivationShapeError(
            expected_shape=(7800, 1536),
            actual_shape=(7799, 1536),
            device="cuda:0",
        )

        # When
        message = str(error)

        # Then
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            message,
            "mm_fp4_svdquant: activation must be a CUDA [7800, 1536] "
            "tensor, got (7799, 1536) on cuda:0 "
            "(caller reshapes to [M, I] first)",
        )
        self.assertEqual(error.args, (message,))


if __name__ == "__main__":
    unittest.main()
