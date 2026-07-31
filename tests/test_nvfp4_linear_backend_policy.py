from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).parents[1]
    / "tllm_linear_lite"
    / "nvfp4_linear_backend.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "nvfp4_linear_backend_policy_under_test",
    _MODULE_PATH,
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load module spec from {_MODULE_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

Nvfp4LinearBackendRequest = _MODULE.Nvfp4LinearBackendRequest
VALID_NVFP4_LINEAR_GEMM_BACKENDS = (
    _MODULE.VALID_NVFP4_LINEAR_GEMM_BACKENDS
)
resolve_nvfp4_linear_backend = _MODULE.resolve_nvfp4_linear_backend


class Nvfp4LinearBackendPolicyTests(unittest.TestCase):
    def test_explicit_external_backend_is_preserved_when_requested(self) -> None:
        # Given
        requests = (
            Nvfp4LinearBackendRequest("trtllm_gen", 4096, 4096, True),
            Nvfp4LinearBackendRequest("flashinfer", 4096, 4096, True),
            Nvfp4LinearBackendRequest("autotune", 4096, 4096, True),
        )

        # When
        resolved = tuple(
            resolve_nvfp4_linear_backend(
                request,
                cutedsl_available=True,
                blackwell_sm=True,
            )
            for request in requests
        )

        # Then
        self.assertEqual(
            resolved,
            ("trtllm_gen", "flashinfer", "autotune"),
        )
        self.assertIn("trtllm_gen", VALID_NVFP4_LINEAR_GEMM_BACKENDS)
        self.assertIn("flashinfer", VALID_NVFP4_LINEAR_GEMM_BACKENDS)
        self.assertIn("autotune", VALID_NVFP4_LINEAR_GEMM_BACKENDS)
        self.assertIn("heuristic", VALID_NVFP4_LINEAR_GEMM_BACKENDS)
        self.assertNotIn("auto", VALID_NVFP4_LINEAR_GEMM_BACKENDS)

    def test_cutedsl_is_selected_when_heuristic_is_eligible(self) -> None:
        # Given
        request = Nvfp4LinearBackendRequest("heuristic", 4096, 4096, True)

        # When
        resolved = resolve_nvfp4_linear_backend(
            request,
            cutedsl_available=True,
            blackwell_sm=True,
        )

        # Then
        self.assertEqual(resolved, "cutedsl")

    def test_cutlass_is_selected_when_heuristic_cutedsl_is_ineligible(
        self,
    ) -> None:
        # Given
        request = Nvfp4LinearBackendRequest("heuristic", 4096, 4096, True)

        # When
        resolved = resolve_nvfp4_linear_backend(
            request,
            cutedsl_available=False,
            blackwell_sm=True,
        )

        # Then
        self.assertEqual(resolved, "cutlass")

    def test_cublaslt_is_selected_when_heuristic_shape_is_ragged(self) -> None:
        # Given
        request = Nvfp4LinearBackendRequest("heuristic", 65, 48, True)

        # When
        resolved = resolve_nvfp4_linear_backend(
            request,
            cutedsl_available=True,
            blackwell_sm=True,
        )

        # Then
        self.assertEqual(resolved, "cublaslt")

if __name__ == "__main__":
    unittest.main()
