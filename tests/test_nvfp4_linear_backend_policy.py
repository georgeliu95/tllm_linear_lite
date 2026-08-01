from __future__ import annotations

import importlib.util
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


class _FakeDtype:
    pass


@dataclass(frozen=True, slots=True)
class _FakeShape:
    m: int
    n: int
    k: int


def _load_selection_module() -> tuple[ModuleType, _FakeDtype]:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    bfloat16 = _FakeDtype()
    fake_torch = ModuleType("torch")
    fake_torch.dtype = _FakeDtype
    fake_torch.bfloat16 = bfloat16

    fake_types = ModuleType("tllm_linear_lite.ops.gemm.types")
    fake_types.Nvfp4GemmShape = _FakeShape

    fake_cuda_core = ModuleType(
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cuda_core"
    )
    fake_cuda_core.supports = lambda shape: (
        shape.m <= 16 and shape.n % 2 == 0 and shape.k % 16 == 0
    )

    fake_cutlass = ModuleType(
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutlass"
    )
    fake_cutlass.supports = lambda shape: (
        shape.k % 32 == 0 and shape.n % 32 == 0
    )

    fake_cutedsl = ModuleType(
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl"
    )
    fake_cutedsl.supports = lambda shape, dtype, sm, *, available: (
        available
        and dtype is bfloat16
        and shape.k % 32 == 0
        and sm in {100, 103, 120, 121}
    )

    module_path = package_root / "ops" / "gemm" / "nvfp4" / "selection.py"
    spec = importlib.util.spec_from_file_location(
        "nvfp4_linear_backend_policy_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    injected = {
        "torch": fake_torch,
        "tllm_linear_lite.ops.gemm.types": fake_types,
        fake_cuda_core.__name__: fake_cuda_core,
        fake_cutlass.__name__: fake_cutlass,
        fake_cutedsl.__name__: fake_cutedsl,
        spec.name: module,
    }
    with patch.dict(sys.modules, injected):
        spec.loader.exec_module(module)
    return module, bfloat16


class Nvfp4LinearBackendPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module, cls.bfloat16 = _load_selection_module()

    def _request(
        self,
        backend: str,
        *,
        m: int = 64,
        n: int = 4096,
        k: int = 4096,
        cutedsl_available: bool = True,
        cutedsl_automatic: bool = True,
    ):
        return self.module.Nvfp4GemmSelectionRequest(
            requested_backend=backend,
            shape=_FakeShape(m=m, n=n, k=k),
            output_dtype=self.bfloat16,
            cutedsl_available=cutedsl_available,
            cutedsl_automatic=cutedsl_automatic,
            sm_version=100,
            allow_cuda_core=False,
        )

    def test_explicit_external_backend_is_preserved_when_requested(self) -> None:
        resolved = tuple(
            self.module.resolve_nvfp4_gemm_backend(self._request(backend))
            for backend in ("trtllm_gen", "flashinfer", "autotune")
        )
        self.assertEqual(resolved, ("trtllm_gen", "flashinfer", "autotune"))

    def test_cutedsl_is_selected_when_heuristic_is_eligible(self) -> None:
        resolved = self.module.resolve_nvfp4_gemm_backend(
            self._request("heuristic")
        )
        self.assertEqual(resolved, "cutedsl")

    def test_cutlass_is_selected_when_cutedsl_is_not_automatic(self) -> None:
        resolved = self.module.resolve_nvfp4_gemm_backend(
            self._request("heuristic", cutedsl_automatic=False)
        )
        self.assertEqual(resolved, "cutlass")

    def test_cublaslt_handles_ragged_shape(self) -> None:
        resolved = self.module.resolve_nvfp4_gemm_backend(
            self._request(
                "heuristic",
                n=4095,
                k=4095,
                cutedsl_available=False,
                cutedsl_automatic=False,
            )
        )
        self.assertEqual(resolved, "cublaslt")

    def test_linear_policy_excludes_cuda_core_for_swizzled_scales(self) -> None:
        resolved = self.module.resolve_nvfp4_gemm_backend(
            self._request(
                "heuristic",
                m=1,
                cutedsl_available=False,
                cutedsl_automatic=False,
            )
        )
        self.assertEqual(resolved, "cutlass")


if __name__ == "__main__":
    unittest.main()
