"""Contracts for the public Python package layout."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tllm_linear_lite"


class PythonPackageArchitectureTests(unittest.TestCase):
    def test_layers_contain_concrete_class_modules(self) -> None:
        linear = PACKAGE / "layers" / "linear"
        elementwise = PACKAGE / "layers" / "elementwise"

        self.assertTrue((linear / "fp8_blockscale_dynamic_linear.py").is_file())
        self.assertTrue((linear / "nvfp4_dynamic_linear.py").is_file())
        self.assertTrue((linear / "svdquant_linear.py").is_file())
        self.assertTrue((linear / "svdquant_fp8_blockscale_linear.py").is_file())
        self.assertTrue((linear / "svdquant_nvfp4_linear.py").is_file())
        self.assertFalse((linear / "svdquant").exists())
        self.assertTrue((elementwise / "wan_qk_rope.py").is_file())

    def test_nvfp4_gemm_backends_share_one_namespace(self) -> None:
        backends = PACKAGE / "ops" / "gemm" / "nvfp4" / "backends"
        for module in (
            "cublaslt.py",
            "cuda_core.py",
            "cutlass.py",
            "flashinfer.py",
            "trtllm_gen.py",
        ):
            with self.subTest(module=module):
                module_path = backends / module
                self.assertTrue(module_path.is_file())
                self.assertIn(
                    "def run(",
                    module_path.read_text(encoding="utf-8"),
                )
        cutedsl_init = backends / "cutedsl" / "__init__.py"
        self.assertTrue(cutedsl_init.is_file())
        self.assertIn("def run(", cutedsl_init.read_text(encoding="utf-8"))

    def test_primitives_and_fused_executor_live_under_ops(self) -> None:
        ops = PACKAGE / "ops"
        self.assertTrue((ops / "amax" / "cuda.py").is_file())
        self.assertTrue((ops / "quantize" / "nvfp4.py").is_file())
        self.assertTrue((ops / "decomposition" / "svdquant.py").is_file())
        self.assertTrue((ops / "elementwise" / "wan_qk_rope.py").is_file())
        self.assertTrue(
            (ops / "fused" / "svdquant_nvfp4" / "cutedsl" / "runtime.py").is_file()
        )

    def test_removed_root_modules_do_not_return(self) -> None:
        for relative_path in (
            "amax",
            "cutedsl",
            "quantize",
            "flashinfer_gemm.py",
            "fp8_blockscale_gemm.py",
            "fp8_blockscale_linear.py",
            "nvfp4_gemm.py",
            "nvfp4_linear.py",
            "svdquant.py",
            "svdquant_linear.py",
            "svdquant_nvfp4_linear.py",
            "trtllm_gen_gemm.py",
            "wan_qk_rope.py",
        ):
            with self.subTest(relative_path=relative_path):
                self.assertFalse((PACKAGE / relative_path).exists())

    def test_setup_discovers_nested_packages(self) -> None:
        setup_source = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("packages=find_packages()", setup_source)
        expected = (
            "layers/linear",
            "layers/elementwise",
            "ops/amax",
            "ops/quantize",
            "ops/decomposition",
            "ops/elementwise",
            "ops/gemm/nvfp4/backends/cutedsl",
            "ops/fused/svdquant_nvfp4/cutedsl",
        )
        for package_path in expected:
            with self.subTest(package=package_path):
                self.assertTrue((PACKAGE / package_path / "__init__.py").is_file())

    def test_ops_never_depend_on_layers(self) -> None:
        for module_path in (PACKAGE / "ops").glob("**/*.py"):
            with self.subTest(module=module_path):
                source = module_path.read_text(encoding="utf-8")
                self.assertNotIn("tllm_linear_lite.layers", source)

    def test_fused_svdquant_kernel_uses_public_cutedsl_api(self) -> None:
        fused_cutedsl = (
            PACKAGE / "ops" / "fused" / "svdquant_nvfp4" / "cutedsl"
        )
        for module_name in ("blockscaled_gemm_sm100.py", "nvfp4_gemm.py"):
            with self.subTest(module=module_name):
                source = (fused_cutedsl / module_name).read_text(encoding="utf-8")
                self.assertNotIn("cutlass_ir", source)
                self.assertNotIn("cutlass._mlir", source)
                self.assertNotIn("import ctm", source)


if __name__ == "__main__":
    unittest.main()
