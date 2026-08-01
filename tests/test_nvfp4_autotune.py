from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal
from unittest.mock import patch


class ModuleLoadError(ImportError):
    """A source module could not be loaded for an isolated contract test."""


class _FakeDtype:
    pass


class _FakeTensor:
    pass


class _KernelUnavailableError(RuntimeError):
    def __str__(self) -> str:
        return "kernel unavailable"


_OutputDtype = Literal["float16", "bfloat16", "float32"]


def _load_autotune_module() -> tuple[ModuleType, SimpleNamespace]:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.dtype = _FakeDtype
    fake_torch.float16 = _FakeDtype()
    fake_torch.bfloat16 = _FakeDtype()
    fake_torch.float32 = _FakeDtype()
    fake_cuda = SimpleNamespace(
        is_current_stream_capturing=lambda: False,
    )
    fake_torch.cuda = fake_cuda
    sys.modules["torch"] = fake_torch
    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    sys.modules["tllm_linear_lite"] = fake_package
    sys.modules.pop("tllm_linear_lite.ops.gemm.types", None)

    module_path = package_root / "ops" / "gemm" / "nvfp4" / "autotune.py"
    spec = importlib.util.spec_from_file_location(
        "nvfp4_autotune_under_test",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, fake_cuda


class Nvfp4AutotuneTests(unittest.TestCase):
    def setUp(self) -> None:
        modules_patch = patch.dict(sys.modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        self.module, self.fake_cuda = _load_autotune_module()

    def _key(
        self,
        *,
        sm_version: int = 100,
        m: int = 64,
        n: int = 128,
        k: int = 256,
        output_dtype: _OutputDtype = "bfloat16",
        has_bias: bool = False,
        cutedsl_available: bool = True,
    ):
        return self.module.Nvfp4AutotuneKey(
            device_index=0,
            sm_version=sm_version,
            shape=self.module.Nvfp4GemmShape(m=m, n=n, k=k),
            output_dtype=output_dtype,
            has_bias=has_bias,
            cutedsl_available=cutedsl_available,
        )

    def test_aligned_blackwell_problem_includes_all_swizzled_backends(
        self,
    ) -> None:
        # Given
        key = self._key()

        # When
        candidates = self.module.eligible_nvfp4_autotune_backends(key)

        # Then
        self.assertEqual(
            candidates,
            (
                "cublaslt",
                "cutlass",
                "cutedsl",
                "trtllm_gen",
                "flashinfer",
            ),
        )

    def test_fp32_problem_excludes_backends_without_fp32_output(self) -> None:
        # Given
        key = self._key(output_dtype="float32")

        # When
        candidates = self.module.eligible_nvfp4_autotune_backends(key)

        # Then
        self.assertEqual(candidates, ("cublaslt", "trtllm_gen"))

    def test_ragged_problem_falls_back_to_cublaslt_candidate(self) -> None:
        # Given
        key = self._key(n=65, k=48)

        # When
        candidates = self.module.eligible_nvfp4_autotune_backends(key)

        # Then
        self.assertEqual(candidates, ("cublaslt",))

    def test_fastest_successful_backend_is_cached(self) -> None:
        # Given
        key = self._key(cutedsl_available=False)
        timings = {
            "cublaslt": 0.30,
            "cutlass": 0.20,
            "trtllm_gen": 0.10,
            "flashinfer": 0.15,
        }
        runner = lambda _backend: _FakeTensor()

        # When
        with patch.object(
            self.module,
            "_benchmark_nvfp4_backend",
            side_effect=lambda _runner, backend: timings[backend],
        ) as benchmark:
            first = self.module.autotune_nvfp4_backend(key, runner)
            second = self.module.autotune_nvfp4_backend(key, runner)

        # Then
        self.assertEqual(first.backend, "trtllm_gen")
        self.assertIs(first, second)
        self.assertEqual(benchmark.call_count, len(timings))
        self.assertEqual(
            self.module.get_nvfp4_autotune_selections(),
            (first,),
        )

    def test_failed_backend_is_recorded_and_skipped(self) -> None:
        # Given
        key = self._key(cutedsl_available=False)
        runner = lambda _backend: _FakeTensor()

        def benchmark(_runner, backend):
            if backend == "trtllm_gen":
                raise _KernelUnavailableError
            return {
                "cublaslt": 0.30,
                "cutlass": 0.20,
                "flashinfer": 0.10,
            }[backend]

        # When
        with patch.object(
            self.module,
            "_benchmark_nvfp4_backend",
            side_effect=benchmark,
        ):
            selection = self.module.autotune_nvfp4_backend(key, runner)

        # Then
        self.assertEqual(selection.backend, "flashinfer")
        self.assertEqual(len(selection.failures), 1)
        self.assertEqual(selection.failures[0].backend, "trtllm_gen")
        self.assertIn("kernel unavailable", selection.failures[0].detail)

    def test_cache_miss_during_cuda_graph_capture_is_rejected(self) -> None:
        # Given
        key = self._key()
        self.fake_cuda.is_current_stream_capturing = lambda: True

        # When / Then
        with self.assertRaises(self.module.Nvfp4AutotuneCaptureError):
            self.module.autotune_nvfp4_backend(
                key,
                lambda _backend: _FakeTensor(),
            )


if __name__ == "__main__":
    unittest.main()
