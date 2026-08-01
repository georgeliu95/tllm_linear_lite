from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class _Token:
    pass


_KernelArgument = _Token | int | str | tuple[int, int]


def _load_runner_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "cutedsl"
        / "runner.py"
    )
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.dtype = type
    fake_torch.bfloat16 = object()
    fake_torch.cuda = SimpleNamespace()
    spec = importlib.util.spec_from_file_location(
        "cutedsl_runner_contracts_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"torch": fake_torch, spec.name: module}):
        spec.loader.exec_module(module)
    return module


class CuteDSLRunnerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_runner_module()

    def test_no_valid_tactic_is_reported_as_empty(self) -> None:
        # Given a kernel for which every production tactic is unsupported.
        runner = self.module.CuteDSLNVFP4Runner.__new__(
            self.module.CuteDSLNVFP4Runner,
        )
        runner._cutlass = SimpleNamespace(
            Float4E2M1FN=object(),
            Float8E4M3FN=object(),
            BFloat16=object(),
        )
        runner._kernel_class = SimpleNamespace(
            can_implement=lambda *_args: False,
        )
        runner.sf_vec_size = 16

        # When tactics are queried.
        tactics = runner.get_valid_tactics(128, 256, 512)

        # Then no fabricated fallback tactic is returned.
        self.assertEqual(tactics, [])

    def test_tactic_validation_matches_the_vendored_kernel_contract(self) -> None:
        # Given one runner and a vendored-kernel-shaped can_implement boundary.
        calls: list[tuple[_KernelArgument, ...]] = []

        def can_implement(*args: _KernelArgument) -> bool:
            calls.append(args)
            return True

        runner = self.module.CuteDSLNVFP4Runner.__new__(
            self.module.CuteDSLNVFP4Runner,
        )
        float4 = _Token()
        float8 = _Token()
        bfloat16 = _Token()
        runner._cutlass = SimpleNamespace(
            Float4E2M1FN=float4,
            Float8E4M3FN=float8,
            BFloat16=bfloat16,
        )
        runner._kernel_class = SimpleNamespace(can_implement=can_implement)
        runner.sf_vec_size = 16

        # When tactics are validated for a concrete GEMM.
        runner.get_valid_tactics(128, 256, 512)

        # Then dtype, tile, shape, batch, and layouts follow the current kernel API.
        self.assertEqual(
            calls[0],
            (
                float4,
                float8,
                16,
                bfloat16,
                (128, 128),
                (2, 1),
                128,
                256,
                512,
                1,
                "k",
                "k",
                "n",
            ),
        )

    def test_compile_cache_identity_includes_shape(self) -> None:
        # Given compile specs that differ only by exact problem shape.
        common = {
            "device_index": 0,
            "sm_version": 100,
            "use_tvm_ffi": True,
            "sf_vec_size": 16,
            "mma_tiler_mn": (128, 128),
            "cluster_shape_mn": (2, 1),
            "swap_ab": False,
            "use_prefetch": True,
        }

        # When their cache identities are constructed.
        first = self.module._KernelCompileSpec(
            kernel_shape=(128, 256, 512),
            **common,
        )
        second = self.module._KernelCompileSpec(
            kernel_shape=(256, 256, 512),
            **common,
        )

        # Then shape-specialized kernels cannot collide.
        self.assertNotEqual(first, second)

    def test_compile_cache_identity_includes_device_and_launch_abi(self) -> None:
        # Given otherwise identical compile specs.
        common = {
            "sm_version": 100,
            "sf_vec_size": 16,
            "kernel_shape": (128, 256, 512),
            "mma_tiler_mn": (128, 128),
            "cluster_shape_mn": (2, 1),
            "swap_ab": False,
            "use_prefetch": True,
        }

        # When device and TVM-FFI launch ABI differ.
        device_zero = self.module._KernelCompileSpec(
            device_index=0,
            use_tvm_ffi=True,
            **common,
        )
        device_one = self.module._KernelCompileSpec(
            device_index=1,
            use_tvm_ffi=True,
            **common,
        )
        direct_launch = self.module._KernelCompileSpec(
            device_index=0,
            use_tvm_ffi=False,
            **common,
        )

        # Then neither compile product can be reused incorrectly.
        self.assertNotEqual(device_zero, device_one)
        self.assertNotEqual(device_zero, direct_launch)


if __name__ == "__main__":
    unittest.main()
