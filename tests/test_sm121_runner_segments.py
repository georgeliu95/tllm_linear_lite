"""Pure-Python tests for SM121 CuTe DSL runner helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch


def _load_runner_module() -> Any:
    package_root = Path(__file__).parents[1] / "tllm_linear_lite"
    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = object()
    fake_torch.dtype = type
    fake_torch.Tensor = object
    fake_torch.cuda = SimpleNamespace()

    fake_package = ModuleType("tllm_linear_lite")
    fake_package.__path__ = [str(package_root)]
    fake_cutedsl = ModuleType("tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl")
    fake_cutedsl.__path__ = [
        str(package_root / "ops" / "gemm" / "nvfp4" / "backends" / "cutedsl")
    ]
    module_path = (
        package_root
        / "ops"
        / "gemm"
        / "nvfp4"
        / "backends"
        / "cutedsl"
        / "sm121_runner.py"
    )
    module_name = "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.sm121_runner_under_test"
    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    injected_modules = {
        "torch": fake_torch,
        "tllm_linear_lite": fake_package,
        "tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl": fake_cutedsl,
        module_name: module,
    }
    with patch.dict(sys.modules, injected_modules):
        spec.loader.exec_module(module)
    return module


class Sm121RunnerHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner_module = _load_runner_module()

    def test_scale_storage_accounts_for_128_row_padding(self) -> None:
        # Given partial activation and weight row extents.
        rows = 14_040
        k = 5_120

        # When the minimum scale storage is computed.
        elements = self.runner_module._required_scale_elements(rows, k)

        # Then the scale count includes the final padded 128-row tile.
        self.assertEqual(elements, 4_505_600)

    def test_weight_storage_includes_packed_values_and_block_scales(self) -> None:
        # Given the Wan FFN-up weight shape.
        n = 13_824
        k = 5_120

        # When its resident storage footprint is estimated.
        storage_bytes = self.runner_module._nvfp4_weight_storage_bytes(n, k)

        # Then packed FP4 values and one-byte per-block scales are both counted.
        self.assertEqual(storage_bytes, 39_813_120)

    def test_ffn_up_weight_uses_padding_free_swizzle_eighteen(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            13_952,
            13_824,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 18)

    def test_ffn_down_weight_keeps_swizzle_eight(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            13_952,
            5_120,
            13_824,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 8)

    def test_cross_attention_tile_range_uses_swizzle_eight(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            512,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 8)

    def test_projection_that_fits_l2_uses_swizzle_twenty(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            13_952,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 20)

    def test_large_projection_uses_padding_free_swizzle_twenty(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            133_200,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 20)

    def test_projection_below_large_m_crossover_uses_swizzle_twenty(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            118_800,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 20)

    def test_tail_uses_swizzle_one_even_when_weight_exceeds_l2(self) -> None:
        swizzle = self.runner_module._select_scheduler_swizzle_size(
            88,
            13_824,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(swizzle, 1)

    def test_weight_must_strictly_exceed_l2_for_swizzle_eight(self) -> None:
        n = 13_824
        k = 5_120
        weight_storage_bytes = self.runner_module._nvfp4_weight_storage_bytes(n, k)

        swizzle = self.runner_module._select_scheduler_swizzle_size(
            13_952,
            n,
            k,
            weight_storage_bytes,
        )

        self.assertEqual(swizzle, 1)

    def test_ffn_uses_compiler_opt_level_three(self) -> None:
        level = self.runner_module._select_compiler_opt_level(
            13_824,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(level, 3)

    def test_cache_fit_projection_uses_compiler_opt_level_three(self) -> None:
        level = self.runner_module._select_compiler_opt_level(
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(level, 3)

    def test_large_projection_keeps_single_k_tile_unroll(self) -> None:
        unroll = self.runner_module._select_mainloop_unroll(
            133_200,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(unroll, 1)

    def test_medium_projection_keeps_single_k_tile_unroll(self) -> None:
        unroll = self.runner_module._select_mainloop_unroll(
            118_800,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(unroll, 1)

    def test_ffn_keeps_single_k_tile_unroll(self) -> None:
        unroll = self.runner_module._select_mainloop_unroll(
            133_200,
            13_824,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(unroll, 1)

    def test_cross_attention_uses_twenty_way_mainloop_unroll(self) -> None:
        unroll = self.runner_module._select_mainloop_unroll(
            512,
            5_120,
            5_120,
            32 * 1024 * 1024,
        )

        self.assertEqual(unroll, 20)

    def test_cross_attention_uses_balanced_grid_tactic(self) -> None:
        tactic = self.runner_module._select_production_tactic(
            512,
            5_120,
            5_120,
        )

        self.assertEqual(tactic.mainloop_stages, 4)
        self.assertEqual(tactic.epilogue_stages, 2)
        self.assertEqual(tactic.persistent_grid_clusters, 40)

    def test_other_small_m_projection_keeps_small_m_stage_tactic(self) -> None:
        tactic = self.runner_module._select_production_tactic(
            384,
            5_120,
            5_120,
        )

        self.assertEqual(tactic.mainloop_stages, 4)
        self.assertEqual(tactic.epilogue_stages, 2)
        self.assertIsNone(tactic.persistent_grid_clusters)

    def test_tactic_exposes_no_cluster_multicast_controls(self) -> None:
        tactic = self.runner_module.Sm121Tactic(
            (128, 128, 128),
            (64, 64),
        )

        has_cluster_controls = hasattr(tactic, "cluster_shape_mnk") or hasattr(
            tactic,
            "multicast_scale_factors",
        )

        self.assertFalse(has_cluster_controls)

    def test_persistent_grid_defaults_to_scheduler_selected_grid(self) -> None:
        tactic = self.runner_module.Sm121Tactic(
            (128, 128, 128),
            (64, 64),
        )

        self.assertIsNone(tactic.persistent_grid_clusters)

    def test_persistent_grid_rejects_non_positive_cluster_counts(self) -> None:
        for persistent_grid_clusters in (0, -1):
            with self.subTest(
                persistent_grid_clusters=persistent_grid_clusters,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "persistent_grid_clusters",
                ):
                    self.runner_module.Sm121Tactic(
                        (128, 128, 128),
                        (64, 64),
                        persistent_grid_clusters=persistent_grid_clusters,
                    )

    def test_persistent_grid_rejects_full_grid_combination(self) -> None:
        with self.assertRaisesRegex(ValueError, "persistent_grid_clusters"):
            self.runner_module.Sm121Tactic(
                (128, 128, 128),
                (64, 64),
                use_full_grid_scheduler=True,
                persistent_grid_clusters=40,
            )

    def test_runner_forwards_persistent_grid_to_cooperative_kernel(self) -> None:
        runner_source = (
            Path(self.runner_module.__file__).read_text(encoding="utf-8")
        )
        cooperative_branch = runner_source.partition(
            "if tactic.schedule is Sm121Schedule.COOPERATIVE:"
        )[2].partition("        else:")[0]

        self.assertIn("tactic.persistent_grid_clusters", cooperative_branch)

    def test_cooperative_kernel_caps_fixed_persistent_grid(self) -> None:
        kernel_source = (
            Path(self.runner_module.__file__).parent
            / "kernels"
            / "sm121_blockscaled_gemm_cooperative.py"
        ).read_text(encoding="utf-8")
        compute_grid = kernel_source.partition("    def _compute_grid(")[2].partition(
            "    @staticmethod"
        )[0]
        normalized_compute_grid = " ".join(compute_grid.split())

        self.assertIn(
            "min(total_output_tiles, self.persistent_grid_clusters)",
            normalized_compute_grid,
        )
        self.assertIn("StaticPersistentTileScheduler", compute_grid)

    def test_projection_keeps_default_stage_tactic(self) -> None:
        tactic = self.runner_module._select_production_tactic(
            63_960,
            5_120,
            5_120,
        )

        self.assertEqual(tactic.mainloop_stages, 5)
        self.assertEqual(tactic.epilogue_stages, 1)


if __name__ == "__main__":
    unittest.main()
