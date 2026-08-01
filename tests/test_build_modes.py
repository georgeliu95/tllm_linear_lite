"""Unit tests for CUDA toolkit version discovery used by setup.py."""

from __future__ import annotations

import json
import os
import runpy
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

from build_support.build_modes import default_cuda_architectures, parse_cuda_version


class BuildModeTests(unittest.TestCase):
    def test_fp8_only_build_keeps_forward_compatible_hopper_target(self):
        self.assertEqual(
            default_cuda_architectures(False, False),
            ("8.9", "9.0"),
        )

    def test_full_build_uses_arch_specific_hopper_target(self):
        self.assertEqual(
            default_cuda_architectures(True, False),
            ("8.9", "9.0a", "10.0a", "12.0a"),
        )

    def test_trtllm_gen_adds_server_targets_without_duplicates(self):
        self.assertEqual(
            default_cuda_architectures(True, True),
            ("8.9", "9.0a", "10.0a", "12.0a", "10.3a"),
        )

    def test_full_build_defaults_to_arch_specific_hopper_target(self):
        fake_torch = types.ModuleType("torch")
        fake_torch_utils = types.ModuleType("torch.utils")
        fake_cpp_extension = types.ModuleType("torch.utils.cpp_extension")
        fake_cpp_extension.CUDA_HOME = "/cuda"
        fake_cpp_extension.BuildExtension = type("BuildExtension", (), {})
        fake_cpp_extension.CUDAExtension = lambda **kwargs: kwargs

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch.utils": fake_torch_utils,
                    "torch.utils.cpp_extension": fake_cpp_extension,
                },
            ),
            mock.patch.dict(
                os.environ,
                {"TLLM_LINEAR_LITE_BUILD_MODE": "full"},
            ),
            mock.patch(
                "build_support.build_modes.parse_cuda_version",
                return_value=(13, 1),
            ),
            mock.patch("setuptools.find_packages", return_value=[]),
            mock.patch("setuptools.setup"),
        ):
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            runpy.run_path(Path(__file__).parents[1] / "setup.py")
            archs = os.environ["TORCH_CUDA_ARCH_LIST"].split(";")

        self.assertIn("9.0a", archs)
        self.assertNotIn("9.0", archs)

    def test_no_cuda_home_returns_none(self):
        self.assertIsNone(parse_cuda_version(None))

    def test_reads_version_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "version.json").write_text(
                json.dumps({"cuda": {"version": "13.1.2"}}),
                encoding="utf-8",
            )
            self.assertEqual(parse_cuda_version(root), (13, 1))

    def test_falls_back_to_version_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "version.json").write_text("{invalid", encoding="utf-8")
            (root / "version.txt").write_text(
                "CUDA Version 12.8.0",
                encoding="utf-8",
            )
            self.assertEqual(parse_cuda_version(root), (12, 8))


if __name__ == "__main__":
    unittest.main()
