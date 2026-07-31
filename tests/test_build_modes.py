"""Unit tests for CUDA toolkit version discovery used by setup.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_support.build_modes import parse_cuda_version


class BuildModeTests(unittest.TestCase):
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
