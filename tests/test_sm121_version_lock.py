"""Pure unit tests for the SM121 benchmark version lock."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock


def _load_version_lock_module() -> Any:
    module_path = (
        Path(__file__).parents[1]
        / "tllm_linear_lite"
        / "sm121_version_lock.py"
    )
    spec = importlib.util.spec_from_file_location(
        "sm121_version_lock_under_test",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Sm121VersionLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.version_lock = _load_version_lock_module()

    def test_canonical_hash_is_order_independent_and_stable(self) -> None:
        left = {
            "z": [3, 2, 1],
            "a": {"unicode": "精确", "enabled": True},
        }
        right = {
            "a": {"enabled": True, "unicode": "精确"},
            "z": [3, 2, 1],
        }

        self.assertEqual(
            self.version_lock.canonical_hash(left),
            self.version_lock.canonical_hash(right),
        )
        self.assertEqual(
            self.version_lock.canonical_hash(left),
            "04fd4a9351af342f99286f01f6b928eaf10b37bb94bef7ca9c7c8c544b5046a1",
        )

    def test_vllm_native_wheel_hash_is_a_required_pin(self) -> None:
        self.assertTrue(
            {
                "SM121_VLLM_NATIVE_WHEEL_PATH",
                "SM121_VLLM_NATIVE_WHEEL_SHA256",
            }.issubset(self.version_lock.REQUIRED_PIN_ENV)
        )

    def test_write_then_validate_returns_same_sha(self) -> None:
        evidence = {
            "environment": {
                "container_digest": "sha256:abc",
                "version_selection": "latest",
            },
            "packages": {"torch": "2.11.0"},
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "sm121.lock.json"

            written_sha = self.version_lock.write_lock(lock_path, evidence)
            validated_sha = self.version_lock.validate_lock(lock_path, evidence)
            document = json.loads(lock_path.read_text(encoding="utf-8"))

        self.assertEqual(written_sha, validated_sha)
        self.assertEqual(document["evidence_sha256"], written_sha)
        self.assertEqual(document["schema"], self.version_lock.LOCK_SCHEMA)

    def test_validate_rejects_runtime_mismatch(self) -> None:
        locked = {"packages": {"torch": "2.11.0", "vllm": "0.10.0"}}
        current = {"packages": {"torch": "2.11.0", "vllm": "0.11.0"}}
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "sm121.lock.json"
            self.version_lock.write_lock(lock_path, locked)

            with self.assertRaisesRegex(
                self.version_lock.VersionLockMismatch,
                r"\$\.packages\.vllm",
            ):
                self.version_lock.validate_lock(lock_path, current)

    def test_write_refuses_to_replace_an_existing_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            lock_path = Path(temporary_directory) / "sm121.lock.json"
            self.version_lock.write_lock(lock_path, {"snapshot": 1})

            with self.assertRaises(FileExistsError):
                self.version_lock.write_lock(lock_path, {"snapshot": 2})

            self.assertEqual(
                json.loads(lock_path.read_text())["evidence"],
                {"snapshot": 1},
            )
            self.assertEqual(lock_path.stat().st_mode & 0o777, 0o444)

    @staticmethod
    def _source_pins() -> dict[str, str]:
        return {
            "container_image_id": "sha256:" + "1" * 64,
            "container_platform_digest": "sha256:" + "2" * 64,
            "cublaslt_version": "13.6.0.2",
            "cuda_stable_version": "13.3.1",
            "cutedsl_version": "4.6.1",
            "cutedsl_wheel_sha256": "3" * 64,
            "cutlass_commit": "4" * 40,
            "cutlass_release": "v4.6.1",
            "latest_channel": "stable",
            "latest_resolved_at_utc": "2026-07-28T02:12:41Z",
            "tllm_base_commit": "5" * 40,
            "torch_cuda_arch_list": "12.1a",
            "vllm_reference_wheel_sha256": "6" * 64,
            "vllm_release_commit": "7" * 40,
            "vllm_version": "0.26.0",
        }

    def _pin_environment(self) -> dict[str, str]:
        digest = "sha256:" + "a" * 64
        return {
            "SM121_BENCH_CONTAINER_DIGEST": digest,
            "SM121_BENCH_CONTAINER_IMAGE": f"nvcr.io/test@{digest}",
            "SM121_BENCH_SOURCE_PINS": json.dumps(self._source_pins()),
            "SM121_VLLM_NATIVE_WHEEL_PATH": "/does/not/exist.whl",
            "SM121_VLLM_NATIVE_WHEEL_SHA256": "b" * 64,
            "TORCH_CUDA_ARCH_LIST": "12.1a",
        }

    def test_environment_rejects_a_mutable_container_reference(self) -> None:
        environment = self._pin_environment()
        environment["SM121_BENCH_CONTAINER_IMAGE"] = "nvcr.io/test:latest"

        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(
                self.version_lock.VersionLockError,
                "immutable @sha256 digest",
            ):
                self.version_lock._environment_evidence(True)

    def test_environment_rejects_a_mismatched_container_digest(self) -> None:
        environment = self._pin_environment()
        environment["SM121_BENCH_CONTAINER_DIGEST"] = "sha256:" + "c" * 64

        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(
                self.version_lock.VersionLockError,
                "does not match",
            ):
                self.version_lock._environment_evidence(True)

    def test_comparator_evidence_rejects_parent_gitlink_mismatch(self) -> None:
        pins = self._source_pins()
        evidence = {
            "environment": {"source_pins": pins},
            "cutlass": {
                "initialized": True,
                "clean": True,
                "commit": pins["cutlass_commit"],
                "parent_gitlink_commit": "8" * 40,
            },
            "runtime": {
                "cuda": {"available": True},
                "gpu": {"compute_capability": [12, 1]},
            },
            "cublaslt": {"loaded_sha256": "9" * 64, "version": 130600},
            "tllm_extension": {"files": [{"path": "_C.so"}]},
            "packages": {
                "nvidia-cutlass-dsl": pins["cutedsl_version"],
                "vllm": pins["vllm_version"],
            },
        }

        with self.assertRaisesRegex(
            self.version_lock.VersionLockError,
            "parent CUTLASS gitlink",
        ):
            self.version_lock._validate_comparator_evidence(evidence, True)

    def test_vllm_evidence_rejects_a_missing_operator(self) -> None:
        vllm = ModuleType("vllm")
        custom_ops = ModuleType("vllm._custom_ops")
        custom_ops.cutlass_scaled_fp4_mm = lambda: None

        def import_module(name: str) -> ModuleType:
            if name == "vllm":
                return vllm
            if name == "vllm._custom_ops":
                return custom_ops
            raise ImportError(name)

        fake_torch = SimpleNamespace(ops=SimpleNamespace())
        with mock.patch.object(
            self.version_lock.importlib,
            "import_module",
            side_effect=import_module,
        ):
            with self.assertRaisesRegex(
                self.version_lock.VersionLockError,
                "is not registered",
            ):
                self.version_lock._vllm_evidence(fake_torch, True)


if __name__ == "__main__":
    unittest.main()
