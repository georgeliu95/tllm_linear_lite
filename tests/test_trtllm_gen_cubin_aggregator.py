from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType


class ModuleLoadError(ImportError):
    """The build helper could not be loaded for an isolated test."""


def _load_build_helper() -> ModuleType:
    helper_path = (
        Path(__file__).parents[1]
        / "build_support"
        / "gen_trtllm_gen_cubin_aggregator.py"
    )
    spec = importlib.util.spec_from_file_location(
        "gen_trtllm_gen_cubin_aggregator_under_test",
        helper_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleLoadError(f"Cannot load module spec from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_HELPER = _load_build_helper()
_ARCHIVE_NAME = "Gemm_Test_sm100a.cubin.tar.zst"


class CubinPayloadValidationTests(unittest.TestCase):
    def _write_payload(
        self,
        root: Path,
        archive_bytes: bytes,
        *,
        digest: str | None = None,
        manifest_name: str = _ARCHIVE_NAME,
    ) -> Path:
        archive = root / _ARCHIVE_NAME
        archive.write_bytes(archive_bytes)
        resolved_digest = digest or hashlib.sha256(archive_bytes).hexdigest()
        (root / "CUBINS.sha256").write_text(
            f"{resolved_digest}  {manifest_name}\n",
            encoding="utf-8",
        )
        return archive

    def test_rejects_git_lfs_pointer_before_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pointer = (
                b"version https://git-lfs.github.com/spec/v1\n"
                b"oid sha256:79da3ac372dfe50f7dbb1d4170b4923852bde6380601bafbf4db910f5a6b80ba\n"
                b"size 2048\n"
            )
            self._write_payload(root, pointer)

            with self.assertRaisesRegex(
                _HELPER.CubinPayloadError,
                "git lfs pull",
            ):
                _HELPER.validate_cubin_archives(root)

    def test_rejects_archive_with_wrong_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_payload(root, b"real archive bytes", digest="0" * 64)

            with self.assertRaisesRegex(
                _HELPER.CubinPayloadError,
                _ARCHIVE_NAME,
            ):
                _HELPER.validate_cubin_archives(root)

    def test_accepts_archive_matching_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self._write_payload(root, b"real archive bytes")

            actual = _HELPER.validate_cubin_archives(root)

            self.assertEqual(actual, (archive.resolve(),))

    def test_rejects_manifest_archive_set_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_payload(
                root,
                b"real archive bytes",
                manifest_name="Gemm_Missing_sm100a.cubin.tar.zst",
            )

            with self.assertRaisesRegex(
                _HELPER.CubinPayloadError,
                "manifest",
            ):
                _HELPER.validate_cubin_archives(root)

    def test_rejects_duplicate_manifest_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self._write_payload(root, b"real archive bytes")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            (root / "CUBINS.sha256").write_text(
                f"{digest}  {_ARCHIVE_NAME}\n{digest}  {_ARCHIVE_NAME}\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                _HELPER.CubinPayloadError,
                "(?i)duplicate",
            ):
                _HELPER.validate_cubin_archives(root)


if __name__ == "__main__":
    unittest.main()
