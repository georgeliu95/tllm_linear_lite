# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build-time generator for the trtllm-gen cubin INCBIN aggregator.

This reproduces, under setuptools, what TensorRT-LLM's CMake helper
``tllm_add_cubin_archive_sources`` does: it extracts each vendored
``<stem>.cubin.tar.zst`` to a raw ``<stem>.cubin`` and emits a single C++
translation unit that ``.incbin``s every cubin, exposing the linker symbols
(``<stem>_cubin`` / ``_end`` / ``_len``) that ``KernelMetaInfo.h`` references.

The emitted symbols are Itanium-mangled into the SAME namespace the vendored
``KernelMetaInfo.h`` declares them in — ``gemm::tensorrt_llm::kernels`` — so the
config table resolves against them with no consumer-side codegen.

Decompression happens only at BUILD time. The produced ``.so`` has the raw cubin
bytes baked in, so there is no runtime zstd/tar dependency.
"""

from __future__ import annotations

import hashlib
import os
import string
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Must match the `NAMESPACE` argument of tllm_add_cubin_archive_sources for the
# gemm target (cpp/.../gemm/CMakeLists.txt: "NAMESPACE gemm tensorrt_llm kernels")
# and the namespace block opened in the vendored KernelMetaInfo.h.
_NAMESPACE = ("gemm", "tensorrt_llm", "kernels")
_SYMBOL_SUFFIX = "_cubin"
_ARCHIVE_SUFFIX = ".cubin.tar.zst"
_MANIFEST_NAME = "CUBINS.sha256"
_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
_HEX_DIGITS = frozenset(string.hexdigits)


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class CubinPayloadError(RuntimeError):
    """Vendored TRTLLMGen cubin payload failed integrity validation."""

    detail: str

    def __str__(self) -> str:
        return self.detail


def _mangled_prefix() -> str:
    """Itanium ``_ZN<len><ns>...`` prefix for the target namespace (no trailing E)."""
    return "_ZN" + "".join(f"{len(ns)}{ns}" for ns in _NAMESPACE)


def _mangle(symbol: str, prefix: str) -> str:
    return f"{prefix}{len(symbol)}{symbol}E"


def _read_manifest(cubins_dir: Path) -> dict[str, str]:
    manifest = cubins_dir / _MANIFEST_NAME
    if not manifest.is_file():
        raise CubinPayloadError(
            f"Missing TRTLLMGen cubin integrity manifest: {manifest}"
        )

    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if (
            len(parts) != 2
            or len(parts[0]) != 64
            or any(character not in _HEX_DIGITS for character in parts[0])
            or Path(parts[1]).name != parts[1]
            or not parts[1].endswith(_ARCHIVE_SUFFIX)
        ):
            raise CubinPayloadError(
                f"Invalid {_MANIFEST_NAME} entry at line {line_number}: "
                f"{raw_line!r}"
            )
        digest, filename = parts
        if filename in entries:
            raise CubinPayloadError(
                f"Duplicate cubin manifest entry for {filename!r} "
                f"at line {line_number}"
            )
        entries[filename] = digest.lower()
    return entries


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cubin_archives(
    cubins_dir: str | os.PathLike[str],
) -> tuple[Path, ...]:
    """Validate the complete vendored cubin set before extraction."""
    resolved_dir = Path(cubins_dir).resolve()
    archives = tuple(sorted(resolved_dir.glob(f"*{_ARCHIVE_SUFFIX}")))
    if not archives:
        raise CubinPayloadError(
            f"No *{_ARCHIVE_SUFFIX} archives found in {resolved_dir}. "
            "The vendored cubins are git-LFS objects; run `git lfs pull` first."
        )

    manifest = _read_manifest(resolved_dir)
    archive_names = {archive.name for archive in archives}
    manifest_names = set(manifest)
    if archive_names != manifest_names:
        missing = sorted(manifest_names - archive_names)
        extra = sorted(archive_names - manifest_names)
        raise CubinPayloadError(
            "TRTLLMGen cubin manifest/archive set mismatch: "
            f"missing={missing}, extra={extra}"
        )

    for archive in archives:
        with archive.open("rb") as stream:
            header = stream.read(len(_LFS_POINTER_HEADER))
        if header == _LFS_POINTER_HEADER:
            raise CubinPayloadError(
                f"{archive.name} is a Git-LFS pointer, not a cubin archive. "
                "Run `git lfs pull` before enabling TRTLLMGen."
            )
        actual_digest = _sha256(archive)
        expected_digest = manifest[archive.name]
        if actual_digest != expected_digest:
            raise CubinPayloadError(
                f"SHA256 mismatch for {archive.name}: "
                f"expected {expected_digest}, got {actual_digest}"
            )
    return archives


def _extract_one(archive: Path, dest_dir: Path) -> str:
    """Extract the single ``<stem>.cubin`` member from a ``.cubin.tar.zst`` archive.

    Returns the extracted cubin filename. Prefers the ``zstandard`` Python package
    (a declared build dependency), then the ``zstd`` CLI, and finally
    ``cmake -E tar``. Raises a clear error when none is available.
    """
    stem = archive.name[: -len(_ARCHIVE_SUFFIX)]
    expected = f"{stem}.cubin"

    try:
        import tarfile

        import zstandard

        dctx = zstandard.ZstdDecompressor()
        with (
            archive.open("rb") as fh,
            dctx.stream_reader(fh) as reader,
            tarfile.open(fileobj=reader, mode="r|") as tar,
        ):
            # filter="data" silences the Python 3.12 deprecation and is safe
            # here: archives contain a single regular file.
            try:
                tar.extractall(dest_dir, filter="data")
            except TypeError:
                tar.extractall(dest_dir)  # Python < 3.12 has no `filter` kwarg
    except ImportError:
        from shutil import which

        zstd = which("zstd")
        cmake = which("cmake")
        if zstd is not None:
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".tar") as unpacked:
                subprocess.run(
                    [zstd, "-d", "-c", str(archive)],
                    stdout=unpacked,
                    check=True,
                )
                unpacked.flush()
                with tarfile.open(unpacked.name, mode="r:") as tar:
                    try:
                        tar.extractall(dest_dir, filter="data")
                    except TypeError:
                        tar.extractall(dest_dir)
        elif cmake is not None:
            # CMake auto-detects zstd for `tar xf`.
            subprocess.run(
                [cmake, "-E", "tar", "xf", str(archive)],
                cwd=str(dest_dir),
                check=True,
            )
        else:
            raise CubinPayloadError(
                "Cannot decompress vendored cubins: neither the 'zstandard' Python "
                "package, the 'zstd' CLI, nor 'cmake' is available. Install zstandard "
                "(`pip install zstandard`) to build with "
                "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
            )

    out = dest_dir / expected
    if not out.is_file():
        raise CubinPayloadError(
            f"Extracting {archive.name} did not produce the expected member "
            f"{expected!r} in {dest_dir}."
        )
    return expected


def generate(cubins_dir: str | os.PathLike, out_dir: str | os.PathLike) -> tuple[str, str]:
    """Extract all cubins and emit the INCBIN aggregator .cpp.

    Args:
        cubins_dir: directory holding the vendored ``*.cubin.tar.zst`` archives.
        out_dir:    build directory for extracted cubins + the generated source.

    Returns:
        ``(aggregator_cpp_path, extract_dir)`` — the latter must be added to the
        assembler include path via ``-Wa,-I<extract_dir>`` so ``.incbin`` resolves.

    Raises:
        CubinPayloadError: if validation or extraction fails.
    """
    cubins_dir = Path(cubins_dir).resolve()
    out_dir = Path(out_dir).resolve()
    extract_dir = out_dir / "cubins"
    extract_dir.mkdir(parents=True, exist_ok=True)

    archives = validate_cubin_archives(cubins_dir)

    prefix = _mangled_prefix()
    lines = [
        "// AUTO-GENERATED by build_support/gen_trtllm_gen_cubin_aggregator.py.",
        "// Do not edit; regenerate by re-running the build.",
        '#include "tensorrt_llm/common/cubinIncbin.h"',
        "",
        "namespace gemm { namespace tensorrt_llm { namespace kernels {",
    ]
    for archive in archives:
        stem = archive.name[: -len(_ARCHIVE_SUFFIX)]
        cubin_file = _extract_one(archive, extract_dir)
        symbol = f"{stem}{_SYMBOL_SUFFIX}"
        data = _mangle(symbol, prefix)
        end = _mangle(f"{symbol}_end", prefix)
        length = _mangle(f"{symbol}_len", prefix)
        lines.append(
            f'TLLM_INCBIN_NS({symbol}, "{data}", "{end}", "{length}", "{cubin_file}");'
        )
    lines.append("} } } // namespace gemm::tensorrt_llm::kernels")
    lines.append("")

    aggregator = out_dir / "trtllm_gen_cubin_aggregator.cpp"
    aggregator.write_text("\n".join(lines), encoding="utf-8")
    return str(aggregator), str(extract_dir)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate trtllm-gen cubin INCBIN aggregator")
    ap.add_argument("--cubins-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    agg, ext = generate(args.cubins_dir, args.out_dir)
    print(f"aggregator: {agg}")
    print(f"extract_dir: {ext}")
