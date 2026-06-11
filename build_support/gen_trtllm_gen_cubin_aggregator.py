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

import os
import subprocess
from pathlib import Path

# Must match the `NAMESPACE` argument of tllm_add_cubin_archive_sources for the
# gemm target (cpp/.../gemm/CMakeLists.txt: "NAMESPACE gemm tensorrt_llm kernels")
# and the namespace block opened in the vendored KernelMetaInfo.h.
_NAMESPACE = ("gemm", "tensorrt_llm", "kernels")
_SYMBOL_SUFFIX = "_cubin"
_ARCHIVE_SUFFIX = ".cubin.tar.zst"


def _mangled_prefix() -> str:
    """Itanium ``_ZN<len><ns>...`` prefix for the target namespace (no trailing E)."""
    return "_ZN" + "".join(f"{len(ns)}{ns}" for ns in _NAMESPACE)


def _mangle(symbol: str, prefix: str) -> str:
    return f"{prefix}{len(symbol)}{symbol}E"


def _extract_one(archive: Path, dest_dir: Path) -> str:
    """Extract the single ``<stem>.cubin`` member from a ``.cubin.tar.zst`` archive.

    Returns the extracted cubin filename. Prefers the ``zstandard`` Python package
    (a declared build dependency); falls back to ``cmake -E tar`` if present.
    Raises a clear error if neither path can decompress zstd.
    """
    stem = archive.name[: -len(_ARCHIVE_SUFFIX)]
    expected = f"{stem}.cubin"

    try:
        import tarfile

        import zstandard  # type: ignore

        dctx = zstandard.ZstdDecompressor()
        with archive.open("rb") as fh, dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                # filter="data" silences the Python 3.12 deprecation and is safe
                # here: archives contain a single regular file.
                try:
                    tar.extractall(dest_dir, filter="data")
                except TypeError:
                    tar.extractall(dest_dir)  # Python < 3.12 has no `filter` kwarg
    except ImportError:
        # Fallback: cmake auto-detects zstd for `tar xf`.
        from shutil import which

        if which("cmake") is None:
            raise RuntimeError(
                "Cannot decompress vendored cubins: neither the 'zstandard' Python "
                "package nor 'cmake' is available. Install zstandard "
                "(`pip install zstandard`) to build with "
                "TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1."
            )
        subprocess.run(
            ["cmake", "-E", "tar", "xf", str(archive)],
            cwd=str(dest_dir),
            check=True,
        )

    out = dest_dir / expected
    if not out.is_file():
        raise RuntimeError(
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
        RuntimeError: if no archives are found or an archive fails to extract.
    """
    cubins_dir = Path(cubins_dir).resolve()
    out_dir = Path(out_dir).resolve()
    extract_dir = out_dir / "cubins"
    extract_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted(cubins_dir.glob(f"*{_ARCHIVE_SUFFIX}"))
    if not archives:
        raise RuntimeError(
            f"No *{_ARCHIVE_SUFFIX} archives found in {cubins_dir}. The vendored "
            "cubins are git-LFS objects — run `git lfs pull` first."
        )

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
