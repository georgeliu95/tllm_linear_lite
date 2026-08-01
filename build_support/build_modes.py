"""Build-time CUDA toolkit capability discovery."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def default_cuda_architectures(
    enable_fp4: bool,
    enable_trtllm_gen: bool,
) -> tuple[str, ...]:
    """Return the CUDA targets for an unconfigured extension build."""
    hopper = "9.0a" if enable_fp4 else "9.0"
    architectures = ("8.9", hopper)
    if enable_fp4:
        architectures += ("10.0a", "12.0a")
    if enable_trtllm_gen:
        architectures += tuple(
            arch for arch in ("10.0a", "10.3a") if arch not in architectures
        )
    return architectures


def _version_pair(version: str) -> tuple[int, int]:
    parts = version.split(".")
    return int(parts[0]), int(parts[1])


def _version_from_json(path: Path) -> tuple[int, int] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        version = data.get("cuda", {}).get("version") or data.get("cuda", {}).get("name", "")
        return _version_pair(str(version))
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        return None


def _version_from_text(path: Path) -> tuple[int, int] | None:
    try:
        text = path.read_text(encoding="utf-8")
        for token in text.replace(",", " ").split():
            if token.count(".") >= 1 and token[0].isdigit():
                return _version_pair(token)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _version_from_nvcc(path: Path) -> tuple[int, int] | None:
    try:
        text = subprocess.check_output(
            [str(path), "--version"],
            encoding="utf-8",
            stderr=subprocess.STDOUT,
        )
        for line in text.splitlines():
            if "release " in line:
                release = line.split("release ", 1)[1].split(",", 1)[0]
                return _version_pair(release)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return None


def parse_cuda_version(cuda_home: str | Path | None) -> tuple[int, int] | None:
    """Return the CUDA toolkit major/minor version when it can be discovered."""
    if not cuda_home:
        return None
    root = Path(cuda_home)

    version_json = root / "version.json"
    if version_json.exists():
        version = _version_from_json(version_json)
        if version is not None:
            return version

    version_txt = root / "version.txt"
    if version_txt.exists():
        version = _version_from_text(version_txt)
        if version is not None:
            return version

    nvcc = root / "bin" / "nvcc"
    if nvcc.exists():
        return _version_from_nvcc(nvcc)

    return None
