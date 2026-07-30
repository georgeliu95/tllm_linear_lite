"""Immutable runtime evidence for reproducible SM121 GEMM comparisons.

The benchmark selects the latest available implementations once, writes their
exact runtime evidence to a lock, and validates every later comparison against
that lock.  Collection is intentionally local-only: no registry, package index,
or source remote is queried here.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


LOCK_SCHEMA = "tllm-linear-lite.sm121-benchmark-version-lock/v1"
REQUIRED_PIN_ENV = (
    "SM121_BENCH_CONTAINER_DIGEST",
    "SM121_BENCH_CONTAINER_IMAGE",
    "SM121_BENCH_SOURCE_PINS",
    "SM121_VLLM_NATIVE_WHEEL_PATH",
    "SM121_VLLM_NATIVE_WHEEL_SHA256",
    "TORCH_CUDA_ARCH_LIST",
)
_SHA256_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_REQUIRED_SOURCE_PINS = (
    "container_image_id",
    "container_platform_digest",
    "cublaslt_version",
    "cuda_stable_version",
    "cutedsl_version",
    "cutedsl_wheel_sha256",
    "cutlass_commit",
    "cutlass_release",
    "latest_channel",
    "latest_resolved_at_utc",
    "tllm_base_commit",
    "torch_cuda_arch_list",
    "vllm_reference_wheel_sha256",
    "vllm_release_commit",
    "vllm_version",
)

_SOURCE_ROOTS = (
    "build_support",
    "gemm",
    "quantize",
    "tests",
    "tllm_linear_lite",
)
_SOURCE_ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    ".gitmodules",
    "MANIFEST.in",
    "README.md",
    "setup.py",
)
_IGNORED_PARTS = frozenset(
    {
        ".git",
        ".pytest_cache",
        "__pycache__",
        "artifacts",
        "build",
        "dist",
        "validation_logs",
    }
)
_PACKAGE_DISTRIBUTIONS = (
    "apache-tvm-ffi",
    "cuda-bindings",
    "cuda-core",
    "cuda-pathfinder",
    "cuda-python",
    "flashinfer-python",
    "nvidia-cuda-nvdisasm",
    "nvidia-cutlass-dsl",
    "nvidia-cutlass-dsl-libs-base",
    "nvidia-cutlass-dsl-libs-core",
    "nvidia-cutlass-dsl-libs-cu12",
    "nvidia-cutlass-dsl-libs-cu13",
    "numpy",
    "protobuf",
    "torch",
    "tllm-linear-lite",
    "triton",
    "typing-extensions",
    "vllm",
)


class VersionLockError(RuntimeError):
    """Base class for malformed or incompatible version locks."""


class VersionLockMismatch(VersionLockError):
    """Raised when current runtime evidence differs from the locked evidence."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise TypeError("version-lock evidence must be canonical JSON data") from error
    return encoded.encode("utf-8")


def canonical_hash(value: Any) -> str:
    """Return the SHA-256 of canonical UTF-8 JSON for *value*."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def write_lock(path: str | Path, evidence: Mapping[str, Any]) -> str:
    """Create an immutable lock and return its canonical evidence SHA-256."""

    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        raise FileExistsError(f"refusing to overwrite version lock: {lock_path}")
    # Round-trip through canonical JSON so the caller cannot mutate the object
    # while it is being serialized and every accepted value is plain JSON.
    frozen_evidence = json.loads(_canonical_bytes(evidence))
    evidence_sha256 = canonical_hash(frozen_evidence)
    document = {
        "evidence": frozen_evidence,
        "evidence_sha256": evidence_sha256,
        "schema": LOCK_SCHEMA,
    }
    serialized = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=lock_path.parent,
            encoding="utf-8",
            prefix=f".{lock_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.fchmod(temporary.fileno(), 0o444)
            temporary_name = temporary.name
        # The hard link is atomic and fails if another writer created the lock
        # after the existence check. Both paths are in the same directory.
        os.link(temporary_name, lock_path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
    return evidence_sha256


def _first_difference(expected: Any, actual: Any, path: str = "$") -> str | None:
    if type(expected) is not type(actual):
        return (
            f"{path}: locked type {type(expected).__name__}, "
            f"current type {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        expected_keys = set(expected)
        actual_keys = set(actual)
        if missing := sorted(expected_keys - actual_keys):
            return f"{path}: current evidence is missing keys {missing!r}"
        if extra := sorted(actual_keys - expected_keys):
            return f"{path}: current evidence has extra keys {extra!r}"
        for key in sorted(expected_keys):
            difference = _first_difference(
                expected[key],
                actual[key],
                f"{path}.{key}",
            )
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return (
                f"{path}: locked length {len(expected)}, "
                f"current length {len(actual)}"
            )
        for index, (locked_item, current_item) in enumerate(zip(expected, actual)):
            difference = _first_difference(
                locked_item,
                current_item,
                f"{path}[{index}]",
            )
            if difference is not None:
                return difference
        return None
    if expected != actual:
        return f"{path}: locked {expected!r}, current {actual!r}"
    return None


def validate_lock(path: str | Path, evidence: Mapping[str, Any]) -> str:
    """Validate *evidence* against *path* and return the locked SHA-256.

    A malformed, manually edited, or stale lock raises :class:`VersionLockError`
    before any benchmark runner is constructed.
    """

    lock_path = Path(path)
    try:
        document = json.loads(lock_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise VersionLockError(f"version lock does not exist: {lock_path}") from error
    except json.JSONDecodeError as error:
        raise VersionLockError(f"invalid JSON version lock: {lock_path}") from error
    if not isinstance(document, dict):
        raise VersionLockError("version lock root must be a JSON object")
    if document.get("schema") != LOCK_SCHEMA:
        raise VersionLockError(
            f"unsupported version-lock schema: {document.get('schema')!r}"
        )
    locked_evidence = document.get("evidence")
    if not isinstance(locked_evidence, dict):
        raise VersionLockError("version lock evidence must be a JSON object")
    recorded_sha256 = document.get("evidence_sha256")
    actual_locked_sha256 = canonical_hash(locked_evidence)
    if recorded_sha256 != actual_locked_sha256:
        raise VersionLockError(
            "version lock is internally inconsistent: recorded evidence SHA-256 "
            f"{recorded_sha256!r} != computed {actual_locked_sha256!r}"
        )
    current_evidence = json.loads(_canonical_bytes(evidence))
    current_sha256 = canonical_hash(current_evidence)
    if current_sha256 != actual_locked_sha256:
        difference = _first_difference(locked_evidence, current_evidence)
        raise VersionLockMismatch(
            "SM121 benchmark runtime does not match the fixed version lock "
            f"(locked={actual_locked_sha256}, current={current_sha256}); "
            f"first difference: {difference or 'unknown'}"
        )
    return actual_locked_sha256


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_evidence(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "sha256": _sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _loaded_shared_objects(token: str | None = None) -> list[Path]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []
    matches: set[Path] = set()
    token_lower = token.lower() if token else None
    try:
        lines = maps_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        candidate = fields[-1]
        if not candidate.startswith("/"):
            continue
        candidate = candidate.removesuffix(" (deleted)")
        if token_lower is not None and token_lower not in candidate.lower():
            continue
        path = Path(candidate)
        if path.is_file():
            matches.add(path.resolve())
    return sorted(matches, key=str)


def _load_shared_library(name: str, token: str) -> tuple[Any | None, list[Path], str]:
    paths = _loaded_shared_objects(token)
    candidates: list[str] = [str(path) for path in paths]
    if discovered := ctypes.util.find_library(name):
        candidates.append(discovered)
    errors = []
    for candidate in dict.fromkeys(candidates):
        try:
            library = ctypes.CDLL(candidate)
            return library, _loaded_shared_objects(token), ""
        except OSError as error:
            errors.append(f"{candidate}: {error}")
    return None, paths, "; ".join(errors)


def _call_version_function(
    library: Any | None,
    symbol: str,
    *,
    returns_value: bool,
) -> int | None:
    if library is None:
        return None
    try:
        function = getattr(library, symbol)
        if returns_value:
            function.argtypes = []
            function.restype = ctypes.c_size_t
            return int(function())
        version = ctypes.c_int()
        function.argtypes = [ctypes.POINTER(ctypes.c_int)]
        function.restype = ctypes.c_int
        status = int(function(ctypes.byref(version)))
        return int(version.value) if status == 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _library_evidence(name: str, token: str, symbol: str) -> dict[str, Any]:
    library, paths, error = _load_shared_library(name, token)
    files = [_file_evidence(path) for path in paths]
    return {
        "error": error,
        "files": files,
        "loaded_path": files[0]["path"] if files else None,
        "loaded_sha256": files[0]["sha256"] if files else None,
        "version": _call_version_function(
            library,
            symbol,
            returns_value=symbol == "cublasLtGetVersion",
        ),
    }


def _module_file(module: ModuleType) -> Path | None:
    raw_path = getattr(module, "__file__", None)
    if not raw_path:
        return None
    path = Path(raw_path)
    return path.resolve() if path.is_file() else None


def _combined_file_hash(files: Sequence[dict[str, Any]]) -> str:
    identity = [
        {
            "name": Path(str(file["path"])).name,
            "sha256": file["sha256"],
            "size_bytes": file["size_bytes"],
        }
        for file in files
    ]
    return canonical_hash(identity)


def _extension_evidence(
    *,
    repo_root: Path | None = None,
    module_prefix: str | None = None,
    maps_token: str | None = None,
) -> dict[str, Any]:
    paths: set[Path] = set()
    if repo_root is not None:
        paths.update(path.resolve() for path in repo_root.glob("_C*.so") if path.is_file())
    if module_prefix is not None:
        for name, module in tuple(sys.modules.items()):
            if not name.startswith(module_prefix) or module is None:
                continue
            if (path := _module_file(module)) is not None and ".so" in path.name:
                paths.add(path)
    if maps_token is not None:
        paths.update(_loaded_shared_objects(maps_token))
    files = [_file_evidence(path) for path in sorted(paths, key=str)]
    return {
        "combined_sha256": _combined_file_hash(files),
        "files": files,
        "sha256": files[0]["sha256"] if len(files) == 1 else None,
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for distribution in _PACKAGE_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _distribution_evidence(name: str) -> dict[str, Any]:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return {
            "install_root": None,
            "record_path": None,
            "record_sha256": None,
            "version": None,
        }
    install_root = Path(distribution.locate_file("")).resolve()
    record_path: Path | None = None
    for file in distribution.files or ():
        if file.name == "RECORD" and ".dist-info" in file.as_posix():
            candidate = Path(distribution.locate_file(file))
            if candidate.is_file():
                record_path = candidate.resolve()
                break
    if record_path is not None:
        record_sha256 = _sha256_file(record_path)
    else:
        record_text = distribution.read_text("RECORD")
        record_sha256 = (
            hashlib.sha256(record_text.encode("utf-8")).hexdigest()
            if record_text is not None
            else None
        )
    return {
        "install_root": str(install_root),
        "record_path": str(record_path) if record_path is not None else None,
        "record_sha256": record_sha256,
        "version": distribution.version,
    }


def _source_pins_from_environment() -> dict[str, str]:
    pins: dict[str, str] = {}
    if raw_pins := os.environ.get("SM121_BENCH_SOURCE_PINS"):
        try:
            parsed = json.loads(raw_pins)
        except json.JSONDecodeError as error:
            raise ValueError("SM121_BENCH_SOURCE_PINS must be valid JSON") from error
        if not isinstance(parsed, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed.items()
        ):
            raise ValueError(
                "SM121_BENCH_SOURCE_PINS must be a JSON object of string pins"
            )
        pins.update(parsed)
    prefix = "SM121_BENCH_SOURCE_PIN_"
    for name, value in os.environ.items():
        if name.startswith(prefix):
            pins[name.removeprefix(prefix).lower()] = value
    return dict(sorted(pins.items()))


def _environment_evidence(include_vllm: bool) -> dict[str, Any]:
    required_pin_names = (
        REQUIRED_PIN_ENV
        if include_vllm
        else tuple(
            name
            for name in REQUIRED_PIN_ENV
            if name
            not in {
                "SM121_VLLM_NATIVE_WHEEL_PATH",
                "SM121_VLLM_NATIVE_WHEEL_SHA256",
            }
        )
    )
    missing_pins = [name for name in required_pin_names if not os.environ.get(name)]
    if missing_pins:
        raise VersionLockError(
            "fixed-latest SM121 benchmark is missing required immutable pins: "
            + ", ".join(missing_pins)
        )
    image = os.environ.get("SM121_BENCH_CONTAINER_IMAGE")
    digest = os.environ.get("SM121_BENCH_CONTAINER_DIGEST")
    if digest is None or _SHA256_DIGEST_PATTERN.fullmatch(digest) is None:
        raise VersionLockError(
            "SM121_BENCH_CONTAINER_DIGEST must be sha256:<64 lowercase hex>"
        )
    assert image is not None
    if "@sha256:" not in image:
        raise VersionLockError(
            "SM121_BENCH_CONTAINER_IMAGE must use an immutable @sha256 digest"
        )
    image_digest = image.rsplit("@", 1)[-1]
    if image_digest != digest:
        raise VersionLockError(
            "container image digest does not match SM121_BENCH_CONTAINER_DIGEST"
        )
    source_pins = _source_pins_from_environment()
    missing_source_pins = [
        name for name in _REQUIRED_SOURCE_PINS if not source_pins.get(name)
    ]
    if missing_source_pins:
        raise VersionLockError(
            "SM121_BENCH_SOURCE_PINS is missing fixed latest-version fields: "
            + ", ".join(missing_source_pins)
        )
    for name in ("container_image_id", "container_platform_digest"):
        if _SHA256_DIGEST_PATTERN.fullmatch(source_pins[name]) is None:
            raise VersionLockError(f"source pin {name} is not a SHA256 digest")
    for name in ("cutedsl_wheel_sha256", "vllm_reference_wheel_sha256"):
        if _SHA256_PATTERN.fullmatch(source_pins[name]) is None:
            raise VersionLockError(f"source pin {name} is not a SHA256 hash")
    for name in ("cutlass_commit", "tllm_base_commit", "vllm_release_commit"):
        if _GIT_COMMIT_PATTERN.fullmatch(source_pins[name]) is None:
            raise VersionLockError(f"source pin {name} is not a full git commit")
    if source_pins["latest_channel"] != "stable":
        raise VersionLockError("latest_channel must be exactly 'stable'")
    if source_pins["torch_cuda_arch_list"] != os.environ["TORCH_CUDA_ARCH_LIST"]:
        raise VersionLockError(
            "TORCH_CUDA_ARCH_LIST does not match the fixed source pin"
        )
    native_wheel_sha256 = os.environ.get("SM121_VLLM_NATIVE_WHEEL_SHA256")
    native_wheel: dict[str, Any] | None = None
    if (
        include_vllm
        and (
            native_wheel_sha256 is None
            or _SHA256_PATTERN.fullmatch(native_wheel_sha256) is None
        )
    ):
        raise VersionLockError(
            "SM121_VLLM_NATIVE_WHEEL_SHA256 must be 64 lowercase hex"
        )
    if include_vllm:
        native_wheel_path = Path(
            os.environ["SM121_VLLM_NATIVE_WHEEL_PATH"]
        ).expanduser()
        if not native_wheel_path.is_file():
            raise VersionLockError(
                f"native vLLM wheel does not exist: {native_wheel_path}"
            )
        native_wheel = _file_evidence(native_wheel_path)
        if native_wheel["sha256"] != native_wheel_sha256:
            raise VersionLockError(
                "native vLLM wheel does not match its fixed SHA256 pin"
            )
    return {
        "container_digest": digest,
        "container_digest_pinned": True,
        "container_image": image,
        "latest_policy": os.environ.get(
            "SM121_BENCH_LATEST_POLICY",
            "select-latest-once-then-validate-immutable-runtime-evidence",
        ),
        "required_pins": {
            name: os.environ.get(name) for name in required_pin_names
        },
        "vllm_native_wheel": native_wheel,
        "source_pins": source_pins,
        "version_selection": os.environ.get(
            "SM121_BENCH_VERSION_SELECTION",
            "latest",
        ),
    }


def _run_git(repo: Path, *arguments: str) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repo.resolve()}",
                "-C",
                str(repo),
                *arguments,
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    if completed.returncode != 0:
        return False, completed.stderr.strip()
    return True, completed.stdout.rstrip("\n")


def _is_source_path(relative: Path) -> bool:
    if any(part in _IGNORED_PARTS for part in relative.parts):
        return False
    if len(relative.parts) == 1:
        return relative.name in _SOURCE_ROOT_FILES
    return relative.parts[0] in _SOURCE_ROOTS


def _source_paths(repo_root: Path) -> tuple[list[Path], str]:
    success, output = _run_git(
        repo_root,
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    )
    if success:
        paths = [
            Path(raw)
            for raw in output.split("\0")
            if raw and _is_source_path(Path(raw))
        ]
        return sorted(set(paths), key=lambda path: path.as_posix()), "git-ls-files"
    paths = []
    for root_name in _SOURCE_ROOTS:
        root = repo_root / root_name
        if not root.exists():
            continue
        paths.extend(
            path.relative_to(repo_root)
            for path in root.rglob("*")
            if (path.is_file() or path.is_symlink())
            and _is_source_path(path.relative_to(repo_root))
        )
    paths.extend(
        Path(name) for name in _SOURCE_ROOT_FILES if (repo_root / name).is_file()
    )
    return sorted(set(paths), key=lambda path: path.as_posix()), "filesystem-walk"


def _deterministic_tree_hash(
    root: Path,
    relative_paths: Sequence[Path],
) -> dict[str, Any]:
    digest = hashlib.sha256()
    digest.update(b"sm121-source-tree-v1\0")
    file_count = 0
    for relative in relative_paths:
        path = root / relative
        if path.is_symlink():
            kind = b"symlink"
            content_hash = hashlib.sha256(
                os.readlink(path).encode("utf-8")
            ).hexdigest()
        elif path.is_file():
            kind = b"file"
            content_hash = _sha256_file(path)
        else:
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(kind)
        digest.update(b"\0")
        digest.update(content_hash.encode("ascii"))
        digest.update(b"\0")
        file_count += 1
    return {
        "algorithm": "sha256(path-nul-kind-nul-content-sha256)-v1",
        "file_count": file_count,
        "sha256": digest.hexdigest(),
    }


def _source_tree_evidence(repo_root: Path) -> dict[str, Any]:
    relative_paths, selection = _source_paths(repo_root)
    return {
        **_deterministic_tree_hash(repo_root, relative_paths),
        "selection": selection,
    }


def _cutlass_evidence(repo_root: Path) -> dict[str, Any]:
    relative = Path("3rdparty/cutlass")
    cutlass_root = repo_root / relative
    parent_gitlink_commit: str | None = None
    parent_gitlink_error = ""
    gitlink_ok, gitlink_output = _run_git(
        repo_root,
        "ls-files",
        "--stage",
        "--",
        relative.as_posix(),
    )
    if gitlink_ok and gitlink_output:
        fields = gitlink_output.split(maxsplit=2)
        if len(fields) >= 2 and fields[0] == "160000":
            parent_gitlink_commit = fields[1]
    elif not gitlink_ok:
        parent_gitlink_error = gitlink_output
    initialized = False
    commit: str | None = None
    clean: bool | None = None
    status: list[str] = []
    error = ""
    success, top_level = _run_git(cutlass_root, "rev-parse", "--show-toplevel")
    if success and Path(top_level).resolve() == cutlass_root.resolve():
        initialized = True
        commit_ok, commit_output = _run_git(cutlass_root, "rev-parse", "HEAD")
        status_ok, status_output = _run_git(
            cutlass_root,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        )
        if commit_ok:
            commit = commit_output
        else:
            error = commit_output
        if status_ok:
            status = status_output.splitlines() if status_output else []
            clean = not status
        elif not error:
            error = status_output
    else:
        if parent_gitlink_commit is not None:
            commit = parent_gitlink_commit
        error = top_level if not success else "CUTLASS submodule is not initialized"
    return {
        "clean": clean,
        "commit": commit,
        "initialized": initialized,
        "parent_gitlink_commit": parent_gitlink_commit,
        "parent_gitlink_error": parent_gitlink_error,
        "status": status,
        "status_sha256": canonical_hash(status),
        "error": error,
    }


def _nvidia_smi_evidence(index: int) -> dict[str, str]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--id",
                str(index),
                "--query-gpu=uuid,driver_version,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise VersionLockError("nvidia-smi identity probe failed") from error
    fields = [field.strip() for field in completed.stdout.splitlines()[0].split(",")]
    if len(fields) != 3 or not all(fields):
        raise VersionLockError("nvidia-smi returned an invalid GPU identity")
    return {
        "uuid": fields[0],
        "kernel_driver": fields[1],
        "pci_bus_id": fields[2],
    }


def _python_torch_cuda_evidence(torch: ModuleType) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    runtime_library = _library_evidence(
        "cudart",
        "libcudart",
        "cudaRuntimeGetVersion",
    )
    driver_library = _library_evidence(
        "cuda",
        "libcuda.so",
        "cuDriverGetVersion",
    )
    device: dict[str, Any] | None = None
    if cuda_available:
        index = int(torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(index)
        device = {
            "compute_capability": [
                int(properties.major),
                int(properties.minor),
            ],
            "l2_cache_size_bytes": getattr(properties, "L2_cache_size", None),
            "multi_processor_count": int(properties.multi_processor_count),
            "name": properties.name,
            "nvidia_smi": _nvidia_smi_evidence(index),
            "total_memory_bytes": int(properties.total_memory),
        }
    return {
        "cuda": {
            "available": cuda_available,
            "compiled_runtime": getattr(torch.version, "cuda", None),
            "runtime_version": runtime_library["version"],
        },
        "driver": {
            "version": driver_library["version"],
        },
        "gpu": device,
        "python": {
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "system": {
            "kernel_release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.system(),
        },
        "torch": {
            "version": getattr(torch, "__version__", None),
        },
    }


def _module_tree_evidence(module: ModuleType) -> dict[str, Any]:
    module_path = _module_file(module)
    search_locations = getattr(
        getattr(module, "__spec__", None),
        "submodule_search_locations",
        None,
    )
    root: Path | None = None
    if search_locations:
        for location in search_locations:
            candidate = Path(location)
            if candidate.is_dir():
                root = candidate.resolve()
                break
    if root is None and module_path is not None:
        root = module_path.parent
    tree = None
    if root is not None:
        relative_paths = sorted(
            (
                path.relative_to(root)
                for path in root.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and (path.suffix in {".py", ".so"} or ".so." in path.name)
            ),
            key=lambda path: path.as_posix(),
        )
        tree = _deterministic_tree_hash(root, relative_paths)
    return {
        "file": _file_evidence(module_path) if module_path is not None else None,
        "module": module.__name__,
        "tree": tree,
    }


def _cutedsl_evidence() -> dict[str, Any]:
    distributions = {
        name: _distribution_evidence(name)
        for name in (
            "apache-tvm-ffi",
            "cuda-bindings",
            "cuda-core",
            "cuda-pathfinder",
            "cuda-python",
            "nvidia-cuda-nvdisasm",
            "nvidia-cutlass-dsl",
            "nvidia-cutlass-dsl-libs-base",
            "nvidia-cutlass-dsl-libs-core",
            "nvidia-cutlass-dsl-libs-cu12",
            "nvidia-cutlass-dsl-libs-cu13",
            "numpy",
            "protobuf",
            "typing-extensions",
        )
    }
    missing = [
        name
        for name, evidence in distributions.items()
        if evidence["version"] is None
    ]
    if missing:
        raise VersionLockError(
            "CuTeDSL runtime distributions are missing: " + ", ".join(missing)
        )
    try:
        module = importlib.import_module("cutlass")
    except Exception as error:
        raise VersionLockError("CuTeDSL module import failed") from error
    return {
        "distributions": distributions,
        "error": "",
        "module": _module_tree_evidence(module),
    }


def _operator_schemas(torch: ModuleType, namespace: str, operator: str) -> list[str]:
    try:
        packet = getattr(getattr(torch.ops, namespace), operator)
        schemas = getattr(packet, "_schemas", None)
        if isinstance(schemas, dict) and schemas:
            return sorted(str(schema) for schema in schemas.values())
        default = getattr(packet, "default")
        return [str(default._schema)]
    except Exception as error:
        return [f"<unavailable: {error!r}>"]


def _vllm_evidence(torch: ModuleType, include_vllm: bool) -> dict[str, Any]:
    if not include_vllm:
        return {
            "requested": False,
        }
    try:
        module = importlib.import_module("vllm")
        custom_ops = importlib.import_module("vllm._custom_ops")
        try:
            importlib.import_module("vllm._C")
        except Exception:
            # Some wheels register the extension from _custom_ops without an
            # importable vllm._C module.
            pass
    except Exception as error:
        raise VersionLockError("vLLM comparator import failed") from error
    wrapper = getattr(custom_ops, "cutlass_scaled_fp4_mm", None)
    if not callable(wrapper):
        raise VersionLockError(
            "vLLM public cutlass_scaled_fp4_mm wrapper is not callable"
        )
    schemas = _operator_schemas(torch, "_C", "cutlass_scaled_fp4_mm")
    if not schemas or any(schema.startswith("<unavailable:") for schema in schemas):
        raise VersionLockError(
            "torch.ops._C.cutlass_scaled_fp4_mm is not registered"
        )
    extension = _extension_evidence(
        module_prefix="vllm",
        maps_token="/vllm/",
    )
    if not extension["files"]:
        raise VersionLockError("vLLM native extension was not loaded")
    module_file = _module_file(module)
    custom_ops_file = _module_file(custom_ops)
    return {
        "custom_ops_file": (
            _file_evidence(custom_ops_file) if custom_ops_file is not None else None
        ),
        "error": "",
        "extension": extension,
        "module_file": (
            _file_evidence(module_file) if module_file is not None else None
        ),
        "op_schemas": schemas,
        "requested": True,
        "distribution": _distribution_evidence("vllm"),
        "native_wheel_sha256": os.environ.get(
            "SM121_VLLM_NATIVE_WHEEL_SHA256"
        ),
        "version": getattr(module, "__version__", None)
        or _package_versions().get("vllm"),
    }


def _validate_comparator_evidence(
    evidence: Mapping[str, Any],
    include_vllm: bool,
) -> None:
    source_pins = evidence["environment"]["source_pins"]
    cutlass = evidence["cutlass"]
    if not cutlass["initialized"] or cutlass["clean"] is not True:
        raise VersionLockError("CUTLASS checkout must be initialized and clean")
    if cutlass["commit"] != source_pins["cutlass_commit"]:
        raise VersionLockError(
            "CUTLASS checkout does not match the fixed latest release commit"
        )
    parent_gitlink = cutlass["parent_gitlink_commit"]
    if parent_gitlink is not None and parent_gitlink != cutlass["commit"]:
        raise VersionLockError(
            "parent CUTLASS gitlink does not match the checked-out commit"
        )

    runtime = evidence["runtime"]
    if not runtime["cuda"]["available"]:
        raise VersionLockError("CUDA is unavailable in the benchmark runtime")
    if runtime["gpu"] is None or runtime["gpu"]["compute_capability"] != [12, 1]:
        raise VersionLockError("fixed benchmark requires an SM121 GPU")

    cublaslt = evidence["cublaslt"]
    if cublaslt["loaded_sha256"] is None or cublaslt["version"] is None:
        raise VersionLockError("cuBLASLt library identity/version probe failed")
    if not evidence["tllm_extension"]["files"]:
        raise VersionLockError("tllm_linear_lite native extension was not loaded")

    packages = evidence["packages"]
    if packages["nvidia-cutlass-dsl"] != source_pins["cutedsl_version"]:
        raise VersionLockError(
            "CuTeDSL package version does not match the fixed latest version"
        )
    if include_vllm and packages["vllm"] != source_pins["vllm_version"]:
        raise VersionLockError(
            "vLLM package version does not match the fixed latest version"
        )


def collect_runtime_evidence(
    repo_root: str | Path,
    include_vllm: bool,
) -> dict[str, Any]:
    """Collect exact local runtime/source evidence without network access."""

    root = Path(repo_root).expanduser().resolve()
    if not (root / "tllm_linear_lite").is_dir():
        raise ValueError(f"not a tllm_linear_lite repository root: {root}")
    environment = _environment_evidence(include_vllm)
    torch = importlib.import_module("torch")
    runtime = _python_torch_cuda_evidence(torch)
    evidence = {
        "cublaslt": _library_evidence(
            "cublasLt",
            "libcublasLt",
            "cublasLtGetVersion",
        ),
        "cutedsl": _cutedsl_evidence(),
        "cutlass": _cutlass_evidence(root),
        "environment": environment,
        "packages": _package_versions(),
        "runtime": runtime,
        "source_tree": _source_tree_evidence(root),
        "tllm_extension": _extension_evidence(
            repo_root=root / "tllm_linear_lite",
            module_prefix="tllm_linear_lite._C",
            maps_token="/tllm_linear_lite/",
        ),
        "vllm": _vllm_evidence(torch, include_vllm),
    }
    _validate_comparator_evidence(evidence, include_vllm)
    return evidence
