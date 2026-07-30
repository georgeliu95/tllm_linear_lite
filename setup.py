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

"""
Build script for tllm_linear_lite CUDA extension.

Usage:
    pip install -e .          # editable install
    python setup.py build_ext --inplace  # build only

Build modes:
    TLLM_LINEAR_LITE_BUILD_MODE=auto      # default: full when CUDA>=13.1, else FP8-only
    TLLM_LINEAR_LITE_BUILD_MODE=full      # NVFP4 + FP8 blockscale
    TLLM_LINEAR_LITE_BUILD_MODE=fp8_only  # FP8 blockscale only, useful on Hopper/CUDA 12.x
    TLLM_LINEAR_LITE_BUILD_MODE=elementwise_only
                                           # fused elementwise extension only

After building, use the ops as:
    import tllm_linear_lite
    torch.ops.tllm_linear_lite.fp4_quantize(...)
    torch.ops.tllm_linear_lite.cublaslt_fp4_gemm(...)
"""

import json
import os
import subprocess
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.resolve()
QUANTIZE_DIR = ROOT_DIR / "quantize"
GEMM_DIR = ROOT_DIR / "gemm"
ELEMENTWISE_DIR = ROOT_DIR / "elementwise"

BUILD_MODE = os.environ.get(
    "TLLM_LINEAR_LITE_BUILD_MODE",
    "auto",
).strip().lower()
if BUILD_MODE not in {"auto", "full", "fp8_only", "elementwise_only"}:
    raise ValueError(
        "TLLM_LINEAR_LITE_BUILD_MODE must be one of: "
        "auto, full, fp8_only, elementwise_only"
    )


def _parse_cuda_version() -> tuple[int, int] | None:
    """Return CUDA toolkit major/minor from CUDA_HOME files when available."""
    cuda_home_str = CUDA_HOME or os.environ.get("CUDA_HOME")
    if not cuda_home_str:
        return None
    cuda_home = Path(cuda_home_str)

    version_json = cuda_home / "version.json"
    if version_json.exists():
        try:
            data = json.loads(version_json.read_text(encoding="utf-8"))
            version = data.get("cuda", {}).get("version") or data.get("cuda", {}).get("name", "")
            parts = str(version).split(".")
            return int(parts[0]), int(parts[1])
        except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
            pass

    version_txt = cuda_home / "version.txt"
    if version_txt.exists():
        try:
            text = version_txt.read_text(encoding="utf-8")
            for token in text.replace(",", " ").split():
                if token.count(".") >= 1 and token[0].isdigit():
                    parts = token.split(".")
                    return int(parts[0]), int(parts[1])
        except (OSError, ValueError, IndexError):
            pass

    nvcc = cuda_home / "bin" / "nvcc"
    if nvcc.exists():
        try:
            text = subprocess.check_output(
                [str(nvcc), "--version"],
                encoding="utf-8",
                stderr=subprocess.STDOUT,
            )
            for line in text.splitlines():
                if "release " not in line:
                    continue
                release = line.split("release ", 1)[1].split(",", 1)[0]
                parts = release.split(".")
                return int(parts[0]), int(parts[1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass

    return None


def _enable_fp4_sources() -> bool:
    """Select whether to build CUDA-13.1/Blackwell-only NVFP4 sources."""
    if BUILD_MODE in {"fp8_only", "elementwise_only"}:
        return False

    cuda_version = _parse_cuda_version()
    cuda_supports_fp4 = cuda_version is not None and cuda_version >= (13, 1)
    if BUILD_MODE == "full":
        if not cuda_supports_fp4:
            raise RuntimeError(
                "TLLM_LINEAR_LITE_BUILD_MODE=full requires CUDA Toolkit >= 13.1 "
                "for NVFP4 sources. Use TLLM_LINEAR_LITE_BUILD_MODE=fp8_only "
                "on CUDA 12.x Hopper systems."
            )
        return True

    return cuda_supports_fp4


# ---------------------------------------------------------------------------
# Source files
# ---------------------------------------------------------------------------
fp8_sources = [
    str(QUANTIZE_DIR / "fp8_blockscale_quantize_op.cu"),
    str(GEMM_DIR / "cublaslt_fp8_blockscale_gemm.cpp"),
    # FP8 blockscale arch-specific kernels (P2 / P3)
    str(GEMM_DIR / "sm89_fp8_blockscale_gemm_op.cu"),         # P2: Ada CUTLASS
    str(GEMM_DIR / "deep_gemm_fp8_blockscale_gemm_op.cu"),    # P3: Hopper deep_gemm JIT
]

elementwise_sources = [
    # Model-independent fused elementwise ops.
    str(ELEMENTWISE_DIR / "wan_qk_rope_op.cu"),
]

fp4_sources = [
    # NVFP4 quantize ops
    str(QUANTIZE_DIR / "quantization.cu"),
    str(QUANTIZE_DIR / "fp4_quantize_op.cu"),
    # NVFP4 GEMM ops
    str(GEMM_DIR / "cublaslt_fp4_gemm.cpp"),
    str(GEMM_DIR / "cuda_core_nvfp4_gemm.cu"),
    str(GEMM_DIR / "cutlass_fp4_gemm_op.cu"),
    # CUTLASS FP4 GEMM template instantiations (slow to compile, ~50 kernels each)
    str(GEMM_DIR / "cutlass_fp4" / "fp4_gemm_fp16.cu"),
    str(GEMM_DIR / "cutlass_fp4" / "fp4_gemm_bf16.cu"),
]

enable_fp4 = _enable_fp4_sources()

# ---------------------------------------------------------------------------
# trtllm_gen Blackwell FP8 backend (opt-in, OFF by default)
# ---------------------------------------------------------------------------
# Host-C++ TrtllmGenGemmRunner + generated export interface + INCBIN-embedded
# cubins. Build-gated via TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN so non-Blackwell /
# CUDA 12.x installs build unchanged and need no zstd tooling.
enable_trtllm_gen = (
    BUILD_MODE != "elementwise_only"
    and os.environ.get("TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN", "0").strip() == "1"
)
trtllm_gen_sources: list[str] = []
trtllm_gen_include_dirs: list[str] = []
trtllm_gen_cxx_flags: list[str] = []
if enable_trtllm_gen:
    import sys as _sys

    _sys.path.insert(0, str(ROOT_DIR / "build_support"))
    from gen_trtllm_gen_cubin_aggregator import generate as _gen_trtllm_gen_aggregator

    _TRTLLM_GEN_DIR = GEMM_DIR / "trtllm_gen"
    # Extract the vendored (git-LFS) cubins and emit the INCBIN aggregator .cpp.
    _aggregator_cpp, _extract_dir = _gen_trtllm_gen_aggregator(
        _TRTLLM_GEN_DIR / "trtllmGen_gemm_export" / "cubins",
        ROOT_DIR / "build" / "trtllm_gen_gen",
    )
    trtllm_gen_sources = [
        str(GEMM_DIR / "trtllm_gen_fp8_blockscale_gemm_op.cpp"),
        str(_TRTLLM_GEN_DIR / "KernelRunner.cpp"),
        _aggregator_cpp,
    ]
    trtllm_gen_include_dirs = [
        str(_TRTLLM_GEN_DIR),
        str(_TRTLLM_GEN_DIR / "trtllmGen_gemm_export"),
        str(_TRTLLM_GEN_DIR / "lite_compat"),
    ]
    # The export tree self-defines its check/log macros under
    # TLLM_GEN_EXPORT_INTERFACE; TLLM_ENABLE_CUDA enables the CUDA launch path.
    # -Wa,-I lets the aggregator's `.incbin` find the extracted raw cubins.
    trtllm_gen_cxx_flags = [
        "-DTLLM_GEN_EXPORT_INTERFACE",
        "-DTLLM_ENABLE_CUDA",
        f"-Wa,-I{_extract_dir}",
    ]

sources = (
    fp8_sources
    + (fp4_sources if enable_fp4 else [])
    + trtllm_gen_sources
)

# ---------------------------------------------------------------------------
# CUTLASS FP4 GEMM headers
# ---------------------------------------------------------------------------
CUTLASS_FP4_DIR = GEMM_DIR / "cutlass_fp4"

# ---------------------------------------------------------------------------
# CUTLASS (vendored, header-only)
# ---------------------------------------------------------------------------
CUTLASS_DIR = ROOT_DIR / "3rdparty" / "cutlass"
CUTLASS_INCLUDE = CUTLASS_DIR / "include"
CUTLASS_TOOLS_INCLUDE = CUTLASS_DIR / "tools" / "util" / "include"

# ---------------------------------------------------------------------------
# Compile flags
# ---------------------------------------------------------------------------
cxx_flags = [
    "-std=c++17",
    "-O3",
]

nvcc_flags = [
    "-std=c++17",
    "-O3",
    "--use_fast_math",
    "-DENABLE_BF16",
    "-DENABLE_FP8",
    # PyTorch's CUDAExtension defines __CUDA_NO_* conversion macros before
    # user flags. FP8 quantize kernels need half/bfloat16 <-> float conversion.
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    # Suppress annoying warnings from CUDA headers
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
]

if enable_fp4:
    nvcc_flags.extend([
        "-DENABLE_FP4",
        "-DUSING_OSS_CUTLASS_FP4_GEMM",
    ])

# trtllm_gen host sources (op wrapper, runner, cubin aggregator) need the
# export-interface defines and the assembler include path for the cubin
# aggregator's `.incbin`. No-op for the other .cpp sources.
cxx_flags.extend(trtllm_gen_cxx_flags)

# Let PyTorch's BuildExtension handle CUDA architectures via TORCH_CUDA_ARCH_LIST.
# Set a default if not already in the environment.
# NOTE: sm_100a (not sm_100) is required for Blackwell-specific instructions
# used in FP4 kernels (e2m1 conversion PTX, __nv_fp8_e8m0, etc.).
# The "a" suffix means architecture-specific (non-forward-compatible).
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    _archs = ["8.9", "9.0"]
    if enable_fp4:
        _archs += ["10.0a", "12.0a"]
    if enable_trtllm_gen:
        # Blackwell server SMs so the .cu device kernels (e.g. the FP8 quantizer)
        # run on B200 (sm_100) / GB300 (sm_103) when this backend is enabled.
        for _a in ("10.0a", "10.3a"):
            if _a not in _archs:
                _archs.append(_a)
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(_archs)

# Include paths.
# GEMM_DIR is essential: NVRTC at runtime resolves <deep_gemm/...> includes
# relative to it, and the vendored deep_gemm/ and ada_blockwise/ headers all
# live under GEMM_DIR.
include_dirs = [
    str(ELEMENTWISE_DIR),
    str(QUANTIZE_DIR),
    str(GEMM_DIR),
    str(CUTLASS_FP4_DIR),
    str(CUTLASS_INCLUDE),
    str(CUTLASS_TOOLS_INCLUDE),
] + trtllm_gen_include_dirs


def _env_paths(name: str) -> list[str]:
    value = os.environ.get(name, "")
    if not value:
        return []
    return [path for path in value.split(os.pathsep) if path]


include_dirs += _env_paths("TLLM_LINEAR_LITE_EXTRA_INCLUDE_DIRS")
library_dirs = _env_paths("TLLM_LINEAR_LITE_EXTRA_LIBRARY_DIRS")

# ---------------------------------------------------------------------------
# Library dependencies
# ---------------------------------------------------------------------------
# - cublasLt: FP4 + cuBLASLt FP8 BlockScale paths
# - nvrtc:    deep_gemm JIT compilation (P3)
# - cuda:     CUDA Driver API used by deep_gemm Runtime (cuLibraryLoad...)
libraries = ["cublasLt", "nvrtc", "cuda"]

# ---------------------------------------------------------------------------
# Extension
# ---------------------------------------------------------------------------
ext_modules = []
if BUILD_MODE != "elementwise_only":
    ext_modules.append(
        CUDAExtension(
            name="tllm_linear_lite._C",
            sources=sources,
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
        )
    )

ext_modules.append(
    CUDAExtension(
        name="tllm_linear_lite._elementwise_C",
        sources=elementwise_sources,
        include_dirs=[str(ELEMENTWISE_DIR)],
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    )
)

# ---------------------------------------------------------------------------
# Wheel packaging: ship the vendored trtllm-gen payload inside the package
# ---------------------------------------------------------------------------
class _BuildPyVendorTrtllmGen(_build_py):
    """When the trtllm_gen backend is built, copy its vendored payload (cubins,
    export/compat headers, build helper, provenance) into
    ``tllm_linear_lite/_vendor/`` in the build tree, so it ships inside the wheel
    and is reachable via ``importlib.resources`` from an installed path.

    Only runs for gate-on builds; gate-off wheels stay lean. The build-time cubin
    extraction still reads the original ``gemm/trtllm_gen`` source tree, so this
    copy is purely for the shipped/installed artifact.
    """

    def run(self):
        super().run()
        if not enable_trtllm_gen:
            return
        import shutil

        dst_root = Path(self.build_lib) / "tllm_linear_lite" / "_vendor"
        vend_dst = dst_root / "trtllm_gen"
        if vend_dst.exists():
            shutil.rmtree(vend_dst)
        shutil.copytree(GEMM_DIR / "trtllm_gen", vend_dst)
        shutil.copy2(
            ROOT_DIR / "build_support" / "gen_trtllm_gen_cubin_aggregator.py",
            dst_root / "gen_trtllm_gen_cubin_aggregator.py",
        )


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
setup(
    name="tllm_linear_lite",
    version="0.1.0",
    description=(
        "Standalone NVFP4 + FP8 blockscale quantize / GEMM ops "
        "(no TensorRT-LLM dependency)"
    ),
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension, "build_py": _BuildPyVendorTrtllmGen},
    python_requires=">=3.10",
    extras_require={
        "cutedsl": [
            "nvidia-cutlass-dsl[cu13]>=4.6.1",
            "cuda-core",
            "apache-tvm-ffi==0.1.12",
        ],
    },
)
