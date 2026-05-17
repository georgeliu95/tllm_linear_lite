/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * [Standalone -- new file]
 *
 * lite_compat.h - Minimal compatibility shim for vendored deep_gemm/.
 *
 * The deep_gemm headers vendored from TensorRT-LLM use a handful of
 * TLLM_*-style macros and ``tensorrt_llm::common::getSMVersion()``. This
 * file provides drop-in replacements so the vendored headers compile inside
 * tllm_linear_lite without dragging in the full tensorrt_llm namespace.
 *
 * NOTE: This header is the only place where deep_gemm headers were patched
 * after vendoring. All other deep_gemm/*.cuh files are byte-identical to
 * the upstream TensorRT-LLM revision.
 */

#pragma once

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

// ===========================================================================
// SM version (replaces tensorrt_llm::common::getSMVersion)
// ===========================================================================

namespace tensorrt_llm
{
namespace common
{

inline int getSMVersion()
{
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    return prop.major * 10 + prop.minor;
}

inline int getMultiProcessorCount()
{
    int nSM = 0;
    int deviceID = 0;
    cudaGetDevice(&deviceID);
    cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, deviceID);
    return nSM;
}

} // namespace common
} // namespace tensorrt_llm

// ===========================================================================
// Logging / throw macros (replace TLLM_LOG_*, TLLM_THROW)
//
// deep_gemm/compiler.cuh logs at INFO/WARNING/ERROR. We route everything
// to stderr at WARNING+ and silence INFO unless TLLM_LINEAR_LITE_DG_DEBUG=1.
// ===========================================================================

namespace tllm_linear_lite
{
namespace dg_log
{

inline bool dg_debug_enabled()
{
    static bool enabled = []
    {
        char const* env = std::getenv("TLLM_LINEAR_LITE_DG_DEBUG");
        return env != nullptr && std::string(env) == "1";
    }();
    return enabled;
}

inline void log_info(char const* fmt, ...)
{
    if (!dg_debug_enabled())
    {
        return;
    }
    std::fputs("[deep_gemm INFO] ", stderr);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

inline void log_warning(char const* fmt, ...)
{
    std::fputs("[deep_gemm WARN] ", stderr);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

inline void log_error(char const* fmt, ...)
{
    std::fputs("[deep_gemm ERROR] ", stderr);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

[[noreturn]] inline void throw_formatted(char const* fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw std::runtime_error(std::string("[deep_gemm] ") + buf);
}

} // namespace dg_log
} // namespace tllm_linear_lite

#define TLLM_LOG_INFO(fmt, ...) ::tllm_linear_lite::dg_log::log_info(fmt, ##__VA_ARGS__)
#define TLLM_LOG_WARNING(fmt, ...) ::tllm_linear_lite::dg_log::log_warning(fmt, ##__VA_ARGS__)
#define TLLM_LOG_ERROR(fmt, ...) ::tllm_linear_lite::dg_log::log_error(fmt, ##__VA_ARGS__)
#define TLLM_THROW(fmt, ...) ::tllm_linear_lite::dg_log::throw_formatted(fmt, ##__VA_ARGS__)

// ===========================================================================
// JIT include directory discovery (replaces pip show tensorrt_llm logic)
//
// NVRTC needs to locate <deep_gemm/nvrtc_std.cuh>, <deep_gemm/nvrtc_cutlass.cuh>
// and <deep_gemm/fp8_gemm_impl.cuh> at compile time. The TRT-LLM original
// queries `pip show tensorrt_llm` for an install location; we replace that
// with one of the following, in order:
//
//   1. Env var ``TLLM_LINEAR_LITE_DG_INCLUDE_DIR`` (semicolon-separated paths)
//   2. CUDA toolkit include directories, for headers such as <cuda_bf16.h>.
//   3. The directory containing this header file, as produced by ``__FILE__``
//      at compile time (i.e. wherever the .so was built from).
//
// If neither yields a path containing deep_gemm/, the user gets a clear
// runtime error pointing them at the env var.
// ===========================================================================

#include <filesystem>
#include <vector>

namespace tllm_linear_lite
{
namespace dg_log
{

inline void append_unique_include_dir(
    std::vector<std::filesystem::path>& dirs, std::filesystem::path const& dir, bool require_exists)
{
    if (dir.empty())
    {
        return;
    }
    if (require_exists && !std::filesystem::exists(dir))
    {
        return;
    }
    auto normalized = dir.lexically_normal();
    if (std::find(dirs.begin(), dirs.end(), normalized) == dirs.end())
    {
        dirs.push_back(normalized);
    }
}

inline std::vector<std::filesystem::path> get_jit_include_dirs()
{
    std::vector<std::filesystem::path> dirs;

    // (1) Env var override.
    if (char const* env = std::getenv("TLLM_LINEAR_LITE_DG_INCLUDE_DIR"))
    {
        std::string s(env);
        size_t start = 0;
        while (start <= s.size())
        {
            size_t end = s.find(';', start);
            if (end == std::string::npos) end = s.size();
            if (end > start)
            {
                append_unique_include_dir(dirs, std::filesystem::path(s.substr(start, end - start)), false);
            }
            start = end + 1;
        }
    }

    // (2) CUDA headers used by generated NVRTC sources.
    if (char const* cuda_home = std::getenv("CUDA_HOME"))
    {
        append_unique_include_dir(dirs, std::filesystem::path(cuda_home) / "include", true);
    }
    if (char const* cuda_path = std::getenv("CUDA_PATH"))
    {
        append_unique_include_dir(dirs, std::filesystem::path(cuda_path) / "include", true);
    }
    append_unique_include_dir(dirs, std::filesystem::path("/usr/local/cuda/include"), true);

    // (3) Derive from __FILE__ (the absolute path baked in at build time).
    // The vendored layout is .../gemm/deep_gemm/lite_compat.h, so the
    // include root that NVRTC needs is the parent directory (which contains
    // a "deep_gemm" subdirectory).
    std::filesystem::path here(__FILE__);
    std::filesystem::path deep_gemm_dir = here.parent_path();          // .../gemm/deep_gemm
    std::filesystem::path include_root = deep_gemm_dir.parent_path(); // .../gemm
    if (std::filesystem::exists(include_root / "deep_gemm"))
    {
        append_unique_include_dir(dirs, include_root, true);
    }

    return dirs;
}

} // namespace dg_log
} // namespace tllm_linear_lite
