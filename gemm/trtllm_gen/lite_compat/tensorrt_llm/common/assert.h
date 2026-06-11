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

// Lite compat shim for tensorrt_llm/common/assert.h.
//
// The vendored trtllm-gen GEMM export tree (KernelRunner + GemmInterface) uses
// only TLLM_CHECK and TLLM_CHECK_WITH_INFO from this header (TLLM_CHECK_ERROR /
// TLLM_LOG_* are self-defined inside GemmOptions.h under TLLM_GEN_EXPORT_INTERFACE).
// We map both to a plain std::runtime_error throw so the runner has no dependency
// on TRT-LLM's logging / exception machinery. The throwing helper lives in the
// exact namespace the upstream macros qualify against (tensorrt_llm::common).

#pragma once

#include "tensorrt_llm/common/config.h"

#include <stdexcept>
#include <string>

namespace tensorrt_llm
{
namespace common
{
// Defined in plain (non-ABI-versioned) tensorrt_llm::common so that the
// fully-qualified references emitted by the macros below resolve directly.
[[noreturn]] inline void liteCheckFailed(char const* file, int line, std::string const& msg)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + msg);
}
} // namespace common
} // namespace tensorrt_llm

#if defined(_WIN32)
#define TLLM_LIKELY(x) (x)
#define TLLM_UNLIKELY(x) (x)
#else
#define TLLM_LIKELY(x) __builtin_expect((x), 1)
#define TLLM_UNLIKELY(x) __builtin_expect((x), 0)
#endif

#define TLLM_CHECK(val)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(!static_cast<bool>(val)))                                                                    \
        {                                                                                                              \
            ::tensorrt_llm::common::liteCheckFailed(__FILE__, __LINE__, #val);                                         \
        }                                                                                                              \
    } while (0)

// The vendored callers pass a plain message string for `info`; any printf-style
// trailing arguments are intentionally not formatted here (no caller uses them).
#define TLLM_CHECK_WITH_INFO(val, info, ...)                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        if (TLLM_UNLIKELY(!static_cast<bool>(val)))                                                                    \
        {                                                                                                              \
            ::tensorrt_llm::common::liteCheckFailed(__FILE__, __LINE__, (info));                                       \
        }                                                                                                              \
    } while (0)
