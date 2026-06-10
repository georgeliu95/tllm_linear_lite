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

// Lite compat shim for tensorrt_llm/common/cudaUtils.h.
//
// The vendored trtllm-gen GEMM runner uses exactly one symbol from this header:
// tensorrt_llm::common::getSMVersion(). We reproduce its SM-compute-capability
// query (matching upstream behavior, including the 121 -> 120 GeForce remap)
// without pulling in TRT-LLM's wider cuda utilities. Defined in plain
// tensorrt_llm::common to match the fully-qualified call site in KernelRunner.

#pragma once

#include <cuda_runtime_api.h>

namespace tensorrt_llm
{
namespace common
{
inline int getSMVersion(bool queryRealSmArch = false)
{
    int device = -1;
    cudaGetDevice(&device);
    int sm_major = 0;
    int sm_minor = 0;
    cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device);
    int const sm = sm_major * 10 + sm_minor;
    // Match upstream: SM 12.1 GeForce reports as 120 unless the real arch is requested.
    if (sm == 121 && !queryRealSmArch)
    {
        return 120;
    }
    return sm;
}
} // namespace common
} // namespace tensorrt_llm
