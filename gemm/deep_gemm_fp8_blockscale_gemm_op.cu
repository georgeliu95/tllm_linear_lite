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
 * Standalone Hopper (SM90) FP8 block-scaled GEMM for tllm_linear_lite,
 * powered by the DeepSeek deep_gemm NVRTC JIT kernel.
 *
 * Provides:
 *   torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm(
 *       a, b, scale_a, scale_b, out_dtype=None) -> Tensor
 *
 * Inputs and scale layouts:
 *   - a        : FP8 E4M3 [M, K], contiguous (row-major)
 *   - b        : FP8 E4M3 [N, K], contiguous (row-major)
 *   - scale_a  : FP32 [K/128, pad4(M)]  row-major   (DeepGemm act-scale layout)
 *   - scale_b  : FP32 [N/128, K/128]    row-major   (matches cuBLASLt BLK128x128)
 *
 * This is the SM90-only path. SM != 90 will raise. The first call for a
 * given (N, K, block_m, block_n, num_stages, num_tma_multicast, GemmType)
 * tuple JIT-compiles the kernel via NVRTC and caches it on disk
 * (default $HOME/.cache/tllm_linear_lite_dg/cache; override via
 * TRTLLM_DG_CACHE_DIR).
 *
 * The vendored deep_gemm headers live in gemm/deep_gemm/. Because
 * compiler.cuh and jit_utils.cuh define several non-inline free functions
 * (getJitIncludeDirs, gemm_type_to_string, etc.), this TU is intentionally
 * the *only* place that pulls in deep_gemm/fp8_gemm.cuh — sharing those
 * symbols across .cu files would trigger ODR errors at link time.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

// deep_gemm vendored headers (must include fp8_gemm.cuh from exactly one TU).
#include "deep_gemm/fp8_gemm.cuh"

namespace tllm_linear_lite::deep_gemm_blockscale
{

namespace
{

int getMultiProcessorCount()
{
    int nSM = 0;
    int deviceID = 0;
    cudaGetDevice(&deviceID);
    cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, deviceID);
    return nSM;
}

int getSMVersion()
{
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    return prop.major * 10 + prop.minor;
}

cudaDataType_t toCudaDataType(at::ScalarType dtype)
{
    switch (dtype)
    {
    case at::ScalarType::BFloat16: return CUDA_R_16BF;
    default:
        throw std::runtime_error(
            "deep_gemm FP8 blockscale GEMM only supports BFloat16 output (got non-bf16)");
    }
}

// Mirror of TRT-LLM gemm_dispatch (fp8_blockscale_gemm_kernel.cuh:640).
// Selects block sizes, builds the JIT runtime, runs the kernel.
void run_deep_gemm(void* mat_a, int ld_a, void* mat_b, int ld_b, void* mat_d, int ld_d, float* scales_a,
    float* scales_b, uint32_t shape_m, uint32_t shape_n, uint32_t shape_k, cudaStream_t stream)
{
    int num_device_sms = getMultiProcessorCount();
    constexpr uint32_t block_k = 128;
    constexpr uint32_t num_problems = 1;

    uint32_t const m_threshold = 32;
    if (shape_m >= m_threshold)
    {
        auto [best_block_m, best_block_n, best_num_stages, best_num_tma_multicast, best_smem_size]
            = ::deep_gemm::jit::get_best_gemm_config(shape_m, shape_n, shape_k, num_problems, num_device_sms);

        auto runtime = ::deep_gemm::jit::getGlobalCompiler().build(shape_n, shape_k, best_block_m, best_block_n,
            block_k, num_problems, best_num_stages, best_num_tma_multicast, ::deep_gemm::GemmType::Normal);
        auto kernel = reinterpret_cast<cudaKernel_t>(runtime->getKernel());
        ::deep_gemm::runGemm(kernel, mat_a, ld_a, mat_b, ld_b, mat_d, ld_d, scales_a, scales_b, shape_m, shape_n,
            shape_k, best_block_m, best_block_n, block_k, num_problems, best_num_tma_multicast,
            ::deep_gemm::GemmType::Normal, static_cast<int*>(nullptr), stream, num_device_sms,
            static_cast<uint32_t>(best_smem_size));
    }
    else
    {
        // Small-M: swap A/B so the kernel ratio is favorable.
        auto [best_block_m, best_block_n, best_num_stages, best_num_tma_multicast, best_smem_size]
            = ::deep_gemm::jit::get_best_gemm_config(
                shape_n, shape_m, shape_k, num_problems, num_device_sms, false, true);
        auto runtime = ::deep_gemm::jit::getGlobalCompiler().build(shape_n, shape_k, best_block_m, best_block_n,
            block_k, num_problems, best_num_stages, best_num_tma_multicast, ::deep_gemm::GemmType::Normal, true);
        auto kernel = reinterpret_cast<cudaKernel_t>(runtime->getKernel());
        ::deep_gemm::runGemmSwapAB(kernel, mat_b, ld_b, mat_a, ld_a, mat_d, ld_d, scales_b, scales_a, shape_n, shape_m,
            shape_k, best_block_m, best_block_n, block_k, num_problems, best_num_tma_multicast,
            ::deep_gemm::GemmType::Normal, static_cast<int*>(nullptr), stream, num_device_sms,
            static_cast<uint32_t>(best_smem_size));
    }
}

} // anonymous namespace

at::Tensor deep_gemm_fp8_blockscale_gemm(at::Tensor const& a, at::Tensor const& b, at::Tensor const& scale_a,
    at::Tensor const& scale_b, std::optional<c10::ScalarType> out_dtype)
{
    TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(a.scalar_type() == at::ScalarType::Float8_e4m3fn, "a must be FP8 E4M3");
    TORCH_CHECK(b.scalar_type() == at::ScalarType::Float8_e4m3fn, "b must be FP8 E4M3");
    TORCH_CHECK(scale_a.scalar_type() == at::ScalarType::Float, "scale_a must be float32");
    TORCH_CHECK(scale_b.scalar_type() == at::ScalarType::Float, "scale_b must be float32");
    TORCH_CHECK(scale_a.is_contiguous() && scale_b.is_contiguous(), "scale tensors must be contiguous");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D");
    TORCH_CHECK(a.sizes()[1] == b.sizes()[1], "a.shape[1] (", a.sizes()[1],
        ") must equal b.shape[1] (", b.sizes()[1], ")");

    int sm = getSMVersion();
    TORCH_CHECK(sm == 90,
        "deep_gemm FP8 blockscale GEMM only supports SM90 (Hopper). Current SM=", sm,
        ". Use cublaslt_fp8_blockscale_gemm instead.");

    int64_t m = a.sizes()[0];
    int64_t n = b.sizes()[0];
    int64_t k = a.sizes()[1];
    TORCH_CHECK(k % 128 == 0, "K must be a multiple of 128, got ", k);
    TORCH_CHECK(n % 16 == 0, "N must be a multiple of 16, got ", n);

    int64_t k_blocks = k / 128;
    int64_t n_blocks = (n + 127) / 128;
    int64_t m_padded = ((m + 3) / 4) * 4;

    // scale_a layout is (K/128, pad4(M)) row-major (DeepGemm layout).
    TORCH_CHECK(scale_a.dim() == 2 && scale_a.sizes()[0] == k_blocks && scale_a.sizes()[1] == m_padded,
        "scale_a must have shape [K/128, pad4(M)]=[", k_blocks, ", ", m_padded, "] (DeepGemm layout), got ",
        scale_a.sizes());
    TORCH_CHECK(scale_b.dim() == 2 && scale_b.sizes()[0] == n_blocks && scale_b.sizes()[1] == k_blocks,
        "scale_b must have shape [ceil(N/128), K/128]=[", n_blocks, ", ", k_blocks, "], got ",
        scale_b.sizes());

    at::ScalarType dtype = out_dtype.value_or(at::ScalarType::BFloat16);
    (void) toCudaDataType(dtype); // BF16 enforced.
    at::Tensor out = at::empty({m, n}, a.options().dtype(dtype));

    at::cuda::CUDAGuard deviceGuard(a.device());
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();

    run_deep_gemm(
        a.data_ptr(), static_cast<int>(k),
        b.data_ptr(), static_cast<int>(k),
        out.data_ptr(), static_cast<int>(n),
        scale_a.data_ptr<float>(), scale_b.data_ptr<float>(),
        static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k),
        stream);

    return out;
}

} // namespace tllm_linear_lite::deep_gemm_blockscale

// ============================================================================
// Op registration
// ============================================================================

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def("deep_gemm_fp8_blockscale_gemm(Tensor a, Tensor b, Tensor scale_a, Tensor scale_b, "
          "ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("deep_gemm_fp8_blockscale_gemm",
        &tllm_linear_lite::deep_gemm_blockscale::deep_gemm_fp8_blockscale_gemm);
}
