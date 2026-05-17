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
 * Standalone SM89 (Ada / L40 / L4) FP8 block-scaled GEMM for
 * tllm_linear_lite.
 *
 * Provides:
 *   torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm(
 *       a, b, scale_a, scale_b, out_dtype=None) -> Tensor
 *
 * Inputs and scale layouts (same as deep_gemm path):
 *   - a        : FP8 E4M3 [M, K], contiguous (row-major)
 *   - b        : FP8 E4M3 [N, K], contiguous (row-major)
 *   - scale_a  : FP32 [K/128, pad4(M)]  row-major   (DeepGemm act-scale layout)
 *   - scale_b  : FP32 [N/128, K/128]    row-major
 *
 * Backed by ada_blockwise/sm89_fp8_gemm_1d1d.cuh (CUTLASS / CUTE manual
 * kernel). Kernel tile shape is fixed at <32, 128, 128> with 3 stages, as in
 * the upstream TRT-LLM gemm_dispatch_sm89 (fp8_blockscale_gemm_kernel.cuh:681).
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

// Vendored SM89 CUTLASS / CUTE kernel headers.
#include "ada_blockwise/sm89_fp8_gemm_1d1d.cuh"

namespace tllm_linear_lite::sm89_blockscale
{

namespace
{

int getSMVersion()
{
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    return prop.major * 10 + prop.minor;
}

// Mirror of TRT-LLM gemm_dispatch_sm89
// (fp8_blockscale_gemm_kernel.cuh:681) — minus error-string conversion macros.
void run_sm89_gemm(void* mat_a, void* mat_b, void* mat_d, float* scales_a, float* scales_b, uint32_t shape_m,
    uint32_t shape_n, uint32_t shape_k, cudaStream_t stream)
{
    using ElementInput = cute::float_e4m3_t;
    using ElementOutput = cute::bfloat16_t;
    using ElementAccum = float;
    using ElementBlockScale = float;
    static constexpr int Stages = 3;
    using TileShape = cutlass::gemm::GemmShape<32, 128, 128>;
    using KT = ada_blockwise_gemm::AdaBlockwiseGemmTraits<ElementInput, ElementOutput, ElementAccum, ElementBlockScale,
        Stages, TileShape::kM, TileShape::kN, TileShape::kK>;
    using GemmKernel = ada_blockwise_gemm::AdaBlockwiseGemmKernel<KT>;

    static constexpr int kSmemSize = KT::kSmemSize;
    static constexpr int kThreadCount = KT::kThreadCount;
    int grid_m = (shape_m + KT::kTileM - 1) / KT::kTileM;
    int grid_n = (shape_n + KT::kTileN - 1) / KT::kTileN;
    int grid_k = 1;
    dim3 grid(grid_m, grid_n, grid_k);
    dim3 block(kThreadCount, 1, 1);

    auto result = cudaFuncSetAttribute(ada_blockwise_gemm::sm89_fp8_gemm_1d1d_impl<GemmKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSize);
    TORCH_CHECK(result == cudaSuccess, "sm89 kernel cudaFuncSetAttribute failed: ", cudaGetErrorString(result));

    ada_blockwise_gemm::sm89_fp8_gemm_1d1d_impl<GemmKernel>
        <<<grid, block, kSmemSize, stream>>>(shape_m, shape_n, shape_k, mat_a, mat_b, mat_d, scales_a, scales_b);

    result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, "sm89 kernel launch failed: ", cudaGetErrorString(result));
}

} // anonymous namespace

at::Tensor sm89_fp8_blockscale_gemm(at::Tensor const& a, at::Tensor const& b, at::Tensor const& scale_a,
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
    TORCH_CHECK(sm == 89,
        "sm89 FP8 blockscale GEMM only supports SM89 (Ada). Current SM=", sm,
        ". Use cublaslt_fp8_blockscale_gemm or deep_gemm_fp8_blockscale_gemm instead.");

    int64_t m = a.sizes()[0];
    int64_t n = b.sizes()[0];
    int64_t k = a.sizes()[1];
    TORCH_CHECK(k % 128 == 0, "K must be a multiple of 128, got ", k);
    TORCH_CHECK(n % 128 == 0,
        "SM89 kernel uses TileN=128 so N must be a multiple of 128, got ", n);

    int64_t k_blocks = k / 128;
    int64_t n_blocks = n / 128;
    int64_t m_padded = ((m + 3) / 4) * 4;

    TORCH_CHECK(scale_a.dim() == 2 && scale_a.sizes()[0] == k_blocks && scale_a.sizes()[1] == m_padded,
        "scale_a must have shape [K/128, pad4(M)]=[", k_blocks, ", ", m_padded, "] (DeepGemm layout), got ",
        scale_a.sizes());
    TORCH_CHECK(scale_b.dim() == 2 && scale_b.sizes()[0] == n_blocks && scale_b.sizes()[1] == k_blocks,
        "scale_b must have shape [N/128, K/128]=[", n_blocks, ", ", k_blocks, "], got ",
        scale_b.sizes());

    at::ScalarType dtype = out_dtype.value_or(at::ScalarType::BFloat16);
    TORCH_CHECK(dtype == at::ScalarType::BFloat16,
        "sm89 FP8 blockscale GEMM only supports BFloat16 output");
    at::Tensor out = at::empty({m, n}, a.options().dtype(dtype));

    at::cuda::CUDAGuard deviceGuard(a.device());
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();

    run_sm89_gemm(a.data_ptr(), b.data_ptr(), out.data_ptr(), scale_a.data_ptr<float>(), scale_b.data_ptr<float>(),
        static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k), stream);

    return out;
}

} // namespace tllm_linear_lite::sm89_blockscale

// ============================================================================
// Op registration
// ============================================================================

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def("sm89_fp8_blockscale_gemm(Tensor a, Tensor b, Tensor scale_a, Tensor scale_b, "
          "ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("sm89_fp8_blockscale_gemm",
        &tllm_linear_lite::sm89_blockscale::sm89_fp8_blockscale_gemm);
}
