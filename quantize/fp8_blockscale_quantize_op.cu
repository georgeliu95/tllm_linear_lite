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
 * [Standalone -- new file, derived from TensorRT-LLM]
 *
 * FP8 block-scale quantize kernels and PyTorch ops for tllm_linear_lite.
 *
 * Derived from TensorRT-LLM's
 *   cpp/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/
 *     fp8_blockscale_gemm_kernel.cuh
 * (Apache 2.0 License). Two kernels are ported:
 *   - scale_1x128_kernel  (activation: 1x128 per-row block, FP32 scale, optional UE8M0)
 *   - scale_128x128_kernel (weight: 128x128 block, FP32 scale)
 *
 * Two scale-factor layouts are supported (sf_layout parameter):
 *   0 = ROW_MAJOR    (M, K/128)        — required by cuBLASLt VEC128_32F
 *   1 = DEEPGEMM     (K/128, pad4(M))  — required by TRT-LLM deep_gemm
 * The 128x128 kernel always writes (N/128, K/128) row-major, which matches both
 * cuBLASLt BLK128x128_32F and TRT-LLM deep_gemm.
 *
 * Registered ops:
 *   torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128(
 *       input: Tensor[M, K] bf16/fp16,
 *       sf_layout: int,
 *       use_ue8m0: bool,
 *   ) -> (Tensor fp8[M, K], Tensor scales[...])
 *
 *   torch.ops.tllm_linear_lite.fp8_blockscale_quantize_128x128(
 *       input: Tensor[N, K] bf16/fp16,
 *   ) -> (Tensor fp8[N, K], Tensor scales[N/128, K/128])
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "tllm_compat.cuh"

namespace tllm_linear_lite::fp8_blockscale
{

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

template <typename T>
__device__ __host__ constexpr T div_up(T a, int b)
{
    return (a + b - 1) / b;
}

template <typename T>
__forceinline__ __device__ T find_max_elem_in_warp(T value)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        value = T(::max(float(value), __shfl_down_sync(0xFFFFFFFF, float(value), offset)));
    }
    value = T(__shfl_sync(0xffffffff, float(value), 0));
    return value;
}

// ---------------------------------------------------------------------------
// scale_1x128_kernel
//   - Input  [M, K] (bf16/fp16), row-major
//   - Output [M, K] (fp8_e4m3),  row-major
//   - Scales depend on SF_LAYOUT:
//       0 (ROW_MAJOR): [M,        K/128]   row-major  (cuBLASLt VEC128)
//       1 (DEEPGEMM):  [K/128, pad4(M)]   row-major  (TRT-LLM deep_gemm)
//   - Each warp processes one (row, K-block-of-128) tile.
// ---------------------------------------------------------------------------
template <typename InputType, typename OutputType, int SF_LAYOUT, bool USE_UE8M0>
__global__ void scale_1x128_kernel(OutputType* output, float* scales, InputType const* input, int dim_x /* K */,
    int dim_y /* M */, int sf_stride /* row stride of scales in fp32 elems */)
{
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
    int const k_blocks = div_up(dim_x, 128);
    using Input2Type = typename std::conditional<std::is_same<InputType, half>::value, half2, __nv_bfloat162>::type;

    int total_tiles = k_blocks * dim_y;
    for (int warp_idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32; warp_idx < total_tiles;
         warp_idx += gridDim.x * blockDim.x / 32)
    {
        int row = warp_idx / k_blocks;
        int kblk = warp_idx % k_blocks;

        InputType const* input_line = input + (size_t) row * dim_x + (size_t) kblk * 128;
        InputType input_amax = InputType(0);
        int lane_id_x2 = (threadIdx.x % 32) * 2;

        // Each thread reads 4 elements (2 half2 / bfloat162) across the 128-element block.
        Input2Type input_frag2[2] = {Input2Type(0, 0), Input2Type(0, 0)};
#pragma unroll
        for (int i = 0; i < 2; i++)
        {
            if (kblk * 128 + i * 64 + lane_id_x2 < dim_x)
            {
                input_frag2[i] = *((Input2Type const*) input_line + lane_id_x2 / 2);
            }
            input_line += 64;
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
        {
            if (kblk * 128 + i * 64 + lane_id_x2 < dim_x)
            {
                input_amax = InputType(__hmax(input_amax,
                    __hmax(__habs(input_frag2[i].x), __habs(input_frag2[i].y))));
            }
        }

        InputType amax = find_max_elem_in_warp(input_amax);
        amax = tensorrt_llm::common::cuda_max(amax, InputType(1e-10f));

        float quant_scale = 448.f / float(amax);
        float dequant_scale;

        if constexpr (USE_UE8M0)
        {
            // Round dequant scale to UE8M0 (power of 2).
            float dequant_scale_raw = 1.f / quant_scale;
            __nv_fp8_e8m0 ue8m0_scale;
            ue8m0_scale.__x
                = __nv_cvt_float_to_e8m0(dequant_scale_raw, __NV_SATFINITE, cudaRoundPosInf);
            dequant_scale = float(ue8m0_scale);
            quant_scale = dequant_scale != 0.f ? 1.f / dequant_scale : 1.f;
        }
        else
        {
            dequant_scale = 1.f / quant_scale;
        }

        if (lane_id_x2 == 0)
        {
            if constexpr (SF_LAYOUT == 0)
            {
                // Row-major (M, K/128): scales[row, kblk]
                scales[(size_t) row * sf_stride + kblk] = dequant_scale;
            }
            else
            {
                // DeepGemm (K/128, pad4(M)): scales[kblk, row]
                scales[(size_t) kblk * sf_stride + row] = dequant_scale;
            }
        }

        OutputType* output_line = output + (size_t) row * dim_x + (size_t) kblk * 128;
#pragma unroll
        for (int i = 0; i < 2; i++)
        {
            if (kblk * 128 + i * 64 + lane_id_x2 < dim_x)
            {
                float value_1 = float(input_frag2[i].x) * quant_scale;
                float value_2 = float(input_frag2[i].y) * quant_scale;
                output_line[lane_id_x2] = OutputType(value_1);
                output_line[lane_id_x2 + 1] = OutputType(value_2);
            }
            output_line += 64;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// scale_128x128_kernel
//   - Input  [N, K] (bf16/fp16), row-major
//   - Output [N, K] (fp8_e4m3),  row-major
//   - Scales [N/128, K/128] row-major (always — matches cuBLASLt BLK128x128_32F
//     and TRT-LLM deep_gemm).
//   - Each warp processes one (128 x 128) tile, scanning over 128 rows.
// ---------------------------------------------------------------------------
template <typename InputType, typename OutputType>
__global__ void scale_128x128_kernel(
    OutputType* output, float* scales, InputType const* input, int dim_x /* K */, int dim_y /* N */)
{
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
    int n_blocks = div_up(dim_y, 128);
    int k_blocks = div_up(dim_x, 128);

    for (int warp_idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32; warp_idx < n_blocks * k_blocks;
         warp_idx += gridDim.x * blockDim.x / 32)
    {
        int nblk = warp_idx / k_blocks;
        int kblk = warp_idx % k_blocks;

        // -- Compute amax over 128 rows x 128 cols (1 warp per tile).
        InputType const* tile_origin = input + (size_t) nblk * 128 * dim_x + (size_t) kblk * 128;
        InputType input_amax = InputType(0);
        int lane_id = threadIdx.x % 32;

        for (int i = 0; i < 128; i++)
        {
            if (nblk * 128 + i >= dim_y)
            {
                break;
            }
            InputType const* row_ptr = tile_origin + (size_t) i * dim_x;
            for (int j = 0; j < 4; j++)
            {
                int col = kblk * 128 + j * 32 + lane_id;
                if (col >= dim_x)
                {
                    break;
                }
                input_amax = InputType(::max(float(input_amax),
                    fabsf(float(row_ptr[j * 32 + lane_id]))));
            }
        }

        InputType amax = find_max_elem_in_warp(input_amax);
        amax = tensorrt_llm::common::cuda_max(amax, InputType(1e-10f));
        float quant_scale = 448.f / float(amax);
        float dequant_scale = 1.f / quant_scale;

        if (lane_id == 0)
        {
            scales[(size_t) nblk * k_blocks + kblk] = dequant_scale;
        }

        // -- Quantize the same 128x128 tile.
        OutputType* out_origin = output + (size_t) nblk * 128 * dim_x + (size_t) kblk * 128;
        for (int i = 0; i < 128; i++)
        {
            if (nblk * 128 + i >= dim_y)
            {
                break;
            }
            InputType const* row_in = tile_origin + (size_t) i * dim_x;
            OutputType* row_out = out_origin + (size_t) i * dim_x;
            for (int j = 0; j < 4; j++)
            {
                int col = kblk * 128 + j * 32 + lane_id;
                if (col >= dim_x)
                {
                    break;
                }
                row_out[j * 32 + lane_id] = OutputType(float(row_in[j * 32 + lane_id]) * quant_scale);
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

namespace
{

int getMultiProcessorCount()
{
    return tensorrt_llm::common::getMultiProcessorCount();
}

void checkMinSM89(char const* op_name)
{
    int sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm >= 89,
        op_name, " requires SM89 or newer because the FP8 blockscale kernels are guarded by "
        "__CUDA_ARCH__ >= 890. Current SM=", sm);
}

void checkLaunch(char const* kernel_name)
{
    cudaError_t result = cudaGetLastError();
    TORCH_CHECK(result == cudaSuccess, kernel_name, " launch failed: ", cudaGetErrorString(result));
}

template <typename InputType, typename OutputType, int SF_LAYOUT>
void launch_1x128(OutputType* output, float* scales, InputType const* input, int dim_x, int dim_y, int sf_stride,
    bool use_ue8m0, cudaStream_t stream)
{
    int num_sms = getMultiProcessorCount();
    dim3 grid(num_sms * 8);
    dim3 block(256);
    if (use_ue8m0)
    {
        scale_1x128_kernel<InputType, OutputType, SF_LAYOUT, true>
            <<<grid, block, 0, stream>>>(output, scales, input, dim_x, dim_y, sf_stride);
    }
    else
    {
        scale_1x128_kernel<InputType, OutputType, SF_LAYOUT, false>
            <<<grid, block, 0, stream>>>(output, scales, input, dim_x, dim_y, sf_stride);
    }
    checkLaunch("scale_1x128_kernel");
}

} // namespace

// ---------------------------------------------------------------------------
// PyTorch ops
// ---------------------------------------------------------------------------

/// Quantize a 2D bf16/fp16 tensor to FP8 E4M3 with per-row 1x128 block scaling.
///
/// @param input      [M, K] tensor, bf16 or fp16, CUDA, contiguous.
/// @param sf_layout  0 = ROW_MAJOR (M, K/128) row-major  (cuBLASLt)
///                   1 = DEEPGEMM  (K/128, pad4(M)) row-major  (TRT-LLM deep_gemm)
/// @param use_ue8m0  If true, dequant scale is rounded to UE8M0 (power-of-two)
///                   then re-encoded back to FP32. Stored format is still FP32.
/// @return (fp8[M, K], scales[...]) tuple.
std::tuple<at::Tensor, at::Tensor> fp8_blockscale_quantize_1x128(
    at::Tensor const& input, int64_t sf_layout, bool use_ue8m0)
{
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 2, "input must be 2D, got ", input.dim());
    TORCH_CHECK(sf_layout == 0 || sf_layout == 1, "sf_layout must be 0 (ROW_MAJOR) or 1 (DEEPGEMM)");

    int64_t M = input.sizes()[0];
    int64_t K = input.sizes()[1];
    TORCH_CHECK(K % 16 == 0, "K must be a multiple of 16, got ", K);

    at::cuda::CUDAGuard deviceGuard(input.device());
    checkMinSM89("fp8_blockscale_quantize_1x128");
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();

    auto out_options = input.options().dtype(at::ScalarType::Float8_e4m3fn);
    at::Tensor fp8 = at::empty({M, K}, out_options);

    int64_t k_blocks = (K + 127) / 128;
    at::Tensor scales;
    int sf_stride;
    if (sf_layout == 0)
    {
        // Row-major (M, K/128). Padding is not required by cuBLASLt but
        // we keep the buffer compact.
        scales = at::empty({M, k_blocks}, input.options().dtype(at::ScalarType::Float));
        sf_stride = static_cast<int>(k_blocks);
    }
    else
    {
        // DeepGemm (K/128, pad4(M)) -- the leading dim is pad4(M).
        int64_t m_padded = ((M + 3) / 4) * 4;
        scales = at::empty({k_blocks, m_padded}, input.options().dtype(at::ScalarType::Float));
        sf_stride = static_cast<int>(m_padded);
    }

    auto dispatch = [&](auto input_type_tag)
    {
        using IT = decltype(input_type_tag);
        if (sf_layout == 0)
        {
            launch_1x128<IT, __nv_fp8_e4m3, 0>(reinterpret_cast<__nv_fp8_e4m3*>(fp8.data_ptr()),
                scales.data_ptr<float>(), reinterpret_cast<IT const*>(input.data_ptr()),
                static_cast<int>(K), static_cast<int>(M), sf_stride, use_ue8m0, stream);
        }
        else
        {
            launch_1x128<IT, __nv_fp8_e4m3, 1>(reinterpret_cast<__nv_fp8_e4m3*>(fp8.data_ptr()),
                scales.data_ptr<float>(), reinterpret_cast<IT const*>(input.data_ptr()),
                static_cast<int>(K), static_cast<int>(M), sf_stride, use_ue8m0, stream);
        }
    };

    if (input.scalar_type() == at::ScalarType::BFloat16)
    {
        dispatch(__nv_bfloat16{});
    }
    else if (input.scalar_type() == at::ScalarType::Half)
    {
        dispatch(half{});
    }
    else
    {
        TORCH_CHECK(false, "input dtype must be bfloat16 or float16, got ", input.scalar_type());
    }

    return {fp8, scales};
}

/// Quantize a 2D bf16/fp16 tensor to FP8 E4M3 with 128x128 block scaling.
///
/// @param input  [N, K] tensor, bf16 or fp16, CUDA, contiguous.
/// @return (fp8[N, K], scales[N/128, K/128]) tuple.
std::tuple<at::Tensor, at::Tensor> fp8_blockscale_quantize_128x128(at::Tensor const& input)
{
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 2, "input must be 2D, got ", input.dim());

    int64_t N = input.sizes()[0];
    int64_t K = input.sizes()[1];
    TORCH_CHECK(K % 16 == 0, "K must be a multiple of 16, got ", K);

    at::cuda::CUDAGuard deviceGuard(input.device());
    checkMinSM89("fp8_blockscale_quantize_128x128");
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();

    int64_t n_blocks = (N + 127) / 128;
    int64_t k_blocks = (K + 127) / 128;

    auto out_options = input.options().dtype(at::ScalarType::Float8_e4m3fn);
    at::Tensor fp8 = at::empty({N, K}, out_options);
    at::Tensor scales = at::empty({n_blocks, k_blocks}, input.options().dtype(at::ScalarType::Float));

    int num_sms = getMultiProcessorCount();
    dim3 grid(num_sms);
    dim3 block(256);

    if (input.scalar_type() == at::ScalarType::BFloat16)
    {
        scale_128x128_kernel<__nv_bfloat16, __nv_fp8_e4m3>
            <<<grid, block, 0, stream>>>(reinterpret_cast<__nv_fp8_e4m3*>(fp8.data_ptr()),
                scales.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),
                static_cast<int>(K), static_cast<int>(N));
    }
    else if (input.scalar_type() == at::ScalarType::Half)
    {
        scale_128x128_kernel<half, __nv_fp8_e4m3>
            <<<grid, block, 0, stream>>>(reinterpret_cast<__nv_fp8_e4m3*>(fp8.data_ptr()),
                scales.data_ptr<float>(),
                reinterpret_cast<half const*>(input.data_ptr()),
                static_cast<int>(K), static_cast<int>(N));
    }
    else
    {
        TORCH_CHECK(false, "input dtype must be bfloat16 or float16, got ", input.scalar_type());
    }

    checkLaunch("scale_128x128_kernel");

    return {fp8, scales};
}

} // namespace tllm_linear_lite::fp8_blockscale

// ---------------------------------------------------------------------------
// Op registration
// ---------------------------------------------------------------------------

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def(
        "fp8_blockscale_quantize_1x128(Tensor input, int sf_layout=0, bool use_ue8m0=False) "
        "-> (Tensor, Tensor)");
    m.def("fp8_blockscale_quantize_128x128(Tensor input) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("fp8_blockscale_quantize_1x128", &tllm_linear_lite::fp8_blockscale::fp8_blockscale_quantize_1x128);
    m.impl("fp8_blockscale_quantize_128x128", &tllm_linear_lite::fp8_blockscale::fp8_blockscale_quantize_128x128);
}
