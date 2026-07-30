/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
 * Fused Wan Q/K rotary embedding.
 *
 * Query and key use Wan's [batch, sequence, heads, 128] interleaved layout.
 * The FP32 cache stores 64 cosine values followed by 64 sine values for each
 * sequence position. One launch transforms both Q and K.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace tllm_linear_lite::elementwise
{

constexpr int kHeadSize = 128;
constexpr int kPairsPerHead = kHeadSize / 2;
constexpr int kThreads = 128;
constexpr int kPairsPerThread = 4;
constexpr int kThreadsPerRow = kPairsPerHead / kPairsPerThread;
constexpr int kRowsPerBlockIteration = kThreads / kThreadsPerRow;
constexpr int kTargetIterationsPerThread = 40;
constexpr int kMinimumBlocksPerSm = 4;

template <typename Pair>
union PairBits
{
    uint32_t bits;
    Pair pair;
};

template <typename Scalar>
struct PairIO;

template <>
struct PairIO<__nv_bfloat16>
{
    using Pair = __nv_bfloat162;

    __device__ static float2 to_float2(Pair value)
    {
        return __bfloat1622float2(value);
    }

    __device__ static Pair from_float2(float2 value)
    {
        return __float22bfloat162_rn(value);
    }
};

template <>
struct PairIO<half>
{
    using Pair = half2;

    __device__ static float2 to_float2(Pair value)
    {
        return __half22float2(value);
    }

    __device__ static Pair from_float2(float2 value)
    {
        return __floats2half2_rn(value.x, value.y);
    }
};

__device__ __forceinline__ float2 rotate_pair(float2 input, float cosine, float sine)
{
    return make_float2(
        fmaf(-input.y, sine, input.x * cosine),
        fmaf(input.x, sine, input.y * cosine));
}

template <typename Scalar>
__device__ __forceinline__ uint4 rotate_vector(
    uint4 input,
    float4 cosine,
    float4 sine)
{
    uint32_t input_words[kPairsPerThread]
        = {input.x, input.y, input.z, input.w};
    float cosine_values[kPairsPerThread]
        = {cosine.x, cosine.y, cosine.z, cosine.w};
    float sine_values[kPairsPerThread]
        = {sine.x, sine.y, sine.z, sine.w};
    uint32_t output_words[kPairsPerThread];

#pragma unroll
    for (int index = 0; index < kPairsPerThread; ++index)
    {
        PairBits<typename PairIO<Scalar>::Pair> input_pair;
        input_pair.bits = input_words[index];
        float2 const rotated = rotate_pair(
            PairIO<Scalar>::to_float2(input_pair.pair),
            cosine_values[index],
            sine_values[index]);
        PairBits<typename PairIO<Scalar>::Pair> output_pair;
        output_pair.pair = PairIO<Scalar>::from_float2(rotated);
        output_words[index] = output_pair.bits;
    }
    return make_uint4(
        output_words[0],
        output_words[1],
        output_words[2],
        output_words[3]);
}

template <typename Scalar>
__global__ __launch_bounds__(kThreads) void wan_qk_rope_kernel(
    Scalar const* __restrict__ query,
    Scalar const* __restrict__ key,
    float const* __restrict__ cos_sin_cache,
    Scalar* __restrict__ query_output,
    Scalar* __restrict__ key_output,
    int64_t row_count,
    int64_t sequence_length,
    int64_t heads)
{
    int const pair = (threadIdx.x % kThreadsPerRow) * kPairsPerThread;
    int const row_in_group = threadIdx.x / kThreadsPerRow;
    int64_t const row_group_count
        = (row_count + kRowsPerBlockIteration - 1) / kRowsPerBlockIteration;

    for (int64_t row_group = blockIdx.x; row_group < row_group_count; row_group += gridDim.x)
    {
        int64_t const row = row_group * kRowsPerBlockIteration + row_in_group;
        if (row >= row_count)
        {
            continue;
        }

        int64_t const token = (row / heads) % sequence_length;
        int64_t const cache_offset = token * kHeadSize;
        float4 const cosine = *reinterpret_cast<float4 const*>(
            cos_sin_cache + cache_offset + pair);
        float4 const sine = *reinterpret_cast<float4 const*>(
            cos_sin_cache + cache_offset + kPairsPerHead + pair);
        int64_t const scalar_offset = row * kHeadSize + pair * 2;
        uint4 const query_vector = *reinterpret_cast<uint4 const*>(
            query + scalar_offset);
        uint4 const key_vector = *reinterpret_cast<uint4 const*>(
            key + scalar_offset);

        *reinterpret_cast<uint4*>(query_output + scalar_offset)
            = rotate_vector<Scalar>(query_vector, cosine, sine);
        *reinterpret_cast<uint4*>(key_output + scalar_offset)
            = rotate_vector<Scalar>(key_vector, cosine, sine);
    }
}

std::tuple<at::Tensor, at::Tensor> wan_qk_rope(
    at::Tensor const& query,
    at::Tensor const& key,
    at::Tensor const& cos_sin_cache)
{
    TORCH_CHECK(query.is_cuda(), "query must be a CUDA tensor");
    TORCH_CHECK(key.is_cuda(), "key must be a CUDA tensor");
    TORCH_CHECK(
        cos_sin_cache.is_cuda(), "cos_sin_cache must be a CUDA tensor");
    TORCH_CHECK(query.is_contiguous(), "query must be contiguous");
    TORCH_CHECK(key.is_contiguous(), "key must be contiguous");
    TORCH_CHECK(
        cos_sin_cache.is_contiguous(), "cos_sin_cache must be contiguous");
    TORCH_CHECK(query.dim() == 4, "query must be rank-4 [B, S, H, D]");
    TORCH_CHECK(key.dim() == 4, "key must be rank-4 [B, S, H, D]");
    TORCH_CHECK(
        query.sizes() == key.sizes(),
        "query and key must have identical shapes");
    TORCH_CHECK(
        query.scalar_type() == key.scalar_type(),
        "query and key must have identical dtypes");
    TORCH_CHECK(
        query.scalar_type() == at::ScalarType::BFloat16
            || query.scalar_type() == at::ScalarType::Half,
        "query and key must use bfloat16 or float16");
    TORCH_CHECK(
        query.get_device() == key.get_device()
            && query.get_device() == cos_sin_cache.get_device(),
        "query, key, and cos_sin_cache must be on the same CUDA device");
    TORCH_CHECK(
        query.size(3) == kHeadSize,
        "Wan fused Q/K RoPE requires head size 128, got ",
        query.size(3));
    TORCH_CHECK(
        cos_sin_cache.dim() == 2,
        "cos_sin_cache must be rank-2 [sequence, 128]");
    TORCH_CHECK(
        cos_sin_cache.scalar_type() == at::ScalarType::Float,
        "cos_sin_cache must use float32");
    TORCH_CHECK(
        cos_sin_cache.size(0) == query.size(1)
            && cos_sin_cache.size(1) == kHeadSize,
        "cos_sin_cache must have shape [query.size(1), 128]");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(query.data_ptr()) % alignof(uint4) == 0
            && reinterpret_cast<uintptr_t>(key.data_ptr()) % alignof(uint4) == 0
            && reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr())
                % alignof(float4)
                == 0,
        "query, key, and cos_sin_cache must be 16-byte aligned");

    c10::cuda::CUDAGuard device_guard(query.device());
    cudaStream_t const stream
        = at::cuda::getCurrentCUDAStream(query.get_device()).stream();
    int const sm_count
        = at::cuda::getDeviceProperties(query.get_device())->multiProcessorCount;

    int64_t const row_count
        = query.size(0) * query.size(1) * query.size(2);
    int64_t const row_group_count
        = (row_count + kRowsPerBlockIteration - 1) / kRowsPerBlockIteration;
    int64_t const target_blocks
        = (row_group_count + kTargetIterationsPerThread - 1)
        / kTargetIterationsPerThread;
    int64_t const minimum_blocks
        = static_cast<int64_t>(sm_count) * kMinimumBlocksPerSm;
    int const blocks = static_cast<int>(
        std::min(row_group_count, std::max(target_blocks, minimum_blocks)));

    at::Tensor query_output = at::empty_like(query);
    at::Tensor key_output = at::empty_like(key);
    if (row_count == 0)
    {
        return {query_output, key_output};
    }

    if (query.scalar_type() == at::ScalarType::BFloat16)
    {
        wan_qk_rope_kernel<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16 const*>(query.data_ptr()),
            reinterpret_cast<__nv_bfloat16 const*>(key.data_ptr()),
            cos_sin_cache.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(query_output.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(key_output.data_ptr()),
            row_count,
            query.size(1),
            query.size(2));
    }
    else
    {
        wan_qk_rope_kernel<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<half const*>(query.data_ptr()),
            reinterpret_cast<half const*>(key.data_ptr()),
            cos_sin_cache.data_ptr<float>(),
            reinterpret_cast<half*>(query_output.data_ptr()),
            reinterpret_cast<half*>(key_output.data_ptr()),
            row_count,
            query.size(1),
            query.size(2));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {query_output, key_output};
}

} // namespace tllm_linear_lite::elementwise

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def(
        "wan_qk_rope(Tensor query, Tensor key, Tensor cos_sin_cache) "
        "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl(
        "wan_qk_rope",
        &tllm_linear_lite::elementwise::wan_qk_rope);
}
