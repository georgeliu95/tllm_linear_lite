/*
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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
 * [Standalone FP4-only modification]
 *
 * This file is derived from TensorRT-LLM's tensorrt_llm/kernels/quantization.cu.
 *
 * Changes from the original:
 *   - Replaced includes: tensorrt_llm/common/{assert,config,cudaTypeUtils,cudaUtils,
 *     envUtils,quantTypeUtils,reduceKernelUtils}.cuh/h,
 *     tensorrt_llm/kernels/quantization.{cuh,h}
 *     -> tllm_compat.cuh + quantization.cuh + quantization.h (local headers)
 *   - Removed: invokeQuantization<T>() impl + instantiations (float/half/bf16 -> INT8)
 *   - Removed: invokePerTokenQuantization<T>() impl + INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION
 *              macro + all instantiations (float/half/bf16 -> int8/fp8_e4m3)
 *   - Removed: invokeMxFP8Quantization<T>() impl (FP16/BF16 -> MXFP8)
 *   - Removed: invokeMxFP8Quantization<half> and <__nv_bfloat16> template instantiations
 *   - Kept:    invokeFP4Quantization<T>() impl + instantiations (half/bf16/fp8 x SF_VEC_SIZE 16/32)
 *   - Kept:    block_scale_interleave_kernel, block_scale_interleave_reverse_kernel,
 *              invokeBlockScaleInterleave, invokeBlockScaleInterleaveReverse
 *   - Kept:    VecTypeImpl, VecType, getMaxAbs,
 *              computePerTokenGlobalScaleForFP4QuantizationKernel,
 *              computePerTokenGlobalScaleForFP4Quantization + instantiations (half/bf16)
 *   - Added:   kernelVersion param to invokeFP4Quantization (0=v0, 1=v1 optimized)
 *   - Added:   scaleRule param + adaptive 4/6 dispatch branch that launches
 *              opt_quantize_with_block_size_adaptive<Rule> (MSE/MAE/ABS_MAX)
 */

#include "tllm_compat.cuh"
#include "quantization.cuh"
#include "quantization.h"
#include <cassert>
#include <float.h>
#include <unordered_map>
 
 using namespace tensorrt_llm::common;
 
 TRTLLM_NAMESPACE_BEGIN
 
namespace kernels
{

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4 Quantization
 
 template <typename T, int SF_VEC_SIZE>
 void invokeFP4Quantization(int b, int m, int n, T const* input, float const* SFScale, int64_t* output, int32_t* SFOuput,
     bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream, int kernelVersion,
     int scaleRule)
 {
 #ifdef ENABLE_FP8
     if constexpr (std::is_same_v<T, __nv_fp8_e4m3>)
     {
         // FP8→FP4 only supports v0; adaptive not supported for FP8 input.
         dim3 block(std::min(int(n / CVT_FP8_TO_FP4_ELTS_PER_THREAD), 512));
         int const numBlocksPerSM = std::max(1u, 2048u / block.x);
         int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
         dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

         auto* kernel_instance = useUE8M0
             ? &quantize_with_block_size<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE, true>
             : &quantize_with_block_size<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE, false>;
         kernel_instance<<<grid, block, 0, stream>>>(b, m, n, n, input, SFScale, reinterpret_cast<uint32_t*>(output),
             reinterpret_cast<uint32_t*>(SFOuput), layout);
     }
     else
 #endif
     {
         // FP16/BF16→FP4.
         int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;

         cudaLaunchConfig_t config;
         config.dynamicSmemBytes = 0;
         config.stream = stream;
         cudaLaunchAttribute attrs[1];
         attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
         attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
         config.numAttrs = 1;
         config.attrs = attrs;

        if (scaleRule != 0)
        {
            // Adaptive v1-based: 16 elems/thread, 1D grid, batch f16x2 (方案 E).
            // Same grid/block as v1 (16 elts/thread → numCols/16 threads).
            dim3 block(std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512));
            int const numBlocksPerSM = std::max(1u, 2048u / block.x);
            dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));
            config.gridDim = grid;
            config.blockDim = block;

#define LAUNCH_ADAPTIVE_KERNEL(RULE)                                                                              \
    do {                                                                                                          \
        auto* ki = &opt_quantize_with_block_size_adaptive<BlockScaleQuantizationType::FP16_TO_FP4, T,             \
            SF_VEC_SIZE, AdaptiveScaleRule::RULE>;                                                                 \
        cudaLaunchKernelEx(&config, ki, b, m, n, n, input, SFScale, reinterpret_cast<uint32_t*>(output),          \
            reinterpret_cast<uint32_t*>(SFOuput), layout);                                                        \
    } while (0)

             switch (scaleRule)
             {
                 case 1: LAUNCH_ADAPTIVE_KERNEL(MSE); break;
                 case 2: LAUNCH_ADAPTIVE_KERNEL(MAE); break;
                 case 3: LAUNCH_ADAPTIVE_KERNEL(ABS_MAX); break;
             }
#undef LAUNCH_ADAPTIVE_KERNEL
         }
         else if (kernelVersion == 0)
         {
             // v0: 8 elements per thread, 16-byte vectorized load (LDG.E.128×1).
             dim3 block(std::min(int(n / CVT_ELTS_PER_THREAD), 512));
             int const numBlocksPerSM = std::max(1u, 2048u / block.x);
             dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));
             config.gridDim = grid;
             config.blockDim = block;

             auto* kernel_instance = useUE8M0
                 ? &quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, true>
                 : &quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, false>;
             cudaLaunchKernelEx(&config, kernel_instance, b, m, n, n, input, SFScale,
                 reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOuput), layout);
         }
         else
         {
             // v1: 16 elements per thread, 256-bit vectorized load (LDG.E.128×2), better ILP.
             dim3 block(std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512));
             int const numBlocksPerSM = std::max(1u, 2048u / block.x);
             dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));
             config.gridDim = grid;
             config.blockDim = block;

             auto* kernel_instance = useUE8M0
                 ? &opt_quantize_with_block_size_v1<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, true>
                 : &opt_quantize_with_block_size_v1<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, false>;
             cudaLaunchKernelEx(&config, kernel_instance, b, m, n, n, input, SFScale,
                 reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOuput), layout);
         }
     }
 }
 
////////////////////////////////////////////////////////////////////////////////////////////////////
 
 __global__ void block_scale_interleave_kernel(int numBatches, int numRows, int numRowsPadded, int numCols,
     int numColsPadded, uint8_t const* SFIn, uint8_t* SFOutput)
 {
     for (int rowIdx = blockIdx.x; rowIdx < numRowsPadded; rowIdx += gridDim.x)
     {
         for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
         {
             for (int colIdx = threadIdx.x; colIdx < numColsPadded; colIdx += blockDim.x)
             {
                 uint8_t sf = 0;
                 if (rowIdx < numRows && colIdx < numCols)
                 {
                     int64_t inOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
                     sf = SFIn[inOffset];
                 }
 
                 std::optional<int> batchIdxOpt = batchIdx;
                 std::optional<int> numRowsOpt = numRows;
 
                 // Without batching, the math in get_sf_out_offset is the same as
                 // int const numSfTilesK = (numCols + 4 - 1) / 4;
                 // int const tileOffset = ((mi / 128) * numSfTilesK + ki / 4) * 512;
                 // int const dstIdx = tileOffset + (mi % 32) * 16 + ((mi % 128) / 32) * 4 + ki % 4;
                 auto dstIdx = get_sf_out_offset_128x4(batchIdxOpt, rowIdx, colIdx, numRowsOpt, numCols);
                 SFOutput[dstIdx] = sf;
             }
         }
     }
 }
 
 __global__ void block_scale_interleave_reverse_kernel(
     int numBatches, int numRows, int numCols, uint8_t const* SFIn, uint8_t* SFOutput)
 {
     for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
     {
         for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
         {
             for (int colIdx = threadIdx.x; colIdx < numCols; colIdx += blockDim.x)
             {
                 std::optional<int> batchIdxOpt = batchIdx;
                 std::optional<int> numRowsOpt = numRows;
 
                 // Get the swizzled input index using the same swizzling pattern
                 auto srcIdx = get_sf_out_offset_128x4(batchIdxOpt, rowIdx, colIdx, numRowsOpt, numCols);
                 auto sf = SFIn[srcIdx];
 
                 // Output goes to linear layout
                 int64_t outOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
                 SFOutput[outOffset] = sf;
             }
         }
     }
 }
 
 // This is intended for weight loading, so m and n are large, b <= 256
 void invokeBlockScaleInterleave(int b, int m, int m_padded, int n, int n_padded, uint8_t const* SFIn, uint8_t* SFOutput,
     int multiProcessorCount, cudaStream_t stream)
 {
     // Each thread reads 1 int8 value
     dim3 block(std::min(n_padded, 1024));
     // Get number of blocks per SM (assume we can fully utilize the SM).
     int const numBlocksPerSM = std::max(1u, 4096u / block.x);
     dim3 grid(std::min(m_padded, multiProcessorCount * numBlocksPerSM));
 
     block_scale_interleave_kernel<<<grid, block, 0, stream>>>(b, m, m_padded, n, n_padded, SFIn, SFOutput);
 }
 
 // This is intended for weight loading, so m and n are large, b <= 256
 void invokeBlockScaleInterleaveReverse(
     int b, int m, int n, uint8_t const* SFIn, uint8_t* SFOutput, int multiProcessorCount, cudaStream_t stream)
 {
     // Each thread reads 1 int8 value
     dim3 block(std::min(n, 1024));
     // Get number of blocks per SM (assume we can fully utilize the SM).
     int const numBlocksPerSM = std::max(1u, 4096u / block.x);
     dim3 grid(std::min(m, multiProcessorCount * numBlocksPerSM));
 
     block_scale_interleave_reverse_kernel<<<grid, block, 0, stream>>>(b, m, n, SFIn, SFOutput);
 }
 
 template <typename T>
 struct VecTypeImpl
 {
     using type = T;
 };
 
 template <>
 struct VecTypeImpl<half>
 {
     using type = half2;
 };
 
 template <>
 struct VecTypeImpl<__nv_bfloat16>
 {
     using type = __nv_bfloat162;
 };
 
 template <typename T>
 using VecType = typename VecTypeImpl<T>::type;
 
 template <typename T>
 __device__ float getMaxAbs(float4& vec)
 {
     auto absMaxVec = cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[0]);
     for (int i = 1; i < 4; ++i)
     {
         absMaxVec = cuda_max(absMaxVec, cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[i]));
     }
     float absMaxVal;
     if constexpr (sizeof(T) == 4)
     {
         absMaxVal = static_cast<float>(absMaxVec);
     }
     else
     {
         absMaxVal = static_cast<float>(cuda_max(absMaxVec.x, absMaxVec.y));
     }
     tensorrt_llm::common::blockReduceMaxV2<float, 1>(&absMaxVal);
     return absMaxVal;
 }
 
 template <typename T>
 __global__ void computePerTokenGlobalScaleForFP4QuantizationKernel(
     int b, int m, int n, T const* input, int const* tokensPerBatch, float* globalScale)
 {
     static constexpr int ElemsPerVec = 16 / sizeof(T);
     int batchIdx = blockIdx.x;
     int realTokensNum = (tokensPerBatch == nullptr) ? m : tokensPerBatch[batchIdx];
     input += batchIdx * m * n;
     globalScale += batchIdx * m;
     for (int tokenIdx = blockIdx.y; tokenIdx < realTokensNum; tokenIdx += gridDim.y)
     {
         float perTokenMaxAbsVal = 0.f;
         for (int vecIdx = threadIdx.x; vecIdx < n / ElemsPerVec; vecIdx += blockDim.x)
         {
             float4 vec = reinterpret_cast<float4 const*>(input + tokenIdx * n)[vecIdx];
             float maxAbsVal = getMaxAbs<T>(vec);
             perTokenMaxAbsVal = cuda_max(perTokenMaxAbsVal, maxAbsVal);
         }
         float globalScaleVal = 448.f * 6.f / perTokenMaxAbsVal;
         if (threadIdx.x == 0)
         {
             globalScale[tokenIdx] = globalScaleVal;
         }
     }
 }
 
 template <typename T>
 void computePerTokenGlobalScaleForFP4Quantization(int b, int m, int n, T const* input, int const* tokensPerBatch,
     float* globalScale, int multiProcessorCount, cudaStream_t stream)
 {
 
     static constexpr int ElemsPerVec = 16 / sizeof(T);
     TLLM_CHECK(n % (ElemsPerVec * 32) == 0 and b > 0);
     dim3 block(std::min(n / ElemsPerVec, 1024));
     dim3 grid(b, std::max(1, std::min(m, multiProcessorCount / b)));
 
     cudaLaunchConfig_t config;
     config.gridDim = grid;
     config.blockDim = block;
     config.dynamicSmemBytes = 0;
     config.stream = stream;
     cudaLaunchAttribute attrs[1];
     attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
     attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
     config.numAttrs = 1;
     config.attrs = attrs;
     TLLM_CUDA_CHECK(cudaLaunchKernelEx(
         &config, computePerTokenGlobalScaleForFP4QuantizationKernel<T>, b, m, n, input, tokensPerBatch, globalScale));
 }
 
////////////////////////////////////////////////////////////////////////////////////////////////////
// Global Amax: TRUE single-kernel reduction using last-block pattern.
//
// Phase 1: each block computes per-row absmax via getMaxAbs + blockReduceMaxV2,
//          writes to blockMaxBuf[blockIdx.x].
// Phase 2: last block (detected via atomic counter) reduces blockMaxBuf → globalAmax.
//
// No zero-init of globalAmax needed (last block writes unconditionally).
// retirementCount is self-resetting (last block sets it back to 0).

template <typename T>
__global__ void computeGlobalAmaxKernel(
    int m, int n, T const* input,
    float* blockMaxBuf, float* output, int* retirementCount,
    float quantRange, float eps)
{
    static constexpr int ElemsPerVec = 16 / sizeof(T);

    // Phase 1: per-block row max (same logic as per-token kernel)
    float blockMax = 0.f;
    for (int rowIdx = blockIdx.x; rowIdx < m; rowIdx += gridDim.x)
    {
        float rowMaxAbsVal = 0.f;
        for (int vecIdx = threadIdx.x; vecIdx < n / ElemsPerVec; vecIdx += blockDim.x)
        {
            float4 vec = reinterpret_cast<float4 const*>(input + rowIdx * n)[vecIdx];
            float maxAbsVal = getMaxAbs<T>(vec);
            rowMaxAbsVal = cuda_max(rowMaxAbsVal, maxAbsVal);
        }
        blockMax = cuda_max(blockMax, rowMaxAbsVal);
    }
    if (threadIdx.x == 0)
    {
        blockMaxBuf[blockIdx.x] = blockMax;
    }

    __threadfence();

    // Retire this block; last block does the final reduction.
    __shared__ bool isLastBlock;
    if (threadIdx.x == 0)
    {
        int ticket = atomicAdd(retirementCount, 1);
        isLastBlock = (ticket == gridDim.x - 1);
    }
    __syncthreads();

    if (isLastBlock)
    {
        float maxVal = 0.f;
        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        {
            maxVal = cuda_max(maxVal, blockMaxBuf[i]);
        }
        blockReduceMaxV2<float, 1>(&maxVal);
        if (threadIdx.x == 0)
        {
            float amax = fmaxf(maxVal, eps);
            output[0] = amax;
            output[1] = (quantRange > 0.f) ? (quantRange / amax) : amax;
            *retirementCount = 0;
        }
    }
}

template <typename T>
void computeGlobalAmax(
    int m, int n, T const* input,
    float* blockMaxBuf, float* output, int* retirementCount,
    float quantRange, float eps,
    int multiProcessorCount, cudaStream_t stream)
{
    static constexpr int ElemsPerVec = 16 / sizeof(T);
    TLLM_CHECK(n % (ElemsPerVec * 32) == 0);
    dim3 block(std::min(n / ElemsPerVec, 1024));
    dim3 grid(std::min(m, multiProcessorCount * 4));

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(
        &config, computeGlobalAmaxKernel<T>,
        m, n, input, blockMaxBuf, output, retirementCount, quantRange, eps));
}

 // Instantiate the function.
 template void invokeFP4Quantization<half, 16>(int b, int m, int n, half const* input, float const* SFScale,
     int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
     cudaStream_t stream, int kernelVersion, int scaleRule);
template void invokeFP4Quantization<half, 32>(int b, int m, int n, half const* input, float const* SFScale,
    int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream, int kernelVersion, int scaleRule);
template void computePerTokenGlobalScaleForFP4Quantization<half>(int b, int m, int n, half const* input,
     int const* tokensPerBatch, float* globalScale, int multiProcessorCount, cudaStream_t stream);
template void computeGlobalAmax<half>(int m, int n, half const* input,
     float* blockMaxBuf, float* output, int* retirementCount,
     float quantRange, float eps, int multiProcessorCount, cudaStream_t stream);
 #ifdef ENABLE_BF16
 template void invokeFP4Quantization<__nv_bfloat16, 16>(int b, int m, int n, __nv_bfloat16 const* input,
     float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
     int multiProcessorCount, cudaStream_t stream, int kernelVersion, int scaleRule);
template void invokeFP4Quantization<__nv_bfloat16, 32>(int b, int m, int n, __nv_bfloat16 const* input,
    float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount, cudaStream_t stream, int kernelVersion, int scaleRule);
template void computePerTokenGlobalScaleForFP4Quantization<__nv_bfloat16>(int b, int m, int n,
     __nv_bfloat16 const* input, int const* tokensPerBatch, float* globalScale, int multiProcessorCount,
     cudaStream_t stream);
template void computeGlobalAmax<__nv_bfloat16>(int m, int n, __nv_bfloat16 const* input,
     float* blockMaxBuf, float* output, int* retirementCount,
     float quantRange, float eps, int multiProcessorCount, cudaStream_t stream);
 #endif
 
 #ifdef ENABLE_FP8
 template void invokeFP4Quantization<__nv_fp8_e4m3, 16>(int b, int m, int n, __nv_fp8_e4m3 const* input,
     float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
     int multiProcessorCount, cudaStream_t stream, int kernelVersion, int scaleRule);
 template void invokeFP4Quantization<__nv_fp8_e4m3, 32>(int b, int m, int n, __nv_fp8_e4m3 const* input,
     float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
     int multiProcessorCount, cudaStream_t stream, int kernelVersion, int scaleRule);
 #endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Cached arch / occupancy helpers to avoid per-call CUDA driver queries.

// Returns true if the current device is SM100+. Cached per device.
static bool isSM100Plus()
{
    static thread_local std::unordered_map<int, bool> cache;
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    auto it = cache.find(deviceId);
    if (it != cache.end()) return it->second;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId);
    bool result = major >= 10;
    cache[deviceId] = result;
    return result;
}

// Returns cached max active blocks per SM for a given kernel + block size.
// Key: (kernelFunc pointer, blockSize).
struct OccupancyKey {
    const void* func;
    int blockSize;
    bool operator==(OccupancyKey const& o) const { return func == o.func && blockSize == o.blockSize; }
};
struct OccupancyKeyHash {
    size_t operator()(OccupancyKey const& k) const {
        return std::hash<const void*>()(k.func) ^ (std::hash<int>()(k.blockSize) << 1);
    }
};

template <typename KernelFunc>
static int cachedMaxActiveBlocks(KernelFunc func, int blockSize)
{
    static thread_local std::unordered_map<OccupancyKey, int, OccupancyKeyHash> cache;
    OccupancyKey key{reinterpret_cast<const void*>(func), blockSize};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int maxActive = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActive, func, blockSize, 0);
    cache[key] = maxActive;
    return maxActive;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Fused Prologue + Quantization launcher

template <typename T, int SF_VEC_SIZE>
bool invokeFusedPrologueQuantization(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream,
    int testMaxActiveBlocks)
{
    // Eligibility: only FP16/BF16, SF_VEC_SIZE==16, no UE8M0, SM100+ only
    if constexpr (SF_VEC_SIZE != 16)
        return false;
    if (useUE8M0)
        return false;

    if (!isSM100Plus())
        return false;

    int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
    dim3 block(std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512));
    int const numBlocksPerSM = std::max(1u, 2048u / block.x);
    dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

    // Occupancy safety gate: ensure full-grid residency for spin-wait barrier.
    auto* kernelFunc = &fused_prologue_quantize_v1<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, false>;
    int maxActiveBlocksPerSM = 0;
    if (testMaxActiveBlocks > 0)
    {
        maxActiveBlocksPerSM = testMaxActiveBlocks;
    }
    else
    {
        maxActiveBlocksPerSM = cachedMaxActiveBlocks(kernelFunc, block.x);
    }
    if (maxActiveBlocksPerSM * multiProcessorCount < static_cast<int>(grid.x))
    {
        return false;  // Fall back to separate kernels.
    }

    // Launch fused kernel via cudaLaunchKernelEx with PDL support.
    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernelFunc,
        m, n, n, input,
        quantRange, eps,
        reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOutput), layout,
        blockMaxBuf, retirementCount, globalScaleOut, readyFlag));

    return true;
}

// Explicit instantiations for fused launcher.
template bool invokeFusedPrologueQuantization<half, 16>(
    int m, int n, half const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream, int testMaxActiveBlocks);
#ifdef ENABLE_BF16
template bool invokeFusedPrologueQuantization<__nv_bfloat16, 16>(
    int m, int n, __nv_bfloat16 const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream, int testMaxActiveBlocks);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Fused Prologue + Quantization V2 launcher (adaptive-capable)
//
// Unlike v1 which uses __launch_bounds__(512, 4), v2 uses (512, 2) for 64 regs/thread.
// Grid capped at numSMs × 2. Occupancy is checked as a debug assertion only —
// (512, 2) guarantees the register budget, and negligible shared memory ensures
// 2 CTAs/SM residency on SM100+.

template <typename T, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
bool invokeFusedPrologueQuantizationV2(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream,
    int testMaxActiveBlocks)
{
    if constexpr (SF_VEC_SIZE != 16)
        return false;

    if (!isSM100Plus())
        return false;

    int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
    dim3 block(std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512));
    // Grid capped at numSMs × 2 (matching launch_bounds minBlocks=2).
    dim3 grid(std::min(numBlocksForM, multiProcessorCount * 2));

    auto* kernelFunc = &fused_prologue_quantize_v2<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, Rule>;

    // Occupancy safety gate: ensure full-grid residency for spin-wait barrier.
    int maxActiveBlocksPerSM = 0;
    if (testMaxActiveBlocks > 0)
    {
        maxActiveBlocksPerSM = testMaxActiveBlocks;
    }
    else
    {
        maxActiveBlocksPerSM = cachedMaxActiveBlocks(kernelFunc, block.x);
    }
    if (maxActiveBlocksPerSM * multiProcessorCount < static_cast<int>(grid.x))
    {
        return false;
    }

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernelFunc,
        m, n, n, input,
        quantRange, eps,
        reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOutput), layout,
        blockMaxBuf, retirementCount, globalScaleOut, readyFlag));

    return true;
}

// Explicit instantiations for v2 fused launcher: 4 rules × 2 dtypes.
#define INSTANTIATE_FUSED_V2(T, RULE) \
    template bool invokeFusedPrologueQuantizationV2<T, 16, AdaptiveScaleRule::RULE>( \
        int m, int n, T const* input, \
        float quantRange, float eps, \
        int64_t* output, int32_t* SFOutput, \
        QuantizationSFLayout layout, \
        int multiProcessorCount, \
        float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag, \
        cudaStream_t stream, int testMaxActiveBlocks);

INSTANTIATE_FUSED_V2(half, NONE)
INSTANTIATE_FUSED_V2(half, MSE)
INSTANTIATE_FUSED_V2(half, MAE)
INSTANTIATE_FUSED_V2(half, ABS_MAX)
#ifdef ENABLE_BF16
INSTANTIATE_FUSED_V2(__nv_bfloat16, NONE)
INSTANTIATE_FUSED_V2(__nv_bfloat16, MSE)
INSTANTIATE_FUSED_V2(__nv_bfloat16, MAE)
INSTANTIATE_FUSED_V2(__nv_bfloat16, ABS_MAX)
#endif
#undef INSTANTIATE_FUSED_V2

////////////////////////////////////////////////////////////////////////////////////////////////////
// V3 fused launcher: 8 elts/thread, 2D grid, __launch_bounds__(512, 3).

template <typename T, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
bool invokeFusedPrologueQuantizationV3(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream,
    int testMaxActiveBlocks)
{
    if constexpr (SF_VEC_SIZE != 16)
        return false;

    if (!isSM100Plus())
        return false;

    // 8 elts/thread → blockDim.x = min(n/8, 512)
    dim3 block(std::min(int(n / CVT_ELTS_PER_THREAD), 512));

    // Number of column tiles
    bool isSfSwizzled = layout == QuantizationSFLayout::SWIZZLED;
    int numColsForSf = isSfSwizzled ? PadUpFn(n, 4 * SF_VEC_SIZE) : n;
    int numColThreadsForSf = numColsForSf / CVT_ELTS_PER_THREAD;
    int numColTiles = (numColThreadsForSf + block.x - 1) / block.x;

    auto* kernelFunc = &fused_prologue_quantize_v3<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, Rule>;

    // Occupancy safety gate
    int maxActiveBlocksPerSM = 0;
    if (testMaxActiveBlocks > 0)
    {
        maxActiveBlocksPerSM = testMaxActiveBlocks;
    }
    else
    {
        maxActiveBlocksPerSM = cachedMaxActiveBlocks(kernelFunc, block.x);
    }
    int maxTotalBlocks = maxActiveBlocksPerSM * multiProcessorCount;

    int numBlocksForM = isSfSwizzled ? PadUpFn(m, 128) : m;
    dim3 grid;
    grid.y = numColTiles;
    grid.x = std::min(numBlocksForM, maxTotalBlocks / static_cast<int>(grid.y));

    if (static_cast<int>(grid.x) < 1 || static_cast<int>(grid.x * grid.y) > maxTotalBlocks)
    {
        return false;
    }

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernelFunc,
        m, n, n, input,
        quantRange, eps,
        reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOutput), layout,
        blockMaxBuf, retirementCount, globalScaleOut, readyFlag));

    return true;
}

// Explicit instantiations for v3 fused launcher: 3 adaptive rules × 2 dtypes.
#define INSTANTIATE_FUSED_V3(T, RULE) \
    template bool invokeFusedPrologueQuantizationV3<T, 16, AdaptiveScaleRule::RULE>( \
        int m, int n, T const* input, \
        float quantRange, float eps, \
        int64_t* output, int32_t* SFOutput, \
        QuantizationSFLayout layout, \
        int multiProcessorCount, \
        float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag, \
        cudaStream_t stream, int testMaxActiveBlocks);

INSTANTIATE_FUSED_V3(half, MSE)
INSTANTIATE_FUSED_V3(half, MAE)
INSTANTIATE_FUSED_V3(half, ABS_MAX)
#ifdef ENABLE_BF16
INSTANTIATE_FUSED_V3(__nv_bfloat16, MSE)
INSTANTIATE_FUSED_V3(__nv_bfloat16, MAE)
INSTANTIATE_FUSED_V3(__nv_bfloat16, ABS_MAX)
#endif
#undef INSTANTIATE_FUSED_V3

 } // namespace kernels

 TRTLLM_NAMESPACE_END