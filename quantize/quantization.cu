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
 *   - Added:   kernelVersion param to invokeFP4Quantization
 *              (0=ORIGINAL, 1=AUTO, 2=TMA_GENERIC,
 *               3=TMA_SM120_OPT)
 *   - Added:   scaleRule param + adaptive 4/6 dispatch branch that launches
 *              opt_quantize_with_block_size_adaptive<Rule> (MSE/MAE/ABS_MAX)
 */

#include "tllm_compat.cuh"
#include "quantization.cuh"
#include "quantization.h"
#include <cudaTypedefs.h>
#include <float.h>
#include <unordered_map>
 
 using namespace tensorrt_llm::common;
 
 TRTLLM_NAMESPACE_BEGIN
 
namespace kernels
{

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4 Quantization

namespace
{

constexpr uint64_t TMA_MIN_PROBLEM_ELEMENTS = uint64_t{1} << 27;

constexpr bool hasTmaWorkloadSize(int b, int m, int n)
{
    return static_cast<uint64_t>(b) * static_cast<uint64_t>(m) * static_cast<uint64_t>(n)
        >= TMA_MIN_PROBLEM_ELEMENTS;
}

static_assert(!hasTmaWorkloadSize(1, 20280, 5120));
static_assert(hasTmaWorkloadSize(1, 26520, 5120));
static_assert(hasTmaWorkloadSize(1, 14040, 13824));
static_assert(hasTmaWorkloadSize(2, 14040, 5120));

} // namespace

template <class T>
CUtensorMap makeTmaQuantizationDescriptor(T const* globalAddress, uint64_t const (&globalDimensions)[3],
    uint64_t const (&globalStridesInBytes)[2], uint32_t const (&boxDimensions)[3])
{
    alignas(64) CUtensorMap tensorMap{};
    constexpr uint32_t RANK = 3;
    uint32_t const elementStrides[RANK] = {1, 1, 1};

    cudaDriverEntryPointQueryResult driverStatus;
    void* encodeTiledPtr = nullptr;
#if CUDA_VERSION >= 12050
    TLLM_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &encodeTiledPtr, 12000,
        cudaEnableDefault, &driverStatus));
#else
    TLLM_CUDA_CHECK(cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &encodeTiledPtr, cudaEnableDefault, &driverStatus));
#endif
    TLLM_CHECK_WITH_INFO(
        driverStatus == cudaDriverEntryPointSuccess && encodeTiledPtr != nullptr,
        "Failed to get cuTensorMapEncodeTiled entry point");

    CUtensorMapDataType dataType;
    if constexpr (std::is_same_v<T, half>)
    {
        dataType = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    }
#ifdef ENABLE_BF16
    else if constexpr (std::is_same_v<T, __nv_bfloat16>)
    {
        dataType = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    }
#endif
    else
    {
        static_assert(!std::is_same_v<T, T>, "TMA quantization only supports FP16 and BF16 input");
    }

    auto encodeTiled = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(encodeTiledPtr);
    CUresult const result = encodeTiled(&tensorMap, dataType, RANK, const_cast<T*>(globalAddress),
        globalDimensions, globalStridesInBytes, boxDimensions, elementStrides,
        CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
    TLLM_CHECK_WITH_INFO(result == CUDA_SUCCESS, "Failed to encode TMA tensor map");
    return tensorMap;
}

template <class T, TmaQuantizationVariant Variant = TmaQuantizationVariant::GENERIC>
void launchFP4QuantizationTma(int b, int m, int n, T const* input, float const* SFScale,
    int64_t* output, int32_t* SFOutput, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream)
{
    using Traits = TmaQuantizationTraits<T>;

    dim3 const block(288);
    int const effectiveRows = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
    int const numRowTiles = (effectiveRows + Traits::TMA_ROW_TILE - 1) / Traits::TMA_ROW_TILE;
    dim3 const grid(std::min(numRowTiles, multiProcessorCount));
    size_t const smemSize = getTmaQuantizationSmemSize<T>();

    uint64_t const globalDimensions[3] = {
        static_cast<uint64_t>(Traits::TMA_COL_TILE),
        static_cast<uint64_t>(b) * static_cast<uint64_t>(m),
        static_cast<uint64_t>(n / Traits::TMA_COL_TILE),
    };
    uint64_t const globalStridesInBytes[2] = {
        static_cast<uint64_t>(n) * sizeof(T),
        static_cast<uint64_t>(Traits::TMA_COL_TILE) * sizeof(T),
    };
    uint32_t const boxDimensions[3] = {
        static_cast<uint32_t>(Traits::TMA_COL_TILE),
        static_cast<uint32_t>(Traits::TMA_ROW_TILE),
        static_cast<uint32_t>(Traits::NUM_CONSUMER_WARPS),
    };
    alignas(64) CUtensorMap const tensorMap
        = makeTmaQuantizationDescriptor(input, globalDimensions, globalStridesInBytes, boxDimensions);

    auto* kernel = &opt_quantize_with_block_size_tma<T, Variant>;
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemSize)));

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smemSize;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, b, m, n, n, input, SFScale,
        reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOutput), layout, tensorMap));
}

 template <typename T, int SF_VEC_SIZE>
 void invokeFP4Quantization(int b, int m, int n, T const* input, float const* SFScale, int64_t* output, int32_t* SFOuput,
     bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream, int kernelVersion,
     int scaleRule)
 {
     TLLM_CHECK_WITH_INFO(
         kernelVersion >= static_cast<int>(FP4QuantizationKernel::ORIGINAL)
             && kernelVersion <= static_cast<int>(FP4QuantizationKernel::TMA_SM120_OPT),
         "kernelVersion must be 0 (ORIGINAL), 1 (AUTO), 2 (TMA_GENERIC), "
         "or 3 (TMA_SM120_OPT)");
     auto selectedKernel = static_cast<FP4QuantizationKernel>(kernelVersion);

     // AUTO is the production optimized policy. On SM120, select TMA only
     // after the problem is large enough to amortize its pipeline. The element
     // threshold follows the measured LDG/TMA crossover and keeps small
     // cross-attention plus the two smallest K=5120 video shapes on LDG.
     if constexpr (SF_VEC_SIZE == 16
         && (std::is_same_v<T, half>
#ifdef ENABLE_BF16
             || std::is_same_v<T, __nv_bfloat16>
#endif
             ))
     {
         bool const isTmaContract = selectedKernel == FP4QuantizationKernel::AUTO && scaleRule == 0 && b > 0
             && !useUE8M0 && SFScale != nullptr && layout == QuantizationSFLayout::SWIZZLED && m >= 1024
             && n > 0 && n % 512 == 0 && reinterpret_cast<uintptr_t>(input) % 16 == 0
             && tensorrt_llm::common::getSMVersion() == 120;
         if (isTmaContract && hasTmaWorkloadSize(b, m, n))
         {
             selectedKernel = FP4QuantizationKernel::TMA_GENERIC;
         }
     }

     if (selectedKernel == FP4QuantizationKernel::TMA_GENERIC
         || selectedKernel == FP4QuantizationKernel::TMA_SM120_OPT)
     {
         if constexpr (SF_VEC_SIZE == 16
             && (std::is_same_v<T, half>
#ifdef ENABLE_BF16
                 || std::is_same_v<T, __nv_bfloat16>
#endif
                 ))
         {
             TLLM_CHECK_WITH_INFO(scaleRule == 0, "TMA quantization does not support adaptive scale rules");
             TLLM_CHECK_WITH_INFO(!useUE8M0, "TMA quantization requires NVFP4 E4M3 scale factors");
             TLLM_CHECK_WITH_INFO(SFScale != nullptr, "TMA quantization requires a global scale");
             TLLM_CHECK_WITH_INFO(b > 0 && m > 0 && n > 0, "TMA quantization requires non-empty input dimensions");
             TLLM_CHECK_WITH_INFO(m >= 1024, "TMA quantization is restricted to M >= 1024");
             TLLM_CHECK_WITH_INFO(n % 512 == 0, "TMA quantization requires N to be divisible by 512");
             TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(input) % 16 == 0,
                 "TMA quantization requires a 16-byte aligned input pointer");
             TLLM_CHECK_WITH_INFO(
                 tensorrt_llm::common::getSMVersion() >= 100,
                 "TMA quantization requires a Blackwell-class GPU");

             if (selectedKernel == FP4QuantizationKernel::TMA_SM120_OPT)
             {
                 TLLM_CHECK_WITH_INFO(layout == QuantizationSFLayout::SWIZZLED,
                     "SM120 optimized TMA requires swizzled scale layout");
                 TLLM_CHECK_WITH_INFO(tensorrt_llm::common::getSMVersion() == 120,
                     "SM120 optimized TMA requires compute capability 12.0");
                 launchFP4QuantizationTma<T, TmaQuantizationVariant::SM120_OPTIMIZED>(
                     b, m, n, input, SFScale, output, SFOuput, layout, multiProcessorCount, stream);
             }
             else
             {
                 launchFP4QuantizationTma<T>(
                     b, m, n, input, SFScale, output, SFOuput, layout, multiProcessorCount, stream);
             }
             return;
         }
         else
         {
             TLLM_CHECK_WITH_INFO(false, "TMA quantization only supports FP16/BF16 input with SF_VEC_SIZE=16");
         }
     }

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
         else if (selectedKernel == FP4QuantizationKernel::ORIGINAL)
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
             // v1: 16 elements per thread; SM120 uses one native 256-bit load.
             dim3 block(std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512));
             thread_local int const maxThreadsPerSM
                 = tensorrt_llm::common::getMaxThreadsPerMultiProcessor();
             int const numBlocksPerSM = std::max(1u, static_cast<unsigned>(maxThreadsPerSM) / block.x);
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
 __device__ float getLocalMaxAbs(float4 const& vec)
 {
     auto const* vecPtr = reinterpret_cast<VecType<T> const*>(&vec);
     auto absMaxVec = cuda_abs(vecPtr[0]);
     for (int i = 1; i < 4; ++i)
     {
         absMaxVec = cuda_max(absMaxVec, cuda_abs(vecPtr[i]));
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
     return absMaxVal;
 }

 template <typename T>
 __device__ float getMaxAbs(float4 const& vec)
 {
     float absMaxVal = getLocalMaxAbs<T>(vec);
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
// Phase 1: each thread accumulates its assigned vectors, then each block performs
//          one reduction per row and writes blockMaxBuf[blockIdx.x].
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
            float4 const vec = reinterpret_cast<float4 const*>(input + rowIdx * n)[vecIdx];
            rowMaxAbsVal = cuda_max(rowMaxAbsVal, getLocalMaxAbs<T>(vec));
        }
        tensorrt_llm::common::blockReduceMaxV2<float, 1>(&rowMaxAbsVal);
        if (threadIdx.x == 0)
        {
            blockMax = cuda_max(blockMax, rowMaxAbsVal);
        }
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
    int const numVecs = n / ElemsPerVec;
    thread_local int const smVersion = tensorrt_llm::common::getSMVersion();
    // NCU shows that a 256-thread block lets the large-K SM120 path reach one
    // resident wave and about 96% DRAM SOL; the smaller K=5120 path is unchanged.
    bool const useSm120LargeShape = smVersion == 120 && numVecs > 1024;
    dim3 block(useSm120LargeShape ? 256 : std::min(numVecs, 1024));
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
    TLLM_CUDA_CHECK(cudaGetDevice(&deviceId));
    auto it = cache.find(deviceId);
    if (it != cache.end()) return it->second;
    int major = 0;
    TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId));
    bool result = major >= 10;
    cache[deviceId] = result;
    return result;
}

// Returns cached max active blocks per SM for a given kernel + block size.
// Key: (kernelFunc pointer, blockSize).
struct OccupancyKey {
    int device;
    const void* func;
    int blockSize;
    bool operator==(OccupancyKey const& o) const
    {
        return device == o.device && func == o.func && blockSize == o.blockSize;
    }
};
struct OccupancyKeyHash {
    size_t operator()(OccupancyKey const& k) const {
        return std::hash<int>()(k.device) ^ (std::hash<const void*>()(k.func) << 1)
            ^ (std::hash<int>()(k.blockSize) << 2);
    }
};

template <typename KernelFunc>
static int cachedMaxActiveBlocks(KernelFunc func, int blockSize)
{
    static thread_local std::unordered_map<OccupancyKey, int, OccupancyKeyHash> cache;
    int deviceId = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&deviceId));
    OccupancyKey key{deviceId, reinterpret_cast<const void*>(func), blockSize};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int maxActive = 0;
    TLLM_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActive, func, blockSize, 0));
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
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut,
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
        blockMaxBuf, retirementCount, globalScaleOut));

    return true;
}

// Explicit instantiations for fused launcher.
template bool invokeFusedPrologueQuantization<half, 16>(
    int m, int n, half const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut,
    cudaStream_t stream, int testMaxActiveBlocks);
#ifdef ENABLE_BF16
template bool invokeFusedPrologueQuantization<__nv_bfloat16, 16>(
    int m, int n, __nv_bfloat16 const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut,
    cudaStream_t stream, int testMaxActiveBlocks);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Fused Prologue + Quantization V2 launcher (adaptive-capable)
//
// Unlike v1 which uses __launch_bounds__(512, 4), v2 uses (512, 3) for ~43 regs/thread.
// Grid capped at numSMs × 3. Occupancy is queried via cachedMaxActiveBlocks and
// grid is capped to maxActiveBlocks * multiProcessorCount for spin-wait safety.

template <typename T, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
bool invokeFusedPrologueQuantizationV2(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut,
    cudaStream_t stream,
    int testMaxActiveBlocks)
{
    if constexpr (SF_VEC_SIZE != 16)
        return false;

    if (!isSM100Plus())
        return false;

    int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
    int defaultBlockSize = std::min(int(n / CVT_OPT_ELTS_PER_THREAD), 512);

    auto* kernelFunc = &fused_prologue_quantize_v2<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, Rule>;

    // Runtime block-size tuning: try both the default block size and a smaller
    // alternative (256 threads). Pick whichever yields higher total grid coverage
    // (maxActiveBlocks * multiProcessorCount), as more grid blocks means better
    // row-level parallelism and memory latency hiding.
    int maxActiveBlocksPerSM = 0;
    dim3 block(defaultBlockSize);
    if (testMaxActiveBlocks > 0)
    {
        maxActiveBlocksPerSM = testMaxActiveBlocks;
    }
    else
    {
        int defaultOcc = cachedMaxActiveBlocks(kernelFunc, defaultBlockSize);
        int altBlockSize = 256;
        if (altBlockSize < defaultBlockSize)
        {
            int altOcc = cachedMaxActiveBlocks(kernelFunc, altBlockSize);
            if (altOcc * altBlockSize > defaultOcc * defaultBlockSize)
            {
                // Alternative gives more total threads resident per SM
                block = dim3(altBlockSize);
                maxActiveBlocksPerSM = altOcc;
            }
            else
            {
                maxActiveBlocksPerSM = defaultOcc;
            }
        }
        else
        {
            maxActiveBlocksPerSM = defaultOcc;
        }
    }
    int maxTotalBlocks = maxActiveBlocksPerSM * multiProcessorCount;
    if (maxTotalBlocks < 1)
    {
        return false;
    }
    // When testMaxActiveBlocks is set as a debug override, enforce the same
    // strict residency gate as v1: fail if the grid would need to be capped.
    // This allows tests to force fallback with testMaxActiveBlocks=1.
    if (testMaxActiveBlocks > 0 && maxTotalBlocks < numBlocksForM)
    {
        return false;
    }
    dim3 grid(std::min(numBlocksForM, maxTotalBlocks));

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;

    // L2 access-policy window: hint the input tensor for persistent L2 caching
    // when the working set fits within the device L2 budget. This improves Phase 2
    // reload hit rate (the main benefit of fusing Phase 1 + Phase 2).
    size_t inputBytes = static_cast<size_t>(m) * n * sizeof(T);
    struct CachedL2Info
    {
        int l2CacheSize = -1;
        size_t maxWindowSize = 0;
    };
    static thread_local std::unordered_map<int, CachedL2Info> l2Cache;
    int deviceId = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&deviceId));
    auto& cachedL2 = l2Cache[deviceId];
    if (cachedL2.l2CacheSize < 0)
    {
        cudaDeviceProp prop;
        TLLM_CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
        cachedL2.l2CacheSize = prop.l2CacheSize;
        cachedL2.maxWindowSize = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    }

    cudaLaunchAttribute attrs[2];
    int numAttrs = 0;
    attrs[numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[numAttrs].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    numAttrs++;

    // Guard against both L2 size and the device's access-policy window limit.
    size_t maxPolicyBytes = std::min(
        static_cast<size_t>(cachedL2.l2CacheSize),
        cachedL2.maxWindowSize > 0 ? cachedL2.maxWindowSize : static_cast<size_t>(cachedL2.l2CacheSize));
    if (inputBytes > 0 && inputBytes <= maxPolicyBytes && cachedL2.l2CacheSize > 0)
    {
        cudaAccessPolicyWindow policyWindow = {};
        policyWindow.base_ptr = const_cast<void*>(static_cast<void const*>(input));
        policyWindow.num_bytes = inputBytes;
        policyWindow.hitRatio = 1.0f;
        policyWindow.hitProp = cudaAccessPropertyPersisting;
        policyWindow.missProp = cudaAccessPropertyStreaming;
        attrs[numAttrs].id = cudaLaunchAttributeAccessPolicyWindow;
        attrs[numAttrs].val.accessPolicyWindow = policyWindow;
        numAttrs++;
    }
    config.numAttrs = numAttrs;
    config.attrs = attrs;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernelFunc,
        m, n, n, input,
        quantRange, eps,
        reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOutput), layout,
        blockMaxBuf, retirementCount, globalScaleOut));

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
        float* blockMaxBuf, int* retirementCount, float* globalScaleOut, \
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

} // namespace kernels
 
 TRTLLM_NAMESPACE_END
