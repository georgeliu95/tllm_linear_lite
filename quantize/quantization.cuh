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
 * This file is derived from TensorRT-LLM's tensorrt_llm/kernels/quantization.cuh.
 *
 * Changes from the original:
 *   - Replaced includes: tensorrt_llm/common/{assert,config,cudaTypeUtils,cudaUtils,
 *     quantTypeUtils,reduceKernelUtils}.cuh/h, tensorrt_llm/kernels/quantization.h
 *     -> tllm_compat.cuh + quantization.h (local headers)
 *   - Removed: quantizedKernel() x3 overloads   (INT8 scalar quantization kernels for float4/half2/bf162)
 *   - Removed: DstVec<T,N> template              (output vector packing for per-token quant)
 *   - Removed: clampAndAbsMax()                   (clamping helper for per-token quant)
 *   - Removed: quantizeAndStore()                 (quantize + store helper for per-token quant)
 *   - Removed: perTokenQuantization<T> kernel     (per-token INT8/FP8 quantization kernel,
 *              depends on QuantMode, QuantTypeStaticVals, packed_as, blockAllReduceMax,
 *              blockReduceSumV2, cuda_cast, cuda_clamp, cuda_sum)
 *   - Kept:    FP4/MXFP8 quantization kernels and helpers:
 *              fp32_vec_to_e2m1, fp32_vec_to_e4m3, reciprocal_approximate_ftz, exp2f_rcp,
 *              PackedVec, cvt_warp_fp16_to_fp4, cvt_warp_fp8_to_fp4, cvt_warp_fp16_to_mxfp8,
 *              get_sf_out_offset_128x4, cvt_quant_get_sf_out_offset, quantize_with_block_size
 *   - Note:    cvt_warp_fp16_to_mxfp8 is kept because quantize_with_block_size template
 *              references BlockScaleQuantizationType::FP16_TO_MXFP8; removing it would
 *              require modifying the kernel template structure.
 *   - Added:   opt_quantize_with_block_size_v1 — optimized kernel (16 elems/thread,
 *              256-bit vectorized load via LDG.E.128×2, better ILP)
 *   - Added:   FourOverSix adaptive 4/6 block scaling:
 *              AdaptiveScaleRule enum (NONE/MSE/MAE/ABS_MAX),
 *              fake_quant_e2m1_8<Rule> (register-efficient fake-quant + error),
 *              cvt_warp_fp16_to_fp4_adaptive (per-block r=6 vs r=4 selection),
 *              opt_quantize_with_block_size_adaptive kernel (streaming, ~21 R32 peak)
 */

#include <cuda.h>
#include <cutlass/arch/barrier.h>
#include <cute/arch/copy_sm90_tma.hpp>
#include <float.h>
#include <type_traits>

#include "tllm_compat.cuh"
#include "quantization.h"
 
 using namespace tensorrt_llm::common;
 
 TRTLLM_NAMESPACE_BEGIN
 
namespace kernels
{

////////////////////////////////////////////////////////////////////////////////////////////////////
// Atomic max for float (positive values only — safe for amax which is always >= 0).
// Uses IEEE 754 property: for non-negative floats, integer comparison preserves order.
static __device__ __forceinline__ float atomicMaxFloat(float* addr, float value)
{
    return __int_as_float(atomicMax(reinterpret_cast<int*>(addr), __float_as_int(value)));
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4/MXFP8 Quantization
 
 constexpr int CVT_ELTS_PER_THREAD = 8;
 constexpr int CVT_FP4_THREADS_PER_WARP = 32;
 constexpr int CVT_FP8_TO_FP4_ELTS_PER_THREAD = 16;
 
 // Convert 8 float32 values into 8 e2m1 values (represented as one uint32_t).
 inline __device__ uint32_t fp32_vec_to_e2m1(float (&array)[8])
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     uint32_t val;
     asm volatile(
         "{\n"
         ".reg .b8 byte0;\n"
         ".reg .b8 byte1;\n"
         ".reg .b8 byte2;\n"
         ".reg .b8 byte3;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
         "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
         "}"
         : "=r"(val)
         : "f"(array[0]), "f"(array[1]), "f"(array[2]), "f"(array[3]), "f"(array[4]), "f"(array[5]), "f"(array[6]),
         "f"(array[7]));
     return val;
 #else
     // static_assert(false, "not supported.");
     return 0;
 #endif
 }
 
 // Convert 4 float2 values into 8 e2m1 values (represented as one uint32_t).
 inline __device__ uint32_t fp32_vec_to_e2m1(float2 (&array)[4])
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     uint32_t val;
     asm volatile(
         "{\n"
         ".reg .b8 byte0;\n"
         ".reg .b8 byte1;\n"
         ".reg .b8 byte2;\n"
         ".reg .b8 byte3;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
         "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
         "}"
         : "=r"(val)
         : "f"(array[0].x), "f"(array[0].y), "f"(array[1].x), "f"(array[1].y), "f"(array[2].x), "f"(array[2].y),
         "f"(array[3].x), "f"(array[3].y));
     return val;
 #else
     // static_assert(false, "not supported.");
     return 0;
 #endif
 }
 
 // Convert 8 float2 values into 16 e2m1 values (represented as one uint64_t).
 inline __device__ uint64_t fp32_vec_to_e2m1(float2 (&array)[8])
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     uint64_t val;
     asm volatile(
         "{\n"
         ".reg .b8 byte0;\n"
         ".reg .b8 byte1;\n"
         ".reg .b8 byte2;\n"
         ".reg .b8 byte3;\n"
         ".reg .b8 byte4;\n"
         ".reg .b8 byte5;\n"
         ".reg .b8 byte6;\n"
         ".reg .b8 byte7;\n"
         ".reg .b32 val0;\n"
         ".reg .b32 val1;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte0,  %2,  %1;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte1,  %4,  %3;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte2,  %6,  %5;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte3,  %8,  %7;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte4, %10,  %9;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte5, %12, %11;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte6, %14, %13;\n"
         "cvt.rn.satfinite.e2m1x2.f32   byte7, %16, %15;\n"
         "mov.b32 val0, {byte0, byte1, byte2, byte3};\n"
         "mov.b32 val1, {byte4, byte5, byte6, byte7};\n"
         "mov.b64 %0, {val0, val1};\n"
         "}"
         : "=l"(val)
         : "f"(array[0].x), "f"(array[0].y), "f"(array[1].x), "f"(array[1].y), "f"(array[2].x), "f"(array[2].y),
         "f"(array[3].x), "f"(array[3].y), "f"(array[4].x), "f"(array[4].y), "f"(array[5].x), "f"(array[5].y),
         "f"(array[6].x), "f"(array[6].y), "f"(array[7].x), "f"(array[7].y));
     return val;
 #else
     // static_assert(false, "not supported.");
     return 0;
 #endif
 }
 
 // Convert 4 float2 values into 8 e4m3 values (represented as one uint64_t).
 inline __device__ uint64_t fp32_vec_to_e4m3(float2 (&array)[4])
 {
     union
     {
         uint64_t val;
         __nv_fp8x2_e4m3 elts[4];
     } u;
 
     static_assert(sizeof(u.val) == sizeof(u.elts), "Expected to alias uint64_t and __nv_fp8x2_e4m3[4]");
 
     u.elts[0] = __nv_fp8x2_e4m3(array[0]);
     u.elts[1] = __nv_fp8x2_e4m3(array[1]);
     u.elts[2] = __nv_fp8x2_e4m3(array[2]);
     u.elts[3] = __nv_fp8x2_e4m3(array[3]);
     return u.val;
 }
 
 // Fast reciprocal.
 inline __device__ float reciprocal_approximate_ftz(float a)
 {
     float b;
     asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
     return b;
 }
 
 __device__ __forceinline__ float exp2f_rcp(uint8_t exp)
 {
     constexpr uint32_t FP32_EXPONENT_BIAS = 127;
     return (exp == 0) ? 1 : exp2f(FP32_EXPONENT_BIAS - static_cast<float>(exp));
 }
 
 // Define a 16 bytes packed data type.
 template <class Type>
 struct PackedVec
 {
     typename TypeConverter<Type>::Type elts[4];
     static_assert(sizeof(elts) == sizeof(Type) * CVT_ELTS_PER_THREAD,
         "Vector size should match the number of elements per thread.");
 };
 
 template <>
 struct PackedVec<__nv_fp8_e4m3>
 {
     __nv_fp8x2_e4m3 elts[8];
     static_assert(sizeof(elts) == sizeof(__nv_fp8_e4m3) * CVT_FP8_TO_FP4_ELTS_PER_THREAD,
         "Vector size should match the number of elements per thread.");
 };
 
 // Quantizes the provided PackedVec into the uint32_t output
 template <class Type, int SF_VEC_SIZE, bool UE8M0_SF>
 __device__ uint32_t cvt_warp_fp16_to_fp4(PackedVec<Type>& vec, float SFScaleVal, uint8_t* SFout)
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     // Get absolute maximum values among the local 8 values.
     auto localMax = cuda_abs(vec.elts[0]);
 
 // Local maximum value.
 #pragma unroll
     for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++)
     {
         localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
     }
 
     constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
     // Get the absolute maximum among all 16 values (two threads for 16, four threads for 32).
     localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
     if constexpr (CVT_NUM_THREADS_PER_SF == 4)
     {
         localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 2), localMax);
     }
     // Get the final absolute maximum values.
     float vecMax = float(cuda_max(localMax.x, localMax.y));
 
     // 8 bits representation of the SF.
     uint8_t fp8SFVal;
     float outputScale;
     // Write the SF to global memory (STG.8).
     if constexpr (UE8M0_SF)
     {
         __nv_fp8_e8m0 tmp;
         // Scale the max value to the range of E2m1.
         vecMax *= reciprocal_approximate_ftz(6.0f);
         tmp.__x = __nv_cvt_float_to_e8m0(vecMax, __NV_SATFINITE, cudaRoundPosInf);
         fp8SFVal = tmp.__x;
         outputScale = vecMax != 0 ? exp2f_rcp(fp8SFVal) : 0.0f;
     }
     else
     {
         // Get the SF (max value of the vector / max value of e2m1).
         // maximum value of e2m1 = 6.0.
         // TODO: use half as compute data type.
         auto SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
         // Here SFValue is always positive, so E4M3 is the same as UE4M3.
         __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
         fp8SFVal = tmp.__x;
         SFValue = static_cast<float>(tmp);
         // Get the output scale.
         // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal)) * reciprocal(SFScaleVal))
         outputScale = vecMax != 0 ? reciprocal_approximate_ftz(SFValue * reciprocal_approximate_ftz(SFScaleVal)) : 0.0f;
     }
 
     if (SFout)
     {
         // Write the SF to global memory (STG.8).
         *SFout = fp8SFVal;
     }
 
     // Convert the input to float.
     float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];
 
 #pragma unroll
     for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++)
     {
         if constexpr (std::is_same_v<Type, half>)
         {
             fp2Vals[i] = __half22float2(vec.elts[i]);
         }
         else
         {
             fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
         }
         fp2Vals[i].x *= outputScale;
         fp2Vals[i].y *= outputScale;
     }
 
     // Convert to e2m1 values.
     uint32_t e2m1Vec = fp32_vec_to_e2m1(fp2Vals);
 
     // Write the e2m1 values to global memory.
     return e2m1Vec;
 #else
     return 0;
 #endif
 }
 
 template <class Type, int SF_VEC_SIZE, bool UE8M0_SF>
 __device__ uint64_t cvt_warp_fp8_to_fp4(PackedVec<Type>& vec, float SFScaleVal, uint8_t* SFout)
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
 
     float const dequant_to_fp16_scale = 6.f * reciprocal_approximate_ftz(SFScaleVal);
 
     // Dequant fp8 to fp16
     __half2 vec_half2[8];
 #pragma unroll
     for (int i = 0; i < CVT_FP8_TO_FP4_ELTS_PER_THREAD / 2; i++)
     {
         float2 tmp = static_cast<float2>(vec.elts[i]);
         tmp.x *= dequant_to_fp16_scale;
         tmp.y *= dequant_to_fp16_scale;
         vec_half2[i] = __float22half2_rn(tmp);
     }
 
     // Get absolute maximum values among the local 8 values.
     auto localMax = __habs2(vec_half2[0]);
     // Local maximum value.
 #pragma unroll
     for (int i = 1; i < CVT_FP8_TO_FP4_ELTS_PER_THREAD / 2; i++)
     {
         localMax = __hmax2(localMax, __habs2(vec_half2[i]));
     }
 
     constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_FP8_TO_FP4_ELTS_PER_THREAD;
     if constexpr (CVT_NUM_THREADS_PER_SF == 2)
     {
         // For block 32, we need to reduce the local max across two threads.
         localMax = __hmax2(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
     }
 
     // Get the final absolute maximum values.
     float vecMax = float(__hmax(localMax.x, localMax.y));
 
     // Get the SF (max value of the vector / max value of e2m1).
     // maximum value of e2m1 = 6.0.
     // TODO: use half as compute data type.
     float SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
     float SFValueNarrow;
     // 8 bits representation of the SF.
     uint8_t fp8SFVal;
     // Write the SF to global memory (STG.8).
     if constexpr (UE8M0_SF)
     {
         __nv_fp8_e8m0 tmp;
         tmp.__x = __nv_cvt_float_to_e8m0(SFValue, __NV_SATFINITE, cudaRoundPosInf);
         SFValueNarrow = static_cast<float>(tmp);
         fp8SFVal = tmp.__x;
     }
     else
     {
         // Here SFValue is always positive, so E4M3 is the same as UE4M3.
         __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
         fp8SFVal = tmp.__x;
         SFValueNarrow = static_cast<float>(tmp);
     }
     // Get the output scale.
     // Recipe: final_scale = reciprocal(fp32(fp8(SFValue * SFScaleVal))) * reciprocal(SFScaleVal))
     float outputScale = SFValue != 0 ? SFScaleVal * reciprocal_approximate_ftz(SFValueNarrow) : 0.0f;
 
     if (SFout)
     {
         // Write the SF to global memory (STG.8).
         *SFout = fp8SFVal;
     }
 
     // Convert the input to float.
     float2 fp2Vals[CVT_FP8_TO_FP4_ELTS_PER_THREAD / 2];
 
 #pragma unroll
     for (int i = 0; i < CVT_FP8_TO_FP4_ELTS_PER_THREAD / 2; i++)
     {
         fp2Vals[i] = __half22float2(vec_half2[i]);
         fp2Vals[i].x *= outputScale;
         fp2Vals[i].y *= outputScale;
     }
 
     // Convert to e2m1 values.
     uint64_t e2m1Vec = fp32_vec_to_e2m1(fp2Vals);
 
     // Write the e2m1 values to global memory.
     return e2m1Vec;
 #else
     return 0;
 #endif
 }
 
 // Quantizes the provided PackedVec into the uint64_t output
 template <class Type, int SF_VEC_SIZE>
 __device__ uint64_t cvt_warp_fp16_to_mxfp8(PackedVec<Type>& vec, uint8_t* SFout)
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     // Get absolute maximum values among the local 8 values.
     auto localMax = cuda_abs(vec.elts[0]);
 
 // Local maximum value.
 #pragma unroll
     for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++)
     {
         localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
     }
 
     constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
     // Get the absolute maximum among all 16 values (two threads for 16, four threads for 32).
     localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
     if constexpr (CVT_NUM_THREADS_PER_SF == 4)
     {
         localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 2), localMax);
     }
     // Get the final absolute maximum values.
     float vecMax = float(cuda_max(localMax.x, localMax.y));
 
     // Get the SF (max value of the vector / max value of mxfp8).
     float SFValue = vecMax * reciprocal_approximate_ftz(448.0f);
     // 8 bits representation of the SF.
     uint8_t fp8SFVal;
     // Write the SF to global memory (STG.8).
     __nv_fp8_e8m0 tmpSFVal;
     tmpSFVal.__x = __nv_cvt_float_to_e8m0(SFValue, __NV_SATFINITE, cudaRoundPosInf);
     SFValue = static_cast<float>(tmpSFVal);
     fp8SFVal = tmpSFVal.__x;
     // Get the output scale (reciprocal of the SFValue).
     float outputScale = vecMax != 0.f ? reciprocal_approximate_ftz(SFValue) : 0.0f;
 
     if (SFout)
     {
         // Write the SF to global memory (STG.8).
         *SFout = fp8SFVal;
     }
 
     // Convert the input to float.
     float2 fp2Vals[CVT_ELTS_PER_THREAD / 2];
 
 #pragma unroll
     for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++)
     {
         if constexpr (std::is_same_v<Type, half>)
         {
             fp2Vals[i] = __half22float2(vec.elts[i]);
         }
         else
         {
             fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
         }
         fp2Vals[i].x *= outputScale;
         fp2Vals[i].y *= outputScale;
     }
 
     // Convert to e4m3 values.
     uint64_t e4m3Vec = fp32_vec_to_e4m3(fp2Vals);
 
     // Write the e4m3 values to global memory.
     return e4m3Vec;
 #else
     return 0;
 #endif
 }
 
 inline __host__ __device__ int64_t get_sf_out_offset_128x4(
     std::optional<int> batchIdx, int mIdx, int kIdx, std::optional<int> numRows, int numColVecs)
 {
     // SF layout [numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
     // --> index [mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]
 
     // batched tensor
     // SF layout [numBTiles, numMTiles, numKTiles, 32 (mTile), 4 (mTile), 4(kTile)]
     // --> index [bTileIdx, mTileIdx, kTileIdx, outerMIdx, innerMIdx, innerKIdx]
 
     int32_t innerKIdx = (kIdx % 4);
     int64_t innerKStride = 1;
 
     int32_t innerMIdx = (mIdx % (32 * 4)) / 32;
     int64_t innerMStride = 4 * innerKStride; // 4
 
     // M tile layout [32, 4] is column-major.
     int32_t outerMIdx = (mIdx % 32);
     int64_t outerMStride = 4 * innerMStride; // 16
 
     int32_t kTileIdx = (kIdx / 4);
     int64_t kTileStride = 32 * outerMStride; // 512
 
     // SF vector size 16 or 32. We round the "numCols" up to a multiple of 64 or 128.
     // It is the same as rounding the "numColVecs" up to a multiple of 4.
     int32_t numKTiles = (numColVecs + 4 - 1) / 4;
     int32_t mTileIdx = mIdx / (32 * 4);
     int64_t mTileStride = numKTiles * kTileStride;
 
     // Each SF block has 128 rows so pad rows to the multiple of 128.
     int32_t numMTiles = (numRows.value_or(0) + 128 - 1) / 128;
     int64_t bTileStride = numMTiles * mTileStride;
 
     // Compute the global offset.
     int64_t SFOffset = batchIdx.value_or(0) * bTileStride + mTileIdx * mTileStride + kTileIdx * kTileStride
         + outerMIdx * outerMStride + innerMIdx * innerMStride + innerKIdx * innerKStride;
 
     return SFOffset;
 }
 
template <class SFType, int CVT_NUM_THREADS_PER_SF>
__device__ uint8_t* cvt_quant_get_sf_out_offset(std::optional<int> batchIdx, int rowIdx, int colVecIdx,
    std::optional<int> numRows, int numColVecs, SFType* SFout, QuantizationSFLayout layout)
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     // Each thread holds one vector.
     static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2 || CVT_NUM_THREADS_PER_SF == 4);
 
     // One pair of threads write one SF to global memory.
     // TODO: stage through smem for packed STG.32
     // is it better than STG.8 from 4 threads ?
     if (threadIdx.x % CVT_NUM_THREADS_PER_SF == 0)
     {
         if (layout == QuantizationSFLayout::SWIZZLED)
         {
             // SF vector index (16 elements share one SF in the K dimension).
             // numRows and numCols are unpadded.
             int32_t kIdx = colVecIdx / CVT_NUM_THREADS_PER_SF;
             int32_t mIdx = rowIdx;
 
             auto SFOffset = get_sf_out_offset_128x4(batchIdx, mIdx, kIdx, numRows, numColVecs);
             return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
         }
         else if (layout == QuantizationSFLayout::LINEAR)
         {
             // Linear row-major layout, no padding required.
             // TMA processes a complete 16-row tile at the M tail. Unlike the
             // swizzled layout, linear SF storage has no padded rows, so those
             // consumers must not form or write an out-of-bounds pointer.
             if (numRows.has_value() && rowIdx >= numRows.value())
             {
                 return nullptr;
             }

             int32_t KTileIdx = colVecIdx / CVT_NUM_THREADS_PER_SF;
 
             int32_t numKTiles = numColVecs;
             int64_t mTileStride = numKTiles;
 
             int64_t BTileStride = numRows.value_or(0) * mTileStride;
 
             int64_t SFOffset = batchIdx.value_or(0) * BTileStride + rowIdx * mTileStride + KTileIdx;
             return reinterpret_cast<uint8_t*>(SFout) + SFOffset;
         }
         else
         {
             return nullptr;
         }
     }
 #endif
    return nullptr;
}

__device__ __forceinline__ uint8_t* getTmaSwizzledSfOut(
    uint32_t* sfOut, int batchIdx, int rowIdx, int colVecIdx,
    int64_t mTileStride, int64_t bTileStride)
{
    if (sfOut == nullptr)
    {
        return nullptr;
    }

    int64_t const offset = static_cast<int64_t>(batchIdx) * bTileStride
        + static_cast<int64_t>(rowIdx >> 7) * mTileStride
        + static_cast<int64_t>(colVecIdx >> 2) * 512
        + static_cast<int64_t>(rowIdx & 31) * 16
        + static_cast<int64_t>((rowIdx >> 5) & 3) * 4
        + (colVecIdx & 3);
    return reinterpret_cast<uint8_t*>(sfOut) + offset;
}

template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, bool UE8M0_SF>
__global__ void
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
     __launch_bounds__(512, 4) quantize_with_block_size(
 #else
 quantize_with_block_size(
 #endif
         int32_t numbatches, int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
         float const* SFScale, uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout)
 {
 #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
 
     // The elements per thread.
     static constexpr int ELTS_PER_THREAD = quantization_type == BlockScaleQuantizationType::FP8_TO_FP4
         ? CVT_FP8_TO_FP4_ELTS_PER_THREAD
         : CVT_ELTS_PER_THREAD;
 
     using PackedVec = PackedVec<Type>;
     static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD; // 2 or 4
     static_assert(sizeof(PackedVec) == sizeof(Type) * ELTS_PER_THREAD, "Vec size is not matched.");
 
     // Get the global scaling factor, which will be applied to the SF.
     // Note SFScale is the same as next GEMM's alpha, which is (448.f / (Alpha_A / 6.f)).
     // This value is prepared by model, no need to be protected by ACKBULK
     float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[0];
 
     // Is it swizzled layout?
     bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
 
     // The number of padded rows considering 128x4 SF layout.
     int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
     int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;
 
     // The number of threads in the column dimension。
     // Note that numCols/numPaddedCols/numColsForSf are guaranteed to be multiples of ELTS_PER_THREAD.
     int numColThreads = numCols / ELTS_PER_THREAD;
     int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
     int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;
 
     cudaGridDependencySynchronize();
     // Input tensor batch/row/col loops.
     // Optimization: Iterate over actual rows first (hot path), then padding rows (cold path)
     // This improves performance for small batch sizes with swizzled layout
     for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
     {
         // Early exit for padding-only blocks: if this block only processes padding rows,
         // we can skip the batch loop and just zero out the scale factors
         bool isRowPadding = (rowIdx >= numRows);
 
         if (isRowPadding)
         {
             // Fast path: This row is entirely padding, only zero out scale factors.
             // Note: Padding rows do NOT exist in the output tensor (which is sized [numRows, K]),
             // they only exist in the swizzled scale factor layout. Do NOT write to output buffer here.
             for (int batchIdx = 0; batchIdx < numbatches; batchIdx++)
             {
                 for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
                 {
                     std::optional<int> optionalBatchIdx = batchIdx;
                     std::optional<int> optionalNumRows = numRows;
 
                     // The SF output pointer.
                     auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                         optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);
 
                     // Set the SF padding to 0.
                     if (sf_out != nullptr)
                     {
                         sf_out[0] = 0x00;
                     }
                 }
             }
         }
         else
         {
             // Normal path: This row contains actual data
             for (int batchIdx = 0; batchIdx < numbatches; batchIdx++)
             {
                 for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
                 {
                     std::optional<int> optionalBatchIdx = batchIdx;
                     std::optional<int> optionalNumRows = numRows;
 
                     // The SF output pointer.
                     auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                         optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);
 
                     // The input tensor offset.
                     int64_t inOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numColThreads + colIdx;
                     int64_t outOffset
                         = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numPaddedColThreads + colIdx;
 
                     // Set the values to 0 of those are padded columns.
                     if (colIdx >= numColThreads && colIdx < numPaddedColThreads)
                     {
                         // Dispatch the quantization kernel.
                         if constexpr (quantization_type == BlockScaleQuantizationType::FP16_TO_FP4)
                         {
                             reinterpret_cast<uint32_t*>(out)[outOffset] = 0u;
                         }
                         else if constexpr (quantization_type == BlockScaleQuantizationType::FP8_TO_FP4
                             || quantization_type == BlockScaleQuantizationType::FP16_TO_MXFP8)
                         {
                             reinterpret_cast<uint64_t*>(out)[outOffset] = 0ull;
                         }
                     }
 
                     // Set the SF padding to 0.
                     if (colIdx >= numColThreads)
                     {
                         // Set the SF padding to 0.
                         if (sf_out != nullptr)
                         {
                             sf_out[0] = 0x00;
                         }
                     }
                     else
                     {
                         // Load the input vector.
                         PackedVec in_vec = reinterpret_cast<PackedVec const*>(in)[inOffset];
 
                         // Dispatch the quantization kernel.
                         if constexpr (quantization_type == BlockScaleQuantizationType::FP16_TO_FP4)
                         {
                             reinterpret_cast<uint32_t*>(out)[outOffset]
                                 = cvt_warp_fp16_to_fp4<Type, SF_VEC_SIZE, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
                         }
                         else if constexpr (quantization_type == BlockScaleQuantizationType::FP8_TO_FP4)
                         {
                             reinterpret_cast<uint64_t*>(out)[outOffset]
                                 = cvt_warp_fp8_to_fp4<__nv_fp8_e4m3, SF_VEC_SIZE, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
                         }
                         else if constexpr (quantization_type == BlockScaleQuantizationType::FP16_TO_MXFP8)
                         {
                             reinterpret_cast<uint64_t*>(out)[outOffset]
                                 = cvt_warp_fp16_to_mxfp8<Type, SF_VEC_SIZE>(in_vec, sf_out);
                         }
                     }
                 }
             }
         }
     }
     cudaTriggerProgrammaticLaunchCompletion();
 #endif
 }
 
////////////////////////////////////////////////////////////////////////////////////////////////////
// v1 Optimization: 16 elements per thread, 256-bit vectorized load, increased ILP

// v1 processes 16 elements per thread (vs 8 in v0).
constexpr int CVT_OPT_ELTS_PER_THREAD = 16;

/*
 * PackedVec_Opt: 32-byte aligned vector holding 16 FP16/BF16 elements (8 vec2 values).
 * Used exclusively by opt_quantize_with_block_size_v1.
 */
template <class Type>
struct __align__(32) PackedVec_Opt
{
    typename TypeConverter<Type>::Type elts[8];
    static_assert(sizeof(elts) == sizeof(Type) * CVT_OPT_ELTS_PER_THREAD,
        "Vector size should match the number of elements per thread.");
};

/*
 * Four-stage TMA tile shared by the generic and SM120-optimized quantizers.
 *
 * One producer warp loads a 16x512 element tile. Eight consumer warps each
 * own 64 columns and quantize two groups of eight rows, with four lanes per
 * row and 16 input elements per lane.
 */
template <class Type>
struct TmaQuantizationTraits
{
    static_assert(std::is_same_v<Type, half>
#ifdef ENABLE_BF16
            || std::is_same_v<Type, __nv_bfloat16>
#endif
        ,
        "TMA quantization only supports FP16 and BF16 input");

    using SmemType = Type;

    static constexpr int TMA_ROW_TILE = 16;
    static constexpr int TMA_COL_TILE = 64;
    static constexpr int NUM_STAGES = 4;
    static constexpr int NUM_CONSUMER_WARPS = 8;
    static constexpr int THREADS_PER_ROW = 4;
    static constexpr int ROWS_PER_WARP = 8;
    static constexpr int ROW_ITERATIONS = TMA_ROW_TILE / ROWS_PER_WARP;
    static constexpr int ELTS_PER_THREAD = CVT_OPT_ELTS_PER_THREAD;
    static constexpr int SMEM_COLS = NUM_CONSUMER_WARPS * TMA_COL_TILE;
    static constexpr int SMEM_STAGE_SIZE = TMA_ROW_TILE * SMEM_COLS;
    static constexpr size_t SMEM_DATA_SIZE = NUM_STAGES * SMEM_STAGE_SIZE * sizeof(SmemType);

    struct ThreadIndexing
    {
        int const colIdxLocal;
        int const rowIdxLocal;
        int const baseColIdx;
        int const baseColVecIdx;
        int colIdx;
        int colVecIdx;

        __device__ ThreadIndexing(int laneIdx, int consumerWarpIdx)
            : colIdxLocal(laneIdx % THREADS_PER_ROW)
            , rowIdxLocal(laneIdx / THREADS_PER_ROW)
            , baseColIdx(consumerWarpIdx * TMA_COL_TILE + colIdxLocal * ELTS_PER_THREAD)
            , baseColVecIdx(consumerWarpIdx * (TMA_COL_TILE / ELTS_PER_THREAD) + colIdxLocal)
            , colIdx(baseColIdx)
            , colVecIdx(baseColVecIdx)
        {
        }

        __device__ void reset()
        {
            colIdx = baseColIdx;
            colVecIdx = baseColVecIdx;
        }

        __device__ void advanceCol()
        {
            colIdx += NUM_CONSUMER_WARPS * TMA_COL_TILE;
            colVecIdx = colIdx / ELTS_PER_THREAD;
        }

        __device__ void advanceColOnly()
        {
            colIdx += NUM_CONSUMER_WARPS * TMA_COL_TILE;
        }
    };

    template <class PackedVec>
    __device__ static PackedVec loadInputVec(
        float4 const* baseFloat4, int threadRowIdxLocal, int threadColIdxLocal)
    {
        // TMA SWIZZLE_128B permutes each row's eight float4 values by row XOR column.
        int const swizzledCol = threadColIdxLocal * 2;
        int const float4Idx0 = threadRowIdxLocal * (TMA_COL_TILE / 8)
            + (threadRowIdxLocal ^ swizzledCol);
        int const float4Idx1 = threadRowIdxLocal * (TMA_COL_TILE / 8)
            + (threadRowIdxLocal ^ (swizzledCol + 1));

        float4 loadData[2];
        loadData[0] = baseFloat4[float4Idx0];
        loadData[1] = baseFloat4[float4Idx1];
        return reinterpret_cast<PackedVec&>(loadData[0]);
    }
};

enum class TmaQuantizationVariant
{
    GENERIC,
    SM120_OPTIMIZED,
};

constexpr size_t TMA_QUANTIZATION_BARRIER_SECTION_SIZE = 1024;

template <class Type>
constexpr size_t getTmaQuantizationSmemSize()
{
    return TMA_QUANTIZATION_BARRIER_SECTION_SIZE + TmaQuantizationTraits<Type>::SMEM_DATA_SIZE;
}

/*
 * Fallback 32-byte load using two consecutive 128-bit operations.
 * This remains the established path for older targets and adaptive quantization.
 */
template <class T>
__device__ __forceinline__ void load_256bit(T* dst, void const* src)
{
    static_assert(sizeof(T) == 32, "load_256bit requires T to be exactly 32 bytes");
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
    char const* src_char = reinterpret_cast<char const*>(src);

    // First 128-bit load (bytes 0-15)
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(dst_u32[0]), "=r"(dst_u32[1]), "=r"(dst_u32[2]), "=r"(dst_u32[3])
        : "l"(src_char)
    );

    // Second 128-bit load (bytes 16-31)
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(dst_u32[4]), "=r"(dst_u32[5]), "=r"(dst_u32[6]), "=r"(dst_u32[7])
        : "l"(src_char + 16)
    );
}

/*
 * PTX ISA 8.8 (CUDA 12.9+) adds native 256-bit vector loads for sm_100+.
 * Keep this helper separate so only the SM120 v1 path opts into the wide
 * operation after checking the input address at runtime.
 */
template <class T>
__device__ __forceinline__ void load_256bit_v8(T* dst, void const* src)
{
    static_assert(sizeof(T) == 32, "load_256bit_v8 requires T to be exactly 32 bytes");
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);

    asm volatile(
        "ld.global.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(dst_u32[0]), "=r"(dst_u32[1]), "=r"(dst_u32[2]), "=r"(dst_u32[3]),
          "=r"(dst_u32[4]), "=r"(dst_u32[5]), "=r"(dst_u32[6]), "=r"(dst_u32[7])
        : "l"(src)
    );
}

/*
 * A contiguous tensor can start at a non-zero storage offset. Load it at the
 * FP16/BF16 element's natural two-byte alignment when neither vector-load
 * alignment contract is satisfied.
 */
template <class T>
__device__ __forceinline__ void load_256bit_naturally_aligned(T* dst, void const* src)
{
    static_assert(sizeof(T) == 32, "load_256bit_naturally_aligned requires T to be exactly 32 bytes");
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst);
    char const* src_char = reinterpret_cast<char const*>(src);

#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        uint16_t low;
        uint16_t high;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(low) : "l"(src_char + i * 4));
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(high) : "l"(src_char + i * 4 + 2));
        dst_u32[i] = static_cast<uint32_t>(low) | (static_cast<uint32_t>(high) << 16);
    }
}

template <class T>
__device__ __forceinline__ void load_256bit_128_or_naturally_aligned(T* dst, void const* src)
{
    uintptr_t const address = reinterpret_cast<uintptr_t>(src);

    if ((address & 15U) == 0)
    {
        load_256bit(dst, src);
        return;
    }

    load_256bit_naturally_aligned(dst, src);
}

template <class T>
__device__ __forceinline__ void load_256bit_for_pointer(T* dst, void const* src)
{
    uintptr_t const address = reinterpret_cast<uintptr_t>(src);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) &&                                                        \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    if ((address & 31U) == 0)
    {
        load_256bit_v8(dst, src);
        return;
    }
#endif

    load_256bit_128_or_naturally_aligned(dst, src);
}

/*
 * Optimized (v1) inner implementation: process 16 elements per thread for increased ILP.
 *
 * Key differences from cvt_warp_fp16_to_fp4 (v0, 8 elements/thread):
 * - Input: PackedVec_Opt with 8 half2/bfloat162 (16 elements, 32 bytes)
 * - Output: uint64_t (16 e2m1 values)
 * - SF thread cooperation:
 *   - SF_VEC_SIZE=16: CVT_NUM_THREADS_PER_SF=1 (single thread, no shuffle)
 *   - SF_VEC_SIZE=32: CVT_NUM_THREADS_PER_SF=2 (two threads, one shuffle)
 *
 * More compute per memory load hides L1TEX scoreboard stall (~7 cycles, ~40% of CPI).
 */
template <class Type, int SF_VEC_SIZE, bool UE8M0_SF, typename VecType>
__device__ uint64_t cvt_warp_fp16_to_fp4_impl_opt(VecType& vec, float SFScaleVal, uint8_t* SFout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // Get absolute maximum values among the local 16 values (8 vec2 elements).
    auto localMax = cuda_abs(vec.elts[0]);

#pragma unroll
    for (int i = 1; i < CVT_OPT_ELTS_PER_THREAD / 2; i++)
    {
        localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
    }

    // SF thread cooperation:
    // - SF_VEC_SIZE=16, CVT_OPT_ELTS_PER_THREAD=16: CVT_NUM_THREADS_PER_SF=1 (single thread)
    // - SF_VEC_SIZE=32, CVT_OPT_ELTS_PER_THREAD=16: CVT_NUM_THREADS_PER_SF=2 (two threads)
    constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_OPT_ELTS_PER_THREAD;
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "v1 only supports SF_VEC_SIZE of 16 (1 thread) or 32 (2 threads)");

    // Cross-thread max reduction only needed when two threads share one SF slot.
    if constexpr (CVT_NUM_THREADS_PER_SF == 2)
    {
        localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
    }

    float vecMax = float(cuda_max(localMax.x, localMax.y));

    uint8_t fp8SFVal;
    float outputScale;
    if constexpr (UE8M0_SF)
    {
        __nv_fp8_e8m0 tmp;
        vecMax *= reciprocal_approximate_ftz(6.0f);
        tmp.__x = __nv_cvt_float_to_e8m0(vecMax, __NV_SATFINITE, cudaRoundPosInf);
        fp8SFVal = tmp.__x;
        outputScale = vecMax != 0 ? exp2f_rcp(fp8SFVal) : 0.0f;
    }
    else
    {
        // maximum value of e2m1 = 6.0
        auto SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
        __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
        fp8SFVal = tmp.__x;
        SFValue = static_cast<float>(tmp);
        outputScale = vecMax != 0 ? reciprocal_approximate_ftz(SFValue * reciprocal_approximate_ftz(SFScaleVal)) : 0.0f;
    }

    if (SFout)
    {
        *SFout = fp8SFVal;
    }

    // Convert the input to float: 8 vec2 elements = 16 floats.
    float2 fp2Vals[CVT_OPT_ELTS_PER_THREAD / 2];

#pragma unroll
    for (int i = 0; i < CVT_OPT_ELTS_PER_THREAD / 2; i++)
    {
        if constexpr (std::is_same_v<Type, half>)
        {
            fp2Vals[i] = __half22float2(vec.elts[i]);
        }
        else
        {
            fp2Vals[i] = __bfloat1622float2(vec.elts[i]);
        }
        fp2Vals[i].x *= outputScale;
        fp2Vals[i].y *= outputScale;
    }

    // Convert 16 floats to 16 e2m1 values packed in uint64_t.
    uint64_t e2m1Vec = fp32_vec_to_e2m1(fp2Vals);
    return e2m1Vec;
#else
    return 0;
#endif
}

/*
 * v1 Kernel: Optimized 16 elements per thread for increased ILP (FP16/BF16 to FP4 only).
 *
 * This kernel processes 16 elements per thread instead of 8, doubling the
 * compute work per memory load. This helps hide L1TEX scoreboard stalls
 * by providing more independent operations for the scheduler.
 *
 * Key differences from v0 (quantize_with_block_size):
 * - ELTS_PER_THREAD: 16 instead of 8
 * - PackedVec: 32 bytes instead of 16 bytes (SM120 uses a native 256-bit load)
 * - Output: uint64_t (16 e2m1 values) instead of uint32_t (8 e2m1 values)
 * - numColThreads: numCols / 16 instead of numCols / 8
 *
 * NOTE: This v1 kernel only supports FP16/BF16 to FP4 quantization.
 * FP8 to FP4 and FP16 to MXFP8 are not supported in v1.
 */
template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, bool UE8M0_SF>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __launch_bounds__(512, 3) opt_quantize_with_block_size_v1(
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __launch_bounds__(512, 4) opt_quantize_with_block_size_v1(
#else
opt_quantize_with_block_size_v1(
#endif
        int32_t numbatches, int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float const* SFScale, uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

    // v1 only supports FP16/BF16 to FP4 quantization.
    static_assert(quantization_type == BlockScaleQuantizationType::FP16_TO_FP4,
        "opt_quantize_with_block_size_v1 only supports FP16_TO_FP4 quantization type");

    static constexpr int ELTS_PER_THREAD = CVT_OPT_ELTS_PER_THREAD;
    using PackedVec = PackedVec_Opt<Type>;
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD;
    static_assert(sizeof(PackedVec) == sizeof(Type) * ELTS_PER_THREAD, "Vec size is not matched.");
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "v1 only supports SF_VEC_SIZE of 16 (1 thread) or 32 (2 threads)");

    float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[0];

    bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
    int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;

    // v1 processes 16 elements per thread, so numColThreads = numCols / 16.
    int numColThreads = numCols / ELTS_PER_THREAD;
    int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
    int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;

    asm volatile("griddepcontrol.wait;");
    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
    {
        for (int batchIdx = 0; batchIdx < numbatches; batchIdx++)
        {
            for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
            {
                int64_t inOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numColThreads + colIdx;
                bool const hasInput = rowIdx < numRows && colIdx < numColThreads;
                PackedVec in_vec;
                if (hasInput)
                {
                    // Issue the input load before independent SF/output address
                    // calculations so their integer work can cover load latency.
                    load_256bit_for_pointer(
                        &in_vec, reinterpret_cast<char const*>(in) + inOffset * sizeof(PackedVec));
                }

                std::optional<int> optionalBatchIdx = batchIdx;
                std::optional<int> optionalNumRows = numRows;

                // Each thread covers SF_VEC_SIZE/16 = 1 or 2 SF slots.
                auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                    optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);

                int64_t outOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numPaddedColThreads + colIdx;

                // Zero out padded columns in the output tensor.
                if (rowIdx < numRows && colIdx >= numColThreads && colIdx < numPaddedColThreads)
                {
                    // v1 outputs uint64_t (16 e2m1 values).
                    reinterpret_cast<uint64_t*>(out)[outOffset] = 0ull;
                }

                // Zero out SF for padding rows or padding columns.
                if (rowIdx >= numRows || colIdx >= numColThreads)
                {
                    if (sf_out != nullptr)
                    {
                        sf_out[0] = 0x00;
                    }
                }
                else
                {
                    // Dispatch the v1 quantization implementation (16 elements, uint64_t output).
                    reinterpret_cast<uint64_t*>(out)[outOffset]
                        = cvt_warp_fp16_to_fp4_impl_opt<Type, SF_VEC_SIZE, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

/*
 * TMA quantizer: one producer warp and eight consumer warps.
 * The host path guarantees FP16/BF16 input, SF_VEC_SIZE=16, and a column
 * count divisible by the 512-element TMA tile.
 */
template <class Type, TmaQuantizationVariant Variant = TmaQuantizationVariant::GENERIC>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __launch_bounds__(288, 2) opt_quantize_with_block_size_tma(
#else
opt_quantize_with_block_size_tma(
#endif
        int32_t numbatches, int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float const* SFScale, uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout,
        const __grid_constant__ CUtensorMap tensorMap)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using Traits = TmaQuantizationTraits<Type>;
    using SmemType = typename Traits::SmemType;
    using TmaBarrier = cutlass::arch::ClusterTransactionBarrier;
    using PackedVec = PackedVec_Opt<Type>;

    static constexpr int SF_VEC_SIZE = 16;
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / Traits::ELTS_PER_THREAD;
    static constexpr bool IS_SM120_OPTIMIZED = Variant == TmaQuantizationVariant::SM120_OPTIMIZED;
    static_assert(CVT_NUM_THREADS_PER_SF == 1, "TMA quantization requires one thread per scale-factor vector");
    static_assert(sizeof(PackedVec) == sizeof(Type) * Traits::ELTS_PER_THREAD, "Vec size is not matched.");

    int const warpIdx = threadIdx.x / CVT_FP4_THREADS_PER_WARP;
    int const laneIdx = threadIdx.x % CVT_FP4_THREADS_PER_WARP;

    // SWIZZLE_128B requires at least 128-byte alignment; reserve the trailing
    // 1024 bytes for the full/empty transaction barriers.
    extern __shared__ __align__(1024) uint8_t smemRaw[];
    SmemType* smem = reinterpret_cast<SmemType*>(smemRaw);
    auto* fullBarriers = reinterpret_cast<TmaBarrier*>(smemRaw + Traits::SMEM_DATA_SIZE);
    auto* emptyBarriers = fullBarriers + Traits::NUM_STAGES;

    float const SFScaleVal = SFScale[0];
    bool const isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int const numPaddedRowsForSf = IS_SM120_OPTIMIZED
        ? PadUpFn(numRows, 128)
        : (isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows);
    int64_t const sfMTileStride = static_cast<int64_t>(numPaddedCols) * 8;
    int64_t const sfBTileStride
        = static_cast<int64_t>(PadUpFn(numRows, 128) / 128) * sfMTileStride;
    static constexpr int SF_POINTER_ADVANCE
        = (Traits::NUM_CONSUMER_WARPS * Traits::TMA_COL_TILE / SF_VEC_SIZE / 4) * 512;

    asm volatile("griddepcontrol.wait;");

    if (warpIdx == 0 && laneIdx == 0)
    {
#pragma unroll
        for (int stage = 0; stage < Traits::NUM_STAGES; ++stage)
        {
            fullBarriers[stage].init(1);
            emptyBarriers[stage].init(Traits::NUM_CONSUMER_WARPS);
#pragma unroll
            for (int consumerWarp = 0; consumerWarp < Traits::NUM_CONSUMER_WARPS; ++consumerWarp)
            {
                emptyBarriers[stage].arrive();
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    uint32_t stageIdx = 0;
    uint32_t phase = 0;

    if (warpIdx == 0 && laneIdx == 0)
    {
        for (int rowIdx = blockIdx.x * Traits::TMA_ROW_TILE; rowIdx < numPaddedRowsForSf;
             rowIdx += gridDim.x * Traits::TMA_ROW_TILE)
        {
            for (int batchIdx = 0; batchIdx < numbatches; ++batchIdx)
            {
                for (int colIdx = 0; colIdx < numCols;
                     colIdx += Traits::NUM_CONSUMER_WARPS * Traits::TMA_COL_TILE)
                {
                    emptyBarriers[stageIdx].wait(phase);

                    cute::SM90_TMA_LOAD_3D::copy(&tensorMap,
                        reinterpret_cast<uint64_t*>(&fullBarriers[stageIdx]), 0ULL,
                        smem + stageIdx * Traits::SMEM_STAGE_SIZE, 0,
                        batchIdx * numRows + rowIdx, colIdx / Traits::TMA_COL_TILE);
                    fullBarriers[stageIdx].arrive_and_expect_tx(
                        Traits::SMEM_STAGE_SIZE * sizeof(SmemType));

                    stageIdx = stageIdx == Traits::NUM_STAGES - 1 ? 0 : stageIdx + 1;
                    phase ^= stageIdx == 0;
                }
            }
        }
    }
    else if (warpIdx >= 1 && warpIdx <= Traits::NUM_CONSUMER_WARPS)
    {
        int const consumerWarpIdx = warpIdx - 1;
        typename Traits::ThreadIndexing threadIndex(laneIdx, consumerWarpIdx);

        for (int rowIdx = blockIdx.x * Traits::TMA_ROW_TILE; rowIdx < numPaddedRowsForSf;
             rowIdx += gridDim.x * Traits::TMA_ROW_TILE)
        {
            for (int batchIdx = 0; batchIdx < numbatches; ++batchIdx)
            {
                std::optional<int> optionalBatchIdx = batchIdx;
                std::optional<int> optionalNumRows = numRows;
                threadIndex.reset();

                uint8_t* sfOutRows[Traits::ROW_ITERATIONS];
                uint64_t* outputRows[Traits::ROW_ITERATIONS];
                if constexpr (IS_SM120_OPTIMIZED)
                {
#pragma unroll
                    for (int rowIteration = 0; rowIteration < Traits::ROW_ITERATIONS; ++rowIteration)
                    {
                        int const threadRowIdxGlobal = rowIdx + threadIndex.rowIdxLocal
                            + rowIteration * Traits::ROWS_PER_WARP;
                        sfOutRows[rowIteration] = getTmaSwizzledSfOut(
                            SFout, batchIdx, threadRowIdxGlobal, threadIndex.colVecIdx,
                            sfMTileStride, sfBTileStride);

                        if (threadRowIdxGlobal < numRows)
                        {
                            int64_t const rowOffset
                                = static_cast<int64_t>(batchIdx * numRows + threadRowIdxGlobal)
                                * numPaddedCols;
                            outputRows[rowIteration] = reinterpret_cast<uint64_t*>(out)
                                + (rowOffset + threadIndex.colIdx) / Traits::ELTS_PER_THREAD;
                        }
                        else
                        {
                            outputRows[rowIteration] = nullptr;
                        }
                    }
                }

                for (int colIdx = 0; colIdx < numCols;
                     colIdx += Traits::NUM_CONSUMER_WARPS * Traits::TMA_COL_TILE)
                {
                    fullBarriers[stageIdx].wait(phase);

                    SmemType* smemStage = smem + stageIdx * Traits::SMEM_STAGE_SIZE;
                    PackedVec preloadedRows[Traits::ROW_ITERATIONS];
                    if constexpr (IS_SM120_OPTIMIZED)
                    {
#pragma unroll
                        for (int rowIteration = 0; rowIteration < Traits::ROW_ITERATIONS; ++rowIteration)
                        {
                            float4 const* baseFloat4 = reinterpret_cast<float4 const*>(
                                smemStage + consumerWarpIdx * Traits::TMA_COL_TILE * Traits::TMA_ROW_TILE
                                + rowIteration * Traits::TMA_COL_TILE * Traits::ROWS_PER_WARP);
                            preloadedRows[rowIteration] = Traits::template loadInputVec<PackedVec>(
                                baseFloat4, threadIndex.rowIdxLocal, threadIndex.colIdxLocal);
                        }
                    }

#pragma unroll
                    for (int rowIteration = 0; rowIteration < Traits::ROW_ITERATIONS; ++rowIteration)
                    {
                        int const threadRowIdxGlobal = rowIdx + threadIndex.rowIdxLocal
                            + rowIteration * Traits::ROWS_PER_WARP;
                        uint64_t* threadOut;
                        uint8_t* sfOut;
                        if constexpr (IS_SM120_OPTIMIZED)
                        {
                            threadOut = outputRows[rowIteration];
                            sfOut = sfOutRows[rowIteration];
                        }
                        else
                        {
                            int64_t const rowOffset
                                = static_cast<int64_t>(batchIdx * numRows + threadRowIdxGlobal)
                                * numPaddedCols;
                            int64_t const threadOutOffset
                                = (rowOffset + threadIndex.colIdx) / Traits::ELTS_PER_THREAD;
                            threadOut = reinterpret_cast<uint64_t*>(out) + threadOutOffset;
                            sfOut = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                                optionalBatchIdx, threadRowIdxGlobal, threadIndex.colVecIdx, optionalNumRows,
                                numPaddedCols / SF_VEC_SIZE, SFout, layout);

                            if (threadRowIdxGlobal < numRows && threadIndex.colIdx >= numCols
                                && threadIndex.colIdx < numPaddedCols)
                            {
                                *threadOut = 0ull;
                            }
                        }

                        bool const hasInput = IS_SM120_OPTIMIZED
                            ? threadRowIdxGlobal < numRows
                            : threadRowIdxGlobal < numRows && threadIndex.colIdx < numCols;
                        if (!hasInput)
                        {
                            if (sfOut != nullptr)
                            {
                                sfOut[0] = 0x00;
                            }
                        }
                        else
                        {
                            PackedVec inVec;
                            if constexpr (IS_SM120_OPTIMIZED)
                            {
                                inVec = preloadedRows[rowIteration];
                            }
                            else
                            {
                                float4 const* baseFloat4 = reinterpret_cast<float4 const*>(
                                    smemStage + consumerWarpIdx * Traits::TMA_COL_TILE * Traits::TMA_ROW_TILE
                                    + rowIteration * Traits::TMA_COL_TILE * Traits::ROWS_PER_WARP);
                                inVec = Traits::template loadInputVec<PackedVec>(
                                    baseFloat4, threadIndex.rowIdxLocal, threadIndex.colIdxLocal);
                            }

                            uint64_t const quantized
                                = cvt_warp_fp16_to_fp4_impl_opt<Type, SF_VEC_SIZE, false>(
                                    inVec, SFScaleVal, sfOut);
                            if constexpr (IS_SM120_OPTIMIZED)
                            {
                                asm volatile("st.global.L1::no_allocate.u64 [%0], %1;"
                                             :
                                             : "l"(threadOut), "l"(quantized)
                                             : "memory");
                            }
                            else
                            {
                                *threadOut = quantized;
                            }
                        }
                    }

                    if constexpr (IS_SM120_OPTIMIZED)
                    {
                        threadIndex.advanceColOnly();
#pragma unroll
                        for (int rowIteration = 0; rowIteration < Traits::ROW_ITERATIONS; ++rowIteration)
                        {
                            if (sfOutRows[rowIteration] != nullptr)
                            {
                                sfOutRows[rowIteration] += SF_POINTER_ADVANCE;
                            }
                            if (outputRows[rowIteration] != nullptr)
                            {
                                outputRows[rowIteration]
                                    += Traits::NUM_CONSUMER_WARPS * Traits::TMA_COL_TILE
                                    / Traits::ELTS_PER_THREAD;
                            }
                        }
                    }
                    else
                    {
                        threadIndex.advanceCol();
                    }
                    if (laneIdx == 0)
                    {
                        emptyBarriers[stageIdx].arrive();
                    }

                    stageIdx = stageIdx == Traits::NUM_STAGES - 1 ? 0 : stageIdx + 1;
                    phase ^= stageIdx == 0;
                }
            }
        }
    }

    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// FourOverSix Adaptive 4/6 Block Scaling

/*
 * Fake-quantize 4 half2 values (8 elements) to E2M1, dequantize back, and
 * accumulate error — all in a single register-efficient pass.
 *
 * Accepts half2 input directly (no float array materialization). Float
 * conversion happens just-in-time inside the loop body, and the converted
 * values are immediately consumed for scaling, error computation, then
 * discarded — keeping register pressure minimal.
 *
 * Returns the packed E2M1 output (uint32_t = 8 nibbles).
 *
 * Processes 8 elements (4 half2) rather than the full 16-element block to cap
 * register pressure. The caller invokes this twice (lo + hi halves) so the
 * second call reuses the same physical regs after the first's die.
 *
 * Quantization uses the f16x2/bf16x2 → e2m1x2 path (PTX ISA 9.1, CUDA 13.1+):
 * scale multiplication stays in half precision (HMUL2, 1 inst per pair) and
 * cvt.rn.satfinite.e2m1x2.f16x2 takes the half2 directly — avoiding the
 * half→float conversion + f32 scale multiply of the original f32 path.
 * Trade-off: fp16 scale has 10-bit mantissa vs fp32's 23-bit; acceptable for
 * the adaptive error-comparison use case (both candidates lose similar precision).
 * Requires: CUDA 13.1+ (PTX ISA 9.1). CUDA 13.0 ptxas will reject this.
 *
 * NOTE on .b8 boundary constraint and why batch mode is optimal:
 * cvt.e2m1x2 outputs .b8 which CANNOT cross asm boundaries via "=r" — ptxas
 * rejects "Arguments mismatch". Two alternatives were tested and rejected:
 * - F-cvt (per-pair + cvt.u32.u8 widen): spill +224%, +8% regression
 * - F2 (all-in-PTX single asm): 11 operands live → spill +224%, +6% regression
 * Batch mode (4 small asm blocks) lets the compiler release/reuse registers
 * between blocks, minimizing spill. See issue doc §8 experiments 14-16.
 */
template <AdaptiveScaleRule Rule, class HalfType>
__device__ __forceinline__ uint32_t fake_quant_e2m1_8(
    HalfType const (&h2)[4], float outputScale, float decodeScale, float& err)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // --- Quant: scale in half precision + f16x2/bf16x2 → e2m1x2 (PTX ISA 9.1) ---
    uint32_t e2m1_packed;
    {
        HalfType scale_vec;
        if constexpr (std::is_same_v<HalfType, __half2>)
            scale_vec = __float2half2_rn(outputScale);
        else
            scale_vec = __float2bfloat162_rn(outputScale);

        HalfType sq0 = __hmul2(h2[0], scale_vec);
        HalfType sq1 = __hmul2(h2[1], scale_vec);
        HalfType sq2 = __hmul2(h2[2], scale_vec);
        HalfType sq3 = __hmul2(h2[3], scale_vec);

        uint32_t u0 = reinterpret_cast<uint32_t&>(sq0);
        uint32_t u1 = reinterpret_cast<uint32_t&>(sq1);
        uint32_t u2 = reinterpret_cast<uint32_t&>(sq2);
        uint32_t u3 = reinterpret_cast<uint32_t&>(sq3);

        if constexpr (std::is_same_v<HalfType, __half2>)
        {
            asm(
                "{\n"
                ".reg .b8 byte0, byte1, byte2, byte3;\n"
                "cvt.rn.satfinite.e2m1x2.f16x2 byte0, %1;\n"
                "cvt.rn.satfinite.e2m1x2.f16x2 byte1, %2;\n"
                "cvt.rn.satfinite.e2m1x2.f16x2 byte2, %3;\n"
                "cvt.rn.satfinite.e2m1x2.f16x2 byte3, %4;\n"
                "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
                "}"
                : "=r"(e2m1_packed)
                : "r"(u0), "r"(u1), "r"(u2), "r"(u3)
            );
        }
        else
        {
            asm(
                "{\n"
                ".reg .b8 byte0, byte1, byte2, byte3;\n"
                "cvt.rn.satfinite.e2m1x2.bf16x2 byte0, %1;\n"
                "cvt.rn.satfinite.e2m1x2.bf16x2 byte1, %2;\n"
                "cvt.rn.satfinite.e2m1x2.bf16x2 byte2, %3;\n"
                "cvt.rn.satfinite.e2m1x2.bf16x2 byte3, %4;\n"
                "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
                "}"
                : "=r"(e2m1_packed)
                : "r"(u0), "r"(u1), "r"(u2), "r"(u3)
            );
        }
    }

    // Per-byte dequant: each DEQUANT_BYTE extracts one .b8 from e2m1_packed and
    // converts back to f16x2. Separate asm blocks (non-volatile) so the compiler
    // can interleave dequant with error computation if profitable.
#define DEQUANT_BYTE(IDX, BSEL)                                       \
    uint32_t dq##IDX;                                                  \
    asm(                                                               \
        "{\n"                                                          \
        ".reg .b8 b0, b1, b2, b3;\n"                                  \
        "mov.b32 {b0, b1, b2, b3}, %1;\n"                             \
        "cvt.rn.f16x2.e2m1x2 %0, " BSEL ";\n"                        \
        "}\n"                                                          \
        : "=r"(dq##IDX) : "r"(e2m1_packed)                            \
    )

#define ERROR_PAIR(IDX)                                                \
    {                                                                  \
        float2 orig;                                                   \
        if constexpr (std::is_same_v<HalfType, __half2>)               \
            orig = __half22float2(h2[IDX]);                            \
        else                                                           \
            orig = __bfloat1622float2(h2[IDX]);                        \
        half2 dq_h = reinterpret_cast<half2&>(dq##IDX);               \
        float2 dq_f = __half22float2(dq_h);                           \
        dq_f.x *= decodeScale;                                        \
        dq_f.y *= decodeScale;                                        \
        float dx = dq_f.x - orig.x;                                   \
        float dy = dq_f.y - orig.y;                                   \
        if constexpr (Rule == AdaptiveScaleRule::MSE)                  \
            err += dx * dx + dy * dy;                                  \
        else if constexpr (Rule == AdaptiveScaleRule::MAE)             \
            err += fabsf(dx) + fabsf(dy);                             \
        else if constexpr (Rule == AdaptiveScaleRule::ABS_MAX)         \
            err = fmaxf(err, fmaxf(fabsf(dx), fabsf(dy)));           \
    }

    DEQUANT_BYTE(0, "b0"); ERROR_PAIR(0);
    DEQUANT_BYTE(1, "b1"); ERROR_PAIR(1);
    DEQUANT_BYTE(2, "b2"); ERROR_PAIR(2);
    DEQUANT_BYTE(3, "b3"); ERROR_PAIR(3);

#undef DEQUANT_BYTE
#undef ERROR_PAIR

    return e2m1_packed;
#else
    return 0;
#endif
}

/*
 * Adaptive 4/6 inner implementation (streaming, 16 elements per thread).
 *
 * Sequentially computes fake-quant + error for r=6 then r=4, selecting the
 * candidate with lower error. Only ~21 R32 registers at peak — no spilling.
 *
 * The r=4 candidate uses scale_expansion_factor=1.5 (sf_4 = sf_6_hp * 1.5),
 * mapping input to E2M1 range [-4, 4] instead of [-6, 6]. This avoids the
 * coarse 4→6 interval (gap=2) at the cost of one fewer quantization level.
 *
 * Both candidates' SF values fit in E4M3 (max 256 for r=6, max 384 for r=4,
 * both < 448). The decoder is agnostic to the r choice — it simply uses
 * x_reconstructed = e2m1_val * sf_e4m3 / SFScaleVal.
 */
template <class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule, typename VecType>
__device__ uint64_t cvt_warp_fp16_to_fp4_adaptive(VecType& vec, float SFScaleVal, uint8_t* SFout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static_assert(Rule != AdaptiveScaleRule::NONE, "Use cvt_warp_fp16_to_fp4_impl_opt for non-adaptive");

    // --- Step 1: Compute vecMax (same as v1) ---
    auto localMax = cuda_abs(vec.elts[0]);
#pragma unroll
    for (int i = 1; i < CVT_OPT_ELTS_PER_THREAD / 2; i++)
    {
        localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
    }

    constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_OPT_ELTS_PER_THREAD;
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "adaptive only supports SF_VEC_SIZE of 16 (1 thread) or 32 (2 threads)");

    if constexpr (CVT_NUM_THREADS_PER_SF == 2)
    {
        localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
    }

    float vecMax = float(cuda_max(localMax.x, localMax.y));

    // --- Step 2: Compute E4M3 SF candidates for r=6 and r=4 ---
    float sf_hp = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
    __nv_fp8_e4m3 sf_6_e4m3 = __nv_fp8_e4m3(sf_hp);
    __nv_fp8_e4m3 sf_4_e4m3 = __nv_fp8_e4m3(sf_hp * 1.5f);

    float rcp_SFScale = reciprocal_approximate_ftz(SFScaleVal);

    // Zero-copy references: reinterpret vec.elts[0..3] and vec.elts[4..7] as
    // const-ref arrays without copying values into separate registers.
    // Saves ~8 regs vs naive `lo_6[4] = {vec.elts[0], ...}` value copy.
    using HalfVecT = typename TypeConverter<Type>::Type;
    using Arr4Ref = HalfVecT const (&)[4];
    Arr4Ref lo = reinterpret_cast<Arr4Ref>(vec.elts[0]);
    Arr4Ref hi = reinterpret_cast<Arr4Ref>(vec.elts[4]);

    // --- Step 3+4: r=6 fake-quant + error (stored as initial winner) ---
    // Scoped block: sf_f / outputScale / decodeScale die at '}', freeing ~3 regs
    // before r=4 scope allocates its own set — prevents both sets coexisting.
    float best_err = 0.0f;
    uint32_t e2m1_lo, e2m1_hi;
    __nv_fp8_e4m3 sf_best = sf_6_e4m3;
    {
        float sf_f = static_cast<float>(sf_6_e4m3);
        float decodeScale = sf_f * rcp_SFScale;
        float outputScale = vecMax != 0 ? reciprocal_approximate_ftz(decodeScale) : 0.0f;
        // Process 16 elements as two batches of 8 to keep register pressure low.
        // fake_quant_e2m1_8 peaks at 8 regs (s0-s7 scaled floats for quant asm input);
        // a hypothetical 16-at-once would need 16 simultaneous regs, blowing the budget.
        // The second call reuses the same physical regs after the first call's s0-s7 die.
        // best_err accumulates across both calls (passed by reference).
        e2m1_lo = fake_quant_e2m1_8<Rule>(lo, outputScale, decodeScale, best_err);
        e2m1_hi = fake_quant_e2m1_8<Rule>(hi, outputScale, decodeScale, best_err);
    }

    // --- Step 5: r=4 fake-quant + error ---
    // Scoped block reuses the same ~3 reg slots freed from r=6 scope above.
    float err_4 = 0.0f;
    uint32_t e2m1_4_lo, e2m1_4_hi;
    {
        float sf_f = static_cast<float>(sf_4_e4m3);
        float decodeScale = sf_f * rcp_SFScale;
        float outputScale = vecMax != 0 ? reciprocal_approximate_ftz(decodeScale) : 0.0f;
        e2m1_4_lo = fake_quant_e2m1_8<Rule>(lo, outputScale, decodeScale, err_4);
        e2m1_4_hi = fake_quant_e2m1_8<Rule>(hi, outputScale, decodeScale, err_4);
    }

    // --- Step 6: For SF_VEC_SIZE=32, reduce errors across 2 threads ---
    if constexpr (CVT_NUM_THREADS_PER_SF == 2)
    {
        if constexpr (Rule == AdaptiveScaleRule::ABS_MAX)
        {
            best_err = fmaxf(best_err, __shfl_xor_sync(uint32_t(-1), best_err, 1));
            err_4 = fmaxf(err_4, __shfl_xor_sync(uint32_t(-1), err_4, 1));
        }
        else
        {
            best_err += __shfl_xor_sync(uint32_t(-1), best_err, 1);
            err_4 += __shfl_xor_sync(uint32_t(-1), err_4, 1);
        }
    }

    // --- Step 7: Overwrite with r=4 if it produces lower error ---
    // Serialized winner selection: r=6 result already in e2m1_lo/hi, conditionally
    // overwrite with r=4. Avoids keeping separate winner_lo/hi/sf variables.
    if (err_4 < best_err)
    {
        e2m1_lo = e2m1_4_lo;
        e2m1_hi = e2m1_4_hi;
        sf_best = sf_4_e4m3;
    }

    if (SFout)
    {
        *SFout = sf_best.__x;
    }

    // Pack two uint32_t halves into one uint64_t.
    uint64_t e2m1_out;
    asm volatile("mov.b64 %0, {%1, %2};" : "=l"(e2m1_out) : "r"(e2m1_lo), "r"(e2m1_hi));
    return e2m1_out;
#else
    return 0;
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// FourOverSix Adaptive Kernel: streaming 4/6 selection with per-thread sequential error comparison

/*
 * Adaptive kernel: same structure as opt_quantize_with_block_size_v1 but calls
 * cvt_warp_fp16_to_fp4_adaptive for per-block 4/6 scale selection.
 *
 * Only supports FP16/BF16→FP4 with E4M3 scale factors (not UE8M0).
 * The caller must pass globalScale = 1536/amax (not 2688/amax).
 */
template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // (512, 3): register budget = 65536 / (512*3) = 42 regs/thread.
    // (512, 3): register budget = 65536 / (512*3) = 42 regs/thread.
    // Kernel compiles to 40 regs with 8 STL/LDL spill instructions (acceptable).
    // (512, 4) at 32 regs: 28 STL/LDL (+250%), spill requests +237%, latency +7%.
    // SASS code is nearly identical (21 LDG both); the difference is entirely
    // from local memory spilling at the tighter register budget.
    __launch_bounds__(512, 3) opt_quantize_with_block_size_adaptive(
#else
opt_quantize_with_block_size_adaptive(
#endif
        int32_t numbatches, int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float const* SFScale, uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

    static_assert(quantization_type == BlockScaleQuantizationType::FP16_TO_FP4,
        "adaptive kernel only supports FP16_TO_FP4");
    static_assert(Rule != AdaptiveScaleRule::NONE,
        "use opt_quantize_with_block_size_v1 for non-adaptive quantization");

    static constexpr int ELTS_PER_THREAD = CVT_OPT_ELTS_PER_THREAD;
    using PackedVec = PackedVec_Opt<Type>;
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD;
    static_assert(sizeof(PackedVec) == sizeof(Type) * ELTS_PER_THREAD, "Vec size mismatch.");
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "adaptive only supports SF_VEC_SIZE of 16 or 32");

    float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[0];

    bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
    int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;

    int numColThreads = numCols / ELTS_PER_THREAD;
    int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
    int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;

    asm volatile("griddepcontrol.wait;");
    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
    {
        for (int batchIdx = 0; batchIdx < numbatches; batchIdx++)
        {
            for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
            {
                std::optional<int> optionalBatchIdx = batchIdx;
                std::optional<int> optionalNumRows = numRows;

                auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                    optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);

                int64_t inOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numColThreads + colIdx;
                int64_t outOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numPaddedColThreads + colIdx;

                if (rowIdx < numRows && colIdx >= numColThreads && colIdx < numPaddedColThreads)
                {
                    reinterpret_cast<uint64_t*>(out)[outOffset] = 0ull;
                }

                if (rowIdx >= numRows || colIdx >= numColThreads)
                {
                    if (sf_out != nullptr)
                    {
                        sf_out[0] = 0x00;
                    }
                }
                else
                {
                    PackedVec in_vec;
                    load_256bit_128_or_naturally_aligned(
                        &in_vec, reinterpret_cast<char const*>(in) + inOffset * sizeof(PackedVec));

                    reinterpret_cast<uint64_t*>(out)[outOffset]
                        = cvt_warp_fp16_to_fp4_adaptive<Type, SF_VEC_SIZE, Rule>(in_vec, SFScaleVal, sf_out);
                }
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Method G: 2 threads/SF adaptive kernel (8 elements per thread)
//
// Compared to the v1-based adaptive kernel (16 elts/thread):
// - vec.elts[4] instead of [8] → ~4 fewer regs → less spill
// - Single fake_quant_e2m1_8 call (no lo/hi split)
// - Needs cross-thread shuffle for amax + error reduction
// - Output: uint32 per thread (vs uint64 in v1-based)
// - numColThreads = numCols / 8 (2× more column iterations per block)

/*
 * Inner implementation: 8 elements/thread, 2+ threads cooperate per SF block.
 * Same adaptive logic (r=6 vs r=4 selection) but lower register pressure.
 */
template <class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__device__ uint32_t cvt_warp_fp16_to_fp4_adaptive_v2(PackedVec<Type>& vec, float SFScaleVal, uint8_t* SFout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static_assert(Rule != AdaptiveScaleRule::NONE, "Use cvt_warp_fp16_to_fp4 for non-adaptive");

    // --- Step 1: amax over 4 half2 (8 elements) ---
    auto localMax = cuda_abs(vec.elts[0]);
#pragma unroll
    for (int i = 1; i < CVT_ELTS_PER_THREAD / 2; i++)
    {
        localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
    }

    // Cross-thread amax: 2 threads for SF_VEC_SIZE=16, 4 for SF_VEC_SIZE=32.
    constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / CVT_ELTS_PER_THREAD;
    static_assert(CVT_NUM_THREADS_PER_SF == 2 || CVT_NUM_THREADS_PER_SF == 4,
        "v2 adaptive requires SF_VEC_SIZE >= 16 with 8 elts/thread");

    localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 1), localMax);
    if constexpr (CVT_NUM_THREADS_PER_SF == 4)
    {
        localMax = cuda_max(__shfl_xor_sync(uint32_t(-1), localMax, 2), localMax);
    }

    float vecMax = float(cuda_max(localMax.x, localMax.y));

    // --- Step 2: E4M3 SF candidates for r=6 and r=4 ---
    float sf_hp = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
    __nv_fp8_e4m3 sf_6_e4m3 = __nv_fp8_e4m3(sf_hp);
    __nv_fp8_e4m3 sf_4_e4m3 = __nv_fp8_e4m3(sf_hp * 1.5f);

    float rcp_SFScale = reciprocal_approximate_ftz(SFScaleVal);

    using HalfVecT = typename TypeConverter<Type>::Type;
    using Arr4Ref = HalfVecT const (&)[4];
    Arr4Ref data = reinterpret_cast<Arr4Ref>(vec.elts[0]);

    // --- Step 3: r=6 fake-quant + error (single call, 8 elements) ---
    float best_err = 0.0f;
    uint32_t e2m1;
    __nv_fp8_e4m3 sf_best = sf_6_e4m3;
    {
        float sf_f = static_cast<float>(sf_6_e4m3);
        float decodeScale = sf_f * rcp_SFScale;
        float outputScale = vecMax != 0 ? reciprocal_approximate_ftz(decodeScale) : 0.0f;
        e2m1 = fake_quant_e2m1_8<Rule>(data, outputScale, decodeScale, best_err);
    }

    // --- Step 4: r=4 fake-quant + error ---
    float err_4 = 0.0f;
    uint32_t e2m1_4;
    {
        float sf_f = static_cast<float>(sf_4_e4m3);
        float decodeScale = sf_f * rcp_SFScale;
        float outputScale = vecMax != 0 ? reciprocal_approximate_ftz(decodeScale) : 0.0f;
        e2m1_4 = fake_quant_e2m1_8<Rule>(data, outputScale, decodeScale, err_4);
    }

    // --- Step 5: Cross-thread error reduction ---
    if constexpr (Rule == AdaptiveScaleRule::ABS_MAX)
    {
        best_err = fmaxf(best_err, __shfl_xor_sync(uint32_t(-1), best_err, 1));
        err_4 = fmaxf(err_4, __shfl_xor_sync(uint32_t(-1), err_4, 1));
        if constexpr (CVT_NUM_THREADS_PER_SF == 4)
        {
            best_err = fmaxf(best_err, __shfl_xor_sync(uint32_t(-1), best_err, 2));
            err_4 = fmaxf(err_4, __shfl_xor_sync(uint32_t(-1), err_4, 2));
        }
    }
    else
    {
        best_err += __shfl_xor_sync(uint32_t(-1), best_err, 1);
        err_4 += __shfl_xor_sync(uint32_t(-1), err_4, 1);
        if constexpr (CVT_NUM_THREADS_PER_SF == 4)
        {
            best_err += __shfl_xor_sync(uint32_t(-1), best_err, 2);
            err_4 += __shfl_xor_sync(uint32_t(-1), err_4, 2);
        }
    }

    // --- Step 6: Winner selection ---
    if (err_4 < best_err)
    {
        e2m1 = e2m1_4;
        sf_best = sf_4_e4m3;
    }

    if (SFout)
    {
        *SFout = sf_best.__x;
    }

    return e2m1;
#else
    return 0;
#endif
}

/*
 * v2 Adaptive kernel: 8 elements/thread, 2D grid (rows × column tiles).
 *
 * blockIdx.x → row, blockIdx.y → column tile. Column dimension is parallelized
 * in the grid instead of serialized in the inner loop. Each block processes
 * exactly 1 column tile per row → no multi-iteration column loop overhead.
 *
 * With SF_VEC_SIZE=16 and 8 elts/thread: 2 threads cooperate per SF block via
 * shuffle. Lower register pressure (~36 regs) than the v1-based 16 elts/thread.
 */
template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // Same budget as v1's (512,3) = 42 regs. blockDim=384, same concurrent
    // threads/SM as v1 (4 blocks × 384 = 1536). Column parallelism via gridDim.y.
    __launch_bounds__(512, 3) opt_quantize_with_block_size_adaptive_v2(
#else
opt_quantize_with_block_size_adaptive_v2(
#endif
        int32_t numbatches, int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float const* SFScale, uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

    static_assert(quantization_type == BlockScaleQuantizationType::FP16_TO_FP4,
        "adaptive v2 kernel only supports FP16_TO_FP4");
    static_assert(Rule != AdaptiveScaleRule::NONE,
        "use opt_quantize_with_block_size_v1 for non-adaptive quantization");

    static constexpr int ELTS_PER_THREAD = CVT_ELTS_PER_THREAD;  // = 8
    using PackedVecT = PackedVec<Type>;  // 16 bytes (4 × half2)
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD;
    static_assert(sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD, "Vec size mismatch.");
    static_assert(CVT_NUM_THREADS_PER_SF == 2 || CVT_NUM_THREADS_PER_SF == 4,
        "v2 adaptive requires 2 or 4 threads per SF");

    float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[0];

    bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
    int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;

    int numColThreads = numCols / ELTS_PER_THREAD;
    int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
    int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;

    // Column index: blockIdx.y selects the column tile, threadIdx.x within it.
    int colIdx = blockIdx.y * blockDim.x + threadIdx.x;

    asm volatile("griddepcontrol.wait;");
    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
    {
        for (int batchIdx = 0; batchIdx < numbatches; batchIdx++)
        {
            // Skip threads beyond the column range (from the last tile).
            if (colIdx >= numColThreadsForSf) continue;

            std::optional<int> optionalBatchIdx = batchIdx;
            std::optional<int> optionalNumRows = numRows;

            auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);

            int64_t inOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numColThreads + colIdx;
            int64_t outOffset = static_cast<int64_t>(batchIdx * numRows + rowIdx) * numPaddedColThreads + colIdx;

            if (rowIdx < numRows && colIdx >= numColThreads && colIdx < numPaddedColThreads)
            {
                reinterpret_cast<uint32_t*>(out)[outOffset] = 0u;
            }

            if (rowIdx >= numRows || colIdx >= numColThreads)
            {
                if (sf_out != nullptr)
                {
                    sf_out[0] = 0x00;
                }
            }
            else
            {
                PackedVecT in_vec;
                {
                    uint32_t* dst = reinterpret_cast<uint32_t*>(&in_vec);
                    char const* src = reinterpret_cast<char const*>(in) + inOffset * sizeof(PackedVecT);
                    asm volatile(
                        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                        : "l"(src)
                    );
                }

                reinterpret_cast<uint32_t*>(out)[outOffset]
                    = cvt_warp_fp16_to_fp4_adaptive_v2<Type, SF_VEC_SIZE, Rule>(in_vec, SFScaleVal, sf_out);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////////////////////////////////////////////
// Fused Prologue + Quantization (single kernel: amax reduction → grid barrier → quantize)
//
// Two-phase persistent kernel that eliminates the separate prologue kernel launch.
// Phase 1: Grid-stride amax reduction with last-block atomic ticket pattern.
// Phase 2: Re-load input (expected L2-cached) and quantize using computed global_scale.
//
// Self-resetting barrier: retirementCount is reset to 0 by the last block after
// computing the global amax, doubling as both the barrier signal and preparation
// for the next launch. No per-launch cudaMemsetAsync needed.
//
// Workspace:
//   blockMaxBuf[gridDim.x]  — per-CTA partial amax
//   retirementCount[1]      — atomic ticket counter (must be 0 on first call, self-resets)
//   globalScaleOut[2]       — [amax, quantRange/amax]

template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, bool UE8M0_SF>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __launch_bounds__(512, 4) fused_prologue_quantize_v1(
#else
fused_prologue_quantize_v1(
#endif
        int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float quantRange, float eps,
        uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout,
        float* blockMaxBuf, int* retirementCount, float* globalScaleOut)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

    static_assert(quantization_type == BlockScaleQuantizationType::FP16_TO_FP4,
        "fused_prologue_quantize_v1 only supports FP16_TO_FP4");

    // Wait for programmatic stream dependencies (PDL) before reading input.
    asm volatile("griddepcontrol.wait;");

    // ---- Phase 1: Amax reduction ----
    // Grid-stride loop over rows, compute per-thread absolute max, then block reduce.
    static constexpr int ElemsPerVec = 16 / sizeof(Type);
    float threadMax = 0.f;
    for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
    {
        for (int vecIdx = threadIdx.x; vecIdx < numCols / ElemsPerVec; vecIdx += blockDim.x)
        {
            float4 vec = reinterpret_cast<float4 const*>(in + static_cast<int64_t>(rowIdx) * numCols)[vecIdx];
            // Extract abs max from the vector elements.
            auto* elems = reinterpret_cast<Type const*>(&vec);
            for (int e = 0; e < ElemsPerVec; ++e)
            {
                float val = fabsf(static_cast<float>(elems[e]));
                threadMax = fmaxf(threadMax, val);
            }
        }
    }
    // Single block reduce at the end.
    blockReduceMaxV2<float, 1>(&threadMax);
    float blockMax = threadMax;
    if (threadIdx.x == 0)
    {
        blockMaxBuf[blockIdx.x] = blockMax;
    }

    __threadfence();

    // Last-block detection via atomic ticket.
    __shared__ bool isLastBlock;
    if (threadIdx.x == 0)
    {
        int ticket = atomicAdd(retirementCount, 1);
        isLastBlock = (ticket == gridDim.x - 1);
    }
    __syncthreads();

    if (isLastBlock)
    {
        // Reduce all per-block maxes.
        float maxVal = 0.f;
        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        {
            maxVal = cuda_max(maxVal, blockMaxBuf[i]);
        }
        blockReduceMaxV2<float, 1>(&maxVal);
        if (threadIdx.x == 0)
        {
            float amax = fmaxf(maxVal, eps);
            globalScaleOut[0] = amax;
            globalScaleOut[1] = quantRange / amax;
            __threadfence();
            // Self-resetting barrier: reset retirementCount to 0 as the signal
            // AND preparation for the next launch. See fused_phase1_amax_barrier
            // for the full safety argument.
            *retirementCount = 0;
        }
    }

    // ---- Grid-wide barrier: spin until retirementCount is reset to 0 ----
    if (threadIdx.x == 0)
    {
        if (!isLastBlock)
        {
            volatile int* rc = reinterpret_cast<volatile int*>(retirementCount);
            while (*rc != 0)
            {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(32);
#endif
            }
        }
    }
    __threadfence();
    __syncthreads();

    // ---- Phase 2: Quantization (same as opt_quantize_with_block_size_v1) ----
    static constexpr int ELTS_PER_THREAD = CVT_OPT_ELTS_PER_THREAD;
    using PackedVec = PackedVec_Opt<Type>;
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD;
    static_assert(sizeof(PackedVec) == sizeof(Type) * ELTS_PER_THREAD, "Vec size mismatch");
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "v1 only supports SF_VEC_SIZE of 16 or 32");

    float const SFScaleVal = globalScaleOut[1];

    bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
    int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;

    int numColThreads = numCols / ELTS_PER_THREAD;
    int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
    int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;

    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
    {
        for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
        {
            std::optional<int> optionalBatchIdx = 0;
            std::optional<int> optionalNumRows = numRows;

            auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);

            int64_t inOffset = static_cast<int64_t>(rowIdx) * numColThreads + colIdx;
            int64_t outOffset = static_cast<int64_t>(rowIdx) * numPaddedColThreads + colIdx;

            if (rowIdx < numRows && colIdx >= numColThreads && colIdx < numPaddedColThreads)
            {
                reinterpret_cast<uint64_t*>(out)[outOffset] = 0ull;
            }

            if (rowIdx >= numRows || colIdx >= numColThreads)
            {
                if (sf_out != nullptr)
                {
                    sf_out[0] = 0x00;
                }
            }
            else
            {
                PackedVec in_vec;
                load_256bit(&in_vec, reinterpret_cast<char const*>(in) + inOffset * sizeof(PackedVec));

                reinterpret_cast<uint64_t*>(out)[outOffset]
                    = cvt_warp_fp16_to_fp4_impl_opt<Type, SF_VEC_SIZE, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Fused Prologue + Quantization V2 (adaptive-capable variant)
//
// Identical structure to v1 but with lower occupancy for higher register budget:
//   __launch_bounds__(512, 3) → ~43 regs/thread (vs 32 in v1)
//
// Phase 1 extracted as __noinline__ device function to force register release.
// Without this, ptxas holds Phase 1 registers (R0-R31) live across the barrier
// into Phase 2, inflating total register count from ~40 to ~63.
template <class Type>
__device__ __noinline__ void fused_phase1_amax_barrier(
    int32_t numRows, int32_t numCols, Type const* in,
    float quantRange, float eps,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static constexpr int ElemsPerVec = 16 / sizeof(Type);
    float threadMax = 0.f;
    for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
    {
        for (int vecIdx = threadIdx.x; vecIdx < numCols / ElemsPerVec; vecIdx += blockDim.x)
        {
            float4 vec = reinterpret_cast<float4 const*>(in + static_cast<int64_t>(rowIdx) * numCols)[vecIdx];
            auto* elems = reinterpret_cast<Type const*>(&vec);
            for (int e = 0; e < ElemsPerVec; ++e)
            {
                float val = fabsf(static_cast<float>(elems[e]));
                threadMax = fmaxf(threadMax, val);
            }
        }
    }
    blockReduceMaxV2<float, 1>(&threadMax);
    if (threadIdx.x == 0)
    {
        blockMaxBuf[blockIdx.x] = threadMax;
    }

    __threadfence();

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
            globalScaleOut[0] = amax;
            globalScaleOut[1] = quantRange / amax;
            __threadfence();
            // Reset retirementCount to 0 as the barrier signal AND self-reset
            // for the next launch. All blocks have already done their atomicAdd,
            // so no block will read a stale ticket. Non-last blocks spin on
            // retirementCount != 0 below; this store releases them.
            // Safe with PDL: this reset happens in Phase 1, long before any
            // block exits the kernel, so no next-launch block can race.
            *retirementCount = 0;
        }
    }

    // Grid-wide barrier: spin until retirementCount is reset to 0 by the last
    // block (which has finished the amax reduction and published globalScaleOut).
    if (threadIdx.x == 0)
    {
        if (!isLastBlock)
        {
            volatile int* rc = reinterpret_cast<volatile int*>(retirementCount);
            while (*rc != 0)
            {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(32);
#endif
            }
        }
    }
    __threadfence();
    __syncthreads();
#endif
}

// Phase 2 extracted as __noinline__ device function.
// Both phases as __noinline__ ensures no registers are live across the Phase 1→2
// boundary. All parameters are reloaded from kernel constant memory at each call.
// Total regs = max(Phase1, Phase2) instead of Phase1 + Phase2.
template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__device__ __noinline__ void fused_phase2_quantize(
    int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
    uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout,
    float* globalScaleOut)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static constexpr int ELTS_PER_THREAD = CVT_OPT_ELTS_PER_THREAD;
    using PackedVecT = PackedVec_Opt<Type>;
    static constexpr int CVT_NUM_THREADS_PER_SF = SF_VEC_SIZE / ELTS_PER_THREAD;
    static_assert(sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD, "Vec size mismatch");
    static_assert(CVT_NUM_THREADS_PER_SF == 1 || CVT_NUM_THREADS_PER_SF == 2,
        "v2 only supports SF_VEC_SIZE of 16 or 32");

    float const SFScaleVal = globalScaleOut[1];

    bool isSfSwizzledLayout = layout == QuantizationSFLayout::SWIZZLED;
    int numPaddedRowsForSf = isSfSwizzledLayout ? PadUpFn(numRows, 128) : numRows;
    int numColsForSf = isSfSwizzledLayout ? PadUpFn(numPaddedCols, 4 * SF_VEC_SIZE) : numPaddedCols;

    int numColThreads = numCols / ELTS_PER_THREAD;
    int numPaddedColThreads = numPaddedCols / ELTS_PER_THREAD;
    int numColThreadsForSf = numColsForSf / ELTS_PER_THREAD;

    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)
    {
        for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)
        {
            std::optional<int> optionalBatchIdx = 0;
            std::optional<int> optionalNumRows = numRows;

            auto sf_out = cvt_quant_get_sf_out_offset<uint32_t, CVT_NUM_THREADS_PER_SF>(
                optionalBatchIdx, rowIdx, colIdx, optionalNumRows, numPaddedCols / SF_VEC_SIZE, SFout, layout);

            int64_t inOffset = static_cast<int64_t>(rowIdx) * numColThreads + colIdx;
            int64_t outOffset = static_cast<int64_t>(rowIdx) * numPaddedColThreads + colIdx;

            if (rowIdx < numRows && colIdx >= numColThreads && colIdx < numPaddedColThreads)
            {
                reinterpret_cast<uint64_t*>(out)[outOffset] = 0ull;
            }

            if (rowIdx >= numRows || colIdx >= numColThreads)
            {
                if (sf_out != nullptr)
                {
                    sf_out[0] = 0x00;
                }
            }
            else
            {
                PackedVecT in_vec;
                load_256bit(&in_vec, reinterpret_cast<char const*>(in) + inOffset * sizeof(PackedVecT));

                if constexpr (Rule == AdaptiveScaleRule::NONE)
                {
                    reinterpret_cast<uint64_t*>(out)[outOffset]
                        = cvt_warp_fp16_to_fp4_impl_opt<Type, SF_VEC_SIZE, false>(in_vec, SFScaleVal, sf_out);
                }
                else
                {
                    reinterpret_cast<uint64_t*>(out)[outOffset]
                        = cvt_warp_fp16_to_fp4_adaptive<Type, SF_VEC_SIZE, Rule>(in_vec, SFScaleVal, sf_out);
                }
            }
        }
    }
#endif
}

// Template parameter AdaptiveScaleRule replaces bool UE8M0_SF:
//   Rule == NONE  → dispatches to cvt_warp_fp16_to_fp4_impl_opt (same as v1)
//   Rule != NONE  → dispatches to cvt_warp_fp16_to_fp4_adaptive (16-elts/thread)
//
// Grid: 1D, capped at numSMs × maxActiveBlocks. Spin-wait safe because grid
// is capped to occupancy limit → all CTAs in grid are resident.

template <BlockScaleQuantizationType quantization_type, class Type, int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __launch_bounds__(512, 3) fused_prologue_quantize_v2(
#else
fused_prologue_quantize_v2(
#endif
        int32_t numRows, int32_t numCols, int32_t numPaddedCols, Type const* in,
        float quantRange, float eps,
        uint32_t* out, uint32_t* SFout, QuantizationSFLayout layout,
        float* blockMaxBuf, int* retirementCount, float* globalScaleOut)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

    static_assert(quantization_type == BlockScaleQuantizationType::FP16_TO_FP4,
        "fused_prologue_quantize_v2 only supports FP16_TO_FP4");

    asm volatile("griddepcontrol.wait;");

    // Phase 1: __noinline__ call — registers released on return.
    fused_phase1_amax_barrier<Type>(numRows, numCols, in,
        quantRange, eps, blockMaxBuf, retirementCount, globalScaleOut);

    // Phase 2: __noinline__ call — params reloaded from constant memory, no cross-call spill.
    fused_phase2_quantize<quantization_type, Type, SF_VEC_SIZE, Rule>(
        numRows, numCols, numPaddedCols, in, out, SFout, layout, globalScaleOut);

    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__global__ void block_scale_interleave_kernel(
    int numbatches, int numRows, int numCols, uint8_t const* SFIn, uint8_t* SFOutput);
} // namespace kernels

TRTLLM_NAMESPACE_END
