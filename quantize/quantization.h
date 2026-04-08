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
 * This file is derived from TensorRT-LLM's tensorrt_llm/kernels/quantization.h.
 *
 * Changes from the original:
 *   - Replaced includes: tensorrt_llm/common/config.h, tensorrt_llm/common/quantization.h
 *     -> tllm_compat.cuh (standalone compatibility header)
 *   - Removed: invokeQuantization<T>()          (INT8 scalar quantization)
 *   - Removed: invokePerTokenQuantization<T>()   (per-token INT8/FP8 quantization, depends on QuantMode)
 *   - Removed: invokeMxFP8Quantization<T>()      (MXFP8 block quantization)
 *   - Kept:    invokeFP4Quantization<T>()         (FP4 block quantization)
 *   - Kept:    invokeBlockScaleInterleave()        (SF layout conversion: linear -> swizzled)
 *   - Kept:    invokeBlockScaleInterleaveReverse() (SF layout conversion: swizzled -> linear)
 *   - Kept:    computePerTokenGlobalScaleForFP4Quantization<T>() (per-token global scale for NVFP4)
 *   - Kept:    QuantizationSFLayout, BlockScaleQuantizationType, PadUpFn,
 *              computeSwizzledLayoutSFSize, computeLinearLayoutSFSize
 *   - Added:   invokeFP4Quantization params: kernelVersion (0=v0, 1=v1), scaleRule (0=standard,
 *              1=MSE, 2=MAE, 3=ABS_MAX for adaptive 4/6)
 */

 #pragma once

#include "tllm_compat.cuh"
 
 TRTLLM_NAMESPACE_BEGIN
 enum class QuantizationSFLayout
 {
     // Block scale factors are stored in swizzled layout for cutlass FP4 kernel. Scale factor
     // blocks are organized in 512-byte blocks in global memory, with each block having 128x4 FP8 values.
     // The SF matrix dimensions are therefore padded - rows to the nearest multiple of 128 and columns to
     // the nearest multiple of 4.
     //
     // The scale factor block rows map to data block rows in an interleaved pattern:
     // For a scale factor row 'i', it maps to data block row: (i % 4) * 32 + (i / 4)
     // Column 'j' in the scale factor block corresponds to scaling the j-th block in the data tensor.
     //
     // Please refer to https://nvbugs/4165523 for more details about the swizzled layout.
     SWIZZLED,
     // Block scale factors are stored in linear layout (row-major). This is used in some trtllm-gen kernels standard.
     LINEAR
 };
 
 // This denotes the input and output data types of the block scale quantization.
 enum class BlockScaleQuantizationType
 {
     FP16_TO_FP4 = 0,
     FP8_TO_FP4 = 1,
     FP16_TO_MXFP8 = 2,
 };
 
 #define PadUpFn(X, Y) ((X + Y - 1) / (Y) * (Y))
 
 // totalCloumn should be in SFMatrix, not activation Matrix, so no sfVecSize needed.
 inline int64_t computeSwizzledLayoutSFSize(int totalRow, int totalColumn)
 {
     int paddedRow = PadUpFn(totalRow, 128);
     int paddedColumn = PadUpFn(totalColumn, 4);
     return static_cast<int64_t>(paddedRow) * paddedColumn;
 }
 
 inline int64_t computeLinearLayoutSFSize(int totalRow, int totalColumn)
 {
     return static_cast<int64_t>(totalRow) * totalColumn;
 }
 
namespace kernels
{

// Adaptive scale rule for 4/6 block quantization.
enum class AdaptiveScaleRule { NONE = 0, MSE = 1, MAE = 2, ABS_MAX = 3 };

template <typename T, int SF_VEC_SIZE = 16>
void invokeFP4Quantization(int b, int m, int n, T const* input, float const* globalScale, int64_t* output,
    int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream = 0,
    int kernelVersion = 1, int scaleRule = 0);

void invokeBlockScaleInterleave(int b, int m, int m_padded, int n, int n_padded, uint8_t const* SFIn, uint8_t* SFOutput,
    int multiProcessorCount, cudaStream_t stream = 0);

void invokeBlockScaleInterleaveReverse(
    int b, int m, int n, uint8_t const* SFIn, uint8_t* SFOutput, int multiProcessorCount, cudaStream_t stream = 0);

template <typename T>
void computePerTokenGlobalScaleForFP4Quantization(int b, int m, int n, T const* input, int const* tokensPerBatch,
    float* globalScale, int multiProcessorCount, cudaStream_t stream = 0);

/// Compute global amax and optional global_scale in a single kernel launch.
/// Uses last-block reduction (no zero-init required, self-resetting counter).
/// @param blockMaxBuf     Temp buffer of size >= grid.x floats (no init needed)
/// @param output          Output[0] = clamped amax, output[1] = quantRange/amax (or amax if quantRange==0)
/// @param retirementCount Atomic counter, must be 0 on first call (self-resets)
/// @param quantRange      If > 0, output[1] = quantRange / max(amax, eps). If 0, output[1] = amax.
/// @param eps             Clamping floor for amax to avoid division by zero
template <typename T>
void computeGlobalAmax(int m, int n, T const* input,
    float* blockMaxBuf, float* output, int* retirementCount,
    float quantRange, float eps,
    int multiProcessorCount, cudaStream_t stream = 0);

/// Fused prologue + quantization: single kernel computes amax → global_scale → FP4 quantize.
/// Returns true if the fused path was taken, false if it fell back to separate kernels.
/// Workspace (blockMaxBuf, retirementCount, readyFlag, globalScaleOut) must be pre-allocated.
/// retirementCount and readyFlag must be zeroed via cudaMemsetAsync before launch.
template <typename T, int SF_VEC_SIZE = 16>
bool invokeFusedPrologueQuantization(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream = 0,
    int testMaxActiveBlocks = 0);

/// Fused prologue + quantization V2 (adaptive-capable): __launch_bounds__(512, 2).
/// Template parameter Rule selects adaptive scale rule at compile time.
/// Grid capped at numSMs × 2. Returns true if launched, false if ineligible.
template <typename T, int SF_VEC_SIZE = 16, AdaptiveScaleRule Rule = AdaptiveScaleRule::NONE>
bool invokeFusedPrologueQuantizationV2(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream = 0,
    int testMaxActiveBlocks = 0);

/// Fused prologue + quantization V3 (adaptive only): __launch_bounds__(512, 3).
/// Uses cvt_warp_fp16_to_fp4_adaptive_v2 (8 elts/thread) for lower register pressure.
/// 2D grid (rows × column tiles). Only supports adaptive rules (Rule != NONE).
template <typename T, int SF_VEC_SIZE = 16, AdaptiveScaleRule Rule = AdaptiveScaleRule::MSE>
bool invokeFusedPrologueQuantizationV3(
    int m, int n, T const* input,
    float quantRange, float eps,
    int64_t* output, int32_t* SFOutput,
    QuantizationSFLayout layout,
    int multiProcessorCount,
    float* blockMaxBuf, int* retirementCount, float* globalScaleOut, int* readyFlag,
    cudaStream_t stream = 0,
    int testMaxActiveBlocks = 0);

} // namespace kernels

 TRTLLM_NAMESPACE_END