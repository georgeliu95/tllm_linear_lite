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
 * [Standalone -- new file, based on TRT-LLM]
 *
 * PyTorch Op wrapper for FP4 quantization kernels.
 * Based on TensorRT-LLM's thop/fp4Quantize.cpp (Apache 2.0 License).
 *
 * Changes from the original:
 *   - Replaced all TRT-LLM includes (thUtils.h, cudaUtils.h) with local equivalents
 *   - Replaced CHECK_TH_CUDA/CHECK_INPUT macros with TORCH_CHECK
 *   - Replaced FLOAT4_E2M1X2/SF_DTYPE with local constexpr
 *   - Replaced getMultiProcessorCount() with local implementation
 *   - No userbuffers support
 *   - Added kernelVersion param (0=v0 original, 1=v1 optimized 16 elems/thread)
 *   - Added scaleRule param (0=standard NVFP4, 1=MSE, 2=MAE, 3=ABS_MAX) for
 *     FourOverSix adaptive 4/6 block scaling
 *   - Registered as torch.ops.tllm_linear_lite.{fp4_quantize, calculate_nvfp4_global_scale}
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

#include "tllm_compat.cuh"
#include "quantization.h"

// Per-device fused launch guard.
//
// The fused kernel's spin-wait barrier requires all grid CTAs to be resident
// simultaneously. Concurrent fused launches on different streams on the SAME
// device would compete for SM residency and can deadlock. This guard ensures
// at most one fused kernel is in-flight per device.
//
// Same-stream reuse: CUDA serializes work within a stream, so back-to-back
// fused calls on the same stream cannot overlap. The guard tracks the owning
// stream and allows reuse without waiting for the async callback.
//
// Per-device scoping: independent devices can run fused concurrently.
// Uses a dynamic map (no hard device limit).

struct FusedDeviceSlot {
    // Refcount of in-flight fused kernels on the owning stream.
    // 0 = free. >0 = locked by ownerStream.
    std::atomic<int> refcount{0};
    std::atomic<uintptr_t> ownerStream{0};
};

static std::mutex g_fused_map_mutex;
static std::unordered_map<int, std::unique_ptr<FusedDeviceSlot>> g_fused_slots;

static FusedDeviceSlot& getDeviceSlot(int dev) {
    std::lock_guard<std::mutex> lk(g_fused_map_mutex);
    auto& ptr = g_fused_slots[dev];
    if (!ptr) ptr = std::make_unique<FusedDeviceSlot>();
    return *ptr;
}

// RAII guard for the per-device fused slot.
// Each fused launch increments the refcount; the async callback decrements it.
// The slot is available to other streams only when refcount reaches 0.
// Same-stream launches increment further (CUDA serializes them, so they can't
// overlap). Each launch schedules its own callback to decrement.
struct FusedSlotGuard {
    FusedDeviceSlot* slot = nullptr;
    bool acquired = false;

    bool tryAcquire(int dev, cudaStream_t stream) {
        auto& s = getDeviceSlot(dev);
        uintptr_t streamVal = reinterpret_cast<uintptr_t>(stream);

        int cur = s.refcount.load(std::memory_order_acquire);
        if (cur > 0) {
            // Slot is held. Allow same-stream reuse only.
            if (s.ownerStream.load(std::memory_order_acquire) == streamVal) {
                s.refcount.fetch_add(1, std::memory_order_acq_rel);
                slot = &s;
                acquired = true;
                return true;
            }
            return false;  // different stream holds it
        }

        // Try to acquire from free state (refcount 0 → 1).
        int expected = 0;
        if (s.refcount.compare_exchange_strong(expected, 1)) {
            s.ownerStream.store(streamVal, std::memory_order_release);
            slot = &s;
            acquired = true;
            return true;
        }
        return false;
    }

    void scheduleRelease(cudaStream_t stream) {
        if (acquired && slot) {
            cudaLaunchHostFunc(stream, &releaseCallback, slot);
            acquired = false;  // callback will decrement
        }
    }

    ~FusedSlotGuard() {
        // Exception/early-return path: decrement immediately.
        if (acquired && slot) {
            if (slot->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                slot->ownerStream.store(0, std::memory_order_release);
            }
        }
    }

    FusedSlotGuard() = default;
    FusedSlotGuard(FusedSlotGuard const&) = delete;
    FusedSlotGuard& operator=(FusedSlotGuard const&) = delete;

private:
    static void CUDART_CB releaseCallback(void* userData) {
        auto* s = static_cast<FusedDeviceSlot*>(userData);
        if (s->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Last callback: clear owner so other streams can acquire.
            s->ownerStream.store(0, std::memory_order_release);
        }
    }
};

// ---------------------------------------------------------------------------
// Convenience macros (replaces tensorrt_llm/thop/thUtils.h)
// ---------------------------------------------------------------------------

#define CHECK_TH_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_TYPE(x, st) \
    TORCH_CHECK(x.scalar_type() == st, #x " dtype is ", x.scalar_type(), ", while ", st, " is expected")
#define CHECK_INPUT(x, st) \
    CHECK_TH_CUDA(x);      \
    CHECK_CONTIGUOUS(x);    \
    CHECK_TYPE(x, st)

// FP4 E2M1 packed as uint8 (2 values per byte)
constexpr auto FLOAT4_E2M1X2 = torch::ScalarType::Byte;
// Scale factor dtype: FP8 E4M3 stored as uint8
constexpr auto SF_DTYPE = torch::ScalarType::Byte;

// ---------------------------------------------------------------------------
// fp4_quantize
// ---------------------------------------------------------------------------

/// Quantize a 2D+ tensor from fp16/bf16/fp8 to FP4 (E2M1) with block scaling.
///
/// @param self               Input tensor [*, K], fp16/bf16/fp8_e4m3
/// @param globalScale        Optional [1] float tensor = (448 * 6) / self.abs().max()
/// @param sfVecSize          Scale factor vector size: 16 (NVFP4) or 32 (MXFP4)
/// @param sfUseUE8M0         If true, use UE8M0 scale factors (MXFP4 style)
/// @param isSfSwizzledLayout If true, scale factors in swizzled layout for CUTLASS
/// @param kernelVersion      0=v0 (8 elems/thread), 1=v1 (16 elems/thread, better ILP, FP16/BF16 only)
/// @param scaleRule           0=none (standard NVFP4), 1=MSE, 2=MAE, 3=ABS_MAX (adaptive 4/6)
/// @return (fp4_values, scale_factors) tuple
std::tuple<at::Tensor, at::Tensor> fp4_quantize(
    at::Tensor const& self,
    std::optional<at::Tensor> const& globalScale,
    int64_t sfVecSize,
    bool sfUseUE8M0,
    bool isSfSwizzledLayout,
    int64_t kernelVersion = 1,
    int64_t scaleRule = 0)
{
    CHECK_TH_CUDA(self);
    CHECK_CONTIGUOUS(self);
    if (sfUseUE8M0)
    {
        TORCH_CHECK(sfVecSize == 32, "sfVecSize can only be 32, when sfUseUE8M0 is true");
    }
    else
    {
        TORCH_CHECK(globalScale.has_value(), "globalScale is required when sfUseUE8M0 is false");
        CHECK_INPUT(globalScale.value(), torch::kFloat32);
        TORCH_CHECK(sfVecSize == 16, "sfVecSize can only be 16, when sfUseUE8M0 is false");
    }

    float* globalScalePtr = nullptr;
    if (globalScale.has_value())
    {
        globalScalePtr = globalScale->data_ptr<float>();
    }

    auto const& inputShape = self.sizes();
    auto const& rank = inputShape.size();

    TORCH_CHECK(rank >= 2, "Input should be >=2D tensor.");
    int64_t m = 1;
    for (size_t i = 0; i < rank - 1; i++)
    {
        m *= inputShape[i];
    }
    auto const k = inputShape[rank - 1];
    TORCH_CHECK(k % sfVecSize == 0, "Last dimension must be divisible by sfVecSize");

    // Output shape: same as input but last dim halved (2 FP4 values per byte)
    std::vector<int64_t> outputShape(inputShape.begin(), inputShape.end());
    outputShape[rank - 1] = k / 2;

    at::Tensor valueE2M1 = at::empty(outputShape, self.options().dtype(FLOAT4_E2M1X2));

    // Scale factor size depends on layout
    int64_t SFSize = isSfSwizzledLayout
        ? tensorrt_llm::computeSwizzledLayoutSFSize(m, k / sfVecSize)
        : tensorrt_llm::computeLinearLayoutSFSize(m, k / sfVecSize);

    at::Tensor scaleFP8SF = at::empty({SFSize}, self.options().dtype(SF_DTYPE));

    int mMultiProcessorCount = 0;
    cudaDeviceGetAttribute(&mMultiProcessorCount, cudaDevAttrMultiProcessorCount, self.get_device());

    auto const layout = isSfSwizzledLayout
        ? tensorrt_llm::QuantizationSFLayout::SWIZZLED
        : tensorrt_llm::QuantizationSFLayout::LINEAR;

    auto stream = at::cuda::getCurrentCUDAStream(self.get_device()).stream();

#define LAUNCH_FP4_QUANTIZE_KERNEL(T, SF_VEC_SIZE)                                          \
    tensorrt_llm::kernels::invokeFP4Quantization<T, SF_VEC_SIZE>(                           \
        1, m, k,                                                                            \
        reinterpret_cast<T*>(self.data_ptr()),                                              \
        globalScalePtr,                                                                     \
        reinterpret_cast<int64_t*>(valueE2M1.data_ptr()),                                   \
        reinterpret_cast<int32_t*>(scaleFP8SF.data_ptr()),                                  \
        sfUseUE8M0, layout, mMultiProcessorCount, stream,                                   \
        static_cast<int>(kernelVersion), static_cast<int>(scaleRule))

    if (sfUseUE8M0)
    {
        if (self.scalar_type() == at::ScalarType::Half)
        {
            LAUNCH_FP4_QUANTIZE_KERNEL(half, 32);
        }
        else if (self.scalar_type() == at::ScalarType::BFloat16)
        {
#ifdef ENABLE_BF16
            LAUNCH_FP4_QUANTIZE_KERNEL(__nv_bfloat16, 32);
#else
            TORCH_CHECK(false, "BFloat16 support not enabled at build time.");
#endif
        }
        else if (self.scalar_type() == at::ScalarType::Float8_e4m3fn)
        {
#ifdef ENABLE_FP8
            LAUNCH_FP4_QUANTIZE_KERNEL(__nv_fp8_e4m3, 32);
#else
            TORCH_CHECK(false, "FP8 support not enabled at build time.");
#endif
        }
        else
        {
            TORCH_CHECK(false, "fp4_quantize only supports fp16/bf16/fp8_e4m3 input.");
        }
    }
    else
    {
        if (self.scalar_type() == at::ScalarType::Half)
        {
            LAUNCH_FP4_QUANTIZE_KERNEL(half, 16);
        }
        else if (self.scalar_type() == at::ScalarType::BFloat16)
        {
#ifdef ENABLE_BF16
            LAUNCH_FP4_QUANTIZE_KERNEL(__nv_bfloat16, 16);
#else
            TORCH_CHECK(false, "BFloat16 support not enabled at build time.");
#endif
        }
        else if (self.scalar_type() == at::ScalarType::Float8_e4m3fn)
        {
#ifdef ENABLE_FP8
            LAUNCH_FP4_QUANTIZE_KERNEL(__nv_fp8_e4m3, 16);
#else
            TORCH_CHECK(false, "FP8 support not enabled at build time.");
#endif
        }
        else
        {
            TORCH_CHECK(false, "fp4_quantize only supports fp16/bf16/fp8_e4m3 input.");
        }
    }

#undef LAUNCH_FP4_QUANTIZE_KERNEL

    return {valueE2M1, scaleFP8SF};
}

// ---------------------------------------------------------------------------
// calculate_nvfp4_global_scale
// ---------------------------------------------------------------------------

/// Compute per-token global scale for NVFP4 quantization.
///
/// @param input          Input tensor [token_num, hidden_size] or [batch, token_num, hidden_size]
/// @param tokensPerBatch Optional [batch] int tensor with actual token counts
/// @return globalScale tensor with same shape as input but last dim = 1
at::Tensor calculate_nvfp4_global_scale(
    at::Tensor const& input,
    std::optional<at::Tensor> const& tokensPerBatch)
{
    CHECK_TH_CUDA(input);
    CHECK_CONTIGUOUS(input);

    auto const& inputShape = input.sizes();
    auto const& rank = inputShape.size();

    TORCH_CHECK(rank >= 2 && rank <= 3, "Input must be 2D or 3D tensor.");

    int64_t batch_size = 1;
    int64_t token_num = 1;
    int64_t hidden_size = inputShape[rank - 1];

    if (rank == 2)
    {
        token_num = inputShape[0];
        batch_size = 1;
    }
    else if (rank == 3)
    {
        batch_size = inputShape[0];
        token_num = inputShape[1];
    }

    // Output: same shape as input, last dim = 1
    std::vector<int64_t> outputShape(inputShape.begin(), inputShape.end());
    outputShape[rank - 1] = 1;

    at::Tensor globalScale = at::empty(outputShape, input.options().dtype(torch::kFloat32));

    static int multiProcessorCount = tensorrt_llm::common::getMultiProcessorCount();

    int const* tokensPerBatchPtr = nullptr;
    if (tokensPerBatch.has_value())
    {
        CHECK_TH_CUDA(tokensPerBatch.value());
        CHECK_CONTIGUOUS(tokensPerBatch.value());
        auto const& tokensShape = tokensPerBatch.value().sizes();
        TORCH_CHECK(tokensShape.size() == 1, "tokensPerBatch should have exactly 1 dimension");
        TORCH_CHECK(tokensShape[0] == batch_size, "tokensPerBatch first dimension must match batch size");
        tokensPerBatchPtr = tokensPerBatch.value().data_ptr<int>();
    }

    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();

    if (input.scalar_type() == at::ScalarType::Half)
    {
        tensorrt_llm::kernels::computePerTokenGlobalScaleForFP4Quantization<half>(
            batch_size, token_num, hidden_size,
            reinterpret_cast<half const*>(input.data_ptr()),
            tokensPerBatchPtr,
            globalScale.data_ptr<float>(),
            multiProcessorCount, stream);
    }
    else if (input.scalar_type() == at::ScalarType::BFloat16)
    {
#ifdef ENABLE_BF16
        tensorrt_llm::kernels::computePerTokenGlobalScaleForFP4Quantization<__nv_bfloat16>(
            batch_size, token_num, hidden_size,
            reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),
            tokensPerBatchPtr,
            globalScale.data_ptr<float>(),
            multiProcessorCount, stream);
#else
        TORCH_CHECK(false, "BFloat16 support not enabled at build time.");
#endif
    }
    else
    {
        TORCH_CHECK(false, "calculate_nvfp4_global_scale only supports fp16/bf16 input.");
    }

    return globalScale;
}

// ---------------------------------------------------------------------------
// calculate_global_amax
// ---------------------------------------------------------------------------

/// Compute global absolute maximum across all elements of a 2-D tensor.
/// TRUE single kernel launch — no zero-init, no extra kernels.
///
/// Uses last-block reduction pattern: each block writes per-block max to a
/// temp buffer, then the last block (detected via atomic counter) reduces
/// all per-block maxes into a single scalar.
///
/// All internal buffers are pre-allocated on first call and reused.
///
/// @param input  Input tensor [M, K], fp16/bf16
/// @param output Optional pre-allocated [1] float32 tensor for the result.
///               If nullopt, uses an internal persistent buffer.
/// @return       Scalar float32 tensor containing max(|input|)
/// Compute global amax (and optionally global_scale) in a TRUE single kernel.
///
/// output[0] = max(|input|) clamped to >= eps
/// output[1] = quantRange / output[0]   (if quantRange > 0)
///           = output[0]                 (if quantRange == 0)
///
/// @param input      Input tensor [M, K], fp16/bf16
/// @param quantRange If > 0, fuse the division into the kernel.  2688.0 for NVFP4.
/// @param eps        Floor for amax to prevent division by zero. Default 1e-12.
/// @return           [2] float32 tensor: [amax, global_scale]
at::Tensor calculate_global_amax(
    at::Tensor const& input,
    double quantRange,
    double eps)
{
    CHECK_TH_CUDA(input);
    CHECK_CONTIGUOUS(input);

    auto const& inputShape = input.sizes();
    auto const rank = inputShape.size();
    TORCH_CHECK(rank >= 2, "Input must be >= 2D tensor.");

    int64_t m = 1;
    for (size_t i = 0; i < rank - 1; i++)
    {
        m *= inputShape[i];
    }
    auto const n = inputShape[rank - 1];

    static int multiProcessorCount = tensorrt_llm::common::getMultiProcessorCount();
    int maxGridX = std::min(static_cast<int>(m), multiProcessorCount * 4);

    // Persistent internal buffers — allocated once, reused across calls.
    static at::Tensor blockMaxBuf;
    static at::Tensor retirementCount;
    static at::Tensor outputBuf;
    static int allocatedGridX = 0;

    if (allocatedGridX < maxGridX)
    {
        auto opts = input.options();
        blockMaxBuf = at::empty({maxGridX}, opts.dtype(torch::kFloat32));
        outputBuf = at::empty({2}, opts.dtype(torch::kFloat32));
        retirementCount = at::zeros({1}, opts.dtype(torch::kInt32));
        allocatedGridX = maxGridX;
    }

    auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();

    if (input.scalar_type() == at::ScalarType::Half)
    {
        tensorrt_llm::kernels::computeGlobalAmax<half>(
            m, n,
            reinterpret_cast<half const*>(input.data_ptr()),
            blockMaxBuf.data_ptr<float>(),
            outputBuf.data_ptr<float>(),
            retirementCount.data_ptr<int>(),
            static_cast<float>(quantRange), static_cast<float>(eps),
            multiProcessorCount, stream);
    }
    else if (input.scalar_type() == at::ScalarType::BFloat16)
    {
#ifdef ENABLE_BF16
        tensorrt_llm::kernels::computeGlobalAmax<__nv_bfloat16>(
            m, n,
            reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),
            blockMaxBuf.data_ptr<float>(),
            outputBuf.data_ptr<float>(),
            retirementCount.data_ptr<int>(),
            static_cast<float>(quantRange), static_cast<float>(eps),
            multiProcessorCount, stream);
#else
        TORCH_CHECK(false, "BFloat16 support not enabled at build time.");
#endif
    }
    else
    {
        TORCH_CHECK(false, "calculate_global_amax only supports fp16/bf16 input.");
    }

    return outputBuf;
}

// ---------------------------------------------------------------------------
// fp4_quantize_fused
// ---------------------------------------------------------------------------

/// Fused prologue + quantize: single kernel computes amax + global_scale + FP4 quantize.
/// Returns (fp4_packed, scale_factors, [amax, global_scale]).
/// Falls back to separate kernels if occupancy is insufficient.
///
/// @param self               Input tensor [*, K], fp16/bf16
/// @param sfVecSize          Scale factor vector size (must be 16)
/// @param sfUseUE8M0         Must be false (fused only supports NVFP4)
/// @param isSfSwizzledLayout Scale factor layout
/// @param scaleRule          0=static_6, 1=MSE, 2=MAE, 3=ABS_MAX
/// @param quantRange         2688.0 for NVFP4, 1536.0 for adaptive
/// @param eps                Floor for amax (default 1e-12)
/// @param testMaxActiveBlocks Debug: if > 0, override occupancy check (forces fallback when 1)
/// @param forceV2            Debug: if > 0, skip v1 and use v2 directly for static_6 (test isolation)
std::tuple<at::Tensor, at::Tensor, at::Tensor> fp4_quantize_fused(
    at::Tensor const& self,
    int64_t sfVecSize,
    bool sfUseUE8M0,
    bool isSfSwizzledLayout,
    int64_t scaleRule,
    double quantRange,
    double eps,
    int64_t testMaxActiveBlocks,
    int64_t forceV2)
{
    CHECK_TH_CUDA(self);
    CHECK_CONTIGUOUS(self);

    // Ensure CUDA context is on the input tensor's device (multi-GPU safety).
    at::cuda::CUDAGuard device_guard(self.device());

    // Eligibility check: fused path requires NVFP4 config (sfVecSize=16, no UE8M0).
    // Both static_6 (scaleRule=0) and adaptive rules (1-3) are eligible for fused.
    TORCH_CHECK(scaleRule >= 0 && scaleRule <= 3,
        "Invalid scaleRule: ", scaleRule, ". Must be 0 (static_6), 1 (MSE), 2 (MAE), or 3 (ABS_MAX).");
    bool configEligible = (sfVecSize == 16) && (!sfUseUE8M0);

    auto const& inputShape = self.sizes();
    auto const rank = inputShape.size();
    TORCH_CHECK(rank >= 2, "Input must be >= 2D tensor.");

    int64_t m = 1;
    for (size_t i = 0; i < rank - 1; i++)
    {
        m *= inputShape[i];
    }
    auto const k = inputShape[rank - 1];
    TORCH_CHECK(k % sfVecSize == 0, "Last dimension must be divisible by sfVecSize");

    // Output tensors
    std::vector<int64_t> outputShape(inputShape.begin(), inputShape.end());
    outputShape[rank - 1] = k / 2;
    at::Tensor valueE2M1 = at::empty(outputShape, self.options().dtype(FLOAT4_E2M1X2));

    auto const layout = isSfSwizzledLayout
        ? tensorrt_llm::QuantizationSFLayout::SWIZZLED
        : tensorrt_llm::QuantizationSFLayout::LINEAR;

    int64_t SFSize = isSfSwizzledLayout
        ? tensorrt_llm::computeSwizzledLayoutSFSize(m, k / sfVecSize)
        : tensorrt_llm::computeLinearLayoutSFSize(m, k / sfVecSize);
    at::Tensor scaleFP8SF = at::empty({SFSize}, self.options().dtype(SF_DTYPE));

    // Output: [amax, global_scale, route_flag]
    // route_flag: 1.0 = fused path taken, 0.0 = fallback to split
    at::Tensor amaxScale = at::zeros({3}, self.options().dtype(torch::kFloat32));

    // Per-device SM count (not a single thread_local scalar).
    int mMultiProcessorCount = 0;
    cudaDeviceGetAttribute(&mMultiProcessorCount, cudaDevAttrMultiProcessorCount, self.get_device());
    auto stream = at::cuda::getCurrentCUDAStream(self.get_device()).stream();

    // Workspace: cached per (device, stream) to avoid repeated CUDA allocations.
    // Keying by stream prevents concurrent multi-stream races on the same
    // barrier/control buffers. Within a single stream, calls are serialized
    // by CUDA stream ordering, so reuse is safe.
    int numBlocksForM = isSfSwizzledLayout ? PadUpFn(m, 128) : static_cast<int>(m);
    int blockX = std::min(static_cast<int>(k / 16), 512);
    int numBlocksPerSM = std::max(1, 2048 / blockX);
    int gridX = std::min(numBlocksForM, mMultiProcessorCount * numBlocksPerSM);

    struct FusedWorkspace {
        at::Tensor blockMaxBuf;
        at::Tensor retirementCount;
        at::Tensor readyFlag;
        int capacity = 0;
    };
    // Key: (device_index, stream_raw_ptr). Using a struct avoids bit-aliasing
    // that would occur with bitwise-OR of device into stream pointer.
    struct WsKey {
        int device;
        uintptr_t stream;
        bool operator==(WsKey const& o) const { return device == o.device && stream == o.stream; }
    };
    struct WsKeyHash {
        size_t operator()(WsKey const& k) const {
            return std::hash<int>()(k.device) ^ (std::hash<uintptr_t>()(k.stream) << 1);
        }
    };
    // Thread-local prevents cross-thread aliasing.
    // Bounded to kMaxWsCacheEntries to avoid leaking memory from short-lived streams.
    static constexpr size_t kMaxWsCacheEntries = 32;
    thread_local std::unordered_map<WsKey, FusedWorkspace, WsKeyHash> ws_cache;

    int currentDevice = self.get_device();
    WsKey wsKey{currentDevice, reinterpret_cast<uintptr_t>(stream)};

    // Evict oldest entries if cache is too large (prevents memory leak from
    // short-lived streams).
    if (ws_cache.size() >= kMaxWsCacheEntries && ws_cache.find(wsKey) == ws_cache.end())
    {
        ws_cache.erase(ws_cache.begin());
    }

    auto& ws = ws_cache[wsKey];

    if (ws.capacity < gridX)
    {
        auto opts = at::TensorOptions().device(self.device()).dtype(torch::kFloat32);
        ws.blockMaxBuf = at::empty({gridX}, opts);
        ws.retirementCount = at::empty({1}, opts.dtype(torch::kInt32));
        ws.readyFlag = at::empty({1}, opts.dtype(torch::kInt32));
        ws.capacity = gridX;
    }

    // Zero control state on the launch stream (blockMaxBuf doesn't need zeroing).
    TORCH_CHECK(cudaMemsetAsync(ws.retirementCount.data_ptr<int>(), 0, sizeof(int), stream) == cudaSuccess);
    TORCH_CHECK(cudaMemsetAsync(ws.readyFlag.data_ptr<int>(), 0, sizeof(int), stream) == cudaSuccess);

    bool fusedTaken = false;
    FusedSlotGuard fusedGuard;

    if (configEligible)
    {
    // Acquire the per-device fused launch slot. Non-blocking: if another fused
    // kernel is in-flight on this device from a different stream, fall back to
    // split. Same-stream calls reuse the slot (CUDA serializes them).
    if (!fusedGuard.tryAcquire(currentDevice, stream))
    {
        configEligible = false;  // another fused launch in-flight on this device
    }
    }

    if (configEligible)
    {

// V1 fused launch (static_6 only, __launch_bounds__(512, 4), higher occupancy).
#define TRY_FUSED_V1_LAUNCH(T)                                                                     \
    fusedTaken = tensorrt_llm::kernels::invokeFusedPrologueQuantization<T, 16>(                    \
        m, k, reinterpret_cast<T const*>(self.data_ptr()),                                         \
        static_cast<float>(quantRange), static_cast<float>(eps),                                   \
        reinterpret_cast<int64_t*>(valueE2M1.data_ptr()),                                          \
        reinterpret_cast<int32_t*>(scaleFP8SF.data_ptr()),                                         \
        sfUseUE8M0, layout, mMultiProcessorCount,                                                  \
        ws.blockMaxBuf.data_ptr<float>(), ws.retirementCount.data_ptr<int>(),                      \
        amaxScale.data_ptr<float>(), ws.readyFlag.data_ptr<int>(),                                 \
        stream, static_cast<int>(testMaxActiveBlocks))

// V2 fused launch (__launch_bounds__(512, 2), 64 regs/thread, adaptive-capable).
#define TRY_FUSED_V2_LAUNCH(T, RULE)                                                               \
    fusedTaken = tensorrt_llm::kernels::invokeFusedPrologueQuantizationV2<                         \
        T, 16, tensorrt_llm::kernels::AdaptiveScaleRule::RULE>(                                    \
        m, k, reinterpret_cast<T const*>(self.data_ptr()),                                         \
        static_cast<float>(quantRange), static_cast<float>(eps),                                   \
        reinterpret_cast<int64_t*>(valueE2M1.data_ptr()),                                          \
        reinterpret_cast<int32_t*>(scaleFP8SF.data_ptr()),                                         \
        layout, mMultiProcessorCount,                                                              \
        ws.blockMaxBuf.data_ptr<float>(), ws.retirementCount.data_ptr<int>(),                      \
        amaxScale.data_ptr<float>(), ws.readyFlag.data_ptr<int>(),                                 \
        stream, static_cast<int>(testMaxActiveBlocks))

// Dispatch macro: tries v1 for static_6, then v2 for the given rule.
// forceV2 > 0 skips v1 and goes directly to v2 NONE (test isolation for AC-2).
#define FUSED_DISPATCH(T)                                                                          \
    do {                                                                                           \
        if (scaleRule == 0)                                                                        \
        {                                                                                          \
            if (forceV2 == 0)                                                                      \
            {                                                                                      \
                /* Static_6: try v1 first (higher occupancy) */                                    \
                TRY_FUSED_V1_LAUNCH(T);                                                           \
            }                                                                                      \
            if (!fusedTaken)                                                                       \
            {                                                                                      \
                /* V1 skipped or occupancy gate failed — use v2 NONE */                            \
                TRY_FUSED_V2_LAUNCH(T, NONE);                                                     \
            }                                                                                      \
        }                                                                                          \
        else if (scaleRule == 1) { TRY_FUSED_V2_LAUNCH(T, MSE); }                                 \
        else if (scaleRule == 2) { TRY_FUSED_V2_LAUNCH(T, MAE); }                                 \
        else if (scaleRule == 3) { TRY_FUSED_V2_LAUNCH(T, ABS_MAX); }                             \
    } while (0)

    if (self.scalar_type() == at::ScalarType::Half)
    {
        FUSED_DISPATCH(half);
    }
    else if (self.scalar_type() == at::ScalarType::BFloat16)
    {
#ifdef ENABLE_BF16
        FUSED_DISPATCH(__nv_bfloat16);
#else
        TORCH_CHECK(false, "BFloat16 support not enabled at build time.");
#endif
    }
    else
    {
        TORCH_CHECK(false, "fp4_quantize_fused only supports fp16/bf16 input.");
    }

#undef TRY_FUSED_V1_LAUNCH
#undef TRY_FUSED_V2_LAUNCH
#undef FUSED_DISPATCH

    } // end if (configEligible)

    if (fusedTaken)
    {
        // Schedule async release of the per-device slot after kernel completes.
        fusedGuard.scheduleRelease(stream);
    }
    // If !fusedTaken but configEligible, the RAII guard releases the slot immediately
    // in its destructor (including on exception paths).

    if (!fusedTaken)
    {
        // Fallback: use per-stream workspace for amax, then separate quantize.
        // Avoids the static-buffer calculate_global_amax to prevent multi-stream races.
        int fallbackGridX = std::min(static_cast<int>(m), mMultiProcessorCount * 4);
        if (ws.capacity < fallbackGridX)
        {
            auto opts = at::TensorOptions().device(self.device()).dtype(torch::kFloat32);
            ws.blockMaxBuf = at::empty({fallbackGridX}, opts);
            ws.retirementCount = at::empty({1}, opts.dtype(torch::kInt32));
            ws.readyFlag = at::empty({1}, opts.dtype(torch::kInt32));
            ws.capacity = fallbackGridX;
        }
        TORCH_CHECK(cudaMemsetAsync(ws.retirementCount.data_ptr<int>(), 0, sizeof(int), stream) == cudaSuccess);

        if (self.scalar_type() == at::ScalarType::Half)
        {
            tensorrt_llm::kernels::computeGlobalAmax<half>(
                m, k, reinterpret_cast<half const*>(self.data_ptr()),
                ws.blockMaxBuf.data_ptr<float>(), amaxScale.data_ptr<float>(),
                ws.retirementCount.data_ptr<int>(),
                static_cast<float>(quantRange), static_cast<float>(eps),
                mMultiProcessorCount, stream);
        }
        else if (self.scalar_type() == at::ScalarType::BFloat16)
        {
#ifdef ENABLE_BF16
            tensorrt_llm::kernels::computeGlobalAmax<__nv_bfloat16>(
                m, k, reinterpret_cast<__nv_bfloat16 const*>(self.data_ptr()),
                ws.blockMaxBuf.data_ptr<float>(), amaxScale.data_ptr<float>(),
                ws.retirementCount.data_ptr<int>(),
                static_cast<float>(quantRange), static_cast<float>(eps),
                mMultiProcessorCount, stream);
#endif
        }

        // amaxScale[1] now contains global_scale = quantRange / amax
        at::Tensor globalScaleTensor = amaxScale.slice(0, 1, 2);  // view of slot [1]

        auto [packedFallback, sfFallback] = fp4_quantize(
            self, globalScaleTensor, sfVecSize, sfUseUE8M0, isSfSwizzledLayout, 1, scaleRule);
        return {packedFallback, sfFallback, amaxScale};
    }

    // Signal that fused path was taken (amaxScale[2] = 1.0).
    // Fallback leaves it 0.0 (from at::zeros init).
    amaxScale[2] = 1.0f;
    return {valueE2M1, scaleFP8SF, amaxScale};
}

// ---------------------------------------------------------------------------
// Op registration
// ---------------------------------------------------------------------------

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def(
        "fp4_quantize(Tensor input, Tensor? globalScale, int sfVecSize, "
        "bool sfUseUE8M0=False, bool isSfSwizzledLayout=True, "
        "int kernelVersion=1, int scaleRule=0) -> (Tensor, Tensor)");
    m.def("calculate_nvfp4_global_scale(Tensor input, Tensor? tokensPerBatch) -> Tensor");
    m.def("calculate_global_amax(Tensor input, float quantRange=0.0, float eps=1e-12) -> Tensor");
    m.def(
        "fp4_quantize_fused(Tensor input, int sfVecSize, "
        "bool sfUseUE8M0=False, bool isSfSwizzledLayout=True, "
        "int scaleRule=0, float quantRange=2688.0, float eps=1e-12, "
        "int testMaxActiveBlocks=0, int forceV2=0) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("fp4_quantize", &fp4_quantize);
    m.impl("calculate_nvfp4_global_scale", &calculate_nvfp4_global_scale);
    m.impl("calculate_global_amax", &calculate_global_amax);
    m.impl("fp4_quantize_fused", &fp4_quantize_fused);
}
