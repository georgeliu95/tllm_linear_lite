# Fused Prologue + Quantization Kernel Plan

## 1. Background & Motivation

### Current Two-Kernel Pipeline

```
Kernel 1 (Prologue):  read 168 MB → amax reduction → global_scale    ~63 us
                       ↓ (kernel launch boundary)
Kernel 2 (Quant):     read 168 MB AGAIN → per-block SF → quantize    ~64-129 us
                       Total: ~127-192 us
```

Input data is read **twice** from global memory. On B200 (L2 = 126.5 MB, 148 SMs):

| Shape         | Data Size  | L2 Coverage | Phase 2 Re-load Cost |
|---------------|-----------|-------------|----------------------|
| (1, 6144)     | 0.01 MB   | 100%        | ~0 (全 L2 hit)       |
| (128, 6144)   | 1.5 MB    | 100%        | ~0                   |
| (1024, 6144)  | 12 MB     | 100%        | ~0                   |
| (4096, 6144)  | 48 MB     | 100%        | ~0                   |
| (14400, 6144) | 168.8 MB  | 75%         | ~42 MB from DRAM     |

Fusion goal: single kernel launch, Phase 2 re-load hits L2 cache.

### Expected Savings

- **Small/Medium shapes (<=4096 rows)**: Data fits in L2 entirely.
  Phase 2 re-load ~free. Save full prologue time (13-22 us) + launch overhead.
- **Large shapes (14400 rows)**: 75% L2 hit rate.
  Save ~75% of prologue bandwidth + launch overhead. Estimated ~50 us savings (190 → ~140 us).

---

## 2. Current Architecture Reference

### 2.1 Prologue Kernel (`computeGlobalAmaxKernel`)

- **File**: `quantize/quantization.cu:337-389`
- **Pattern**: Last-block atomic ticket reduction
- **Flow**:
  1. Each CTA loops over rows (`rowIdx += gridDim.x`), computes per-row absmax via vectorized float4 loads
  2. Thread 0 writes `blockMaxBuf[blockIdx.x] = blockMax`
  3. `__threadfence()` ensures visibility
  4. `atomicAdd(retirementCount, 1)` — last CTA (ticket == gridDim.x - 1) reduces blockMaxBuf
  5. Last CTA outputs `[amax, global_scale]`, resets `retirementCount = 0`
- **Grid**: `min(m, multiProcessorCount * 4)`
- **Block**: `min(n / ElemsPerVec, 1024)` where ElemsPerVec = 8 (bf16) or 16 (fp16)

### 2.2 Adaptive Quantization Kernel (`opt_quantize_with_block_size_adaptive`)

- **File**: `quantize/quantization.cuh:1208-1289`
- **Launch bounds**: `__launch_bounds__(512, 3)` → 42 regs/thread budget
- **Grid**: `min(numBlocksForM, multiProcessorCount * numBlocksPerSM)`
- **Block**: `min(n / 16, 512)` (16 elements per thread)
- **Uses**: `griddepcontrol.wait` / `griddepcontrol.launch_dependents` (SM100+)
- **Inner function**: `cvt_warp_fp16_to_fp4_adaptive` (quantization.cuh:1089-1196)
  - Computes vecMax of 16 elements
  - Evaluates both r=6 and r=4 SF candidates
  - fake_quant_e2m1_8 × 2 for each candidate (accumulates error)
  - Selects winner by error metric (MSE/MAE/ABS_MAX)

### 2.3 Static V1 Kernel (`opt_quantize_with_block_size_v1`)

- **File**: `quantize/quantization.cuh:849-931`
- **Launch bounds**: `__launch_bounds__(512, 4)` → 32 regs/thread budget
- Same load pattern, but single-pass r=6 only (no error evaluation)

### 2.4 Python Layer

- **File**: `tllm_linear_lite/quantize/__init__.py:109`
- Currently: `global_scale = (quant_range / x.abs().amax().float()).item()`
  - This is **2 separate kernel launches** (abs + amax), NOT using cuda_prologue
- The `calculate_global_amax` C++ op already exists but isn't wired in

### 2.5 Grid Sync Primitives Available

- **SM100 griddepcontrol**: Already used in both v1 and adaptive kernels
- **Last-block atomic ticket**: Already implemented in prologue kernel
- **No cooperative_groups** in codebase

---

## 3. Fusion Design

### 3.1 Architecture: Two-Phase Persistent Kernel

```
┌─────────────────────────────────────────────────────┐
│                 Fused Kernel (single launch)         │
│                                                      │
│  PHASE 1 — Amax Reduction                           │
│  ┌─────────────────────────────────────────────┐    │
│  │ Each CTA:                                    │    │
│  │   for rowIdx in myRows:                      │    │
│  │     load 256-bit (16 bf16) → compute rowMax  │    │
│  │   blockMaxBuf[blockIdx.x] = blockMax         │    │
│  │   __threadfence()                            │    │
│  │   atomicAdd(retirementCount, 1)              │    │
│  │                                              │    │
│  │ Last CTA:                                    │    │
│  │   reduce blockMaxBuf → amax                  │    │
│  │   global_scale = quant_range / amax          │    │
│  │   store to *globalScalePtr                   │    │
│  │   atomicExch(readyFlag, 1)                   │    │
│  └─────────────────────────────────────────────┘    │
│                       ↓                              │
│  BARRIER — All CTAs spin-wait on readyFlag           │
│                       ↓                              │
│  PHASE 2 — Quantization (L2-cached re-load)         │
│  ┌─────────────────────────────────────────────┐    │
│  │ SFScaleVal = 1.0 / *globalScalePtr           │    │
│  │ Each CTA:                                    │    │
│  │   for rowIdx in myRows:                      │    │
│  │     re-load 256-bit (from L2!)               │    │
│  │     quantize with SFScaleVal (existing code) │    │
│  └─────────────────────────────────────────────┘    │
│                                                      │
│  griddepcontrol.launch_dependents                    │
└─────────────────────────────────────────────────────┘
```

### 3.2 Grid-Wide Barrier Options

**Option A: Atomic flag spin-wait (portable)**

```cuda
// Last CTA after computing global_scale:
__threadfence();
atomicExch(readyFlag, 1);

// All CTAs (including last CTA) after Phase 1:
if (threadIdx.x == 0) {
    while (atomicCAS(readyFlag, 1, 1) != 1) {}  // spin on L2
}
__syncthreads();
```

- Pro: Works on SM80+
- Con: All non-last CTAs spin-wait, wasting SM slots. Acceptable because:
  - Phase 1 is fast (just amax, no heavy compute)
  - Last CTA arrives quickly (within a few us of other CTAs)

**Option B: griddepcontrol two-kernel PDL (SM100+ only)**

Keep as two separate CUDA kernels but use PDL (Programmatic Dependency Launch) so
the quant kernel doesn't wait for full prologue completion on CPU side.
Both kernels already have `griddepcontrol.wait` / `griddepcontrol.launch_dependents`.

- Pro: No spin-wait, HW-managed dependency
- Con: Still two kernel launches (but overlapped); doesn't help L2 reuse

**Recommendation: Option A** for true fusion with L2 benefit. Option B as fallback.

### 3.3 Register Budget Analysis

Phase 1 (amax) needs per-thread:
- `rowMaxAbsVal`: 1 reg
- `blockMax`: 1 reg
- Vectorized load tmp: reused from Phase 2 load pattern
- **Total**: ~2-3 extra regs beyond Phase 2 needs

Phase 2 reuses existing adaptive/v1 kernel code as-is.

**Impact on occupancy**:

| Kernel    | Current Regs | + Fusion | Occupancy Change |
|-----------|-------------|----------|------------------|
| v1        | ~25         | ~28      | 4 blocks/SM → 4 blocks/SM (OK) |
| adaptive  | ~40+8 spill | ~43+8    | 3 blocks/SM → 3 blocks/SM (OK) |

Register overhead is minimal — amax phase reuses the same vectorized load pattern.

### 3.4 Shared Memory for Barrier

Need:
- `__shared__ bool isLastBlock;` (1 byte, already in amax kernel)
- `__shared__ float globalScaleShared;` (4 bytes, broadcast after spin-wait)

Negligible.

---

## 4. Implementation Steps

### Step 1: Add fused kernel template in `quantization.cuh`

Create new kernel function:

```cuda
template <BlockScaleQuantizationType quantization_type, class Type,
          int SF_VEC_SIZE, AdaptiveScaleRule Rule>
__global__ void __launch_bounds__(512, 3)
fused_prologue_quantize_adaptive(
    int32_t numRows, int32_t numCols, int32_t numPaddedCols,
    Type const* in,
    float quantRange, float eps,          // prologue params
    uint32_t* out, uint32_t* SFout,       // quant output
    QuantizationSFLayout layout,
    // workspace (persistent across calls)
    float* blockMaxBuf, int* retirementCount,
    float* globalScaleOut,                // output: [amax, global_scale]
    int* readyFlag)
{
    // ---- PHASE 1: Amax reduction (same as computeGlobalAmaxKernel) ----
    float blockMax = 0.f;
    for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x) {
        // Vectorized load, compute row absmax
        // (reuse same 256-bit load as Phase 2 but only extract absmax)
    }
    if (threadIdx.x == 0) blockMaxBuf[blockIdx.x] = blockMax;
    __threadfence();

    __shared__ bool isLastBlock;
    if (threadIdx.x == 0) {
        int ticket = atomicAdd(retirementCount, 1);
        isLastBlock = (ticket == gridDim.x - 1);
    }
    __syncthreads();

    if (isLastBlock) {
        // Reduce blockMaxBuf → global amax
        float maxVal = 0.f;
        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x)
            maxVal = fmaxf(maxVal, blockMaxBuf[i]);
        blockReduceMaxV2<float, 1>(&maxVal);
        if (threadIdx.x == 0) {
            float amax = fmaxf(maxVal, eps);
            globalScaleOut[0] = amax;
            globalScaleOut[1] = quantRange / amax;
            *retirementCount = 0;
            __threadfence();
            atomicExch(readyFlag, 1);  // signal ready
        }
    }

    // ---- BARRIER: All CTAs wait for global_scale ----
    if (threadIdx.x == 0) {
        if (!isLastBlock) {
            while (atomicCAS(readyFlag, 1, 1) != 1) {}
        }
    }
    __syncthreads();

    float SFScaleVal = 1.0f / globalScaleOut[1];  // broadcast via L1

    // ---- PHASE 2: Quantization (identical to existing adaptive kernel) ----
    // Reset readyFlag for next call (only one thread)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicExch(readyFlag, 0);
    }

    for (int rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x) {
        for (int colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x) {
            // Re-load 256-bit from L2 cache
            PackedVec in_vec;
            load_256bit(&in_vec, ...);
            // Quantize using existing cvt_warp_fp16_to_fp4_adaptive
            reinterpret_cast<uint64_t*>(out)[outOffset]
                = cvt_warp_fp16_to_fp4_adaptive<Type, SF_VEC_SIZE, Rule>(
                    in_vec, SFScaleVal, sf_out);
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
}
```

Similarly create `fused_prologue_quantize_v1` for static scale.

### Step 2: Add launcher in `quantization.cu`

```cuda
template <typename T>
void invokeFusedPrologueQuantization(
    int m, int n, int paddedCols,
    T const* input, float quantRange, float eps,
    uint32_t* output, uint32_t* sfOutput,
    QuantizationSFLayout layout, int scaleRule,
    float* globalScaleOut,  // [amax, global_scale]
    cudaStream_t stream)
{
    // Persistent workspace (static allocation, same as calculate_global_amax)
    static float* blockMaxBuf = nullptr;
    static int* retirementCount = nullptr;
    static int* readyFlag = nullptr;
    // ... allocate on first call ...

    dim3 block(min(n / 16, 512));
    int numBlocksPerSM = max(1u, 2048u / block.x);
    dim3 grid(min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

    // Dispatch by scaleRule
    if (scaleRule == 1)
        fused_prologue_quantize_adaptive<..., MSE><<<grid, block, 0, stream>>>(...);
    else if (scaleRule == 2)
        fused_prologue_quantize_adaptive<..., MAE><<<grid, block, 0, stream>>>(...);
    // ...
}
```

### Step 3: Register new PyTorch op in `fp4_quantize_op.cu`

```cpp
// New op: fused prologue + quantize (no separate global_scale input needed)
at::Tensor fp4_quantize_fused(
    at::Tensor const& input,
    int64_t sfVecSize,
    bool sfUseUE8M0,
    bool isSfSwizzledLayout,
    int64_t scaleRule,
    double quantRange,
    double eps);

// Registration
m.def("fp4_quantize_fused(Tensor input, int sfVecSize, "
      "bool sfUseUE8M0=False, bool isSfSwizzledLayout=True, "
      "int scaleRule=0, float quantRange=2688.0, float eps=1e-12) "
      "-> (Tensor, Tensor, Tensor)");
// Returns: (fp4_packed, sf, [amax, global_scale])
```

### Step 4: Update Python wrapper in `quantize/__init__.py`

```python
def fp4_quantize(x, *, backend="tllm", global_scale=None, scale_rule="static_6",
                 fused=True, **kwargs):
    if backend == "tllm":
        scale_rule_int = _SCALE_RULE_MAP[scale_rule]
        is_adaptive = scale_rule_int != 0
        quant_range = _FOUROVERSIX_QUANT_RANGE if is_adaptive else _TLLM_QUANT_RANGE

        if global_scale is None and fused:
            # Fused path: single kernel computes amax + quantize
            packed, sf, amax_scale = torch.ops.tllm_linear_lite.fp4_quantize_fused(
                x, scaling_vector_size, False, swizzled, scale_rule_int,
                quant_range, 1e-12)
            return (packed, sf)
        else:
            # Legacy path: separate prologue + quantize
            if global_scale is None:
                global_scale = cuda_prologue(x, quant_range)[1].item()
            # ... existing code ...
```

### Step 5: Add test & benchmark

Add to `tests/test_quantize.py`:
- Correctness: `fp4_quantize(fused=True)` output must match `fp4_quantize(fused=False)` bit-exact
- Benchmark: compare fused vs separate for all shapes and scale rules
- Report L2 hit rate estimate and actual speedup

---

## 5. Correctness Validation

| Check | Method |
|-------|--------|
| Amax match | `fused_amax == cuda_prologue_amax` within eps |
| global_scale match | `fused_scale == cuda_prologue_scale` within eps |
| FP4 output match | Bit-exact comparison of packed output tensors |
| Scale factor match | Bit-exact comparison of SF output tensors |
| Multi-call stability | Run 100x, verify retirementCount/readyFlag reset correctly |

---

## 6. Benchmark Matrix

```
Shapes:   (1,6144), (128,6144), (1024,6144), (4096,6144), (14400,6144)
Rules:    static_6, mse, mae, abs_max
Variants: separate (prologue + quant), fused
Metrics:  total latency (us), effective BW (TB/s), MBU%, speedup
```

### Expected Results

| Shape | Separate (us) | Fused (us) | Speedup | Why |
|-------|--------------|------------|---------|-----|
| (1, 6144) | 13 + 64 = 77 | ~65 | 1.18x | 100% L2, save launch |
| (1024, 6144) | 13 + 64 = 77 | ~65 | 1.18x | 100% L2 |
| (4096, 6144) | 22 + 64 = 86 | ~66 | 1.30x | 100% L2, save prologue BW |
| (14400, 6144) | 63 + 127 = 190 | ~145 | 1.31x | 75% L2, save most prologue BW |

---

## 7. Risk & Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Spin-wait deadlock if grid < SM count | High | Assert grid >= blocks needed; persistent thread model guarantees all CTAs launched |
| Register spill increase hurts adaptive | Medium | Phase 1 reuses same load pattern; measure actual spill delta with cuobjdump |
| readyFlag race on multi-call | Medium | Reset readyFlag at Phase 2 start (not end); use atomic ops consistently |
| Non-SM100 compatibility | Low | Fallback to separate kernels; griddepcontrol only at end (Phase 2) |

---

## 8. File Change Summary

| File | Change |
|------|--------|
| `quantize/quantization.cuh` | Add `fused_prologue_quantize_adaptive` and `fused_prologue_quantize_v1` kernels |
| `quantize/quantization.cu` | Add `invokeFusedPrologueQuantization` launcher |
| `quantize/quantization.h` | Add function declaration |
| `quantize/fp4_quantize_op.cu` | Add `fp4_quantize_fused` op wrapper + registration |
| `tllm_linear_lite/quantize/__init__.py` | Add `fused=True` path in `fp4_quantize` |
| `tests/test_quantize.py` | Add fused correctness + benchmark |
