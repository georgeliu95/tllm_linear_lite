# Fused Prologue + FP4 Quantization Kernel

## Goal Description

Fuse the global amax/scale prologue kernel (`computeGlobalAmaxKernel`) with the FP4 quantization kernel (`opt_quantize_with_block_size_v1` / `opt_quantize_with_block_size_adaptive`) into a single two-phase persistent CUDA kernel. The fused kernel eliminates redundant input data reads by leveraging L2 cache temporal locality between Phase 1 (amax reduction) and Phase 2 (quantization), and removes one kernel launch boundary.

Target hardware: NVIDIA Blackwell B200 (SM100, 148 SMs, 126.5 MB L2 cache).

### Current Pipeline (Two Kernels)

```
Kernel 1 (Prologue):  read input → amax reduction → global_scale    ~63 us
                       ↓ (kernel launch boundary, ~5-10 us)
Kernel 2 (Quant):     read input AGAIN → per-block SF → FP4 output  ~64-129 us
                       Total: ~127-192 us
```

### Fused Pipeline (Single Kernel)

```
Phase 1: read input → per-CTA partial amax → last-block global_scale
         ↓ (atomic flag barrier, no kernel boundary)
Phase 2: re-load input (L2 cached) → quantize with global_scale
         Total: ~65-145 us (estimated)
```

### L2 Cache Benefit

| Shape         | Data Size  | L2 Coverage | Phase 2 Re-load Cost     |
|---------------|-----------|-------------|--------------------------|
| (1, 6144)     | 0.01 MB   | 100%        | Near-zero (full L2 hit)  |
| (128, 6144)   | 1.5 MB    | 100%        | Near-zero                |
| (1024, 6144)  | 12 MB     | 100%        | Near-zero                |
| (4096, 6144)  | 48 MB     | 100%        | Near-zero                |
| (14400, 6144) | 168.8 MB  | ~75%        | ~42 MB from DRAM         |

L2 reuse is a hypothesis to be validated via Nsight Compute metrics, not a design assumption.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: Bit-exact FP4 packed output match between fused and two-kernel paths
  - Positive Tests (expected to PASS):
    - Fused output matches separate path for bf16 input, static_6 scale rule, swizzled layout
    - Fused output matches separate path for fp16 input, static_6 scale rule, swizzled layout
    - Fused output matches separate path for bf16 input, mse/mae/abs_max scale rules (adaptive, when implemented)
  - Negative Tests (expected to FAIL):
    - Intentionally corrupted global_scale in separate path produces different FP4 output (proves scale is used)
    - Fused kernel with wrong quantRange (e.g., 2688 instead of 1536 for adaptive) produces different output

- AC-2: Bit-exact scale factor (SF) output match
  - Positive Tests (expected to PASS):
    - All bytes of SF tensor match between fused and separate paths for all supported (dtype x scale_rule x layout) combinations
    - SF values are valid FP8 E4M3 values
  - Negative Tests (expected to FAIL):
    - All-zero input produces SF values reflecting the eps-clamped amax, not zero/NaN
    - Single-element extreme value (e.g., 1e4) produces correct SF without overflow

- AC-3: amax and global_scale output match within float32 precision
  - Positive Tests (expected to PASS):
    - fused_amax matches separate_amax within 1e-6 relative error for all target shapes
    - fused_global_scale matches separate_global_scale within 1e-6 relative error
    - Output layout is [amax, global_scale] consistent with existing prologue contract
  - Negative Tests (expected to FAIL):
    - All-zero input triggers eps clamping: amax = eps (not 0), global_scale = quantRange/eps (not inf)
    - Negative-only input produces same amax as positive-only input of same magnitude (abs correctness)

- AC-4: No deadlock under repeated invocations
  - Positive Tests (expected to PASS):
    - 1000 consecutive calls complete within timeout for each of 5 target shapes
    - 100 calls with alternating shapes (cold workspace reallocation) all complete correctly
  - Negative Tests (expected to FAIL):
    - Forced occupancy-insufficient condition (via debug parameter) triggers fallback, not hang

- AC-5: Measured end-to-end speedup
  - Positive Tests (expected to PASS):
    - Fused latency < separate latency for at least 3 of 5 benchmark shapes
    - Fused path shows L2 hit rate improvement in Nsight Compute (for shapes <= L2 capacity)
  - Negative Tests (expected to FAIL):
    - If no measurable speedup for a given shape, that shape should not default to fused path

- AC-6: Occupancy gate correctly routes to fallback
  - Positive Tests (expected to PASS):
    - Shapes where occupancy is sufficient: fused path is taken and produces correct results
    - Path selection logged/observable for test verification
  - Negative Tests (expected to FAIL):
    - Debug parameter `_test_max_active_blocks=1` forces fallback: fused path NOT taken, results still correct
    - Unsupported config (sfVecSize != 16, sfUseUE8M0 = true, etc.) forces fallback

- AC-7: Per-call workspace is multi-stream safe
  - Positive Tests (expected to PASS):
    - Two concurrent calls on different CUDA streams produce correct independent results
    - Sequential calls on same stream reuse workspace correctly
  - Negative Tests (expected to FAIL):
    - Workspace allocated for stream A is not used by concurrent stream B call

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)

The implementation includes:
- Fused kernel for both static v1 and adaptive (mse/mae/abs_max) scale rules
- Per-call workspace management with (device, stream, capacity) caching
- Non-breaking Python API: `fp4_quantize()` unchanged, new `fp4_quantize_with_amax()` wrapper
- Integration into `NVFP4DynamicLinear.forward()` for end-to-end benefit
- Complete correctness tests (bit-exact, boundary, stress), benchmark suite, and multi-stream tests
- Automatic fallback with full eligibility matrix gating
- Nsight Compute L2 validation data

### Lower Bound (Minimum Acceptable Scope)

The implementation includes:
- Fused kernel for static v1 scale rule only (adaptive deferred)
- Per-call workspace (simple allocation, no caching)
- Non-breaking Python API with `fp4_quantize_with_amax()` wrapper
- Occupancy gate with fallback to two-kernel path
- Correctness tests (bit-exact match) and basic benchmark
- `NVFP4DynamicLinear.forward()` updated to use fused path

### Allowed Choices

- Can use: atomic flag spin-wait for grid barrier (portable to SM80+), `griddepcontrol.launch_dependents` for downstream dependency signaling, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for residency check
- Can use: host-side `cudaMemsetAsync` for per-launch workspace initialization
- Can use: workspace cache with (device, stream, capacity) key, or simple per-call allocation
- Cannot use: cooperative kernel launch (`cudaLaunchCooperativeKernel`) as it has different occupancy constraints
- Cannot use: process-global static workspace buffers (existing anti-pattern, not to be extended)
- Cannot use: hidden side-channel state (attributes, globals) for returning amax/global_scale

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

```
                   ┌──────────────────────────────────────────────┐
                   │  Host: cudaMemsetAsync(readyFlag, 0, stream) │
                   │  Host: cudaMemsetAsync(retireCount, 0, stream)│
                   │  Host: occupancy check → decide fused/split  │
                   └──────────────────┬───────────────────────────┘
                                      │
                   ┌──────────────────▼───────────────────────────┐
                   │         Fused Kernel (single launch)          │
                   │                                               │
                   │  PHASE 1: Amax Reduction                     │
                   │  ┌───────────────────────────────────────┐   │
                   │  │ Each CTA: grid-stride over rows       │   │
                   │  │   load 256-bit → compute rowMax       │   │
                   │  │   blockMaxBuf[blockIdx.x] = blockMax  │   │
                   │  │   __threadfence()                     │   │
                   │  │   ticket = atomicAdd(retireCount, 1)  │   │
                   │  │                                       │   │
                   │  │ Last CTA (ticket == gridDim.x - 1):   │   │
                   │  │   reduce blockMaxBuf → amax           │   │
                   │  │   out[0] = amax                       │   │
                   │  │   out[1] = quantRange / amax          │   │
                   │  │   __threadfence()                     │   │
                   │  │   atomicExch(readyFlag, 1)            │   │
                   │  └───────────────────────────────────────┘   │
                   │                                               │
                   │  BARRIER: non-last CTAs spin on readyFlag     │
                   │  __syncthreads() to broadcast                 │
                   │                                               │
                   │  PHASE 2: Quantization                       │
                   │  ┌───────────────────────────────────────┐   │
                   │  │ SFScaleVal = out[1]  (= quantRange/amax) │
                   │  │ Each CTA: grid-stride over rows       │   │
                   │  │   re-load 256-bit (from L2 cache)     │   │
                   │  │   quantize via existing inner function │   │
                   │  │   store FP4 packed + SF               │   │
                   │  └───────────────────────────────────────┘   │
                   │                                               │
                   │  griddepcontrol.launch_dependents             │
                   └───────────────────────────────────────────────┘
```

### Relevant References

- `quantize/quantization.cu` — `computeGlobalAmaxKernel` (last-block reduction pattern), `invokeFP4Quantization` (kernel dispatch with grid/block config)
- `quantize/quantization.cuh` — `opt_quantize_with_block_size_v1` (static kernel), `opt_quantize_with_block_size_adaptive` (adaptive kernel), `cvt_warp_fp16_to_fp4_adaptive` (inner quantization function), `fake_quant_e2m1_8` (PTX-level quantize + error accumulation)
- `quantize/quantization.h` — Function declarations and enums (`AdaptiveScaleRule`, `QuantizationSFLayout`)
- `quantize/fp4_quantize_op.cu` — PyTorch custom op registration, `calculate_global_amax` op with static workspace pattern (anti-pattern to avoid)
- `tllm_linear_lite/quantize/__init__.py` — Python `fp4_quantize()` wrapper, scale rule dispatch
- `tllm_linear_lite/amax/cuda_amax.py` — `cuda_prologue()` Python wrapper
- `tllm_linear_lite/nvfp4_linear.py` — `NVFP4DynamicLinear.forward()` (primary activation quantization call site, uses amax for GEMM alpha)
- `quantize/tllm_compat.cuh` — Helper functions (`blockReduceMaxV2`, vector types, `cuda_max`)

## Dependencies and Sequence

### Milestones

1. **Static V1 Fusion**: Fused kernel for static_6 scale rule (kernelVersion=1)
   - Implement fused kernel template in quantization.cuh
   - Add launcher with occupancy gate and fallback in quantization.cu
   - Add per-call workspace management in fp4_quantize_op.cu
   - Register `fp4_quantize_fused` PyTorch op
   - Update Python wrapper with `fp4_quantize_with_amax()`
   - Correctness tests (bit-exact, boundary, stress)
   - Benchmark fused vs separate

2. **Adaptive Fusion**: Extend to adaptive scale rules (mse/mae/abs_max)
   - Verify register count with cuobjdump (adaptive kernel at register budget limit)
   - If registers permit: add fused adaptive kernel variant
   - If registers exceed budget: keep adaptive on two-kernel path
   - Correctness and benchmark for adaptive rules

3. **End-to-End Integration**: Wire into real inference path
   - Update `NVFP4DynamicLinear.forward()` to use `fp4_quantize_with_amax()`
   - Benchmark end-to-end latency improvement in linear layer
   - Multi-stream correctness validation

Milestone 1 is the critical path. Milestone 2 depends on compile-time analysis results from Milestone 1. Milestone 3 depends on Milestone 1 minimum.

## Task Breakdown

Each task must include exactly one routing tag:
- `coding`: implemented by Claude
- `analyze`: executed via Codex (`/humanize:ask-codex`)

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|----------------------------|------------|
| task1 | Implement `fused_prologue_quantize_v1` kernel template in quantization.cuh (two-phase: amax reduction + static v1 quantization, atomic flag barrier, host-initialized workspace) | AC-1, AC-2, AC-3 | coding | - |
| task2 | Add `invokeFusedPrologueQuantization` launcher in quantization.cu with occupancy gate (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), eligibility matrix, and automatic fallback to existing two-kernel path | AC-4, AC-6 | coding | task1 |
| task3 | Implement per-call workspace management in fp4_quantize_op.cu: allocate blockMaxBuf, retirementCount, readyFlag per (device, stream, capacity); host-side `cudaMemsetAsync` initialization; no static globals | AC-7 | coding | task2 |
| task4 | Register `fp4_quantize_fused` PyTorch custom op: C++ wrapper, op definition, CUDA dispatch; returns (fp4_packed, sf, [amax, global_scale]) | AC-1, AC-3 | coding | task3 |
| task5 | Update Python wrapper: keep `fp4_quantize()` unchanged (returns 2-tuple), add `fp4_quantize_with_amax()` returning (packed, sf, amax, global_scale); internal fused dispatch when global_scale=None | AC-1, AC-3 | coding | task4 |
| task6 | Write correctness tests: bit-exact FP4/SF match, amax/global_scale precision, boundary cases (zeros, extreme values, eps clamping), 1000x stress test | AC-1, AC-2, AC-3, AC-4 | coding | task5 |
| task7 | Write benchmark: fused vs separate for 5 shapes x static_6, measure latency/BW/MBU, report path selection (fused vs fallback) | AC-5 | coding | task6 |
| task8 | Analyze compiled register count for fused adaptive kernel via cuobjdump; determine if occupancy budget (512 threads, 3 blocks/SM) is maintained | AC-6 | analyze | task1 |
| task9 | Implement `fused_prologue_quantize_adaptive` kernel (only if task8 confirms register budget is met); add adaptive dispatch to launcher | AC-1, AC-2 | coding | task8 |
| task10 | Update `NVFP4DynamicLinear.forward()` to use `fp4_quantize_with_amax()` fused path; preserve fallback behavior | AC-1, AC-5 | coding | task5 |
| task11 | Write multi-stream correctness test: concurrent fused calls on 2+ streams produce correct independent results | AC-7 | coding | task6 |
| task12 | Write occupancy gate fallback test: use `_test_max_active_blocks` debug parameter to force fallback, verify correct results via two-kernel path | AC-6 | coding | task6 |
| task13 | Add backward-compatibility test: existing `fp4_quantize()` API returns identical 2-tuple after fused implementation lands | AC-1 | coding | task5 |

## Claude-Codex Deliberation

### Agreements

- Use quant kernel's grid/block config for the fused kernel; Phase 1 amax adapts via grid-stride loop
- `SFScaleVal` is the forward scale (`quantRange / amax`), not the reciprocal of global_scale
- Host-side `cudaMemsetAsync` for readyFlag and retirementCount initialization (no in-kernel reset)
- Occupancy gate via `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to prevent spin-wait deadlock
- L2 cache reuse is a hypothesis requiring Nsight Compute measurement, not a design assumption
- Per-call workspace (not static globals) for multi-stream safety
- Phased rollout: static v1 first, adaptive only after register verification
- Non-breaking API: `fp4_quantize()` unchanged, new `fp4_quantize_with_amax()` for extended output
- Output contract: `[amax, global_scale]` consistent with existing prologue
- `NVFP4DynamicLinear.forward()` must be updated for end-to-end benefit

### Resolved Disagreements

- **readyFlag reset mechanism**: Claude proposed in-kernel reset by block 0; Codex identified race condition (other CTAs could reach wait before block 0 clears stale flag). Resolution: host-side `cudaMemsetAsync` before launch, eliminating the race entirely.

- **Workspace management**: Claude proposed static globals (matching existing pattern); Codex identified multi-stream aliasing risk. Resolution: per-call workspace keyed by (device, stream, capacity) or simple per-call allocation.

- **API contract**: Claude proposed conditionally returning 2 or 3 values from `fp4_quantize()`; Codex flagged source-compatibility break and hidden side-channel risk. Resolution: `fp4_quantize()` stays 2-tuple, new `fp4_quantize_with_amax()` returns 4 values.

- **Eligibility matrix scope**: Claude initially only gated on occupancy and global_scale=None; Codex required explicit gating on sfVecSize, sfUseUE8M0, dtype, kernelVersion, and layout. Resolution: full eligibility matrix with all conditions.

- **AC-6 testability**: Claude proposed vague "artificially constrained occupancy"; Codex required concrete mechanism. Resolution: `_test_max_active_blocks` debug parameter in C++ op.

### Convergence Status
- Final Status: `converged`
- Rounds: 3 (first-pass analysis + 3 review rounds)
- All REQUIRED_CHANGES addressed; no remaining DISAGREE items

## Pending User Decisions

None. All design decisions resolved through Claude-Codex deliberation.

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Fused Kernel Eligibility Matrix

The fused path requires ALL of the following conditions. Any failure routes to the existing two-kernel path:

| Condition | Check Location |
|-----------|----------------|
| `global_scale is None` | Python wrapper |
| `sfVecSize == 16` | C++ op wrapper |
| `sfUseUE8M0 == false` | C++ op wrapper |
| `dtype in {fp16, bf16}` | C++ op wrapper |
| `kernelVersion == 1` | C++ op wrapper |
| `isSfSwizzledLayout == true` | C++ op wrapper |
| `cudaOccupancy >= grid.x` | C++ launcher (runtime) |
| Adaptive: register budget OK | Compile-time / cuobjdump |

### Register Budget Reference

| Kernel | Current Regs | Launch Bounds | Budget | Fusion Overhead |
|--------|-------------|---------------|--------|-----------------|
| v1 (static) | ~25 | (512, 4) → 32 regs/thread | +7 headroom | ~2-3 regs (safe) |
| adaptive | ~40 + 8 spill | (512, 3) → 42.6 regs/thread | +2.6 headroom | ~2-3 regs (marginal, verify) |

### Workspace Layout

```
blockMaxBuf:     float[gridDim.x]    — per-CTA partial amax
retirementCount: int[1]              — atomic ticket counter (host-zeroed)
readyFlag:       int[1]              — barrier signal (host-zeroed)
globalScaleOut:  float[2]            — [amax, quantRange/amax]
```

All workspace tensors initialized via `cudaMemsetAsync` on the launch stream before kernel dispatch.

--- Original Design Draft Start ---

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

- **File**: `quantize/quantization.cu`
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

- **File**: `quantize/quantization.cuh`
- **Launch bounds**: `__launch_bounds__(512, 3)` → 42 regs/thread budget
- **Grid**: `min(numBlocksForM, multiProcessorCount * numBlocksPerSM)`
- **Block**: `min(n / 16, 512)` (16 elements per thread)
- **Uses**: `griddepcontrol.wait` / `griddepcontrol.launch_dependents` (SM100+)
- **Inner function**: `cvt_warp_fp16_to_fp4_adaptive` (quantization.cuh)
  - Computes vecMax of 16 elements
  - Evaluates both r=6 and r=4 SF candidates
  - fake_quant_e2m1_8 x 2 for each candidate (accumulates error)
  - Selects winner by error metric (MSE/MAE/ABS_MAX)

### 2.3 Static V1 Kernel (`opt_quantize_with_block_size_v1`)

- **File**: `quantize/quantization.cuh`
- **Launch bounds**: `__launch_bounds__(512, 4)` → 32 regs/thread budget
- Same load pattern, but single-pass r=6 only (no error evaluation)

### 2.4 Python Layer

- **File**: `tllm_linear_lite/quantize/__init__.py`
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
│  │   __threadfence()                            │    │
│  │   atomicExch(readyFlag, 1)                   │    │
│  └─────────────────────────────────────────────┘    │
│                       ↓                              │
│  BARRIER — All CTAs spin-wait on readyFlag           │
│                       ↓                              │
│  PHASE 2 — Quantization (L2-cached re-load)         │
│  ┌─────────────────────────────────────────────┐    │
│  │ SFScaleVal = *globalScalePtr                 │    │
│  │ Each CTA:                                    │    │
│  │   for rowIdx in myRows:                      │    │
│  │     re-load 256-bit (from L2!)               │    │
│  │     quantize with SFScaleVal (existing code) │    │
│  └─────────────────────────────────────────────┘    │
│                                                      │
│  griddepcontrol.launch_dependents                    │
└─────────────────────────────────────────────────────┘
```

### 3.2 Grid-Wide Barrier

Atomic flag spin-wait with host-initialized state:

```cuda
// Host (before launch):
cudaMemsetAsync(readyFlag, 0, sizeof(int), stream);
cudaMemsetAsync(retirementCount, 0, sizeof(int), stream);

// Last CTA after computing global_scale:
__threadfence();
atomicExch(readyFlag, 1);

// All non-last CTAs:
if (threadIdx.x == 0) {
    while (atomicCAS(readyFlag, 1, 1) != 1) {}  // spin on L2
}
__syncthreads();
```

Safety guarantee: host-side `cudaMemsetAsync` ensures clean state per launch. Occupancy gate ensures all CTAs can be resident simultaneously (no deadlock from unscheduled CTAs).

### 3.3 Register Budget

Phase 1 (amax) adds per-thread:
- `rowMaxAbsVal`: 1 reg
- `blockMax`: 1 reg
- Vectorized load temporaries: reused from Phase 2 load pattern
- **Total**: ~2-3 extra regs beyond Phase 2 needs

Impact on occupancy:

| Kernel    | Current Regs | + Fusion | Occupancy Change |
|-----------|-------------|----------|------------------|
| v1        | ~25         | ~28      | 4 blocks/SM → 4 blocks/SM (OK) |
| adaptive  | ~40+8 spill | ~43+8    | 3 blocks/SM → verify with cuobjdump |

### 3.4 Shared Memory for Barrier

- `__shared__ bool isLastBlock;` (1 byte)
- `__shared__ float globalScaleShared;` (4 bytes, optional broadcast optimization)
- Negligible shared memory overhead.

---

## 4. Risk & Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Spin-wait deadlock if grid cannot fully reside | High | Occupancy gate at launch time; fall back to two-kernel path |
| Register spill increase on adaptive kernel | Medium | cuobjdump verification (task8); defer adaptive if budget exceeded |
| L2 cache eviction between Phase 1 and Phase 2 | Medium | Hypothesis validated by benchmark; fusion still saves launch overhead even without L2 benefit |
| readyFlag stale from previous launch | Medium | Host-side cudaMemsetAsync per launch; no in-kernel reset |
| griddepcontrol interaction with spin barrier | Low | griddepcontrol only at kernel end (launch_dependents); barrier uses independent atomic flag |
| Workspace allocation overhead | Low | Cache by (device, stream, capacity); amortized over calls |

---

## 5. File Change Summary

| File | Change |
|------|--------|
| `quantize/quantization.cuh` | Add `fused_prologue_quantize_v1` and (conditionally) `fused_prologue_quantize_adaptive` kernel templates |
| `quantize/quantization.cu` | Add `invokeFusedPrologueQuantization` launcher with occupancy gate, eligibility matrix, and fallback |
| `quantize/quantization.h` | Add function declarations for fused launcher |
| `quantize/fp4_quantize_op.cu` | Add `fp4_quantize_fused` op wrapper with per-call workspace; register new PyTorch op |
| `tllm_linear_lite/quantize/__init__.py` | Add `fp4_quantize_with_amax()` wrapper; internal fused dispatch in `fp4_quantize()` |
| `tllm_linear_lite/nvfp4_linear.py` | Update `NVFP4DynamicLinear.forward()` to use `fp4_quantize_with_amax()` |
| `tests/test_quantize.py` | Add fused correctness (bit-exact, boundary, stress), benchmark, multi-stream, and fallback tests |

## 6. Benchmark Matrix

```
Shapes:   (1,6144), (128,6144), (1024,6144), (4096,6144), (14400,6144)
Rules:    static_6, mse, mae, abs_max
Variants: separate (prologue + quant), fused
Metrics:  total latency (us), effective BW (TB/s), MBU%, speedup, L2 hit rate
```

### Expected Results (Static V1)

| Shape | Separate (us) | Fused (us) | Speedup | L2 Coverage |
|-------|--------------|------------|---------|-------------|
| (1, 6144) | 13 + 64 = 77 | ~65 | ~1.18x | 100% |
| (128, 6144) | 13 + 64 = 77 | ~65 | ~1.18x | 100% |
| (1024, 6144) | 13 + 64 = 77 | ~65 | ~1.18x | 100% |
| (4096, 6144) | 22 + 64 = 86 | ~66 | ~1.30x | 100% |
| (14400, 6144) | 63 + 64 = 127 | ~80-100 | ~1.27-1.59x | 75% |

These are estimates. Actual speedups depend on measured L2 hit rates and barrier overhead.

--- Original Design Draft End ---
