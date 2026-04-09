# Post-Optimization ncu Adaptive Profile Report

Device: B200 (148 SMs, CC 10.0)
Rule: MSE (rule_int=1)
Dtype: bf16, Layout: SWIZZLED
Tool: ncu 2025.4.1.0
Code state: barrier opt (volatile+nanosleep), L2 access-policy, block-size tuning, 51M threshold

**SM100 Metric Availability**: On Blackwell (CC 10.0), the following metrics return `n/a`:
- `lts__t_sectors_srcunit_tex_op_read_hit_rate.pct` (L2 hit rate)
- `sm__sass_thread_inst_executed_op_local_ld.sum` / `_st.sum` (spill LD/ST)
- All `smsp__warps_issue_stalled_*` counters (5 stall categories)

Available metrics: `gpu__time_duration.sum`, `dram__bytes_read.sum`, `sm__warps_active.avg.pct_of_peak_sustained_active`

## Shape: (128, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 12.2 | 10.1 | 18.8 |
| Occupancy (%) | 37 | 18 | 59 |
| L2 hit rate (%) | n/a | n/a | n/a |
| DRAM read (MB) | 1.58 | 1.59 | 1.59 |
| Spill LD | n/a | n/a | n/a |
| Spill ST | n/a | n/a | n/a |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_selected (%) | n/a | n/a | n/a |

Split total (ncu) = 12.2 + 10.1 = 22.3 us
Fused/Split ratio (ncu) = 18.8 / 22.3 = 0.84x (fused kernel faster)
Benchmark ratio: ~0.80x (split benefits from PDL overlap)
Grid: split_amax=128, split_quant=128, fused=128

## Shape: (4096, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 45.5 | 64.7 | 90.4 |
| Occupancy (%) | 37 | 18 | 59 |
| L2 hit rate (%) | n/a | n/a | n/a |
| DRAM read (MB) | ~49 | ~49 | ~49 |
| Spill LD | n/a | n/a | n/a |
| Spill ST | n/a | n/a | n/a |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_selected (%) | n/a | n/a | n/a |

Split total (ncu) = 45.5 + 64.7 = 110.2 us
Fused/Split ratio (ncu) = 90.4 / 110.2 = 0.82x (fused kernel faster)
Benchmark ratio: ~0.97x (PDL overlap narrows the gap)
Grid: split_amax=592, split_quant=740, fused=592

## Shape: (6144, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 59.9 | 92.4 | 133.6 |
| Occupancy (%) | 37 | 18 | 59 |
| L2 hit rate (%) | n/a | n/a | n/a |
| DRAM read (MB) | ~72 | ~72 | ~72 |
| Spill LD | n/a | n/a | n/a |
| Spill ST | n/a | n/a | n/a |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_selected (%) | n/a | n/a | n/a |

Split total (ncu) = 59.9 + 92.4 = 152.3 us
Fused/Split ratio (ncu) = 133.6 / 152.3 = 0.88x (fused kernel faster)
Benchmark ratio: ~1.05x (L2 reuse benefit exceeds PDL overlap cost)
Grid: split_amax=592, split_quant=740, fused=592

## Shape: (8192, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 76.5 | 120.0 | 181.1 |
| Occupancy (%) | 37 | 18 | 59 |
| L2 hit rate (%) | n/a | n/a | n/a |
| DRAM read (MB) | ~96 | ~96 | ~96 |
| Spill LD | n/a | n/a | n/a |
| Spill ST | n/a | n/a | n/a |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_selected (%) | n/a | n/a | n/a |

Split total (ncu) = 76.5 + 120.0 = 196.5 us
Fused/Split ratio (ncu) = 181.1 / 196.5 = 0.92x (fused kernel faster)
Benchmark ratio: ~1.01-1.04x (approaching L2 boundary, marginal fused win)
Grid: split_amax=592, split_quant=740, fused=592

## Shape: (14400, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 123.0 | 200.0 | 305.0 |
| Occupancy (%) | 37 | 18 | 59 |
| L2 hit rate (%) | n/a | n/a | n/a |
| DRAM read (MB) | ~169 | ~169 | ~169 |
| Spill LD | n/a | n/a | n/a |
| Spill ST | n/a | n/a | n/a |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_selected (%) | n/a | n/a | n/a |

Split total (ncu) = 123.0 + 200.0 = 323.0 us
Fused/Split ratio (ncu) = 305.0 / 323.0 = 0.94x (fused kernel faster)
Benchmark ratio: highly variable (input exceeds L2 capacity)
Grid: split_amax=592, split_quant=740, fused=592

## MSE vs MAE Comparison at (14400, 6144)

| Metric | MSE fused | MAE fused |
|--------|-----------|-----------|
| Duration (us, ncu) | ~305 | ~295 |
| Grid size | 592 | 592 |
| Block size | 384 | 384 |
| Registers (ptxas) | 63 | 64 |

Root cause: MSE and MAE kernel durations are very similar under ncu replay. The 1-register difference does not change occupancy. Benchmark variance at this shape is high because input (169MB) exceeds L2 (126.5MB), making both rules' fused performance sensitive to cache state. The regression is not MAE-specific.

## nsys Timeline Summary

nsys profile confirms the split vs fused serialization pattern:

**Split path**: `computeGlobalAmaxKernel` and `opt_quantize_with_block_size_adaptive` overlap via PDL. For small shapes, both kernels fit on 148 SMs simultaneously, so the effective total time approaches `max(amax_time, quant_time)`.

**Fused path**: `fused_prologue_quantize_v2` executes Phase 1 (amax) then spin-waits at the barrier, then executes Phase 2 (quantize) — all within a single kernel. No PDL overlap is possible.

nsys kernel summary (20 invocations across 5 shapes):
| Kernel | Total Time | Instances | Median |
|--------|-----------|-----------|--------|
| fused_prologue_quantize_v2 | 930us | 20 | 32.7us |
| opt_quantize_adaptive | 722us | 20 | 22.4us |
| computeGlobalAmaxKernel | 462us | 20 | 18.2us |

## Resource and Occupancy Analysis

**Post-opt fused grid**: 592 blocks (4 blocks/SM on 148 SMs).

**Source of the 592-block launch**: The block-size runtime tuning in `quantize/quantization.cu` compares occupancy for 256-thread and 384-thread blocks via `cachedMaxActiveBlocks()`. On B200, 384 threads with the v2 kernel yields 4 blocks/SM (384×4=1536 threads, 592 total blocks). The pre-optimization baseline had 3 blocks/SM (444 blocks). The improvement comes from the runtime occupancy query returning 4 blocks/SM for the current kernel's register budget, not from the barrier code change.

**Baseline vs post-opt resource envelope**:
| Metric | Baseline | Post-opt | Change |
|--------|----------|----------|--------|
| Regs/thread (MSE) | 63 | 63 | unchanged |
| Spill LD/ST (ptxas) | 0/0 | 0/0 | unchanged |
| Blocks/SM | 3 (claimed) | 4 (measured) | +1 |
| Grid cap | 444 | 592 | +33% |
| L2 policy | none | accessPolicyWindow (bounded) | new |

The occupancy increase from 3→4 blocks/SM may reflect the runtime `cudaOccupancyMaxActiveBlocksPerMultiprocessor` query returning a more accurate value with the current block-size tuning code path, rather than a register count change.
