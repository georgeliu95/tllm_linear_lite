# Fused Prologue Adaptive Kernel Optimization Plan

## Goal Description

Optimize the `fused_prologue_quantize_v2` CUDA kernel for B200 GPUs using a data-driven (profiling-first) approach. The kernel fuses amax computation (Phase 1), a grid-wide spin-wait barrier, and FP4 quantization (Phase 2) into a single persistent-grid kernel. Current performance: fused loses at small shapes (0.70-0.82x), is at noise margin for medium shapes (~0.93-1.02x), and wins at large shapes (1.01-1.09x with rule-dependent variance including MAE regression at 0.95x).

The plan targets:
1. Closing the fused/split performance gap at small and medium shapes to meet hard performance targets
2. Preserving and extending large shape advantages across all adaptive rules
3. Resolving the MAE-specific regression at (14400, 6144)
4. Updating routing policy (Python threshold, C++ dispatcher) to reflect optimized crossover points
5. Reconciling stale code comments with actual `__launch_bounds__` values

All optimization decisions are gated by ncu/nsys profiling data collected in the first milestone. No kernel changes are made before profiling is complete.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification. All performance measurements use: bf16 dtype, SWIZZLED layout, median of 100 iterations, 20 warmup iterations, GPU clocks locked to base frequency.

- AC-1: Complete ncu profiling for 5 shapes x 3 kernel variants with all specified metrics
  - AC-1.1: Profiling script supports rule selection (parameterized, not MSE-only hardcoded)
    - Positive Tests:
      - `python tests/profile_fused_adaptive.py --rule mse` produces NVTX-tagged split+fused runs for MSE
      - `python tests/profile_fused_adaptive.py --rule mae` produces MAE-specific runs
    - Negative Tests:
      - `python tests/profile_fused_adaptive.py --rule invalid` exits with clear error message
  - AC-1.2: ncu analysis tables filled for all 5 shapes (128, 4096, 6144, 8192, 14400) x 3 kernels (split_amax, split_quant, fused) with MSE rule
    - Positive Tests:
      - `cc_fuse_docs/ncu_adaptive_profile.md` contains completed tables for all 5 shapes with duration, occupancy, L2 hit rate, DRAM read, spill LD/ST, and all 5 stall categories
      - Each shape's top stall reason is annotated
    - Negative Tests:
      - Tables with blank cells or placeholder values fail review
  - AC-1.3: Full timing benchmark matrix for MSE/MAE/ABS_MAX across near-threshold and above-threshold shapes
    - Positive Tests:
      - Benchmark covers (4096, 5120, 6144, 8192, 14400) x (MSE, MAE, ABS_MAX) with median/p10/p90
      - Results recorded in `cc_fuse_docs/benchmark_all_rules.md`
    - Negative Tests:
      - Missing any shape x rule combination fails review
  - AC-1.4: MAE profiled with ncu at (14400, 6144) to diagnose regression
    - Positive Tests:
      - ncu table for (14400, 6144) MAE completed alongside MSE for comparison
      - Root cause analysis documented (compute path difference, register pressure, cache behavior, or other)
    - Negative Tests:
      - "Unknown cause" without ncu evidence fails review
  - AC-1.5: Baseline resource snapshot captured before any optimization
    - Positive Tests:
      - Snapshot records: registers/thread, spill LD/ST counts, actual active blocks/SM per rule (NONE, MSE, MAE, ABS_MAX) from ptxas output
    - Negative Tests:
      - Missing any rule variant from snapshot fails review

- AC-2: Small shapes (m <= 128): fused/split ratio >= 0.90x OR confirmed automatic fallback to split via routing
  - Positive Tests:
    - After optimization: `benchmark_fused_vs_split()` at (1, 6144) and (128, 6144) shows fused/split >= 0.90x, OR `resolve_quantize_path()` returns "split" for these shapes
    - If fallback: `query_actual_route()` confirms C++ launcher also routes to split
  - Negative Tests:
    - Fused/split < 0.90x AND default routing sends to fused at these shapes = failure

- AC-3: Medium shapes: fused kernel achieves hard performance targets
  - AC-3.1: m=1024: fused/split ratio >= 0.85x (bf16, median, 100 reps)
    - Positive Tests:
      - `benchmark_fused_v2_adaptive()` at (1024, 6144) MSE shows fused/split >= 0.85x
    - Negative Tests:
      - Fused/split < 0.85x at (1024, 6144) = failure (hard requirement)
  - AC-3.2: m=4096: fused/split ratio >= 1.05x (bf16, median, 100 reps)
    - Positive Tests:
      - `benchmark_fused_v2_adaptive()` at (4096, 6144) MSE shows fused/split >= 1.05x
    - Negative Tests:
      - Fused/split < 1.05x at (4096, 6144) = failure (hard requirement)

- AC-4: Large shapes: fused kernel achieves hard performance targets per rule
  - AC-4.1: m=5120-6144: fused/split ratio >= 1.10x for each adaptive rule individually
    - Positive Tests:
      - Benchmark at (5120, 6144) and (6144, 6144) for MSE, MAE, ABS_MAX each shows >= 1.10x
    - Negative Tests:
      - Any single rule at any shape in this range < 1.10x = failure
  - AC-4.2: m=8192: fused/split ratio >= 1.05x for each adaptive rule individually
    - Positive Tests:
      - Benchmark at (8192, 6144) for MSE, MAE, ABS_MAX each shows >= 1.05x
    - Negative Tests:
      - Any single rule < 1.05x = failure
  - AC-4.3: m=14400: fused/split ratio >= 1.00x for each adaptive rule individually
    - Positive Tests:
      - Benchmark at (14400, 6144) for MSE, MAE, ABS_MAX each shows >= 1.00x
    - Negative Tests:
      - Any single rule < 1.00x = failure (resolves current MAE 0.95x regression)
    - Numeric regression gate: fused/split < 0.97x (median, bf16, 100 reps) = confirmed real regression requiring action; 0.97-1.00x = acceptable variance

- AC-5: Bit-exact correctness maintained
  - Positive Tests:
    - `torch.equal(packed_fused, packed_ref)` passes for all shapes x dtypes x rules in test_fused_quantize.py
    - `torch.equal(sf_fused, sf_ref)` passes for all shapes x dtypes x rules
    - Amax precision: `abs(amax_fused - amax_ref) < 1e-6`
    - Multistream test (2 streams x 50 calls) passes
    - Stress test (1000 consecutive calls) passes with no deadlock
  - Negative Tests:
    - Any bit mismatch in packed FP4 or SF outputs vs split reference = failure
    - Any deadlock or hang during stress test = failure

- AC-6: No resource regression vs baseline snapshot
  - Positive Tests:
    - ptxas output shows spill LD/ST counts <= baseline for each rule variant
    - `cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns >= baseline active blocks/SM
    - Grid capping logic in `invokeFusedPrologueQuantizationV2` maintains full-grid residency guarantee
  - Negative Tests:
    - Spill count increase vs baseline = failure
    - Active blocks/SM decrease vs baseline = failure
    - Any code path where grid > maxActiveBlocks * multiProcessorCount = correctness/deadlock failure

- AC-7: Code comments reconciled with actual implementation
  - Positive Tests:
    - `quantize/quantization.cuh` (around line 1662-1669): comments match actual `__launch_bounds__` values
    - `quantize/quantization.cu` (around line 586-589): launcher comment matches occupancy model
    - `quantize/quantization.h` (around line 132): launch bounds reference updated
    - `quantize/fp4_quantize_op.cu` (around line 554): v2 comment updated
    - `tllm_linear_lite/quantize/__init__.py` (around line 92): Python comment matches actual bounds
  - Negative Tests:
    - Any remaining reference to `(512, 2)` in code comments when kernel uses `(512, 3)` = failure
    - Any remaining "2 CTAs/SM" safety claim when kernel uses 3 blocks/SM = failure

- AC-8: Routing policy documented and consistent across three surfaces
  - AC-8.1: `resolve_quantize_path()` in `tllm_linear_lite/quantize/__init__.py`: single conservative threshold for all adaptive rules, updated if crossover point shifted by optimization
    - Positive Tests:
      - For shapes where fused meets targets: `resolve_quantize_path()` returns "fused"
      - For shapes below threshold: returns "split"
      - Threshold value matches measured crossover point
    - Negative Tests:
      - Threshold routes to fused for a shape range where fused/split < 1.00x for any rule = failure
  - AC-8.2: `invokeFusedPrologueQuantizationV2` C++ launcher: occupancy-gated, may take fused for any size when called explicitly
    - Positive Tests:
      - C++ op called directly with small shape still executes fused (explicit API behavior preserved)
      - Occupancy gate returns false only when hardware cannot guarantee residency
    - Negative Tests:
      - C++ explicit API silently routes to split without occupancy reason = behavior change failure
  - AC-8.3: `NVFP4DynamicLinear._quantize_activation()`: module-level policy unchanged (static_6 fused, adaptive split)
    - Positive Tests:
      - Module uses fused path for static_6 when numel >= threshold and SM100+
      - Module uses split path for all adaptive rules regardless of shape
    - Negative Tests:
      - Module routing behavior changes from baseline without explicit plan amendment = failure

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)

The implementation includes: complete ncu/nsys profiling with per-rule analysis, implementation of multiple optimization directions from the candidate set (A-G) as supported by profiling data, per-shape-per-rule performance scorecards, updated Python routing threshold reflecting the new crossover, comment cleanup across all identified files, parameterized profiling script, and comprehensive benchmark documentation. All 7 candidate directions evaluated, with the top 2-3 implemented based on profiling evidence.

### Lower Bound (Minimum Acceptable Scope)

The implementation includes: complete ncu profiling with MSE + MAE at (14400, 6144), identification of top bottleneck per shape, implementation of the single highest-impact optimization direction sufficient to meet hard performance targets (or documented evidence that targets require routing adjustments), updated routing threshold where fused cannot meet targets, and comment cleanup for stale `__launch_bounds__` references across the 5 identified files.

### Allowed Choices

- Can use: inline PTX assembly, `__nanosleep`, `__ldg`, streaming load/store hints (`ld.global.cg`, `st.global.cs`), `cudaAccessPolicyWindow` L2 persistence hints, `__launch_bounds__` adjustments, shared memory staging, FMA intrinsics, warp-level primitives (`__shfl_xor_sync`, `__reduce_max_sync`), 256-bit vectorized loads via inline PTX, `__habs2`/`__hmax2` half-precision intrinsics
- Can use: adjusting the Python routing threshold (`_FUSED_ELEM_THRESHOLD`), modifying the C++ grid capping logic, adding NVTX markers, modifying the profiling script
- Cannot use: cooperative groups launch model (`cudaLaunchCooperativeKernel`) — requires launch infrastructure redesign, out of scope
- Cannot use: MXFP4 (sfVecSize=32) kernel modifications — separate effort
- Cannot use: changes to `NVFP4DynamicLinear._quantize_activation()` module-level adaptive routing — out of scope this round
- Cannot use: pre-SM100 fallback modifications — Blackwell-only scope

> The draft specifies a profiling-first approach with 7 candidate optimization directions (A-G). The choice of which directions to implement is determined entirely by profiling data, not predetermined. This is a data-gated plan where the specific optimization path is unknown until after profiling.

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

The optimization follows a strict sequence: profile first, then optimize based on data.

**Profiling phase** determines which of these paths is most impactful:

```
If stalled_barrier + stalled_wait + stalled_membar > 15% (small shapes):
    → Direction B (barrier: nanosleep/ldg spin) + Direction F (small shape fast path or split fallback)
    → For m<=128: single-block Phase 1 eliminates grid-wide barrier entirely
    → For m=1024: barrier optimization may close gap from 0.70x to 0.85x target

If stalled_long_scoreboard > 30% (memory latency bound):
    → Direction A (occupancy 3→4 blocks/SM via launch_bounds tuning or smem staging)
    → Direction C (L2 persistence hints for input tensor)
    → More warps hide memory latency; L2 hints reduce DRAM round-trips

If ALU utilization > 60% (compute bound):
    → Direction E (Phase 2 adaptive: r=4 early-exit, FMA accumulation)
    → Direction D (Phase 1: half-precision vectorized ops)

If L2 hit rate drops sharply at large shapes:
    → Direction C (cudaAccessPolicyWindow for input tensor persistence)
    → Explains why fused wins in L2-friendly region but regresses beyond it
```

**MAE regression diagnosis**: The MAE adaptive path takes a different error update path (`cvt_warp_fp16_to_fp4_adaptive` with Rule=MAE) which may have higher register pressure or different memory access patterns than MSE. Per-rule ncu profiling at (14400, 6144) will reveal whether the issue is compute (more ALU ops), memory (different access pattern), or register (higher pressure causing occupancy loss).

### Relevant References

- `quantize/quantization.cuh` — v2 kernel implementation (Phase 1: line ~1671, Phase 2: line ~1743, kernel entry: line ~1819)
- `quantize/quantization.cu` — launcher with grid capping and occupancy query (line ~593-650)
- `quantize/fp4_quantize_op.cu` — C++ dispatcher with v1/v2 cascade and fallback (line ~415-666)
- `tllm_linear_lite/quantize/__init__.py` — Python routing threshold and `resolve_quantize_path()` (line ~68-111)
- `tllm_linear_lite/nvfp4_linear.py` — Module-level dispatch in `_quantize_activation()` (line ~361-406)
- `tests/test_fused_quantize.py` — Comprehensive test suite with bit-exact verification and benchmarks
- `tests/profile_fused_adaptive.py` — ncu/nsys profiling script (currently MSE-only, needs parameterization)
- `tests/measure_occupancy_overhead.py` — Host-side overhead measurement
- `quantize/quantization.h` — `AdaptiveScaleRule` enum and function declarations

## Dependencies and Sequence

### Milestones

1. **Profiling and Data Collection**: Collect ncu/nsys profiling data and full timing benchmarks to identify bottlenecks and prioritize optimization directions
   - Phase A: Extend profiling script to support rule parameter selection
   - Phase B: Run ncu profiling (5 shapes x 3 kernels, MSE; plus MAE at 14400)
   - Phase C: Run nsys timeline for PDL gap and kernel timing analysis
   - Phase D: Run full timing benchmark matrix (5 shapes x 3 rules)
   - Phase E: Capture baseline resource snapshot (regs, spills, occupancy per rule)
   - Phase F: Fill analysis tables, identify top stall per shape, calculate L2 savings, determine compute vs memory bound, diagnose MAE regression
   - Phase G: Produce post-profiling decision table: per (shape, rule) → optimize fused / route split / leave unchanged

2. **Kernel Optimization**: Implement profiling-gated optimizations targeting hard performance requirements
   - Phase A: Implement highest-priority optimization direction (determined by profiling data)
   - Phase B: Benchmark and validate optimization against per-shape per-rule targets
   - Phase C: If targets not met, implement second optimization direction
   - Phase D: Benchmark and validate combined optimizations
   - Phase E: Iterate until hard performance targets are met or routing fallback is necessary

3. **Routing and Policy Update**: Align Python/C++ routing with optimized kernel crossover points
   - Phase A: Determine new crossover point from benchmark data (shape where fused consistently beats split across all rules)
   - Phase B: Update `_FUSED_ELEM_THRESHOLD` in `tllm_linear_lite/quantize/__init__.py` if crossover shifted
   - Phase C: Verify C++ explicit API behavior unchanged
   - Phase D: Verify module-level routing unchanged

4. **Validation and Cleanup**: Full verification pass
   - Phase A: Run complete bit-exact correctness test suite
   - Phase B: Compare resource envelope against baseline snapshot
   - Phase C: Fix stale `__launch_bounds__` comments across 5 identified files
   - Phase D: Generate per-rule performance scorecards (default-routing view and explicit-kernel view)
   - Phase E: Run stress and multistream tests

Milestone 1 blocks Milestone 2 (profiling data required before optimization decisions). Milestone 2 blocks Milestone 3 (routing depends on optimized performance). Milestones 2 and 4 partially overlap (correctness validation runs alongside optimization iterations). Milestone 3 and Milestone 4 can proceed in parallel.

### Measurement Protocol

All benchmark measurements follow this protocol:
- **Dtype**: bf16 (hard acceptance gate); fp16 (no-regression sanity check only)
- **Layout**: SWIZZLED (primary, matches production); LINEAR (regression check only)
- **Warmup**: 20 iterations discarded
- **Repeat**: 100 iterations per measurement
- **Statistic**: median (robust to outliers); report p10/p90
- **Variance**: if p90/p10 spread > 15%, flag as noisy and increase to 500 reps
- **GPU state**: `cudaDeviceSynchronize` + 100ms pause between different shape measurements
- **Clock lock**: `nvidia-smi` lock clocks to base frequency during benchmarks
- **Regression gate**: fused/split < 0.97x (median, bf16, 100 reps) = confirmed real regression; 0.97-1.00x = acceptable variance

## Task Breakdown

Each task must include exactly one routing tag:
- `coding`: implemented by Claude
- `analyze`: executed via Codex (`/humanize:ask-codex`)

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|----------------------------|------------|
| task1 | Parameterize `tests/profile_fused_adaptive.py` to accept `--rule` argument instead of hardcoded `RULE_INT=1` | AC-1.1 | coding | - |
| task2 | Capture baseline resource snapshot: ptxas regs/spills per rule, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` per rule, record in `cc_fuse_docs/baseline_resource_snapshot.md` | AC-1.5 | coding | - |
| task3 | Run ncu profiling for 5 shapes x 3 kernels (MSE) + (14400, 6144) MAE; collect raw metrics | AC-1.2, AC-1.4 | coding | task1 |
| task4 | Run nsys timeline profiling to measure PDL gap and per-phase timing | AC-1.2 | coding | task1 |
| task5 | Run full timing benchmark matrix: (4096, 5120, 6144, 8192, 14400) x (MSE, MAE, ABS_MAX), record to `cc_fuse_docs/benchmark_all_rules.md` | AC-1.3 | coding | - |
| task6 | Analyze ncu data: fill analysis tables, identify top stall per shape, calculate L2 DRAM savings, determine compute vs memory bound, diagnose MAE regression root cause | AC-1.2, AC-1.4 | analyze | task3, task4 |
| task7 | Produce post-profiling decision table: per (shape, rule) recommend optimize/route-split/leave-unchanged; rank optimization directions by expected impact | AC-1.2 | analyze | task5, task6 |
| task8 | Implement highest-priority optimization direction (determined by task7 decision table) | AC-3, AC-4 | coding | task7 |
| task9 | Benchmark optimization #1: per-shape per-rule measurements following measurement protocol | AC-3, AC-4 | coding | task8 |
| task10 | Implement second optimization direction if task9 results do not yet meet all hard targets | AC-2, AC-3, AC-4 | coding | task9 |
| task11 | Benchmark optimization #2: full per-shape per-rule measurements | AC-2, AC-3, AC-4 | coding | task10 |
| task12 | Determine updated crossover point and adjust `_FUSED_ELEM_THRESHOLD` in `tllm_linear_lite/quantize/__init__.py` if needed | AC-8.1 | coding | task9 or task11 |
| task13 | Verify C++ explicit API behavior preserved (no silent routing changes) | AC-8.2 | coding | task8 |
| task14 | Verify module-level routing unchanged in `NVFP4DynamicLinear` | AC-8.3 | coding | task12 |
| task15 | Run full bit-exact correctness test suite (`test_fused_quantize.py`) | AC-5 | coding | task8 |
| task16 | Compare resource envelope (regs, spills, occupancy) against baseline snapshot from task2 | AC-6 | coding | task8 |
| task17 | Fix stale `__launch_bounds__` comments in 5 identified files | AC-7 | coding | - |
| task18 | Generate per-rule performance scorecards: default-routing view and explicit-kernel view | AC-4 | coding | task11 or task9 |
| task19 | Run stress test (1000 calls) and multistream test (2 streams x 50 calls) | AC-5 | coding | task8 |

## Claude-Codex Deliberation

### Agreements

- **Profiling-first approach is correct**: Both sides agree that optimization decisions must be gated by ncu/nsys profiling data, not theory. The kernel has a residency-sensitive spin barrier where premature changes risk correctness/deadlock.
- **Routing fallback is legitimate**: Where fused cannot beat split, routing to split is the correct outcome. The current Python threshold (30M elements) already implements this pattern.
- **Per-rule validation is necessary**: Adaptive rules (MSE/MAE/ABS_MAX) have different compute paths and register pressure. Single aggregate metrics hide rule-specific regressions like the MAE anomaly at (14400, 6144).
- **Resource and deadlock safety are first-class criteria**: The fused kernel's correctness depends on full-grid residency. Any optimization that changes register pressure or occupancy must be verified against the `cachedMaxActiveBlocks` gate.
- **Comment cleanup is required**: The stale `(512, 2)` references across 5 files are misleading and must be reconciled with the actual `(512, 3)` implementation.
- **Cooperative groups launch redesign is out of scope**: Too invasive for this optimization round and unclear benefit over the existing spin-wait barrier.
- **Module-level adaptive fused enablement is out of scope**: `NVFP4DynamicLinear` intentionally keeps adaptive on split; changing this requires separate end-to-end validation.

### Resolved Disagreements

- **AC hardness for below-threshold shapes**: Codex argued that shapes below the 30M routing threshold should not have hard fused performance requirements (since default routing sends them to split anyway). Claude initially agreed to soften these. User overrode: all draft targets are hard requirements on the fused kernel itself, regardless of routing. **Resolution**: Keep hard targets per user decision. The kernel must improve to meet targets OR routing must be updated to explicitly acknowledge the gap.

- **AC-4/5 aggressiveness (per-rule >= 1.05x / >= 1.00x for all)**: Codex argued these ignore documented rule-specific variance and would turn the plan into target-chasing. Claude proposed softening to >= 1.00x (no regression) with >= 1.05x directional. User overrode: hard requirements per draft. **Resolution**: Keep draft targets as hard gates. If profiling shows a rule fundamentally cannot meet the target at a shape, this is documented as a plan amendment requiring user sign-off, not silently accepted.

- **P0 MSE-only profiling insufficiency**: Codex correctly identified that MSE-only ncu profiling cannot diagnose the MAE regression at (14400, 6144). Claude revised to include MAE ncu profiling at that shape plus full timing matrix across all rules. **Resolution**: Accepted. AC-1 now requires MAE profiling at (14400, 6144) and full timing benchmark for all rules at near/above-threshold shapes.

- **Per-rule vs single routing threshold**: Codex raised the possibility of per-rule thresholds if rules diverge significantly. User chose single conservative threshold for simplicity. **Resolution**: Single threshold for all adaptive rules matching current code design. Per-rule thresholds considered only if future data shows > 10% divergence.

- **Noise margin language**: Codex required a numeric decision rule instead of "acceptable variance within noise margin." **Resolution**: Defined < 0.97x as confirmed regression requiring action; 0.97-1.00x as acceptable variance. Measurement protocol defined with 100 reps, median statistic, p10/p90 reporting.

- **Profile script parameterization**: Codex identified that `tests/profile_fused_adaptive.py` has `RULE_INT = 1` hardcoded, making multi-rule profiling impossible. **Resolution**: task1 parameterizes the script to accept `--rule` argument.

### Convergence Status

- Final Status: `converged`
- Rounds: 3 (Round 1: structural revision, Round 2: specification tightening, Round 3: confirmed convergence with no required changes)

## Pending User Decisions

- DEC-1: Performance targets are hard requirements
  - Claude Position: Soften to optimization directions with routing-only convergence acceptable
  - Codex Position: Below-threshold shapes should not require fused wins; per-rule targets too aggressive
  - Tradeoff Summary: Hard requirements may force invasive kernel changes or require plan amendments if profiling shows fundamental limits. Soft targets allow routing-only solutions.
  - Decision Status: **User chose: Hard requirements** — all draft targets (m<=128: >=0.90x or split, m=1024: >=0.85x, m=4096: >=1.05x, m=5120-6144: >=1.10x, m=8192: >=1.05x, m=14400: all rules >=1.00x) are mandatory gates.

- DEC-2: Single vs per-rule routing thresholds
  - Claude Position: Single conservative threshold (simpler, matches current code)
  - Codex Position: Data-driven decision after profiling
  - Tradeoff Summary: Single threshold is simpler but may route fused for a rule that loses at certain shapes. Per-rule is more precise but adds routing complexity.
  - Decision Status: **User chose: Single threshold** — one conservative threshold for all adaptive rules, matching current `_FUSED_ELEM_THRESHOLD` design.

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Profiling Infrastructure
- `tests/profile_fused_adaptive.py` — ncu/nsys profiling script, to be parameterized for rule selection
- `tests/test_fused_quantize.py --benchmark` — full benchmark suite
- `tests/test_fused_quantize.py --benchmark-near-threshold` — threshold boundary benchmarks
- `tests/measure_occupancy_overhead.py` — host-side overhead measurement
- Results recorded to `cc_fuse_docs/` directory

### Kernel Architecture Context
- B200: 148 SMs, 126.5 MB L2 cache, 7.68 TB/s peak DRAM bandwidth
- v2 kernel: `__launch_bounds__(512, 3)`, grid capped at `3 * 148 = 444` blocks
- Phase 1 loads: 128-bit float4 vectorized reads
- Phase 2 loads: 256-bit dual LDG.E.128 via inline PTX (`load_256bit`)
- Barrier: last-block retirement counter + atomicCAS spin-wait + `__threadfence`
- `__noinline__` on Phase 1 and Phase 2 functions forces register release at function boundary
- Register usage (ptxas, zero spill): NONE=40, MSE=63, MAE=64, ABS_MAX=60

### Three Routing Surfaces
1. **C++ explicit API** (`fp4_quantize_fused` / `invokeFusedPrologueQuantizationV2`): occupancy-gated, takes fused for any size when hardware supports it. This is the raw kernel API.
2. **Python default routing** (`resolve_quantize_path()` in `quantize/__init__.py`): threshold-gated (>= 30M elements), SM100+, supported rules/dtypes. This is the user-facing default.
3. **Module dispatch** (`NVFP4DynamicLinear._quantize_activation()`): static_6 uses fused (when eligible), adaptive always uses split. This is the production inference path.

--- Original Design Draft Start ---

# Fused Prologue Adaptive Kernel Optimization Plan

## 1. Current Status (Baseline)

**Hardware**: B200, 148 SMs, 126.5 MB L2, 7.68 TB/s peak DRAM BW
**Kernel**: `fused_prologue_quantize_v2`, `__launch_bounds__(512, 3)`
**Register usage** (ptxas -v, zero spill, `__noinline__` ensures regs = max(Phase1, Phase2)):

| Rule    | Regs | Occupancy    |
|---------|------|--------------|
| NONE    | 40   | 3 blocks/SM  |
| MSE     | 63   | 3 blocks/SM  |
| MAE     | 64   | 3 blocks/SM  |
| ABS_MAX | 60   | 3 blocks/SM  |

**Block/Grid sizing** (n=6144):
- block = min(n/16, 512) = **384**
- grid = min(m, 3 × 148) = min(m, **444**)

### 1.1 最新 Benchmark 数据

*以下数据由 `python tests/test_fused_quantize.py --benchmark` 于 2026-04-08 当天实测*

#### Static fused vs split (bf16, scaleRule=0):

| Shape         | Split(us) | Fused(us) | Speedup |
|---------------|-----------|-----------|---------|
| (1, 6144)     | 19.9      | 24.4      | 0.82x   |
| (128, 6144)   | 19.5      | 24.1      | 0.81x   |
| (1024, 6144)  | 19.8      | 25.9      | 0.76x   |
| (4096, 6144)  | 30.5      | 29.5      | 1.03x   |
| (14400, 6144) | 137.0     | 125.6     | 1.09x   |

#### Adaptive fused V2 vs split adaptive — representative shapes (bf16):

| Shape         | Elems  | Rule    | Split(us) | Fused(us) | Speedup |
|---------------|--------|---------|-----------|-----------|---------|
| (1, 6144)     | 6K     | MSE     | 19.8      | 24.2      | 0.82x   |
| (128, 6144)   | 786K   | MSE     | 19.5      | 24.3      | 0.80x   |
| (1024, 6144)  | 6.3M   | MSE     | 19.9      | 28.3      | 0.70x   |
| (4096, 6144)  | 25.2M  | MSE     | 38.7      | 39.7      | 0.97x   |
| (4096, 6144)  | 25.2M  | ABS_MAX | 36.6      | 39.6      | 0.93x   |
| (14400, 6144) | 88.5M  | MSE     | 155.4     | 146.2     | 1.06x   |
| (14400, 6144) | 88.5M  | MAE     | 186.0     | 195.3     | 0.95x   |
| (14400, 6144) | 88.5M  | ABS_MAX | 168.7     | 166.6     | 1.01x   |

#### Adaptive fused V2 vs split adaptive — near-threshold shapes (bf16):

| Shape         | Elems  | Rule    | Split(us) | Fused(us) | Speedup |
|---------------|--------|---------|-----------|-----------|---------|
| (4096, 6144)  | 25.2M  | MSE     | 48.9      | 47.8      | 1.02x   |
| (4096, 6144)  | 25.2M  | MAE     | 46.8      | 46.0      | 1.02x   |
| (4096, 6144)  | 25.2M  | ABS_MAX | 40.7      | 41.8      | 0.97x   |
| (5120, 6144)  | 31.5M  | MSE     | 52.9      | 49.8      | 1.06x   |
| (5120, 6144)  | 31.5M  | MAE     | 48.9      | 47.6      | 1.03x   |
| (6144, 6144)  | 37.7M  | MSE     | 59.1      | 56.0      | 1.06x   |
| (6144, 6144)  | 37.7M  | MAE     | 59.0      | 53.9      | 1.09x   |
| (8192, 6144)  | 50.3M  | MSE     | 83.7      | 78.7      | 1.06x   |
| (8192, 6144)  | 50.3M  | MAE     | 83.5      | 82.6      | 1.01x   |

### 1.2 Key Observations

1. **小 shape (m ≤ 1024)**: fused 固定输 0.70-0.82x，约 5-8us 固定开销。
2. **中 shape (m=4096, 25M)**: 两个 benchmark 函数给出不同结果：
   - Representative: 0.93-0.97x (fused 略输)
   - Near-threshold: 1.02x (fused 略赢)
   - 说明这个区间处于 noise margin 内，实测有波动。
3. **大 shape (m ≥ 5120)**: fused 基本胜出 1.01-1.09x。
4. **MAE rule 在 (14400,6144) 异常**: 0.95x (fused 输)，但 MSE 1.06x / ABS_MAX 1.01x。
   需要进一步 profile 理解 MAE 的 regression。
5. **与之前 benchmark 数据的差异**: 之前 (8192,6144) 显示 fused 0.90-0.93x (输)，
   现在变成 1.01-1.06x (赢)。可能因删除 V3 后编译产物不同，或系统状态差异。

### 1.3 当前核心问题

Fused 在小 shape 的劣势 (0.70-0.82x) 显著，中 shape 在 noise margin，
大 shape 已有一定优势。**优化重点应放在缩小小/中 shape 的差距**，
同时不 regress 大 shape 的收益。

---

## 2. Structural Analysis (理论层面)

### Fused vs Split 的结构性差异

**Split path** (两个独立 kernel，均使用 PDL):
- Kernel 1 (amax): grid=min(m, 592), block=768, ~5 regs, high occupancy
- Kernel 2 (quantize): grid=min(m, 740), block=384, ~40 regs + 8 spill, 3 blocks/SM
- 两 kernel 通过 PDL 衔接，GPU 端低延迟 transition

**Fused kernel** (单 kernel, Phase 1 + barrier + Phase 2):
- grid=min(m, 444), block=384, 63-64 regs, 3 blocks/SM
- Phase 1: amax reduction → grid-wide spin-wait barrier → Phase 2: quantization
- 所有 block 必须同时 resident (spin-wait 要求)

**已知结构性成本**:
- Grid cap: 444 vs split 的 592+740
- Phase 1 block size: 384 vs split amax 的 768
- Barrier: atomicCAS spin-wait + __threadfence + retirement counter

**已知结构性收益**:
- L2 data reuse: Phase 1 → Phase 2 无 kernel boundary，input data 留在 L2

**未知/需 profiling 验证的问题**:
- Barrier 实际耗时多少？stall 分布是什么样的？
- L2 reuse 的实际收益在各 shape 下有多大？
- Phase 2 是 compute bound 还是 memory bound？
- 3 blocks/SM 的 occupancy 是否足够？stalled_not_selected 比例如何？
- MAE 在 (14400,6144) 为什么 regression？

---

## 3. P0: ncu Profiling (必须先做)

### 3.1 目的

用 ncu profiling 数据回答 Section 2 的未知问题，**用数据而非理论来驱动优化方向**。

### 3.2 Profiling script

`tests/profile_fused_adaptive.py` (已创建)

Profile 的 kernel 组合:

| 标签                    | 对应 kernel                                |
|-------------------------|-------------------------------------------|
| `split_amax`            | `computeGlobalAmaxKernel`                 |
| `split_quant`           | `opt_quantize_with_block_size_adaptive`   |
| `fused`                 | `fused_prologue_quantize_v2`              |

Shapes: (128, 6144), (4096, 6144), (6144, 6144), (8192, 6144), (14400, 6144)

### 3.3 ncu 命令

```bash
ncu --metrics \
  sm__warps_active.avg.pct_of_peak_sustained_active,\
  sm__warps_active.avg.per_cycle_active,\
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
  l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
  lts__t_sectors_srcunit_tex_op_read.sum,\
  lts__t_sectors_srcunit_tex_op_read_hit_rate.pct,\
  dram__bytes_read.sum,\
  sm__sass_thread_inst_executed_op_local_ld.sum,\
  sm__sass_thread_inst_executed_op_local_st.sum,\
  sm__inst_executed_pipe_alu.sum,\
  sm__inst_executed_pipe_fma.sum,\
  smsp__warps_issue_stalled_long_scoreboard.avg.pct_of_peak,\
  smsp__warps_issue_stalled_wait.avg.pct_of_peak,\
  smsp__warps_issue_stalled_barrier.avg.pct_of_peak,\
  smsp__warps_issue_stalled_membar.avg.pct_of_peak,\
  smsp__warps_issue_stalled_not_selected.avg.pct_of_peak,\
  gpu__time_duration.sum \
  -- python tests/profile_fused_adaptive.py
```

nsys timeline (验证 PDL gap, kernel 时序):
```bash
nsys profile --trace=cuda,nvtx python tests/profile_fused_adaptive.py
```

### 3.4 分析模板

对每个 shape 填写:

```
Shape: (M, 6144), bf16, MSE
┌──────────────────────┬──────────────┬──────────────┬──────────────┐
│ Metric               │ split_amax   │ split_quant  │ fused        │
├──────────────────────┼──────────────┼──────────────┼──────────────┤
│ Duration (us)        │              │              │              │
│ Occupancy (%)        │              │              │              │
│ L2 hit rate (%)      │              │              │              │
│ DRAM read (MB)       │              │              │              │
│ Spill LD/ST          │              │              │              │
│ Stall: barrier (%)   │              │              │              │
│ Stall: scoreboard(%) │              │              │              │
│ Stall: wait (%)      │              │              │              │
│ Stall: membar (%)    │              │              │              │
│ Stall: not_sel (%)   │              │              │              │
│ ALU util (%)         │              │              │              │
└──────────────────────┴──────────────┴──────────────┴──────────────┘
Split total = split_amax + split_quant
Fused/Split ratio = fused / split_total
```

### 3.5 P0 输出

分析结果记录到 `cc_fuse_docs/ncu_adaptive_profile.md`，并在其中：
1. 对每个 shape 填写上述表格
2. 标注出每个 shape 下 fused 的 **top stall reason**
3. 计算 L2 reuse 的实际 DRAM saving
4. 判定 fused Phase 2 是 compute bound 还是 memory bound
5. 解释 MAE (14400,6144) 的 regression 原因
6. **基于数据推导出具体的优化方向和预期收益**

---

## 4. Candidate Optimization Directions (待 P0 数据验证)

以下列出已识别的潜在优化方向。**哪些值得做、优先级如何、全部由 P0 的 profiling 数据决定**。

### Direction A: 提升占用率 (3 → 4 blocks/SM)

Grid cap 从 444 → 592 (+33%)。

方法:
- A1: `__launch_bounds__` 调整 (如 `(384, 4)`)，换取更多 spill 来压低 register count
- A2: Shared memory staging (r=6 结果暂存 smem，减少 live registers)
- A3: Kernel params 打包到 shared memory，减少 parameter register 压力

**P0 判定条件**: 如果 `stalled_not_selected` 低，说明 warp 调度不是瓶颈，
提升 occupancy 帮助有限。如果 Phase 2 是 memory bound 而非 compute bound，
更多 warp 可以 hide memory latency。

### Direction B: 减少 barrier 开销

方法:
- B1: Spin-wait 用 `__nanosleep` + `__ldg` 替代 `atomicCAS`
- B2: Cooperative groups `grid.sync()` 替代手写 barrier
- B3: Memory ordering 优化 (`ld.acquire` / `st.release`)

**P0 判定条件**: `stalled_barrier` + `stalled_wait` + `stalled_membar` 的占比。
如果三者加起来 < 5%，barrier 不是瓶颈，不值得优化。

### Direction C: 改善 L2 reuse

方法:
- C1: `cudaAccessPolicyWindow` 将 input tensor 设为 L2 persistent
- C2: Phase 1 的 blockMaxBuf 用 streaming store (`st.global.cs`)
- C3: Last-block reduction 用 streaming load (`ld.global.cg`)

**P0 判定条件**: 对比 fused 和 split_quant 的 L2 hit rate 和 DRAM read。
如果 fused 已经有很高的 L2 hit rate，C 方向收益小。
如果大 shape 的 L2 hit rate 很低但 DRAM read 显著少于 split，说明 L2 reuse 有效但部分失效。

### Direction D: Phase 1 计算优化

方法:
- D1: 向量化 `__habs2` / `__hmax2` 替代逐元素 float 转换
- D2: 256-bit load (load_256bit) 替代 128-bit (float4)
- D3: Warp-level reduction 替代 block-level (减少 __syncthreads)

**P0 判定条件**: 如果 fused kernel 时间中 Phase 1 占比很小 (< 20%)，D 方向意义不大。
需要 nsys timeline 或 NVTX 子区间来判断 Phase 1 vs Phase 2 的时间比例。

### Direction E: Phase 2 adaptive 计算优化

方法:
- E1: r=4 early-exit (当 vecMax 明显在 r=4 范围内时跳过 r=6)
- E2: FMA 替代分步 multiply-add 做 error 累加
- E3: 减少 SF layout 计算开销 (cvt_quant_get_sf_out_offset 简化)

**P0 判定条件**: 如果 ALU utilization 高 (compute bound)，减少计算量直接有效。
如果 memory bound，计算优化帮助有限。

### Direction F: 小 shape 专用快速路径

小 shape (m ≤ 128) 的特征是 grid 很小 (≤128 blocks)，Phase 1 和 Phase 2 的数据量都极少，
性能完全被固定开销主导。

方法:
- F1: 小 shape 用 single-block Phase 1 (只用 1 个 block 做 amax，无需 grid-wide barrier)
- F2: 小 shape 用 warp-level reduction 替代 block-level + grid-level 两级 reduction
- F3: 小 shape 直接 fallback 到 split path (threshold 调低)

**P0 判定条件**: 如果小 shape 的 stall 几乎全在 barrier，且 Phase 1 计算时间极短，
说明问题在 barrier 而非计算。F1/F2 直接消除 barrier，F3 是 zero-effort fallback。

### Direction G: 其他 P0 可能揭示的方向

P0 的 profiling 数据可能揭示以上未覆盖的瓶颈，例如:
- L1 cache thrashing / bank conflict
- Warp divergence in adaptive path
- Instruction cache miss (kernel 太大)
- Register bank conflict
- 其他 stall 原因

这些需要看到具体数据后才能判断。计划保持开放，P0 之后补充新的方向。

---

## 5. Execution Plan

```
P0: ncu Profiling + 分析 (2-3h)
 ├─ 运行 ncu profile (5 shapes × 3 kernels)
 ├─ 运行 nsys timeline
 ├─ 填写分析表格，写入 cc_fuse_docs/ncu_adaptive_profile.md
 ├─ 识别每个 shape 的 top bottleneck
 └─ 基于数据确定优化方向和优先级 → 更新本文档

后续步骤由 P0 结果决定，预期路径举例:

路径 1: 如果 barrier 是主要瓶颈 (小 shape stalled_barrier > 15%)
 → 优先做 Direction B (barrier 优化) + Direction F (小 shape 快速路径)
 → 然后做 Direction A (occupancy) 如果 stalled_not_selected 也显著

路径 2: 如果 memory latency 是主要瓶颈 (stalled_long_scoreboard > 30%)
 → 优先做 Direction A (occupancy, 更多 warp hide latency)
 → 然后做 Direction C (L2 优化) 提高 hit rate

路径 3: 如果 compute 是主要瓶颈 (ALU util > 60%)
 → 优先做 Direction E (Phase 2 计算优化)
 → occupancy 提升帮助有限

路径 4: 如果 L2 miss 是大 shape regression 的原因
 → 优先做 Direction C (L2 persistence hint)
 → 同时验证小 shape 的 L2 hit rate 是否已经接近 100%
```

---

## 6. Profiling Infrastructure

### 6.1 Profiling script

`tests/profile_fused_adaptive.py` — 覆盖 5 个 shape，MSE rule，bf16，带 NVTX 标记。

### 6.2 Benchmark script

`python tests/test_fused_quantize.py --benchmark` — 完整 benchmark。
`python tests/test_fused_quantize.py --benchmark-near-threshold` — threshold 附近细粒度。

每次优化后跑完整 benchmark，结果记录到 `cc_fuse_docs/` 下。

### 6.3 Success criteria

| Shape range    | Current speedup    | Target              |
|----------------|--------------------|---------------------|
| m ≤ 128        | 0.80-0.82x         | ≥ 0.90x 或明确 fallback split |
| m = 1024       | 0.70x              | ≥ 0.85x             |
| m = 4096       | 0.93-1.02x (noisy) | ≥ 1.05x             |
| m = 5120-6144  | 1.02-1.09x         | ≥ 1.10x             |
| m = 8192       | 1.01-1.06x         | 维持 ≥ 1.05x        |
| m = 14400      | 0.95-1.06x (rule依赖) | 所有 rule ≥ 1.00x |

--- Original Design Draft End ---
