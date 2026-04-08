# Fused Prologue + FP4 Quantization v2: Adaptive Support via (512, 2)

## Goal Description

Fuse amax prologue + FP4 quantize for **all** scale rules (static\_6 + adaptive MSE/MAE/ABS\_MAX) by adding a v2 fused kernel with `__launch_bounds__(512, 2)`, providing 64 regs/thread — enough to eliminate register spill for adaptive quantization. V1 with `(512, 4)` is retained for static\_6 (higher occupancy). On SM100+, no split fallback is needed.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

### Support Matrix

- Rules: NONE(0), MSE(1), MAE(2), ABS\_MAX(3)
- Dtypes: fp16, bf16
- SF layouts: SWIZZLED (primary), LINEAR (coverage)
- Representative shapes: (1,6144), (128,6144), (1024,6144), (4096,6144), (14400,6144)

### C++ Op Layer

- AC-1: Bit-exact correctness — fused v2 output (FP4 packed + SF) matches split-path output for each (rule, dtype, SWIZZLED, representative shape) combination. LINEAR layout confirmed bit-exact for at least one shape per rule/dtype. Bit-exact reference is the current split implementation (`opt_quantize_with_block_size_adaptive` which uses `cvt_warp_fp16_to_fp4_adaptive` — the same Phase 2 function fused v2 will use).
  - Positive Tests (expected to PASS):
    - `test_bitexact_adaptive_fused[rule x shape x dtype]`: fused v2 FP4+SF == split for all matrix entries
    - `test_bitexact_adaptive_fused_linear[rule x dtype]`: LINEAR layout bit-exact on (4096,6144)
  - Negative Tests (expected to FAIL):
    - `test_corrupted_global_scale_produces_different_output`: altered global\_scale yields different FP4 output
    - `test_different_quant_range_produces_different_sf`: wrong quant\_range yields different SF

- AC-2: V2 static\_6 matches V1 — v2 with Rule=NONE produces bit-exact output vs v1 on same input.
  - Positive Tests:
    - `test_v2_static6_matches_v1[shape x dtype]`: v2 NONE == v1 on all representative shapes
  - Negative Tests:
    - `test_v2_static6_different_quantrange`: v2 NONE with different quantRange differs from v1

- AC-3: Amax/global\_scale precision — fused v2 amax matches `cuda_prologue` reference within float32 ULP for representative shapes and all rules.
  - Positive Tests:
    - `test_adaptive_amax_precision[rule x dtype]`: amax matches within 1 ULP
    - `test_zero_input_eps_clamp_adaptive`: zero input → amax == eps
  - Negative Tests:
    - `test_zero_input_amax_not_zero`: zero input → amax is eps, not 0.0

- AC-4: No deadlock — 1000+ consecutive calls without hang across all shapes and all rules. Deadlock safety basis: grid ≤ numSMs × 2, `__launch_bounds__(512, 2)` guarantees ≥ 2 CTAs/SM resident → all CTAs in grid are resident → spin-wait is safe.
  - Positive Tests:
    - `test_adaptive_fused_stress[rule]`: 1000 calls across all shapes, no timeout
    - `test_stress_all_shapes_adaptive`: all shapes × all rules, 1000 total calls
  - Negative Tests:
    - `test_pre_sm100_returns_false`: v2 returns false on pre-SM100 (no launch, no deadlock risk)

### Python Routing Layer

- AC-5: Dispatch routing — `resolve_quantize_path` routes adaptive rules to "fused" when tensor ≥ threshold and SM100+. `query_actual_route` returns "fused" or "fallback" (binary).
  - Positive Tests:
    - `test_adaptive_dispatch_routing_fused[rule x large_shape]`: large adaptive → "fused"
    - `test_static6_dispatch_routing_fused[large_shape]`: large static\_6 → "fused"
  - Negative Tests:
    - `test_small_tensor_routes_split[rule]`: small tensor → "split"
    - `test_explicit_global_scale_routes_split`: explicit global\_scale → "split"
    - `test_pre_sm100_routes_split[rule]`: pre-SM100 → "split"

### NVFP4DynamicLinear Layer

- AC-6: Fused activation for adaptive — `_quantize_activation` uses fused path for all scale rules when SM100+ and tensor ≥ threshold.
  - Positive Tests:
    - `test_nvfp4_dynamic_linear_adaptive_fused[rule]`: adaptive + large + SM100+ → fused path, correct output
  - Negative Tests:
    - `test_nvfp4_dynamic_linear_small_split[rule]`: small tensor → split path

### Pre-SM100 Fallback

- AC-7: Pre-SM100 graceful fallback — v2 returns false on pre-SM100, existing split path produces correct results for all configs. Unsupported-config fallback (sfVecSize != 16, sfUseUE8M0) is preserved on all architectures.
  - Positive Tests:
    - `test_v2_fallback_on_pre_sm100`: v2 returns false, fallback correct
    - `test_unsupported_config_fallback_sm100`: sfVecSize != 16 or sfUseUE8M0 → split fallback even on SM100+
  - Negative Tests:
    - `test_no_crash_pre_sm100`: no crash or hang on unsupported arch

### Multi-stream

- AC-8: Workspace isolation — concurrent fused v2 on different streams produce correct independent results. Existing workspace cache (keyed by device+stream) reused for v2.
  - Positive Tests:
    - `test_adaptive_multistream[rule]`: two streams with different inputs → correct independent results
  - Negative Tests:
    - `test_multistream_no_workspace_aliasing`: different streams use different workspace buffers

### Performance

- AC-9: Benchmark evidence — fused v2 adaptive meets or beats split adaptive in throughput on shapes ≥ 30M elements (trend, not hard gate). V2 static\_6 within 10% of v1 static\_6 (informational; v1 remains primary for static\_6). Register spill documented via compiler output (`ptxas -v`).
  - Positive Tests:
    - `benchmark_fused_adaptive`: benchmark data recorded for all rules on representative shapes
    - `benchmark_v2_vs_v1_static`: v2 static\_6 vs v1 static\_6 comparison
    - `ptxas_register_report`: register count and spill status for all v2 instantiations (half/bf16 × 4 rules)
  - Negative Tests:
    - If v2 adaptive is slower than split on target shapes, document and investigate

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)

Full implementation of v2 kernel for all 4 rules × 2 dtypes × 2 layouts, v1-preferred dispatch for static\_6 with v2 fallback, complete test matrix covering AC-1 through AC-9, benchmark evidence, threshold tuning for v2, and updated Python docstrings/comments reflecting the new adaptive fused capability.

### Lower Bound (Minimum Acceptable Scope)

V2 kernel + launcher + dispatch working for all adaptive rules with fp16/bf16 and SWIZZLED layout, bit-exact tests passing (AC-1, AC-2, AC-3), stress test passing (AC-4), basic routing tests (AC-5), and benchmark data recorded (AC-9).

### Allowed Choices

- Can use: same `cvt_warp_fp16_to_fp4_adaptive` (16-elts/thread) function for Phase 2 adaptive path; same workspace structure as v1
- Can use: `cudaOccupancyMaxActiveBlocksPerMultiprocessor` as debug assertion (not runtime gate) since `__launch_bounds__(512, 2)` guarantees register budget
- Cannot use: CLC `try_cancel` or `griddepcontrol.wait` for inter-kernel dependency — this is a single fused kernel
- Cannot use: split fallback on SM100+ for eligible configs — v2 must always succeed for adaptive rules
- Must preserve: unsupported-config fallback for sfVecSize != 16 and sfUseUE8M0 on all architectures
- Must preserve: `testMaxActiveBlocks` forced-fallback mechanism — when set, must bypass both v1 and v2 fused paths (not silently reroute static\_6 from v1 to v2)

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

**V2 kernel design** — identical structure to v1 but with two key differences:

1. `__launch_bounds__(512, 2)` instead of `(512, 4)` → 64 regs/thread budget (vs 32)
2. `AdaptiveScaleRule Rule` template parameter instead of `bool UE8M0_SF`

```
Phase 1: grid-stride amax reduction (identical to v1)
  for (rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
    vectorized load → fabsf → threadMax
  blockReduceMaxV2 → blockMaxBuf[blockIdx.x]

Barrier: atomic ticket + spin-wait (identical to v1)
  Safe because grid ≤ numSMs × 2, all CTAs resident with (512, 2)

Phase 2: grid-stride quantize with compile-time rule dispatch
  if constexpr (Rule == NONE)
    → cvt_warp_fp16_to_fp4_impl_opt (same as v1)
  else
    → cvt_warp_fp16_to_fp4_adaptive (16-elts/thread)
```

**Key implementation detail**: `cvt_warp_fp16_to_fp4_adaptive` has `static_assert(Rule != NONE)`, so the `if constexpr` dispatch is mandatory — the adaptive function cannot be instantiated with `Rule::NONE`. The `Rule == NONE` branch must call `cvt_warp_fp16_to_fp4_impl_opt` instead.

**Register pressure with (512, 2)**:

| Phase | Est. regs | Budget (64) | Fits? |
|---|---|---|---|
| Phase 1 (amax) | ~15-20 | 64 | Yes |
| Barrier | ~5 | 64 | Yes |
| Phase 2 static\_6 | ~32 | 64 | Yes |
| Phase 2 adaptive | ~40-45 | 64 | Yes, ~19 margin |

Phase 1 registers dead by Phase 2 → compiler reuses. Combined peak: ~45 (adaptive), ~35 (static). Both within 64-reg budget. Zero spill expected (to be verified with `ptxas -v` in task3).

**Occupancy comparison**:

| Config | Threads/SM | Regs/thread budget | Grid cap | Spin-wait safe? |
|---|---|---|---|---|
| V1 (512, 4) | 2048 | 32 | numSMs × 4 | Yes (with occupancy gate) |
| V2 (512, 2) | 1024 | 64 | numSMs × 2 | Yes (guaranteed by launch\_bounds) |

**Dispatch flow on SM100+**:

```
configEligible = (sfVecSize == 16) && (!sfUseUE8M0)

scaleRule == 0 (static_6):
  → Try v1 (512,4) first [higher occupancy]
  → If v1 occupancy gate fails → v2 (512,2) with Rule=NONE [always succeeds]

scaleRule != 0 (adaptive):
  → Validate scaleRule ∈ {1, 2, 3} (reject unknown values)
  → v2 (512,2) with corresponding Rule [always succeeds]

Pre-SM100:
  → Split fallback (existing code, unchanged)
```

**Grid structure**: Fused v2 uses 1D grid-stride (same as fused v1), NOT the 2D grid used by the standalone `opt_quantize_with_block_size_adaptive_v2` kernel. This keeps the barrier logic, workspace sizing, and deadlock reasoning identical to v1.

**Quant range handling**: Python layer selects the correct quant\_range before calling the fused op — adaptive uses `_FOUROVERSIX_QUANT_RANGE` (1536.0), static uses `_TLLM_QUANT_RANGE` (2688.0). The fused kernel receives `quantRange` as a parameter (same as v1).

### Relevant References

- `quantize/quantization.cuh` — existing v1 fused kernel (`fused_prologue_quantize_v1`, line ~1520), `AdaptiveScaleRule` enum (line ~936), `cvt_warp_fp16_to_fp4_adaptive` (line ~1089, 16-elts/thread, ~21 regs peak), `cvt_warp_fp16_to_fp4_impl_opt` (line ~754, static\_6 quantize)
- `quantize/quantization.cu` — existing v1 launcher `invokeFusedPrologueQuantization` with occupancy gate (line ~490)
- `quantize/quantization.h` — header declarations
- `quantize/fp4_quantize_op.cu` — C++ op dispatch `fp4_quantize_fused` (line ~413), `configEligible` check (line ~431, currently requires `scaleRule == 0`), `TRY_FUSED_LAUNCH` macro (line ~520), workspace cache (line ~477)
- `tllm_linear_lite/quantize/__init__.py` — Python routing `resolve_quantize_path` (line ~74, currently requires `scale_rule == "static_6"`), `fp4_quantize_with_amax` (line ~188, currently static\_6 only), `_FUSED_ELEM_THRESHOLD` (line ~71, 30M elements), `_SCALE_RULE_MAP` (line ~55, `static_4` maps to 0)
- `tllm_linear_lite/nvfp4_linear.py` — `NVFP4DynamicLinear._quantize_activation` (line ~361, fused only for `static_6`)
- `tests/test_fused_quantize.py` — existing test patterns

## Dependencies and Sequence

### Milestones

1. **Kernel + Launcher**: Add v2 kernel and launcher
   - Phase A: Add `fused_prologue_quantize_v2` kernel template to `quantization.cuh`
   - Phase B: Add `invokeFusedPrologueQuantizationV2` launcher to `quantization.cu` with template instantiations
   - Phase C: Add header declaration to `quantization.h`

2. **C++ Op Dispatch**: Update `fp4_quantize_fused` in `fp4_quantize_op.cu`
   - Phase A: Widen `configEligible` — remove `scaleRule == 0` guard (keep sfVecSize and sfUseUE8M0 guards)
   - Phase B: Add `TRY_FUSED_V2_LAUNCH` macro with `scaleRule` validation (reject unknown values before dispatch)
   - Phase C: Update dispatch: static\_6 → v1 first, v2 NONE fallback; adaptive → v2 with Rule
   - Phase D: Ensure `testMaxActiveBlocks` forced-fallback bypasses both v1 and v2 fused paths
   - Depends on: Milestone 1

3. **Python API**: Update routing and public functions
   - Phase A: `resolve_quantize_path` — allow adaptive rules for fused path
   - Phase B: `fp4_quantize_with_amax` — accept all scale rules
   - Phase C: `fp4_quantize` — fused routing for adaptive (pass correct quant\_range)
   - Phase D: `NVFP4DynamicLinear._quantize_activation` — fused for adaptive when eligible
   - Phase E: Update docstrings/comments that state adaptive is never fused
   - Depends on: Milestone 2

4. **Testing**: Implement test matrix
   - Phase A: AC-1, AC-2, AC-3 correctness tests
   - Phase B: AC-4 stress/deadlock tests
   - Phase C: AC-5 routing tests (update existing tests that assert adaptive → split to now assert adaptive → fused on SM100+)
   - Phase D: AC-6 NVFP4DynamicLinear tests
   - Phase E: AC-7, AC-8 fallback and multi-stream tests (include unsupported-config fallback on SM100+)
   - Depends on: Milestone 3

5. **Benchmarks + Threshold**: Performance validation
   - Phase A: Benchmark fused v2 adaptive vs split adaptive
   - Phase B: Benchmark v2 static\_6 vs v1 static\_6
   - Phase C: Re-measure `_FUSED_ELEM_THRESHOLD` for v2 (may need separate static/adaptive thresholds)
   - Phase D: Record results in `cc_fuse_docs/benchmark_results_v2.txt`
   - Depends on: Milestone 4

## Task Breakdown

Each task must include exactly one routing tag:
- `coding`: implemented by Claude
- `analyze`: executed via Codex (`/humanize:ask-codex`)

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|----------------------------|------------|
| task1 | Add `fused_prologue_quantize_v2` kernel with `__launch_bounds__(512, 2)` and `AdaptiveScaleRule` dispatch to `quantization.cuh`. Phase 2 uses `if constexpr (Rule == NONE)` to dispatch `cvt_warp_fp16_to_fp4_impl_opt` for static\_6 and `cvt_warp_fp16_to_fp4_adaptive` for adaptive. 1D grid-stride, grid ≤ numSMs × 2. | AC-1, AC-2 | coding | - |
| task2 | Add `invokeFusedPrologueQuantizationV2` launcher + template instantiations (4 rules × 2 dtypes × 2 layouts) to `quantization.cu` and declaration to `quantization.h`. Launcher caps grid at numSMs × 2, uses occupancy query as debug assertion. | AC-1, AC-2 | coding | task1 |
| task3 | Verify v2 register usage with `ptxas -v` — confirm ≤ 64 regs and zero spill for all instantiations (half and bf16). Document results. | AC-9 | analyze | task2 |
| task4 | Update `fp4_quantize_fused` dispatch in `fp4_quantize_op.cu`: widen `configEligible` (remove `scaleRule == 0`), add `scaleRule` input validation (reject values outside {0,1,2,3}), add `TRY_FUSED_V2_LAUNCH` macro, cascade static\_6 v1→v2, ensure `testMaxActiveBlocks` forced-fallback bypasses both v1 and v2. | AC-1, AC-5 | coding | task2 |
| task5 | Add `test_v2_static6_matches_v1` — validate v2 NONE == v1 before proceeding | AC-2 | coding | task4 |
| task6 | Add bit-exact adaptive fused tests for all rules/shapes/dtypes (SWIZZLED primary, LINEAR coverage) | AC-1 | coding | task4 |
| task7 | Add amax precision tests for adaptive rules | AC-3 | coding | task4 |
| task8 | Update `resolve_quantize_path` to allow adaptive rules for fused path; update docstrings | AC-5 | coding | task4 |
| task9 | Update `fp4_quantize_with_amax` to accept all scale rules (with correct quant\_range selection); update docstrings | AC-5, AC-6 | coding | task8 |
| task10 | Update `fp4_quantize` fused routing for adaptive (pass `_FOUROVERSIX_QUANT_RANGE` for adaptive rules) | AC-5 | coding | task8 |
| task11 | Update `NVFP4DynamicLinear._quantize_activation` for fused adaptive | AC-6 | coding | task9 |
| task12 | Update existing tests that assert adaptive → split fallback (they should now assert fused on SM100+); update `testMaxActiveBlocks` forced-fallback tests to cover v2 bypass | AC-5, AC-7 | coding | task8 |
| task13 | Add stress/no-deadlock tests for adaptive fused | AC-4 | coding | task6 |
| task14 | Add multi-stream tests for adaptive fused | AC-8 | coding | task6 |
| task15 | Add pre-SM100 fallback tests for v2 and unsupported-config fallback tests on SM100+ | AC-7 | coding | task4 |
| task16 | Benchmark fused v2 adaptive vs split adaptive, v2 static\_6 vs v1 | AC-9 | coding | task13 |
| task17 | Re-measure `_FUSED_ELEM_THRESHOLD` for v2 (evaluate whether separate static/adaptive thresholds are needed), record results | AC-9 | analyze | task16 |

## Claude-Codex Deliberation

### Agreements

- Keeping v1 (512,4) as primary for static\_6 and using v2 (512,2) for adaptive is the right approach — limits regression risk for existing fast path
- Reusing the same two-phase amax → barrier → quantize structure is reasonable and proven
- Pre-SM100 split fallback is the correct architectural boundary
- Skipping CLC `try_cancel` is reasonable — work distribution is regular, grid-stride is simpler
- `cvt_warp_fp16_to_fp4_adaptive` (16-elts/thread) is the correct Phase 2 implementation for adaptive
- Workspace cache (keyed by device+stream) can be reused for v2
- Widening `configEligible` from `scaleRule == 0` to all rules is directionally correct (second Codex agreed)
- Keeping the public route flag binary (fused vs fallback) is reasonable — v1/v2 distinction is internal
- Updating Python routing and `NVFP4DynamicLinear` is necessary and consistent with current wrappers
- The `if constexpr (Rule == NONE)` dispatch is the right design to avoid `static_assert` in `cvt_warp_fp16_to_fp4_adaptive`

### Resolved Disagreements

- **Runtime occupancy gate for v2**: First Codex recommended keeping `cudaOccupancyMaxActiveBlocksPerMultiprocessor` as a runtime gate. Second Codex reiterated this is "safety-critical." Resolution: `__launch_bounds__(512, 2)` guarantees the compiler uses ≤ 64 regs/thread, and this kernel uses negligible shared memory, so 2 CTAs/SM is guaranteed. Keep as a debug assertion that triggers a fatal error if violated (should never fire), not as a runtime fallback gate. No split fallback on SM100+ for eligible configs.

- **"Zero spill" as hard requirement**: Both Codex passes noted this should be verified, not assumed. Resolution: verify with `ptxas -v` per instantiation (task3). If spill occurs, investigate — 64-reg budget with ~45 actual usage should not spill. The plan treats zero spill as a verification item, not a guaranteed fact.

- **CLC design**: Original draft proposed grid=numSMs persistent kernel with CLC label. Through user discussion, clarified that CLC `try_cancel` is not needed. The real solution is simply `__launch_bounds__(512, 2)` with grid capped at numSMs×2 — same pattern as v1 but lower occupancy to accommodate adaptive register pressure.

- **Route flag encoding**: First Codex suggested keeping `amaxScale[2]` binary. Resolution: keep binary (1.0 = any fused path taken, 0.0 = fallback). V1/v2 distinction is internal dispatch detail, not exposed. Second Codex accepted this but suggested a test-only way to distinguish v1/v2 internally — accepted as optional improvement.

- **Kernel naming**: First Codex noted `v2` is ambiguous (repo has `opt_quantize_with_block_size_adaptive_v2`). Resolution: use `fused_prologue_quantize_v2` — the `fused_prologue_` prefix distinguishes it.

- **1D vs 2D grid**: First Codex raised concern about grid structure mismatch. Resolution: fused v2 uses 1D grid-stride (same as fused v1), not the 2D grid of standalone `opt_quantize_with_block_size_adaptive_v2`. Barrier, workspace, and deadlock reasoning are identical to v1.

- **scaleRule validation in C++**: Second Codex identified that the standalone dispatch switch has no `default` case. Resolution: add explicit scaleRule validation in the fused dispatch (reject unknown values) before widening `configEligible`.

- **testMaxActiveBlocks bypass scope**: Second Codex identified that if static\_6 cascades from v1 to v2, forced fallback via `testMaxActiveBlocks=1` must bypass BOTH fused paths, not silently reroute. Resolution: accepted — task4 ensures forced fallback bypasses all fused paths.

- **Existing test updates**: Second Codex noted existing tests explicitly assert adaptive → split; these need updating. Resolution: task12 refined to explicitly update these tests to assert fused on SM100+.

### Convergence Status

- Convergence rounds: 1 (second Codex pass)
- Final Status: `converged`
- All REQUIRED\_CHANGES from second Codex were refinements incorporated into the plan (scaleRule validation, testMaxActiveBlocks bypass, test updates, ptxas verification)
- No high-impact DISAGREE items remain after resolution

## Pending User Decisions

- DEC-1: Fused element threshold for adaptive v2
  - Claude Position: Start with same `_FUSED_ELEM_THRESHOLD = 30M` as v1, re-measure in task17
  - Codex Position: Separate static/adaptive thresholds may be needed since v2 has 2× fewer threads/SM
  - Tradeoff Summary: Single threshold is simpler; per-rule thresholds are more defensible performance-wise. The current 30M is based on static fused measurements, not adaptive.
  - Decision Status: Use 30M initially, tune after benchmarks (task17)

## Implementation Notes

### Code Style Requirements

- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Key Design Rationale

**Why (512, 2) and not (512, 1)?**

`__launch_bounds__(512, 1)` gives 128 regs/thread — far more than needed. The excess budget is wasted as reduced occupancy (512 threads/SM vs 1024). `(512, 2)` provides 64 regs/thread — still 19 regs of margin over adaptive peak (~45) — while doubling threads/SM for better memory bandwidth utilization.

**Why not CLC `try_cancel`?**

CLC `try_cancel` provides dynamic load balancing by stealing work from unstarted CTAs. However:
- This kernel's work is regular (all rows same width) — no load imbalance to balance
- Grid-stride with fixed CTA count is simpler and preserves L2 affinity (same CTA processes same rows in Phase 1 and Phase 2)
- CLC `try_cancel` would complicate Phase 2 work distribution (all grid CTAs consumed in Phase 1)

The core insight is that the only blocker for adaptive fusion was register pressure, not work distribution. `(512, 2)` solves the register pressure directly.

**Why no split fallback on SM100+?**

With `__launch_bounds__(512, 2)` and grid ≤ numSMs × 2:
- Register budget: 64 regs/thread guaranteed by compiler
- Shared memory: negligible (one `bool isLastBlock`)
- Grid residency: 2 CTAs/SM × numSMs ≥ grid → all CTAs resident
- Spin-wait safety: guaranteed by full-grid residency

There is no configuration where v2 fails on SM100+, so split fallback is unnecessary.

**Why `cvt_warp_fp16_to_fp4_adaptive` (v1, 16-elts/thread) and not `cvt_warp_fp16_to_fp4_adaptive_v2` (8-elts/thread)?**

The fused kernel's Phase 2 processes 16 elements per thread (uint64\_t output), matching the v1 fused static\_6 path. Using the v1 adaptive function (16-elts/thread) keeps the kernel structure consistent and matches the current split reference path (`opt_quantize_with_block_size_adaptive`), enabling bit-exact comparison.

### Additional Notes

- `static_4` maps to `scaleRule=0` in `_SCALE_RULE_MAP` (same as `static_6`), so it follows the static\_6 dispatch path. No special handling needed.
- The in-progress modification to `quantization.cuh` (refactoring v1 Phase 1 amax loop to use `PackedVec_Opt<Type>` / `load_256bit` for L2 reuse) should be incorporated into the v2 kernel's Phase 1 as well.

---

## Original Design Draft

The original draft (`fuse_prologue_quant_plan_v2_clc.md`) proposed a "persistent kernel (CLC)" approach with `grid = numSMs` and `__launch_bounds__(512, 1)`. Through design discussion, this was revised to `__launch_bounds__(512, 2)` with `grid = min(numBlocksForM, numSMs × 2)` — a simpler design that achieves the same goal (adaptive fusion) without CLC, with better occupancy (1024 vs 512 threads/SM), and with the same spin-wait safety guarantee.

--- Original Design Draft Start ---

# Fused Prologue + FP4 Quantization v2: Adaptive Support via (512, 2)

## Goal Description

Fuse amax prologue + FP4 quantize for **all** scale rules (static\_6 + adaptive MSE/MAE/ABS\_MAX) by adding a v2 fused kernel with `__launch_bounds__(512, 2)`, providing 64 regs/thread — enough to eliminate register spill for adaptive quantization. V1 with `(512, 4)` is retained for static\_6 (higher occupancy). On SM100+, no split fallback is needed.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

### Support Matrix

- Rules: NONE(0), MSE(1), MAE(2), ABS\_MAX(3)
- Dtypes: fp16, bf16
- SF layouts: SWIZZLED (primary), LINEAR (coverage)
- Representative shapes: (1,6144), (128,6144), (1024,6144), (4096,6144), (14400,6144)

### C++ Op Layer

- AC-1: Bit-exact correctness — fused v2 output (FP4 packed + SF) matches split-path output for each (rule, dtype, SWIZZLED, representative shape) combination. LINEAR layout confirmed bit-exact for at least one shape per rule/dtype.
  - Positive Tests (expected to PASS):
    - `test_bitexact_adaptive_fused[rule x shape x dtype]`: fused v2 FP4+SF == split for all matrix entries
    - `test_bitexact_adaptive_fused_linear[rule x dtype]`: LINEAR layout bit-exact on (4096,6144)
  - Negative Tests (expected to FAIL):
    - `test_corrupted_global_scale_produces_different_output`: altered global\_scale yields different FP4 output
    - `test_different_quant_range_produces_different_sf`: wrong quant\_range yields different SF

- AC-2: V2 static\_6 matches V1 — v2 with Rule=NONE produces bit-exact output vs v1 on same input.
  - Positive Tests:
    - `test_v2_static6_matches_v1[shape x dtype]`: v2 NONE == v1 on all representative shapes
  - Negative Tests:
    - `test_v2_static6_different_quantrange`: v2 NONE with different quantRange differs from v1

- AC-3: Amax/global\_scale precision — fused v2 amax matches `cuda_prologue` reference within float32 ULP for representative shapes and all rules.
  - Positive Tests:
    - `test_adaptive_amax_precision[rule x dtype]`: amax matches within 1 ULP
    - `test_zero_input_eps_clamp_adaptive`: zero input → amax == eps
  - Negative Tests:
    - `test_zero_input_amax_not_zero`: zero input → amax is eps, not 0.0

- AC-4: No deadlock — 1000+ consecutive calls without hang across all shapes and all rules. Deadlock safety basis: grid ≤ numSMs × 2, `__launch_bounds__(512, 2)` guarantees ≥ 2 CTAs/SM resident → all CTAs in grid are resident → spin-wait is safe.
  - Positive Tests:
    - `test_adaptive_fused_stress[rule]`: 1000 calls across all shapes, no timeout
    - `test_stress_all_shapes_adaptive`: all shapes × all rules, 1000 total calls
  - Negative Tests:
    - `test_pre_sm100_returns_false`: v2 returns false on pre-SM100 (no launch, no deadlock risk)

### Python Routing Layer

- AC-5: Dispatch routing — `resolve_quantize_path` routes adaptive rules to "fused" when tensor ≥ threshold and SM100+. `query_actual_route` returns "fused" or "fallback" (binary).
  - Positive Tests:
    - `test_adaptive_dispatch_routing_fused[rule x large_shape]`: large adaptive → "fused"
    - `test_static6_dispatch_routing_fused[large_shape]`: large static\_6 → "fused"
  - Negative Tests:
    - `test_small_tensor_routes_split[rule]`: small tensor → "split"
    - `test_explicit_global_scale_routes_split`: explicit global\_scale → "split"
    - `test_pre_sm100_routes_split[rule]`: pre-SM100 → "split"

### NVFP4DynamicLinear Layer

- AC-6: Fused activation for adaptive — `_quantize_activation` uses fused path for all scale rules when SM100+ and tensor ≥ threshold.
  - Positive Tests:
    - `test_nvfp4_dynamic_linear_adaptive_fused[rule]`: adaptive + large + SM100+ → fused path, correct output
  - Negative Tests:
    - `test_nvfp4_dynamic_linear_small_split[rule]`: small tensor → split path

### Pre-SM100 Fallback

- AC-7: Pre-SM100 graceful fallback — v2 returns false on pre-SM100, existing split path produces correct results for all configs.
  - Positive Tests:
    - `test_v2_fallback_on_pre_sm100`: v2 returns false, fallback correct
  - Negative Tests:
    - `test_no_crash_pre_sm100`: no crash or hang on unsupported arch

### Multi-stream

- AC-8: Workspace isolation — concurrent fused v2 on different streams produce correct independent results. Existing workspace cache (keyed by device+stream) reused for v2.
  - Positive Tests:
    - `test_adaptive_multistream[rule]`: two streams with different inputs → correct independent results
  - Negative Tests:
    - `test_multistream_no_workspace_aliasing`: different streams use different workspace buffers

### Performance

- AC-9: Benchmark evidence — fused v2 adaptive meets or beats split adaptive in throughput on shapes ≥ 30M elements (trend, not hard gate). V2 static\_6 within 10% of v1 static\_6 (informational; v1 remains primary for static\_6). Register spill documented via compiler output.
  - Positive Tests:
    - `benchmark_fused_adaptive`: benchmark data recorded for all rules on representative shapes
    - `benchmark_v2_vs_v1_static`: v2 static\_6 vs v1 static\_6 comparison
  - Negative Tests:
    - If v2 adaptive is slower than split on target shapes, document and investigate

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)

Full implementation of v2 kernel for all 4 rules × 2 dtypes × 2 layouts, v1-preferred dispatch for static\_6 with v2 fallback, complete test matrix covering AC-1 through AC-9, benchmark evidence, and threshold tuning for v2.

### Lower Bound (Minimum Acceptable Scope)

V2 kernel + launcher + dispatch working for all adaptive rules with fp16/bf16 and SWIZZLED layout, bit-exact tests passing (AC-1, AC-2, AC-3), stress test passing (AC-4), basic routing tests (AC-5), and benchmark data recorded (AC-9).

### Allowed Choices

- Can use: same `cvt_warp_fp16_to_fp4_adaptive` (16-elts/thread) function for Phase 2 adaptive path; same workspace structure as v1
- Can use: `cudaOccupancyMaxActiveBlocksPerMultiprocessor` as debug assertion (not runtime gate) since `__launch_bounds__(512, 2)` guarantees register budget
- Cannot use: CLC `try_cancel` or `griddepcontrol.wait` for inter-kernel dependency — this is a single fused kernel
- Cannot use: split fallback on SM100+ — v2 must always succeed for adaptive rules

## Feasibility Hints and Suggestions

### Conceptual Approach

**V2 kernel design** — identical structure to v1 but with two key differences:

1. `__launch_bounds__(512, 2)` instead of `(512, 4)` → 64 regs/thread budget (vs 32)
2. `AdaptiveScaleRule Rule` template parameter instead of `bool UE8M0_SF`

```
Phase 1: grid-stride amax reduction (identical to v1)
  for (rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
    vectorized load → fabsf → threadMax
  blockReduceMaxV2 → blockMaxBuf[blockIdx.x]

Barrier: atomic ticket + spin-wait (identical to v1)
  Safe because grid ≤ numSMs × 2, all CTAs resident with (512, 2)

Phase 2: grid-stride quantize with compile-time rule dispatch
  if constexpr (Rule == NONE)
    → cvt_warp_fp16_to_fp4_impl_opt (same as v1)
  else
    → cvt_warp_fp16_to_fp4_adaptive (16-elts/thread)
```

**Register pressure with (512, 2)**:

| Phase | Est. regs | Budget (64) | Fits? |
|---|---|---|---|
| Phase 1 (amax) | ~15-20 | 64 | Yes |
| Barrier | ~5 | 64 | Yes |
| Phase 2 static\_6 | ~32 | 64 | Yes |
| Phase 2 adaptive | ~40-45 | 64 | Yes, ~19 margin |

Phase 1 registers dead by Phase 2 → compiler reuses. Combined peak: ~45 (adaptive), ~35 (static). Both within 64-reg budget. Zero spill expected (to be verified with `ptxas -v`).

**Occupancy comparison**:

| Config | Threads/SM | Regs/thread budget | Grid cap | Spin-wait safe? |
|---|---|---|---|---|
| V1 (512, 4) | 2048 | 32 | numSMs × 4 | Yes (with occupancy gate) |
| V2 (512, 2) | 1024 | 64 | numSMs × 2 | Yes (guaranteed by launch\_bounds) |

**Dispatch flow on SM100+**:

```
configEligible = (sfVecSize == 16) && (!sfUseUE8M0)

scaleRule == 0 (static_6):
  → Try v1 (512,4) first [higher occupancy]
  → If v1 occupancy gate fails → v2 (512,2) with Rule=NONE [always succeeds]

scaleRule != 0 (adaptive):
  → v2 (512,2) with corresponding Rule [always succeeds]

Pre-SM100:
  → Split fallback (existing code, unchanged)
```

### Relevant References

- `quantize/quantization.cuh` — existing v1 fused kernel (line ~1518), AdaptiveScaleRule enum (line ~936), cvt\_warp\_fp16\_to\_fp4\_adaptive (line ~1089)
- `quantize/quantization.cu` — existing v1 launcher with occupancy gate (line ~457)
- `quantize/quantization.h` — header declarations
- `quantize/fp4_quantize_op.cu` — C++ op dispatch, configEligible check (line ~431), workspace cache
- `tllm_linear_lite/quantize/__init__.py` — Python routing, resolve\_quantize\_path, fp4\_quantize\_with\_amax, \_FUSED\_ELEM\_THRESHOLD
- `tllm_linear_lite/nvfp4_linear.py` — NVFP4DynamicLinear.\_quantize\_activation
- `tests/test_fused_quantize.py` — existing test patterns

## Dependencies and Sequence

### Milestones

1. **Kernel + Launcher**: Add v2 kernel and launcher
   - Phase A: Add `fused_prologue_quantize_v2` kernel template to `quantization.cuh`
   - Phase B: Add `invokeFusedPrologueQuantizationV2` launcher to `quantization.cu` with template instantiations
   - Phase C: Add header declaration to `quantization.h`

2. **C++ Op Dispatch**: Update `fp4_quantize_fused` in `fp4_quantize_op.cu`
   - Phase A: Widen `configEligible` — remove `scaleRule == 0` guard
   - Phase B: Add `TRY_FUSED_V2_LAUNCH` macro
   - Phase C: Update dispatch: static\_6 → v1 first, v2 NONE fallback; adaptive → v2 with Rule
   - Phase D: Remove split fallback for SM100+ eligible configs
   - Depends on: Milestone 1

3. **Python API**: Update routing and public functions
   - Phase A: `resolve_quantize_path` — allow adaptive rules for fused path
   - Phase B: `fp4_quantize_with_amax` — accept all scale rules
   - Phase C: `fp4_quantize` — fused routing for adaptive
   - Phase D: `NVFP4DynamicLinear._quantize_activation` — fused for adaptive when eligible
   - Depends on: Milestone 2

4. **Testing**: Implement test matrix
   - Phase A: AC-1, AC-2, AC-3 correctness tests
   - Phase B: AC-4 stress/deadlock tests
   - Phase C: AC-5 routing tests (update existing tests that assert adaptive fallback)
   - Phase D: AC-6 NVFP4DynamicLinear tests
   - Phase E: AC-7, AC-8 fallback and multi-stream tests
   - Depends on: Milestone 3

5. **Benchmarks + Threshold**: Performance validation
   - Phase A: Benchmark fused v2 adaptive vs split adaptive
   - Phase B: Benchmark v2 static\_6 vs v1 static\_6
   - Phase C: Re-measure `_FUSED_ELEM_THRESHOLD` for v2
   - Phase D: Record results in `cc_fuse_docs/benchmark_results_v2.txt`
   - Depends on: Milestone 4

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
|---------|-------------|-----------|-----|------------|
| task1 | Add `fused_prologue_quantize_v2` kernel with `__launch_bounds__(512, 2)` and `AdaptiveScaleRule` dispatch to `quantization.cuh` | AC-1, AC-2 | coding | - |
| task2 | Add `invokeFusedPrologueQuantizationV2` launcher + instantiations to `quantization.cu` and declaration to `quantization.h` | AC-1, AC-2 | coding | task1 |
| task3 | Verify v2 register usage with `ptxas -v` — confirm ≤ 64 regs for all instantiations | AC-9 | analyze | task2 |
| task4 | Update `fp4_quantize_fused` dispatch in `fp4_quantize_op.cu`: widen configEligible, add v2 dispatch, cascade static\_6 v1→v2 | AC-1, AC-5 | coding | task2 |
| task5 | Add `test_v2_static6_matches_v1` — validate v2 NONE == v1 before proceeding | AC-2 | coding | task4 |
| task6 | Add bit-exact adaptive fused tests for all rules/shapes/dtypes | AC-1 | coding | task4 |
| task7 | Add amax precision tests for adaptive rules | AC-3 | coding | task4 |
| task8 | Update `resolve_quantize_path` to allow adaptive rules for fused | AC-5 | coding | task4 |
| task9 | Update `fp4_quantize_with_amax` to accept all scale rules | AC-5, AC-6 | coding | task8 |
| task10 | Update `fp4_quantize` fused routing for adaptive | AC-5 | coding | task8 |
| task11 | Update `NVFP4DynamicLinear._quantize_activation` for fused adaptive | AC-6 | coding | task9 |
| task12 | Update existing tests that assert adaptive fallback (they should now assert fused on SM100+) | AC-5, AC-7 | coding | task8 |
| task13 | Add stress/no-deadlock tests for adaptive fused | AC-4 | coding | task6 |
| task14 | Add multi-stream tests for adaptive fused | AC-8 | coding | task6 |
| task15 | Add pre-SM100 fallback tests for v2 | AC-7 | coding | task4 |
| task16 | Benchmark fused v2 adaptive vs split adaptive, v2 static\_6 vs v1 | AC-9 | coding | task13 |
| task17 | Re-measure `_FUSED_ELEM_THRESHOLD` for v2, record results | AC-9 | analyze | task16 |

## Claude-Codex Deliberation

### Agreements

- Keeping v1 (512,4) as primary for static\_6 and using v2 (512,2) for adaptive is the right approach — limits regression risk for existing fast path
- Reusing the same two-phase amax → barrier → quantize structure is reasonable and proven
- Pre-SM100 split fallback is the correct architectural boundary
- Skipping CLC `try_cancel` is reasonable — work distribution is regular, grid-stride is simpler
- `cvt_warp_fp16_to_fp4_adaptive` (16-elts/thread) is the correct Phase 2 implementation for adaptive
- Workspace cache (keyed by device+stream) can be reused for v2

### Resolved Disagreements

- **Runtime occupancy gate for v2**: Codex recommended keeping `cudaOccupancyMaxActiveBlocksPerMultiprocessor` as a runtime gate. Resolution: `__launch_bounds__(512, 2)` guarantees the compiler uses ≤ 64 regs/thread, and this kernel uses negligible shared memory, so 2 CTAs/SM is guaranteed. Add as a debug assertion (`assert`), not a runtime fallback gate. User decision: no split fallback on SM100+.

- **"Zero spill" as hard requirement**: Codex noted this should be verified, not assumed. Resolution: verify with `ptxas -v` per instantiation (task3). If spill occurs, investigate — 64-reg budget with ~45 actual usage should not spill.

- **CLC design**: Original draft proposed grid=numSMs persistent kernel with CLC label. Through user discussion, clarified that CLC `try_cancel` is not needed. The real solution is simply `__launch_bounds__(512, 2)` with grid capped at numSMs×2 — same pattern as v1 but lower occupancy to accommodate adaptive register pressure.

- **Route flag encoding**: Codex suggested keeping `amaxScale[2]` binary. Resolution: keep binary (1.0 = any fused path taken, 0.0 = fallback). V1/v2 distinction is internal dispatch detail, not exposed.

- **Kernel naming**: Codex noted `v2` is ambiguous (repo has `opt_quantize_with_block_size_adaptive_v2`). Resolution: use `fused_prologue_quantize_v2` — the `fused_prologue_` prefix distinguishes it.

### Convergence Status

- Final Status: `converged`

## Pending User Decisions

- DEC-1: Fused element threshold for adaptive v2
  - Claude Position: Start with same `_FUSED_ELEM_THRESHOLD = 30M` as v1, re-measure in task17
  - Codex Position: N/A — open question
  - Tradeoff Summary: v2 has 2× fewer threads/SM than v1, so barrier overhead relative to compute may differ. Threshold may need adjustment.
  - Decision Status: Use 30M initially, tune after benchmarks

## Implementation Notes

### Code Style Requirements

- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Key Design Rationale

**Why (512, 2) and not (512, 1)?**

`__launch_bounds__(512, 1)` gives 128 regs/thread — far more than needed. The excess budget is wasted as reduced occupancy (512 threads/SM vs 1024). `(512, 2)` provides 64 regs/thread — still 19 regs of margin over adaptive peak (~45) — while doubling threads/SM for better memory bandwidth utilization.

**Why not CLC `try_cancel`?**

CLC `try_cancel` provides dynamic load balancing by stealing work from unstarted CTAs. However:
- This kernel's work is regular (all rows same width) — no load imbalance to balance
- Grid-stride with fixed CTA count is simpler and preserves L2 affinity (same CTA processes same rows in Phase 1 and Phase 2)
- CLC `try_cancel` would complicate Phase 2 work distribution (all grid CTAs consumed in Phase 1)

The core insight is that the only blocker for adaptive fusion was register pressure, not work distribution. `(512, 2)` solves the register pressure directly.

**Why no split fallback on SM100+?**

With `__launch_bounds__(512, 2)` and grid ≤ numSMs × 2:
- Register budget: 64 regs/thread guaranteed by compiler
- Shared memory: negligible (one `bool isLastBlock`)
- Grid residency: 2 CTAs/SM × numSMs ≥ grid → all CTAs resident
- Spin-wait safety: guaranteed by full-grid residency

There is no configuration where v2 fails on SM100+, so split fallback is unnecessary.

---

## Original Design Draft

The original draft (`fuse_prologue_quant_plan_v2_clc.md`) proposed a "persistent kernel (CLC)" approach with `grid = numSMs` and `__launch_bounds__(512, 1)`. Through design discussion, this was revised to `__launch_bounds__(512, 2)` with `grid = min(numBlocksForM, numSMs × 2)` — a simpler design that achieves the same goal (adaptive fusion) without CLC, with better occupancy (1024 vs 512 threads/SM), and with the same spin-wait safety guarantee.

--- Original Design Draft End ---
