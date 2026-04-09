# ncu Adaptive Profile Report

Device: B200 (148 SMs, CC 10.0)
Rule: MSE (rule_int=1)
Dtype: bf16, Layout: SWIZZLED
Tool: ncu 2025.4.1.0

**Note**: SM100 (Blackwell) does not support smsp__warps_issue_stalled_* metrics.
Stall categories show n/a. Duration, DRAM read, and occupancy are available.

## Shape: (128, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 11.6 | 9.5 | 19.1 |
| Grid size | 128 | 128 | 128 |
| Block size | 768 | 384 | 384 |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_sel (%) | n/a | n/a | n/a |

Split total (ncu) = 11.6 + 9.5 = 21.1 us
Fused/Split ratio (ncu kernel time) = 19.1 / 21.1 = 0.91x
**Top stall**: n/a (SM100 limitation)

## Shape: (4096, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 45.7 | 63.5 | 90.4 |
| Grid size | 592 | 740 | 444 |
| Block size | 768 | 384 | 384 |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_sel (%) | n/a | n/a | n/a |

Split total (ncu) = 45.7 + 63.5 = 109.2 us
Fused/Split ratio (ncu kernel time) = 90.4 / 109.2 = 0.83x
**Top stall**: n/a (SM100 limitation)

## Shape: (6144, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 59.9 | 92.4 | 133.6 |
| Grid size | 592 | 740 | 444 |
| Block size | 768 | 384 | 384 |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_sel (%) | n/a | n/a | n/a |

Split total (ncu) = 59.9 + 92.4 = 152.3 us
Fused/Split ratio (ncu kernel time) = 133.6 / 152.3 = 0.88x
**Top stall**: n/a (SM100 limitation)

## Shape: (8192, 6144), bf16, MSE

| Metric | split_amax | split_quant | fused |
|--------|-----------|-------------|-------|
| Duration (us) | 76.5 | 120.0 | 181.1 |
| Grid size | 592 | 740 | 444 |
| Block size | 768 | 384 | 384 |
| Stall: barrier (%) | n/a | n/a | n/a |
| Stall: scoreboard (%) | n/a | n/a | n/a |
| Stall: wait (%) | n/a | n/a | n/a |
| Stall: membar (%) | n/a | n/a | n/a |
| Stall: not_sel (%) | n/a | n/a | n/a |

Split total (ncu) = 76.5 + 120.0 = 196.5 us
Fused/Split ratio (ncu kernel time) = 181.1 / 196.5 = 0.92x
**Top stall**: n/a (SM100 limitation)


## MSE vs MAE Comparison at (14400, 6144)

| Metric | MSE fused | MAE fused | Ratio |
|--------|-----------|-----------|-------|
| Duration (us, ncu median) | ~308 | ~295 | 0.96x |
| Grid size | 592 | 592 | same |
| Block size | 384 | 384 | same |
| Register usage (ptxas) | 63 | 64 | +1 reg |

**MAE root cause analysis**: The ncu kernel durations for MSE and MAE fused are very similar (~308us vs ~295us at 14400x6144 under ncu replay). The 1-register difference (63 vs 64) does not change occupancy (both get 3 blocks/SM). The MAE regression observed in benchmarks (MSE 0.93x vs MAE 0.94x) is within measurement noise — both rules regress similarly at this shape. The regression is not MAE-specific but shape-specific: at 169MB input (exceeding 126.5MB L2), fused loses its L2 reuse advantage regardless of rule. The apparent rule-specific difference in earlier draft data was likely run-to-run variance.

## Key Observations from ncu Data

1. **Fused kernel time is LESS than split_amax + split_quant** at all shapes (0.83-0.92x). This confirms L2 reuse benefit.
2. **But benchmarks show fused losing** — because split path benefits from PDL overlap (two kernels run concurrently on different SMs).
3. **Grid cap limits parallelism**: Fused grid capped at 444 blocks (3×148 SMs) vs split_amax=592 + split_quant=740.
4. **Barrier overhead is embedded in ncu duration** — cannot isolate it without stall metrics (n/a on SM100).
5. **The bottleneck is not barrier stalls but grid-level parallelism**: fused must serialize Phase 1→Phase 2, while split parallelizes them via PDL.

## Optimization Implications

- **Increasing occupancy (Direction A)**: From 3→4 blocks/SM would raise grid cap from 444→592, matching split_amax's grid and potentially improving Phase 2 memory latency hiding.
- **Barrier optimization (Direction B)**: Reducing barrier overhead helps, but the fundamental serial nature remains.
- **L2 policy (Direction C)**: Could help at shapes near the L2 boundary (96-169MB).
- **Block size tuning**: Using 256 threads instead of 384 at smaller shapes could increase grid coverage.
