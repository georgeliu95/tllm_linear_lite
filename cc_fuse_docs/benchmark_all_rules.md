# Full Timing Benchmark Matrix

Date: 2026-04-08
Device: B200 (148 SMs, 178.3 GB, CC 10.0)
Dtype: bf16, Layout: SWIZZLED

## CUDA Event Timing (from test_fused_quantize.py --benchmark)

### Representative Shapes (all adaptive rules)

| Shape | Elems | Rule | Split(us) | Fused(us) | Speedup | DefaultRoute |
|-------|-------|------|-----------|-----------|---------|--------------|
| (1,6144) | 6K | MSE | 19.8 | 24.3 | 0.81x | split |
| (128,6144) | 786K | MSE | 19.5 | 24.4 | 0.80x | split |
| (1024,6144) | 6.3M | MSE | 19.9 | 28.4 | 0.70x | split |
| (4096,6144) | 25.2M | MSE | 38.6 | 39.7 | 0.97x | split |
| (4096,6144) | 25.2M | ABS_MAX | 36.6 | 39.6 | 0.93x | split |
| (14400,6144) | 88.5M | MSE | 153.5 | 164.7 | 0.93x | fused |
| (14400,6144) | 88.5M | MAE | 186.0 | 197.3 | 0.94x | fused |
| (14400,6144) | 88.5M | ABS_MAX | 169.8 | 164.7 | 1.03x | fused |

### Near-Threshold Shapes (threshold=30M)

| Shape | Elems | Rule | Split(us) | Fused(us) | Speedup | DefaultRoute |
|-------|-------|------|-----------|-----------|---------|--------------|
| (4096,6144) | 25.2M | MSE | 49.0 | 49.9 | 0.98x | split |
| (4096,6144) | 25.2M | MAE | 48.9 | 43.7 | 1.12x | split |
| (4096,6144) | 25.2M | ABS_MAX | 40.7 | 43.6 | 0.93x | split |
| (5120,6144) | 31.5M | MSE | 53.0 | 47.8 | 1.11x | fused |
| (5120,6144) | 31.5M | MAE | 48.9 | 45.9 | 1.06x | fused |
| (5120,6144) | 31.5M | ABS_MAX | 46.8 | 45.7 | 1.03x | fused |
| (6144,6144) | 37.7M | MSE | 59.2 | 56.0 | 1.06x | fused |
| (6144,6144) | 37.7M | MAE | 59.1 | 54.0 | 1.09x | fused |
| (6144,6144) | 37.7M | ABS_MAX | 55.2 | 54.0 | 1.02x | fused |
| (8192,6144) | 50.3M | MSE | 83.6 | 78.7 | 1.06x | fused |
| (8192,6144) | 50.3M | MAE | 81.6 | 82.6 | 0.99x | fused |
| (8192,6144) | 50.3M | ABS_MAX | 83.7 | 80.7 | 1.04x | fused |

### Static Fused vs Split (scaleRule=0)

| Shape | Split(us) | Fused(us) | Speedup |
|-------|-----------|-----------|---------|
| (1,6144) | 19.9 | 24.4 | 0.82x |
| (128,6144) | 19.6 | 24.3 | 0.81x |
| (1024,6144) | 19.7 | 26.0 | 0.76x |
| (4096,6144) | 30.4 | 30.4 | 1.00x |
| (14400,6144) | 137.0 | 125.5 | 1.09x |

## Python Wall-Clock Timing (100 reps, median)

| Shape | Rule | Split(us) | Fused(us) | Speedup | F_p10 | F_p90 |
|-------|------|-----------|-----------|---------|-------|-------|
| (4096,6144) | MSE | 44.6 | 50.5 | 0.88x | 49.7 | 51.5 |
| (4096,6144) | MAE | 43.9 | 49.5 | 0.89x | 48.5 | 50.5 |
| (4096,6144) | ABS_MAX | 42.5 | 49.3 | 0.86x | 48.4 | 50.2 |
| (5120,6144) | MSE | 52.7 | 56.6 | 0.93x | 55.3 | 57.7 |
| (5120,6144) | MAE | 52.2 | 55.4 | 0.94x | 54.2 | 56.3 |
| (5120,6144) | ABS_MAX | 50.2 | 55.1 | 0.91x | 53.7 | 55.9 |
| (6144,6144) | MSE | 65.2 | 66.1 | 0.99x | 65.6 | 66.8 |
| (6144,6144) | MAE | 63.7 | 63.8 | 1.00x | 62.7 | 65.1 |
| (6144,6144) | ABS_MAX | 61.7 | 64.2 | 0.96x | 63.3 | 65.1 |
| (8192,6144) | MSE | 88.6 | 91.4 | 0.97x | 90.4 | 92.8 |
| (8192,6144) | MAE | 87.4 | 87.8 | 1.00x | 86.8 | 89.6 |
| (8192,6144) | ABS_MAX | 84.2 | 87.9 | 0.96x | 87.0 | 89.1 |
| (14400,6144) | MSE | 160.2 | 160.9 | 1.00x | 158.9 | 195.6 |
| (14400,6144) | MAE | 159.5 | 158.3 | 1.01x | 156.5 | 174.1 |
| (14400,6144) | ABS_MAX | 153.3 | 156.9 | 0.98x | 154.5 | 171.9 |

## Gap Analysis vs Hard Targets

| Target | Shape Range | Required | Best Current (CUDA Events) | Gap | Status |
|--------|------------|----------|---------------------------|-----|--------|
| AC-2 | m<=128 | >=0.90x or split | 0.80x, routed to split | - | MET (split fallback) |
| AC-3.1 | m=1024 | >=0.85x | 0.70x | -0.15x | NOT MET |
| AC-3.2 | m=4096 | >=1.05x | 0.93-1.12x (noisy) | -0.12x to +0.07x | NOT MET (inconsistent) |
| AC-4.1 | m=5120-6144 | >=1.10x per rule | ABS_MAX: 1.02-1.03x | -0.07x | NOT MET (ABS_MAX) |
| AC-4.2 | m=8192 | >=1.05x per rule | MAE: 0.99x | -0.06x | NOT MET (MAE) |
| AC-4.3 | m=14400 | >=1.00x per rule | MSE: 0.93x, MAE: 0.94x | -0.07x | NOT MET (MSE, MAE) |
