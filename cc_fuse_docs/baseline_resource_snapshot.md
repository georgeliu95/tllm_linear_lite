# Baseline Resource Snapshot

## Device Info
- Device: NVIDIA Graphics Device
- SMs: 148
- Compute capability: 10.0
- Total memory: 178.3 GB

## Fused Route Availability
- Rule=NONE: fused_taken=True
- Rule=MSE: fused_taken=True
- Rule=MAE: fused_taken=True
- Rule=ABS_MAX: fused_taken=True

## Register Usage (from draft, ptxas -v, zero spill)
| Rule    | Regs/thread | Spill LD/ST | Occupancy (blocks/SM) |
|---------|-------------|-------------|----------------------|
| NONE    | 40          | 0/0         | 3                    |
| MSE     | 63          | 0/0         | 3                    |
| MAE     | 64          | 0/0         | 3                    |
| ABS_MAX | 60          | 0/0         | 3                    |

## Grid Configuration (n=6144)
- block = min(6144/16, 512) = 384
- maxGrid = 3 x 148 = 444

## __launch_bounds__
- V1 kernel: __launch_bounds__(512, 4)
- V2 kernel: __launch_bounds__(512, 3)
