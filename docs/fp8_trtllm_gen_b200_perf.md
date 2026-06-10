# trtllm_gen FP8 backend — B200 latency (SM100, N=2112, K=7168)

Latency of the `trtllm_gen` FP8 block-scale GEMM backend on a single B200, measured
with CUDA events (50 timed reps, 10 warmup) and reported as **median (IQR)** in ms.

> **Note — why there is no cuBLASLt FP8 baseline.** A same-GPU cuBLASLt-FP8-vs-`trtllm_gen`
> comparison is **architecturally impossible**, not merely unmeasured:
> 1. `trtllm_gen` runs **only on SM100/SM103** — the op rejects every other SM (verified on an
>    H100/SM90 node: `test_trtllm_gen_rejects_unsupported_sm` passes, op errors "requires SM100/SM103").
> 2. The lite cuBLASLt FP8 block-scale path uses the `VEC128_32F`/`BLK128x128_32F` scale modes
>    (Hopper-era; "Requires cuBLASLt 12.x"), which return `CUBLAS_STATUS_NOT_SUPPORTED` (error 15) on
>    SM100/B200 (`gemm/cublaslt_fp8_blockscale_gemm.cpp:305`).
>
> So no single GPU runs both backends, and a same-hardware baseline cannot exist. As a comparative
> anchor we report a **dense BF16 `torch.matmul`** reference (full precision, not cuBLASLt FP8) with
> explicit deltas. First-call latency is reported separately from warmed latency. Takeaway: at these
> compute-light shapes the FP8 path is *slower* than dense BF16 on B200 — FP8's win here is weight
> memory (≈2× smaller weights), not raw GEMM latency; the FP8 latency advantage appears on
> larger/weight-bound problems.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B200, SM 10.0 (sm_100) |
| NVIDIA driver | 595.58.03 |
| CUDA toolkit | 13.1 |
| PyTorch | 2.10.0a0+b4e4ee81d3.nv25.12 |
| Container | `nvidia_pytorch_25.12_py3` (enroot) |
| Vendored TRT-LLM | `v1.3.0rc17` (commit `a422420db9`) |
| Build | `TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1`, `BUILD_MODE=full`, `TORCH_CUDA_ARCH_LIST=10.0a` |
| Sampling | 50 timed reps, 10 warmup, CUDA events; median + IQR |
| Benchmark | `validation_logs/trtllm_gen_b200_build/bench_trtllm_gen.py` (raw: `bench.json`) |

## Results (BF16 output, N=2112, K=7168)

One-time **first call** (cold module load + first launch): **0.342 ms** (amortized across all later calls).

| M | Warmed direct op | Full path (quant + GEMM + bias) | `FP8BlockScaleDynamicLinear.forward()` | Dense BF16 `torch.matmul` ref | trtllm_gen vs dense BF16 |
|---:|---|---|---|---|---|
| 7 | 0.0290 ms (IQR 0.0032) | 0.0456 ms (0.0013) | 0.0506 ms (0.0022) | 0.0181 ms (0.0007) | 1.60× slower |
| 64 | 0.0366 ms (0.0022) | 0.0451 ms (0.0013) | 0.0512 ms (0.0014) | 0.0215 ms (0.0014) | 1.70× slower |
| 4096 | 0.1018 ms (0.0033) | 0.1517 ms (0.0016) | 0.1564 ms (0.0011) | 0.0871 ms (0.0008) | 1.17× slower |

## Reading the numbers

- **Warmed direct op** is the GEMM kernel only (cubin already module-loaded). M=7→64 is roughly flat
  (latency-bound); M=4096 scales up as the GEMM becomes more compute-bound, where it closes most of
  the gap to dense BF16 (1.17× vs 1.6–1.7× at small M).
- **Full path** adds 1x128 activation quantization + bias (~0.016 ms fixed overhead at small M).
- **Linear.forward()** adds only ~0.005 ms over the full path (reshape + dispatch).
- **First call (0.342 ms)** is one-time; for decode-style repeated small-M calls, warm an op once at
  startup so it does not appear in per-token latency.
- **cuBLASLt FP8 baseline**: not obtainable on B200 here (NOT_SUPPORTED); see Note. The dense BF16
  reference shows FP8's latency is not a win at these shapes — its value is weight-memory reduction.
