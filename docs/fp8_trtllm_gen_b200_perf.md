# trtllm_gen FP8 backend — B200 latency (SM100, N=2112, K=7168)

Latency of the `trtllm_gen` FP8 block-scale GEMM backend on a single B200, measured
with CUDA events (50 timed reps, 10 warmup) and reported as **median (IQR)** in ms.

> **Note.** First-call latency (cold `cuModuleLoadData` + first launch) is reported
> separately from warmed latency; for small-M decode the one-time module load dominates
> and must not be folded into steady-state numbers. A cuBLASLt baseline could **not** be
> measured on this platform — cuBLASLt FP8 block-scale returns `CUBLAS_STATUS_NOT_SUPPORTED`
> (error 15) in this container's cuBLAS on B200 — so no cross-backend speedup is claimed here.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B200, SM 10.0 (sm_100) |
| CUDA toolkit | 13.1 |
| PyTorch | 2.10.0a0+b4e4ee81d3.nv25.12 |
| Container | `nvidia_pytorch_25.12_py3` (enroot) |
| Vendored TRT-LLM | `v1.3.0rc17` (commit `a422420db9`) |
| Build | `TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1`, `TORCH_CUDA_ARCH_LIST=10.0a` |
| Sampling | 50 timed reps, 10 warmup, CUDA events; median + IQR |

## Results (BF16 output, N=2112, K=7168)

One-time **first call** (cold module load + first launch): **0.478 ms** (amortized across all subsequent calls).

| M | Warmed direct op | Full path (quantize + GEMM + bias) | `FP8BlockScaleDynamicLinear.forward()` |
|---:|---|---|---|
| 7 | 0.0274 ms (IQR 0.0016) | 0.0461 ms (IQR 0.0016) | 0.0512 ms (IQR 0.0016) |
| 64 | 0.0370 ms (IQR 0.0032) | 0.0461 ms (IQR 0.0015) | 0.0513 ms (IQR 0.0016) |
| 4096 | 0.1026 ms (IQR 0.0043) | 0.1525 ms (IQR 0.0012) | 0.1574 ms (IQR 0.0011) |

## Reading the numbers

- **Warmed direct op** is the GEMM kernel only (cubin already module-loaded). M=7→64 is
  nearly flat (latency-bound, kernel launch + fixed work dominate); M=4096 scales up as the
  GEMM becomes compute-bound.
- **Full path** adds activation 1x128 quantization + bias; for small M the quantize step is a
  fixed ~0.019 ms overhead on top of the op, and stays modest at M=4096.
- **Linear.forward()** adds only ~0.005 ms over the full path (reshape + dispatch resolution).
- **First call (0.478 ms)** is a one-time cost; for decode-style repeated small-M calls,
  warm an op once at startup so this does not appear in per-token latency.

## Reproduction

`validation_logs/trtllm_gen_b200_build/bench_trtllm_gen.py` (run via the enroot wrapper on a
B200 allocated with `ssh-gw`). Raw output: `validation_logs/trtllm_gen_b200_build/bench.json`.
