# trtllm_gen FP8 backend — B200 latency (SM100, N=2112, K=7168)

Latency of the `trtllm_gen` FP8 block-scale GEMM backend on a single B200, measured
with CUDA events (50 timed reps, 10 warmup) and reported as **median (IQR)** in ms.
All numbers below — `trtllm_gen`, the cuBLASLt FP8 baseline, and the dense BF16
reference — come from a single same-GPU B200 run.

> **Note — same-GPU cuBLASLt FP8 baseline via `torch._scaled_mm` (per-tensor E4M3).** The lite
> `cublaslt` block-scale op uses the Hopper-era `VEC128_32F`/`BLK128x128_32F` scale modes, which
> return `CUBLAS_STATUS_NOT_SUPPORTED` on SM100/B200 (`gemm/cublaslt_fp8_blockscale_gemm.cpp:305`,
> cuBLAS error 15). PyTorch's `torch._scaled_mm` exposes cuBLASLt's Blackwell-supported FP8 matmul, so
> it provides the cuBLASLt FP8 baseline **on the same B200** as the `trtllm_gen` numbers. **Scale
> granularity differs**: `_scaled_mm` here uses **per-tensor** E4M3 scales, while `trtllm_gen` applies
> **1x128 block** scales (DeepSeek-FP8); the block path does per-128 dequant work for higher numerical
> fidelity, so the latency gap is not a like-for-like accuracy comparison. First-call latency is
> reported separately from warmed latency.
>
> Takeaway: at these compute-light shapes `trtllm_gen` block-scale FP8 runs ~1.4–2.0× slower than
> per-tensor cuBLASLt FP8 and ~1.1–1.7× slower than dense BF16 on B200. trtllm_gen's value at these
> shapes is block-scale numerical fidelity plus ≈2× smaller weights (FP8 vs BF16), not raw GEMM latency.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B200, SM 10.0 (sm_100) |
| NVIDIA driver | 610.43.02 |
| CUDA toolkit | 13.1 |
| PyTorch | 2.10.0a0+b4e4ee81d3.nv25.12 |
| Container | `nvidia_pytorch_25.12_py3` (enroot) |
| Vendored TRT-LLM | `v1.3.0rc17` (commit `a422420db9`) |
| Build | `TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1`, `BUILD_MODE=full`, `TORCH_CUDA_ARCH_LIST=10.0a` |
| Sampling | 50 timed reps, 10 warmup, CUDA events; median + IQR |
| Benchmark | `validation_logs/trtllm_gen_b200_build/bench_trtllm_gen.py` (raw: `bench.json`) |

## Results (BF16 output, N=2112, K=7168)

One-time **first call** (cold module load + first launch): **0.350 ms** (amortized across all later calls).

| M | trtllm_gen warmed op | cuBLASLt FP8 (`torch._scaled_mm`, per-tensor) | trtllm_gen vs cuBLASLt | Dense BF16 `torch.matmul` | trtllm_gen vs dense BF16 |
|---:|---|---|---|---|---|
| 7 | 0.0277 ms (IQR 0.0015) | 0.0196 ms (0.0005) | 1.41× slower | 0.0183 ms (0.0004) | 1.51× slower |
| 64 | 0.0369 ms (0.0024) | 0.0196 ms (0.0009) | 1.88× slower | 0.0218 ms (0.0009) | 1.69× slower |
| 4096 | 0.1024 ms (0.0034) | 0.0526 ms (0.0010) | 1.95× slower | 0.0960 ms (0.0006) | 1.07× slower |

### Full Python path and Linear latency (trtllm_gen)

| M | Full path (quant + GEMM + bias) | `FP8BlockScaleDynamicLinear.forward()` |
|---:|---|---|
| 7 | 0.0470 ms (IQR 0.0011) | 0.0523 ms (0.0022) |
| 64 | 0.0456 ms (0.0012) | 0.0518 ms (0.0009) |
| 4096 | 0.1524 ms (0.0014) | 0.1578 ms (0.0010) |

## cuBLASLt VEC128 block-scale path is SM90-only (cross-GPU context)

The lite `cublaslt` op's `VEC128_32F` block-scale mode — the closest cuBLASLt analogue to trtllm_gen's
1x128 block scaling — is `NOT_SUPPORTED` on B200/SM100 but works on H100/SM90. It is measured on
H100/SM90 (same container/toolkit) for reference only; this is a **different GPU**, so these numbers
are not comparable to the B200 table above:

| M | cuBLASLt VEC128 FP8 (H100/SM90) |
|---:|---|
| 64 | 0.0987 ms (IQR 0.0060) |
| 4096 | 0.1815 ms (IQR 0.0046) |

(M=7 omitted: the VEC128 path requires `M % 4 == 0`.) Raw: `validation_logs/trtllm_gen_b200_build/cublaslt_bench.json`.
This documents the scale-mode architecture boundary; the same-GPU baseline in the main table uses
`torch._scaled_mm` instead, which has no such SM restriction.

## Reading the numbers

- **Warmed direct op** is the GEMM kernel only (cubin already module-loaded). M=7→64 is roughly flat
  (latency-bound); M=4096 scales up as the GEMM becomes more compute-bound, where it closes most of
  the gap to dense BF16 (1.07× vs 1.5–1.7× at small M).
- **Same-GPU cuBLASLt FP8** (`torch._scaled_mm`, per-tensor E4M3) is faster than trtllm_gen at every M
  here — per-tensor scaling applies one scalar per operand, whereas trtllm_gen dequantizes per 1x128
  block. The two are not accuracy-equivalent; the block path trades latency for fidelity.
- **Full path** adds 1x128 activation quantization + bias (~0.016 ms fixed overhead at small M).
- **Linear.forward()** adds only ~0.005 ms over the full path (reshape + dispatch).
- **First call (0.350 ms)** is one-time; for decode-style repeated small-M calls, warm an op once at
  startup so it does not appear in per-token latency.
