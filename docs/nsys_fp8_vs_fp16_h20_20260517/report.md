# H20 NSYS FP8 vs FP16 Kernel-Level Comparison

## Run context

- Date: 2026-05-17.
- Allocation: `sc-2199134` on `viking-prod-583`.
- GPU: NVIDIA H20-3e, SM90.
- Nsight Systems: `2025.3.1.90-253135822126v0`.
- Capture mode: CUDA profiler API range only, after warmup.
- Output directory: `docs/nsys_fp8_vs_fp16_h20_20260517/`.
- Raw artifacts: one `.nsys-rep` and one exported `.sqlite` per profile.
- Parsed summaries: `kernel_summary_profiles.csv` and `kernel_summary_all.csv`.

## Method

The profile driver is `tests/nsys_fp8_vs_fp16_profile.py`.

```bash
nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite=true \
    -o docs/nsys_fp8_vs_fp16_h20_20260517/<profile> \
    python tests/nsys_fp8_vs_fp16_profile.py <args>
```

Kernel aggregation was generated with:

```bash
python tests/nsys_kernel_summary.py docs/nsys_fp8_vs_fp16_h20_20260517
```

`fp8_gemm` profiles pre-quantize activation and weight tensors before the
captured range. `fp8_full` profiles the dynamic Linear module and includes
activation quantization plus FP8 GEMM in the captured range.

`deep_gemm` currently returns BF16 output through this wrapper, so direct
`FP8 -> FP16` comparison is only available for the `cublaslt` backend. The
`deep_gemm` rows are compared against BF16 `F.linear`.

## Large shape: M=8192, N=5120, K=5120, runs=10

| Profile | Captured work | Kernel launches | NSYS kernel total | Kernel avg / iter | CUDA event avg | Kernel speedup |
|---|---|---:|---:|---:|---:|---:|
| `fp16_linear_f16` | FP16 `F.linear` | 10 | 31.151693 ms | 3115.169 us | 3.132950 ms | baseline |
| `fp8_cublaslt_gemm_f16` | FP8 GEMM-only, FP16 output | 20 | 15.301081 ms | 1530.108 us | 1.562246 ms | 2.04x vs FP16 |
| `bf16_linear_bf16` | BF16 `F.linear` | 10 | 31.140611 ms | 3114.061 us | 3.132963 ms | baseline |
| `fp8_deep_gemm_bf16` | FP8 GEMM-only, BF16 output | 10 | 15.800248 ms | 1580.025 us | 2.099181 ms | 1.97x vs BF16 |
| `fp8_deep_full_bf16` | activation quantize + FP8 GEMM | 20 | 16.778537 ms | 1677.854 us | 2.260589 ms | 1.86x vs BF16 |

Top kernels:

| Profile | Kernel | Count | Total | Avg | Share |
|---|---|---:|---:|---:|---:|
| `fp16_linear_f16` | `nvjet_hsh_192x192_64x4_1x1_v_bz_coopB_TNN` | 10 | 31.151693 ms | 3115.169 us | 100.0% |
| `fp8_cublaslt_gemm_f16` | `nvjet_qqhsh_128x128_128x6_1x2_h_bx_coopA_algo2_Ablk128_Bvec128_TNN` | 10 | 15.261818 ms | 1526.182 us | 99.7% |
| `fp8_cublaslt_gemm_f16` | PyTorch `direct_copy_kernel_cuda` | 10 | 0.039263 ms | 3.926 us | 0.3% |
| `bf16_linear_bf16` | `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 10 | 31.140611 ms | 3114.061 us | 100.0% |
| `fp8_deep_gemm_bf16` | `deep_gemm::fp8_gemm_kernel<..., block_m=128, ...>` | 10 | 15.800248 ms | 1580.025 us | 100.0% |
| `fp8_deep_full_bf16` | `deep_gemm::fp8_gemm_kernel<..., block_m=128, ...>` | 10 | 15.841689 ms | 1584.169 us | 94.4% |
| `fp8_deep_full_bf16` | `scale_1x128_kernel<__nv_bfloat16, __nv_fp8_e4m3, ...>` | 10 | 0.936848 ms | 93.685 us | 5.6% |

Large-shape conclusion: at kernel level, FP8 is about 2x faster than the
FP16/BF16 baseline. The full `deep_gemm` path loses some speedup to activation
quantization, but the quantize kernel is still only about 94 us per iteration.

## Small shape: M=128, N=5120, K=5120, runs=50

| Profile | Captured work | Kernel launches | NSYS kernel total | Kernel avg / iter | CUDA event avg | Kernel speedup |
|---|---|---:|---:|---:|---:|---:|
| `fp16_linear_f16` | FP16 `F.linear` | 100 | 3.104211 ms | 62.084 us | 0.067956 ms | baseline |
| `fp8_cublaslt_gemm_f16` | FP8 GEMM-only, FP16 output | 100 | 2.502170 ms | 50.043 us | 0.055844 ms | 1.24x vs FP16 |
| `bf16_linear_bf16` | BF16 `F.linear` | 100 | 3.098894 ms | 61.978 us | 0.067814 ms | baseline |
| `fp8_deep_gemm_bf16` | FP8 GEMM-only, BF16 output | 50 | 1.446982 ms | 28.940 us | 1.711052 ms | 2.14x vs BF16 kernel-only |
| `fp8_deep_full_bf16` | activation quantize + FP8 GEMM | 100 | 1.584363 ms | 31.687 us | 1.840825 ms | 1.96x vs BF16 kernel-only |

Top kernels:

| Profile | Kernel | Count | Total | Avg | Share |
|---|---|---:|---:|---:|---:|
| `fp16_linear_f16` | `nvjet_hsh_144x128_64x6_2x1_v_bz_splitK_TNN` | 50 | 2.823897 ms | 56.478 us | 91.0% |
| `fp16_linear_f16` | `cublasLt::splitKreduce_kernel<..., __half, ...>` | 50 | 0.280314 ms | 5.606 us | 9.0% |
| `fp8_cublaslt_gemm_f16` | `nvjet_qqhsh_128x128_128x6_4x1_v_bx_coopA_algo2_Ablk128_Bvec128_TNN` | 50 | 2.441850 ms | 48.837 us | 97.6% |
| `fp8_cublaslt_gemm_f16` | PyTorch `direct_copy_kernel_cuda` | 50 | 0.060320 ms | 1.206 us | 2.4% |
| `bf16_linear_bf16` | `nvjet_tst_144x128_64x6_2x1_v_bz_splitK_TNN` | 50 | 2.818798 ms | 56.376 us | 91.0% |
| `bf16_linear_bf16` | `cublasLt::splitKreduce_kernel<..., __nv_bfloat16, ...>` | 50 | 0.280096 ms | 5.602 us | 9.0% |
| `fp8_deep_gemm_bf16` | `deep_gemm::fp8_gemm_kernel<..., block_m=72, ...>` | 50 | 1.446982 ms | 28.940 us | 100.0% |
| `fp8_deep_full_bf16` | `deep_gemm::fp8_gemm_kernel<..., block_m=72, ...>` | 50 | 1.449963 ms | 28.999 us | 91.5% |
| `fp8_deep_full_bf16` | `scale_1x128_kernel<__nv_bfloat16, __nv_fp8_e4m3, ...>` | 50 | 0.134400 ms | 2.688 us | 8.5% |

Small-shape conclusion: the `deep_gemm` GPU kernel is fast, but the end-to-end
CUDA event time is not. For `fp8_deep_full_bf16`, NSYS sees only 31.687 us of
GPU kernel work per iteration, while CUDA event timing reports 1.840825 ms per
iteration. The missing time is outside the CUDA kernels in this summary, so the
small-M issue is likely host dispatch, wrapper overhead, or launch-path behavior
rather than Tensor Core math throughput.

By contrast, the `cublaslt` FP8 path has aligned kernel and CUDA-event timings
at small M: 50.043 us kernel time per iteration vs 55.844 us CUDA event time.

## Interpretation

1. Kernel-level FP8 is clearly faster than FP16/BF16 on H20.
2. Large M behaves as expected: GEMM-only FP8 is about 2x faster at kernel level.
3. Activation quantization overhead is modest: about 5.6% of large-shape full
   `deep_gemm` kernel time and about 8.5% of small-shape full `deep_gemm`
   kernel time.
4. The `deep_gemm` small-M performance regression is not caused by the GPU
   kernel itself. The next debugging step should trace CPU/runtime overhead
   around the `deep_gemm` Python/CUDA wrapper path.
5. Until that overhead is fixed, `cublaslt` is the safer backend for small M
   even on SM90, because its kernel-level and end-to-end timings stay close.

