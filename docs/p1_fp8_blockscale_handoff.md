# FP8 BlockScale — P1 + P2 + P3 Handoff

**Status:** P1 (cuBLASLt), P2 (SM89 Ada), P3 (SM90 Hopper deep_gemm) — code complete; H20/SM90 verification passed on 2026-05-17.<br>
**Author of code:** Claude (Opus 4.7) under user direction.<br>
**Fix/verification owner:** OpenAI Codex.<br>
**Out of scope (P4):** SM100/103 trtllm-gen cubins.

This document is the single source of truth for what was changed across the
three phases, why, and what the verifier needs to do.

---

## 0. Project plan & scope decisions

The FP8 block-scale feature was scoped and prioritised up front. These are
the decisions baked into the codebase — record here so a future agent doesn't
re-litigate them.

### Implementation order: **P1 → P3 → P2 → P4**

| Order | Phase | Why this rank |
|---|---|---|
| 1 | P1 — cuBLASLt | Smallest amount of new code (~400 LoC) and covers every SM where cuBLASLt 12.x supports VEC128/BLK128x128. Lets the rest of the pipeline (quantize op, dispatch, Linear module, tests) come online before any kernel-vendor work. |
| 2 | P3 — Hopper deep_gemm | Hopper is the primary deployment target. cuBLASLt on H100 works but is not the fastest path; deep_gemm is the DeepSeek-paper-grade kernel. Doing P3 second gets that performance unlocked early. |
| 3 | P2 — SM89 Ada | Smaller hardware target (L40/L4) than Hopper, so lower-priority. Implementation cost is also modest — pure CUTLASS templates, no JIT. |
| 4 | P4 — SM100/103 trtllm-gen | Deferred. Requires vendoring 109 prebuilt cubin files (3.2 MB) plus the trtllm-gen `KernelRunner`; the cuBLASLt fallback already covers Blackwell server. |

### Scope decisions

| Decision | Status | Rationale |
|---|---|---|
| Single GEMM (Linear-only) | In scope | Drop-in replacement for `nn.Linear`, mirrors `NVFP4DynamicLinear`. |
| MoE / grouped GEMM | **Out of scope** for P1-P3 | Would double the work (additional grouped op per backend); not needed by the current consumer. Re-evaluate when an MoE consumer appears. |
| Strided-batched GEMM | **Out of scope** | Same reasoning as MoE; not required by Linear. |
| Backward pass / training | **Out of scope** | FP8 block-scale is positioned as inference-only here. |
| Full upstream port (BF16 input variants, etc.) | **Out of scope** | The upstream `CutlassFp8BlockScaleGemmRunner` template covers `{bf16, fp8} x {bf16, fp8} -> bf16`; we ship only the FP8/FP8 -> BF16 case. The `bf16` input variants were primarily used by TRT-LLM's internal-quantize convenience paths, which lite doesn't need. |
| Activation / weight quantize op | In scope (own implementation) | Lite's `fp8_blockscale_quantize_*` op is a clean re-implementation supporting both scale layouts (`row_major` + `deepgemm`), not a copy of the TRT-LLM kernel. |

### Verification model

Initial implementation was delegated to a separate agent; the follow-up
verification pass rebuilt the .so on H20, ran GPU tests, and patched the build,
JIT include, cuBLASLt scale-layout, and FP8 tolerance issues found there.

If a kernel is wrong, the most likely root causes are listed in §8.

### Where P4 plugs in (when it lands)

See §10. The dispatch chain in `fp8_blockscale_gemm.py:_resolve_backend()`
is the single entry point — P4 only needs to vendor the cubins, add a host
wrapper similar to `deep_gemm_fp8_blockscale_gemm_op.cu`, and replace the
existing `NotImplementedError` branch for `"trtllm_gen"`.

---

## 1. Phase status overview

| Phase | Backend | Target SM | Status |
|---|---|---|---|
| P1 | `cublaslt` | any (cuBLASLt 12.x w/ VEC128 + BLK128x128 scale modes) | Code complete |
| P2 | `sm89` | SM89 only (Ada / L40 / L4) | Code complete |
| P3 | `deep_gemm` | SM90 only (Hopper / H100/H200/H20) | Code complete |
| P4 | `trtllm_gen` | SM100/103 (B100/B200/GB200) | Reserved (`NotImplementedError`) |

`auto` resolution:

| SM at runtime | Resolves to |
|---|---|
| 89 | `sm89` |
| 90 | `deep_gemm` |
| anything else | `cublaslt` |

---

## 2. File tree (all P1/P2/P3 deltas)

```
tllm_linear_lite/
├── quantize/
│   └── fp8_blockscale_quantize_op.cu          NEW  -- P1 CUDA quantize kernels + ops
├── gemm/
│   ├── cublaslt_fp8_blockscale_gemm.cpp        NEW  -- P1 cuBLASLt op
│   ├── sm89_fp8_blockscale_gemm_op.cu          NEW  -- P2 op (host wrapper)
│   ├── deep_gemm_fp8_blockscale_gemm_op.cu     NEW  -- P3 op (host wrapper)
│   ├── ada_blockwise/                          NEW  -- P2 vendored SM89 CUTLASS kernels
│   │   ├── sm89_fp8_gemm_1d1d.cuh                   byte-identical with TRT-LLM
│   │   └── sm89_utils.cuh                           byte-identical with TRT-LLM
│   └── deep_gemm/                              NEW  -- P3 vendored deep_gemm headers
│       ├── lite_compat.h                            NEW (the one patch file)
│       ├── compiler.cuh                             PATCHED (2 small edits — see §6)
│       ├── fp8_gemm.cuh                             byte-identical with TRT-LLM
│       ├── fp8_gemm_impl.cuh                        byte-identical with TRT-LLM
│       ├── jit_utils.cuh                            byte-identical with TRT-LLM
│       ├── mma_utils.cuh                            byte-identical with TRT-LLM
│       ├── nvrtc_cutlass.cuh                        byte-identical with TRT-LLM
│       ├── nvrtc_std.cuh                            byte-identical with TRT-LLM
│       ├── runtime.cuh                              byte-identical with TRT-LLM
│       ├── scheduler.cuh                            byte-identical with TRT-LLM
│       ├── tma_utils.cuh                            byte-identical with TRT-LLM
│       └── utils.cuh                                byte-identical with TRT-LLM
├── tllm_linear_lite/
│   ├── __init__.py                              MODIFIED  -- docstring lists 3 new ops
│   ├── fp8_blockscale_gemm.py                   NEW (P1, EXTENDED in P2/P3 dispatch + resolver)
│   ├── fp8_blockscale_linear.py                 NEW (P1, EXTENDED in P2/P3 to pick sf_layout)
│   └── quantize/
│       ├── __init__.py                          MODIFIED  -- re-export quantize wrappers
│       └── fp8_blockscale.py                    NEW  -- Python wrapper
├── tests/
│   ├── test_fp8_blockscale_quantize.py          NEW
│   ├── test_fp8_blockscale_gemm.py              NEW (P1) + EXTENDED (sm89 / deep_gemm cases, SM-gated)
│   └── test_fp8_blockscale_linear.py            NEW (P1) + EXTENDED (per-backend parametrize)
├── setup.py                                     MODIFIED  -- 2+1 new sources, +nvrtc/cuda link, deep_gemm include
└── docs/
    └── p1_fp8_blockscale_handoff.md             THIS FILE (rolling P1+P2+P3 handoff)
```

No NVFP4 / cutedsl / amax file was touched. Pre-existing FP4 tests are untouched.

---

## 3. Data flow (per backend)

All three backends share the same Python entry points:

```
nn.Linear  --from_linear-->  FP8BlockScaleDynamicLinear
                                  │
                                  │  __init__:  fp8_blockscale_quantize_weight(W)
                                  │             kernel: scale_128x128_kernel
                                  │             -> weight_fp8 [N,K], weight_sf [N/128, K/128] fp32
                                  ▼
forward(x [..., K]):
    resolved   = resolve_backend(self.gemm_backend, M=M, N=N, K=K, output_dtype=output_dtype)  # shape/dtype-aware
    sf_layout  = required_sf_layout(resolved)
        │  fp8_blockscale_quantize_act(x_2d, sf_layout=sf_layout)
        │  kernel: scale_1x128_kernel<SF_LAYOUT=0|1>
        │  --> act_fp8 [M,K], act_sf [...]   (shape depends on layout)
        ▼
    fp8_blockscale_gemm(act_fp8, weight_fp8, act_sf, weight_sf, backend=resolved)
        │
        │  cublaslt  : torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm    (any SM)
        │              VEC128_32F (act) + BLK128x128_32F (weight) -- row-major sf_a
        │  sm89      : torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm        (SM89 only)
        │              ada_blockwise CUTLASS kernel -- deepgemm sf_a
        │  deep_gemm : torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm   (SM90 only)
        │              NVRTC JIT-compiled kernel -- deepgemm sf_a
        ▼
    out [M, N] bf16 (or specified dtype)
    out += bias   (post-GEMM; no epilogue fusion in any backend yet)
        ▼
    out.reshape(*x.shape[:-1], N)
```

`resolve_backend("auto", M=..., N=..., K=..., output_dtype=...)` +
`required_sf_layout(resolved)` are the two functions the Linear module uses at
quantize time to pick the right `sf_layout`. They are also exported for users
that want to call `fp8_blockscale_gemm` directly.

---

## 4. Scale-factor layout — still the one tricky bit

The activation-scale layout differs across backends:

| Backend     | sf_layout    | Shape                | Storage              |
|------------|--------------|----------------------|----------------------|
| cublaslt    | `row_major`  | (M, K/128)           | row-major FP32       |
| sm89        | `deepgemm`   | (K/128, pad4(M))     | row-major FP32       |
| deep_gemm   | `deepgemm`   | (K/128, pad4(M))     | row-major FP32       |

The two layouts encode **identical scale values**; they only differ in linear
arrangement. `scale_1x128_kernel<SF_LAYOUT>` produces either at compile time,
via a single template parameter (no runtime branch).

Weight scale `[ceil(N/128), ceil(K/128)] row-major FP32` is layout-stable —
all three backends accept the same buffer.

---

## 5. Ops registered

```python
# P1 — works everywhere cuBLASLt does FP8 1x128/128x128
torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm(
    Tensor a,             # [M, K] FP8 E4M3
    Tensor b,             # [N, K] FP8 E4M3
    Tensor scale_a,       # [M, K/128] fp32 row-major
    Tensor scale_b,       # [N/128, K/128] fp32 row-major
    ScalarType? out_dtype=None,
) -> Tensor [M, N]

# P2 — SM89 only
torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm(
    Tensor a, Tensor b,
    Tensor scale_a,       # [K/128, pad4(M)] fp32 row-major (DeepGemm layout)
    Tensor scale_b,       # [N/128, K/128] fp32 row-major
    ScalarType? out_dtype=None,
) -> Tensor               # BFloat16 only

# P3 — SM90 only
torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm(
    Tensor a, Tensor b,
    Tensor scale_a,       # [K/128, pad4(M)] fp32 row-major (DeepGemm layout)
    Tensor scale_b,       # [N/128, K/128] fp32 row-major
    ScalarType? out_dtype=None,
) -> Tensor               # BFloat16 only

# Quantize (shared)
torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128(
    Tensor input, int sf_layout=0, bool use_ue8m0=False,
) -> (Tensor fp8, Tensor scales)
torch.ops.tllm_linear_lite.fp8_blockscale_quantize_128x128(Tensor input)
    -> (Tensor fp8, Tensor scales)
```

Recommended Python entry points:

```python
from tllm_linear_lite.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,    # kwargs: sf_layout, use_ue8m0
    fp8_blockscale_quantize_weight,
)
from tllm_linear_lite.fp8_blockscale_gemm import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear
```

---

## 6. The deep_gemm vendor — what was patched

`gemm/deep_gemm/` is a byte-identical copy of
`TensorRT-LLM/cpp/include/tensorrt_llm/deep_gemm/` **except for two files**:

1. **`gemm/deep_gemm/lite_compat.h`** — NEW shim that provides:
   - `tensorrt_llm::common::getSMVersion()` / `getMultiProcessorCount()`
   - `TLLM_LOG_INFO` / `TLLM_LOG_WARNING` / `TLLM_LOG_ERROR` / `TLLM_THROW` macros
   - `tllm_linear_lite::dg_log::get_jit_include_dirs()` — the lite-side
     replacement for the upstream `pip show tensorrt_llm` lookup
2. **`gemm/deep_gemm/compiler.cuh`** — patched in two places:
   - Added `#include "lite_compat.h"` near the top
   - Replaced the `getJitIncludeDirs()` body (the function that originally
     spawned `popen("pip show tensorrt_llm")`) with a call to
     `tllm_linear_lite::dg_log::get_jit_include_dirs()`

NVRTC at runtime resolves `<deep_gemm/nvrtc_std.cuh>`,
`<deep_gemm/nvrtc_cutlass.cuh>`, `<deep_gemm/fp8_gemm_impl.cuh>` through the
include directories that `get_jit_include_dirs()` returns. The lookup
strategy is:

1. Env var `TLLM_LINEAR_LITE_DG_INCLUDE_DIR` (semicolon-separated paths)
2. CUDA toolkit include directories (`CUDA_HOME/include`, `CUDA_PATH/include`,
   `/usr/local/cuda/include`) for headers such as `<cuda_bf16.h>`
3. Otherwise, the directory containing `lite_compat.h` (derived from
   `__FILE__` at compile time), which points at `<repo>/gemm` — that
   directory contains the `deep_gemm/` subdirectory NVRTC needs.

If you move the source tree after building (e.g. ship the .so to another
machine without sources), set `TLLM_LINEAR_LITE_DG_INCLUDE_DIR=<path>` so
NVRTC can find the headers.

### deep_gemm runtime env vars (inherited from upstream)

| Variable | Effect |
|---|---|
| `TRTLLM_DG_CACHE_DIR` | Override the JIT cache dir (default: `~/.cache/tllm_linear_lite_dg/cache`) |
| `TRTLLM_DG_JIT_DEBUG=1` | Print compile commands + timings |
| `TRTLLM_DG_JIT_USE_NVCC=1` | Use external `nvcc` (default: NVRTC) |
| `TRTLLM_DG_JIT_DUMP_CUBIN=1` | Dump the generated cubin to the cache dir |
| `TRTLLM_DG_NVCC_COMPILER=<path>` | Override nvcc path (only when NVCC mode is on) |
| `TLLM_LINEAR_LITE_DG_INCLUDE_DIR` | NEW — override NVRTC include dirs |
| `TLLM_LINEAR_LITE_DG_DEBUG=1` | NEW — enable INFO-level shim logs |

---

## 7. Build & smoke-run

```bash
cd /home/scratch.georgel_gpu/projects/tllm_linear/tllm_linear_lite
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 pip install -e . --no-build-isolation -v
python -c "
import tllm_linear_lite, torch
ops = torch.ops.tllm_linear_lite
for name in ('cublaslt_fp8_blockscale_gemm',
             'sm89_fp8_blockscale_gemm',
             'deep_gemm_fp8_blockscale_gemm',
             'fp8_blockscale_quantize_1x128',
             'fp8_blockscale_quantize_128x128'):
    assert hasattr(ops, name), name
print('all ops registered')
"
```

### Likely build issues to watch for

1. **CUDA 12.x vs NVFP4 sources.** `setup.py` defaults to `TLLM_LINEAR_LITE_BUILD_MODE=auto`: CUDA < 13.1 builds FP8-only; CUDA >= 13.1 enables the full NVFP4/FP4 source set. Force `TLLM_LINEAR_LITE_BUILD_MODE=full` only on CUDA 13.1+ Blackwell systems.
2. **NVRTC / libcuda not found at link.** `setup.py` adds `libraries=['cublasLt', 'nvrtc', 'cuda']`. If the CUDA toolkit is installed in a non-standard place, set `CUDA_HOME` so PyTorch's `BuildExtension` knows where to look.
3. **deep_gemm header compile errors.** `compiler.cuh` is included only from `deep_gemm_fp8_blockscale_gemm_op.cu` (ODR: it has non-`inline` free functions like `getJitIncludeDirs`, `gemm_type_to_string`, `getDefaultUserDir`). If a future PR includes `deep_gemm/fp8_gemm.cuh` from a second TU, expect link-time multiple-definition errors — make those headers `inline` or include them only once.
4. **`sm89_fp8_blockscale_gemm_op.cu` requires SM89 PTX support.** `nvcc_flags` doesn't currently restrict per-source archs, so this TU will be built for every arch in `TORCH_CUDA_ARCH_LIST`. The kernel body is guarded by `__CUDA_ARCH__ >= 890`; compilation should succeed on every arch but the device kernel is empty on non-SM89. If you see "MMA op SM89_16x8x32... not enabled" at runtime, the `TORCH_CHECK(sm == 89)` ahead of launch should have already caught the misuse.
5. **`deep_gemm_fp8_blockscale_gemm_op.cu` pulls in massive header chains.** Expect this single TU to take noticeable build time (~30-60 s typical). It also produces a large object file (~tens of MB) due to the inlined CUTLASS templates.
6. **`cuda_fp8.h` / `__nv_cvt_float_to_e8m0`.** Needs CUDA 12.x. The same constraint already applied to P1.

---

## 8. Verification plan

```bash
pytest tests/test_fp8_blockscale_quantize.py -v       # CUDA, any SM
pytest tests/test_fp8_blockscale_gemm.py     -v        # CUDA, any SM
pytest tests/test_fp8_blockscale_linear.py    -v        # CUDA, any SM
```

What the tests cover:

| Test | When it runs | What it checks |
|---|---|---|
| `test_quantize_1x128_row_major_reconstructs` | always | FP8 round-trip within `amax/20` |
| `test_quantize_1x128_layouts_agree` | always | row_major vs deepgemm bit-exact |
| `test_quantize_1x128_ue8m0` | always | UE8M0 scales are 2^k |
| `test_quantize_128x128_reconstructs` | always | FP8 round-trip within `amax/20` |
| `test_cublaslt_fp8_blockscale_gemm_matches_reference` | always | cuBLASLt vs FP32 ref < 5% |
| `test_sm89_backend_matches_reference` | SM89 only | sm89 vs FP32 ref < 5% |
| `test_deep_gemm_backend_matches_reference` | SM90 only | deep_gemm vs FP32 ref < 5% |
| `test_resolve_backend_follows_sm_version` | always | auto resolution policy |
| `test_dispatch_auto_matches_resolved_backend` | always | auto == explicit (bit-exact) |
| `test_dispatch_rejects_unimplemented_backend` | always | `trtllm_gen` raises NotImplementedError |
| `test_from_linear_matches_within_fp8_tolerance` | always | Linear module vs nn.Linear < 10% |
| `test_linear_per_backend` (parametrized) | SM-gated | each backend Linear < 10% |
| `test_state_dict_roundtrip` | always | save/load preserves output |

Acceptance: all tests green on the target hardware. If a single test fails,
the bug is most likely in one of these three places:

- **Quantize scale-layout indexing** (`fp8_blockscale_quantize_op.cu:_dispatch`)
- **cuBLASLt A/B-swap idiom** (`cublaslt_fp8_blockscale_gemm.cpp`)
- **deep_gemm JIT include path** if NVRTC fails to find `<deep_gemm/...>` headers

The deep_gemm path has a meaningful first-call latency (hundreds of ms) for
JIT compilation. Tests time out at pytest's default 5min, which should be
plenty even with a cold cache.

---

## 9. Known limitations / gotchas

P1 limitations (still apply):

1. `use_ue8m0=True` only affects act-scale rounding; storage stays FP32.
2. No epilogue bias fusion in any backend.
3. cuBLASLt: M must be a multiple of 4, K must be a multiple of 128, and N must be multiple of 16.
4. cuBLASLt heuristic picks the first algo — no autotune.

P2 (`sm89`) new limitations:

5. Kernel tile is hard-coded at `<32, 128, 128>` with 3 stages, matching
   TRT-LLM `gemm_dispatch_sm89`. **N must be a multiple of 128.**
6. BFloat16 output only.
7. The kernel performs best at large M (≥ 128). For small M, prefer cuBLASLt
   on Ada — but `auto` will still resolve to sm89 on SM89; explicitly pass
   `backend="cublaslt"` if you have a small-M decode path.

P3 (`deep_gemm`) new limitations:

8. **First-call JIT latency.** Each new (N, K, block_m, block_n, num_stages,
   num_tma_multicast, GemmType) tuple takes hundreds of ms to compile.
   Subsequent calls hit either the in-memory or on-disk cache.
9. **JIT cache pollution.** `~/.cache/tllm_linear_lite_dg/` accumulates one
   directory per shape. Clear it periodically or set `TRTLLM_DG_CACHE_DIR`.
10. BFloat16 output only.
11. SwapAB is used internally for `shape_m < 32`; the kernel itself handles
    this, no caller-visible effect.

---

## 10. Where to look next (P4 entry point)

`fp8_blockscale_gemm.py:_resolve_backend()` and the dispatch chain in the
same file are where P4 (`trtllm_gen`) plugs in. Implementing P4 means:

1. Vendor the trtllm-gen cubin archive (`trtllmGen_gemm_export/cubins/*.cubin.tar.zst`,
   ~3.2 MB, 109 files) plus `KernelRunner.{h,cpp}` from TRT-LLM.
2. Write a host wrapper similar to `deep_gemm_fp8_blockscale_gemm_op.cu`.
3. Replace the `NotImplementedError` branch for `"trtllm_gen"`.
4. Update `_resolve_backend()`: on SM100/103 prefer `trtllm_gen` over `cublaslt`.
5. Set `_BACKEND_SF_LAYOUT["trtllm_gen"]` to whatever the trtllm-gen cubins
   actually want (likely `row_major` based on the kernel naming, but verify).

P4 is the only phase that doesn't fit the "vendor source + rebuild" pattern
because the kernels are binary-only artifacts from the trtllm-gen toolchain.

---

## 11. H20 verification results

Hardware / runtime:

- GPU: NVIDIA H20-3e, SM90
- Container: NVIDIA PyTorch 25.05, PyTorch 2.8.0a0, CUDA Toolkit 12.9
- Build command: `CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 pip install -e . --no-build-isolation -v`

Results:

- Build passed with FP8-only source selection on CUDA 12.9: `fp8_blockscale_quantize_op.cu`, `cublaslt_fp8_blockscale_gemm.cpp`, `sm89_fp8_blockscale_gemm_op.cu`, `deep_gemm_fp8_blockscale_gemm_op.cu`.
- `unset TLLM_LINEAR_LITE_DG_INCLUDE_DIR` was used for test runs; deep_gemm JIT found CUDA headers and vendored headers through the built-in include discovery.
- `python -m pytest tests/test_fp8_blockscale_quantize.py tests/test_fp8_blockscale_gemm.py tests/test_fp8_blockscale_linear.py -q -s`: 48 passed, 5 skipped, 1 warning.
- Small dynamic-linear smoke before shape-aware auto policy, shape `(M,N,K)=(128,1024,1024)`:
  - old `backend=auto` (SM90 resolved to deep_gemm): `bf16_ms=0.0156`, `fp8_ms=1.7408`, `max_rel_err=0.0385`.
  - `backend=cublaslt`: `bf16_ms=0.0152`, `fp8_ms=0.0563`, `max_rel_err=0.0385`.
  - Current auto policy should choose `cublaslt` for this small-M shape when cuBLASLt constraints are satisfied.

Remaining open items:

- **SM89 build correctness.** The vendored CUTLASS in lite (`3rdparty/cutlass`)
  must include `cute/arch/mma.hpp`, `cutlass/arch/mma.h`, `cute/atom/mma_atom.hpp`
  etc. used by `ada_blockwise/sm89_utils.cuh`. If those are missing/old,
  expect a compile-time failure on `SM89_16x8x32_F32F8F8F32_TN`.
