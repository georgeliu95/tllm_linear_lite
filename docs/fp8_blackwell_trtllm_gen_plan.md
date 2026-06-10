# FP8 BlockScale Blackwell trtllm-gen Backend — Implementation Plan

## Goal Description

Implement the `trtllm_gen` FP8 block-scale GEMM backend in `tllm_linear_lite` for NVIDIA Blackwell server GPUs (SM100 / SM103). The backend computes `out[M, N] = act_fp8[M, K] @ weight_fp8[N, K]^T` for FP8 E4M3 activations and weights with FP32 block scales, producing BF16 output, by vendoring TensorRT-LLM's `trtllm-gen` generated GEMM export interface plus the `TrtllmGenGemmRunner` boundary and embedding the generated cubin payloads into the extension — with **no dependency on the TensorRT-LLM Python or C++ runtime**.

The work is exposed as a new direct op `torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm`, wired into the existing `fp8_blockscale_gemm()` dispatcher and the `resolve_backend("auto", ...)` policy. The whole backend is **build-gated and OFF by default** so the package keeps building in FP8-only mode on non-Blackwell / CUDA 12.x environments.

Scope is the regular Linear GEMM only. MoE, batched GEMM, the SM120 GeForce E8M0 path, and TRT-LLM's `fp8_swap_ab_gemm` fast path are explicitly out of scope.

> The complete design rationale is preserved verbatim in the **Original Design Draft** section at the bottom of this document. This plan is a superset: it incorporates every draft requirement plus the facts verified during planning and the Claude/Codex convergence outcome.

### Verified ground-truth facts feeding this plan

These were confirmed by reading source during planning; the implementation relies on them.

- **Source is vendored from a pinned upstream into this repo.** The `trtllm-gen` GEMM export tree is taken from TensorRT-LLM `v1.3.0rc17` (commit `a422420db9`): `KernelRunner.{cpp,h}`, `trtllmGen_gemm_export/` (`GemmInterface.h`, `GemmOptions.h`, `KernelMetaInfo.h`, `KernelParams.h`, `KernelTraits.h`, `Enums.h`, `TmaDescriptor.h`, `trtllm/gen/*`), `trtllmGen_gemm_export/cubins/*.cubin.tar.zst` (109 archives, ~2.6 MB; ~3.2 MB with headers), and `cpp/include/tensorrt_llm/common/cubinIncbin.h`. These are copied INTO `tllm_linear_lite` (cubins tracked via git-LFS) so the build and runtime never read an external checkout; the upstream tree is used only as the one-time vendoring source. flashinfer independently vendors the same export tree, confirming portability.
- **Cubin embedding is build-time, not runtime.** Upstream CMake `tllm_add_cubin_archive_sources` runs `cmake -E tar xf` to extract `.cubin.tar.zst` to raw `.cubin`, then the assembler `.incbin`s the raw bytes (via `TLLM_INCBIN_NS`) using `-Wa,-I<extract_dir>`. There is **no runtime zstd/tar dependency**. The emitted symbols are Itanium-mangled in the namespace declared by `KernelMetaInfo.h`.
- **The config table references all 109 cubin symbols.** `KernelMetaInfo.h` statically declares and references every `extern unsigned char const <stem>_cubin[]`. Keeping it unmodified requires embedding all 109 symbols; a subset would require trimming/regenerating the table.
- **The runner is host C++.** `TrtllmGenGemmRunner` + `GemmInterface` load cubins via the CUDA Driver API (`cuModuleLoadData`) at runtime; no `__global__` device code is compiled for them. The INCBIN aggregator is a host `.cpp` assembled with `-Wa,-I`. The build links `libcuda`.
- **The runner swaps A/B internally** when `transposeMmaOutput=true` (`mPtrA=b`, `mPtrSfA=bScale`, `mPtrB=a`, `mPtrSfB=aScale`), so the op caller passes natural order `(act, actScale, weight, weightScale)`; no pre-swap in Python or the op.
- **The upstream thop wrapper** `fp8_block_scale_gemm_blackwell` requires FP8 E4M3 inputs, FP32 scales, `K % 16 == 0`, `N % 16 == 0`, BF16 output; constructs `TrtllmGenGemmRunnerOptions{eltTypeA=E4m3, outputType=Bfloat16, deepSeekFp8=true, transposeMmaOutput=true}`; allocates workspace per call as an `at::empty({bytes}, kChar)` CUDA tensor; then calls `getWorkspaceSizeInBytes` and `run`.
- **The lite quantizer already produces row-major scales.** `quantize/fp8_blockscale_quantize_op.cu` supports `sf_layout="row_major"` → activation scale `[M, K/128]` FP32 row-major, and `sf_layout="deepgemm"` → `[K/128, pad4(M)]`. Weight scale is `[ceil(N/128), K/128]` FP32. If `trtllm_gen` consumes the row-major `[M, K/128]` activation scale, **no quantizer change is needed**.
- **Op presence is currently all-or-nothing.** `tllm_linear_lite/__init__.py` loads `_C*.so` via `torch.ops.load_library` with no `try/except` and no `_op_is_built` helper. A gate-off build simply does not register the new op while all other ops still load, so a `hasattr(torch.ops.tllm_linear_lite, name)` guard is sufficient.
- **No local GPU.** The dev node has no GPU (`nvidia-smi` unavailable). Compilation against the Blackwell cubins and all numerical/performance validation must run on a B200 / SM100 node.

## Acceptance Criteria

Each criterion lists positive tests (expected to PASS when satisfied) and negative tests (expected to FAIL / be rejected when the implementation is correct).

- AC-1: **Vendored sources build behind an opt-in gate** (`TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN`, default OFF) without breaking existing builds.
  - Positive Tests:
    - With the gate OFF, `pip install -e .` and `import tllm_linear_lite` succeed unchanged on the current CUDA-less / non-Blackwell node, and all existing FP8 ops (`cublaslt_fp8_blockscale_gemm`, `sm89_fp8_blockscale_gemm`, `deep_gemm_fp8_blockscale_gemm`) remain registered.
    - With the gate OFF, no zstd tooling is required to build.
    - With the gate ON in a Blackwell-capable CUDA 13.x container, the extension links and `nm -C --defined-only` on the built object/`.so` shows every cubin symbol referenced by `KernelMetaInfo.h` is defined.
  - Negative Tests:
    - With the gate ON but one cubin archive missing, the build fails loudly (link-time undefined reference or an explicit build-helper error), never silently producing a half-populated table.
    - With the gate OFF, `hasattr(torch.ops.tllm_linear_lite, "trtllm_gen_fp8_blockscale_gemm")` is `False` and importing the package does not crash.
- AC-2: **Direct op correctness on SM100 / SM103.** The op `trtllm_gen_fp8_blockscale_gemm(act_fp8[M,K], weight_fp8[N,K], act_sf, weight_sf, output_dtype=None)` requires FP8 E4M3 inputs, FP32 scales, `K % 128 == 0`, `N % 16 == 0`, contiguous tensors, and returns BF16 `[M, N]`.
  - Positive Tests:
    - On B200/SM100, op output matches a dequantize-FP8-then-matmul reference (`a_deq @ b_deq.T`) within the agreed tolerance (see AC-2.1) across the TRT-LLM shape matrix (the `(K, N)` pairs in §Validation, with `M ∈ {7, 64, 128, 4096}`).
    - Repeated calls, multiple shapes, and multiple CUDA streams within one process all produce correct results (workspace-lifetime / module-cache stress).
    - Output dtype is BF16 and shape is `[M, N]`.
  - Negative Tests:
    - Calling on an unsupported SM (89/90/120) raises a clear error.
    - Requesting a non-BF16 output dtype raises a clear error.
    - `N % 16 != 0`, `K % 128 != 0`, or a non-contiguous input raises a clear error.
  - AC-2.1: **Numerical tolerance (assumed directional default; see DEC-3).** Start with the existing-test convention — dequantize-FP8 reference with max relative error `< 5%` — as the merge gate, and additionally check TRT-LLM unit-test shapes against `atol=1e-3, rtol=1e-3` once measured on B200; tighten toward `1e-3` where the hardware supports it.
    - Positive: dequant-reference relative error `< 5%` on all matrix shapes.
    - Negative: an injected `±` scale-magnitude perturbation produces a reference mismatch that the test detects (the tolerance is not so loose it hides real errors).
- AC-3: **Activation scale-factor layout is proven, not assumed.** An analysis task identifies the exact in-memory FP32 activation-scale layout the kernel consumes (via the TRT-LLM unit test plus `KernelParams`). A new quantizer layout is added **only if** the proven layout differs from the existing `row_major` / `deepgemm` layouts.
  - Positive Tests:
    - With the proven-correct layout, the AC-2 dequant-reference test passes.
    - `_BACKEND_SF_LAYOUT["trtllm_gen"]` is set to the proven layout name and documented.
  - Negative Tests:
    - A shape-incompatible wrong layout (e.g. a deliberately transposed `[K/128, M]` tensor passed where `[M, K/128]` is expected) raises in the op's shape validation.
    - A shape-compatible-but-semantically-wrong layout causes the dequant-reference correctness test to FAIL (a dedicated negative test asserting the backend is sensitive to layout correctness).
- AC-4: **Python dispatcher and auto policy.** `_op_is_built` exists and is used in the explicit-backend path.
  - Positive Tests:
    - `fp8_blockscale_gemm(..., backend="trtllm_gen")` runs on SM100/103 when the op is built.
    - After B200 validation enables it, `resolve_backend("auto", sm=100, M=7, N=2112, K=7168, output_dtype=bf16)` returns `"trtllm_gen"`.
    - `resolve_backend("auto", sm=100, output_dtype=float16, ...)` returns `"cublaslt"` when cuBLASLt supports the shape.
  - Negative Tests:
    - Explicit `backend="trtllm_gen"` when the op is not built / SM is unsupported / dtype is not BF16 / shape is unsupported raises a clear, actionable error through dispatcher logic (not a bare op-missing `AttributeError`).
    - A shape-less `resolve_backend("auto", sm=100)` does not return a backend whose activation-scale layout would mislead a downstream quantize call; the shape-less contract is documented.
- AC-5: **Linear and SVDQuant coverage with no new Linear API.**
  - Positive Tests:
    - `FP8BlockScaleDynamicLinear.from_linear(..., gemm_backend="auto")` and `gemm_backend="trtllm_gen"` produce BF16 output matching a BF16/dequant reference within FP8 tolerances on B200.
    - `SVDQuantFP8BlockScaleLinear.from_linear(..., gemm_backend="auto"/"trtllm_gen")` passes its existing numerical tests with the new backend.
    - Bias is added exactly once, post-GEMM.
  - Negative Tests:
    - An unsupported dtype (e.g. FP16 request) falls back to cuBLASLt where cuBLASLt supports the shape, rather than erroring.
- AC-6: **Performance methodology report.** Reports separate (a) first-call module-load latency, (b) warmed direct-op latency, (c) full Python path (activation quantize + GEMM + bias), and (d) `FP8BlockScaleDynamicLinear.forward()` latency.
  - Positive Tests:
    - The report states median + IQR, includes a cuBLASLt baseline, and labels each percentage delta explicitly as faster or slower.
    - The report records hardware, driver, CUDA toolkit, PyTorch version, the vendored TRT-LLM tag, and container image alongside the numbers.
  - Negative Tests:
    - A report that uses an ambiguous `+20%` without a faster/slower label, or that folds first-call module load into warmed latency, is rejected in review.
- AC-7: **Packaging and provenance.** The vendored cubins (git-LFS-tracked in this repo), export/generated headers, compat headers, and build-helper inputs ship in the sdist/wheel; TRT-LLM copyright headers are preserved; a NOTICE / vendoring manifest records the upstream tag and commit. The build and runtime depend on no external TRT-LLM checkout or co-located sibling path.
  - Positive Tests:
    - A built wheel/sdist contains the cubin payloads and required headers, and the package loads and runs the backend without `../TensorRT-LLM` present on the system (verified through `importlib.resources`-style installed-path inspection, not repo-relative paths).
    - The repo contains a NOTICE / manifest naming upstream `v1.3.0rc17` (commit `a422420db9`), the source path, and the embedded cubin set.
  - Negative Tests:
    - Build, install, and runtime must NOT read from any external `../TensorRT-LLM` checkout or co-located sibling; with the adjacent checkout absent, a fresh clone (plus `git lfs pull`) on any node still builds and runs the backend.

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)
All of AC-1 through AC-7 satisfied: the runner + generated export interface + compat layer vendored; all 109 cubins embedded; the direct op correct on the full TRT-LLM shape matrix on B200; `auto` switched to `trtllm_gen` on SM100/103 for BF16 supported shapes *after* validation; dequant + BF16 + negative-layout + stress tests in place; Linear and SVDQuant covered; a performance report with the required disclosures; and packaging + provenance complete. The implementation stops at regular Linear GEMM and does not add MoE, BMM, SM120, or `fp8_swap_ab`.

### Lower Bound (Minimum Acceptable Scope — the GPU-less floor)
A dormant, gate-OFF vendoring change: the runner + export tree + compat layer + cubins are vendored, the build helper and `setup.py` gate work, and packaging/provenance is complete, such that a gate-OFF install/import is byte-for-byte unchanged in behavior and the backend is present-but-not-advertised-as-validated. This floor is reachable on any node with no GPU and no external TRT-LLM checkout, since the cubins travel with the repo (git-LFS). Every criterion that claims direct-op correctness, SM100/103 runtime behavior, `auto` enablement, stress, or performance (AC-2, AC-3 positive, AC-5, AC-6, and the `auto` half of AC-4) requires a B200 node and is gated on DEC-2 (B200 access).

### Allowed Choices
- Can use (the chosen path): vendor `TrtllmGenGemmRunner` + `trtllmGen_gemm_export` + a small lite compat layer + the 109 cubins INTO this repo, with `.cubin.tar.zst` tracked via git-LFS; keep `KernelMetaInfo.h` unmodified (embed all 109); a Python build helper that extracts the in-repo cubins and reproduces the INCBIN aggregation under setuptools.
- Can use (fallback): plain `git add` of the cubins instead of git-LFS (acceptable given the ~2.6 MB, rarely-changing payload), or committing pre-extracted raw `.cubin` plus a checked-in aggregator `.cpp` to avoid the build-time zstd dependency.
- Cannot use: any dependency on the TensorRT-LLM Python/C++ runtime or `torch.ops.trtllm.*` as the backend; a git-submodule of TensorRT-LLM (≈2.9 GB working tree to use ~3.2 MB) or any build-time read of a co-located `../TensorRT-LLM` sibling (local-only, not node-portable); runtime loading of cubins from a loose external `cubins/` directory; enabling `auto → trtllm_gen` before correctness is proven on B200.
- Cannot include (this iteration): MoE / grouped GEMM, batched GEMM, the SM120 GeForce E8M0 transformed-scale path, and the `fp8_swap_ab_gemm` Linear fast path.

## Feasibility Hints and Suggestions

> Reference only — one possible path, not a mandate.

### Conceptual Approach

```
fp8_blockscale_gemm.py (dispatcher)
  └─ torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm   (new op)
       └─ gemm/trtllm_gen_fp8_blockscale_gemm_op.cpp             (op wrapper, mirrors cublaslt op)
            └─ gemm/trtllm_gen/KernelRunner.{cpp,h}              (vendored TrtllmGenGemmRunner)
                 └─ trtllmGen_gemm_export/GemmInterface.h        (cuModuleLoadData + launch)
                      └─ KernelMetaInfo.h ──referenced──> 109 INCBIN-embedded cubin symbols
```

- Op wrapper mirrors `gemm/cublaslt_fp8_blockscale_gemm.cpp`: `TORCH_LIBRARY_FRAGMENT` def + `TORCH_LIBRARY_IMPL(CUDA)` impl; validate CUDA / contiguous / dtype / dims / `K%128` / `N%16` / scale shapes; allocate `out = at::empty({m, n}, act.options().dtype(BFloat16))`; get the stream via `at::cuda::getCurrentCUDAStream(dev).stream()` under a `CUDAGuard`; allocate `workspace = at::empty({bytes}, kChar)` per call; construct `TrtllmGenGemmRunnerOptions{E4m3, Bfloat16, deepSeekFp8=true, transposeMmaOutput=true}`; call `getWorkspaceSizeInBytes` then `run(m, n, k, act, actScale, weight, weightScale, out, nullptr, nullptr, workspace, stream, device)`.
- Compat layer (`gemm/trtllm_gen/lite_compat/`) replaces only what `KernelRunner`/`GemmInterface` use: `TLLM_CHECK_WITH_INFO` → `TORCH_CHECK`; `tensorrt_llm::common::getSMVersion()` → a `cudaDeviceGetAttribute` helper; `getEnvEnablePDL()` → a `getenv` helper; `TRTLLM_NAMESPACE_BEGIN/END` → a tiny `config.h` shim; vendor `cubinIncbin.h`.
- Build helper (`build_support/gen_trtllm_gen_cubin_aggregator.py`, invoked from `setup.py` when the gate is on): extract each in-repo (git-LFS) `.cubin.tar.zst` under `gemm/trtllm_gen/trtllmGen_gemm_export/cubins/` to a build dir; emit one aggregator `.cpp` containing `TLLM_INCBIN`-style entries whose symbols and namespace match `KernelMetaInfo.h` exactly; append the aggregator and op/runner sources to `sources`; add `-Wa,-I<extract_dir>` to the C++ compile args and link `libcuda`.
- Dispatcher: add a real `trtllm_gen` branch in `fp8_blockscale_gemm()` and an `_op_is_built` guard; add `_trtllm_gen_supported(sm, M, N, K, output_dtype)` and wire it into `resolve_backend("auto", ...)` for `sm in {100, 103}`, keeping the cuBLASLt fallback for `M%4==0` BF16 shapes (note: `trtllm_gen` is the only Blackwell path for `M%4!=0` shapes).

### Relevant References
- `tllm_linear_lite/fp8_blockscale_gemm.py` — dispatcher, `_BACKENDS`, `_BACKEND_SF_LAYOUT`, `resolve_backend`, `_format_backend_error`.
- `gemm/cublaslt_fp8_blockscale_gemm.cpp` — the closest BF16-output op-wrapper template.
- `quantize/fp8_blockscale_quantize_op.cu` and `tllm_linear_lite/quantize/fp8_blockscale.py` — existing `row_major` / `deepgemm` scale layouts.
- `tllm_linear_lite/fp8_blockscale_linear.py`, `tllm_linear_lite/svdquant_fp8_linear.py` — Linear modules that already resolve the backend before quantizing; `_VALID_BACKENDS` already includes `trtllm_gen`.
- `setup.py` — `TLLM_LINEAR_LITE_BUILD_MODE` gating and `TORCH_CUDA_ARCH_LIST` handling to mirror.
- `tests/test_fp8_blockscale_gemm.py` — per-backend tests, `skipif(_sm_version())`, dequant reference, tolerances.
- TensorRT-LLM `v1.3.0rc17` (commit `a422420db9`) — used once as the vendoring source (NOT a build/runtime dependency): `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/` (runner, export tree, cubins), `cpp/include/tensorrt_llm/common/cubinIncbin.h`, `cpp/tensorrt_llm/thop/fp8BlockScalingGemm.cpp` (reference wrapper), and the SM100 unit test for the scale-layout proof.

## Dependencies and Sequence

### Milestones
1. **Layout proof + source import (no dispatch change).**
   - Phase A: prove the activation scale-factor layout (analyze).
   - Phase B: vendor runner + export tree + compat + cubins, preserving license headers.
   - Phase C: build helper + `setup.py` opt-in gate + packaging/provenance; verify gate-OFF and (on B200) gate-ON builds.
2. **Direct op + correctness.**
   - Phase A: add the op wrapper.
   - Phase B: direct-op tests (dequant reference, stress, negative layout) on B200.
3. **Dispatcher integration (explicit first, auto after validation).**
   - Phase A: `_op_is_built` + explicit `backend="trtllm_gen"` wiring + error paths.
   - Phase B: enable `auto → trtllm_gen` on SM100/103 only after Milestone 2 correctness passes.
4. **Linear/SVDQuant coverage + performance.**
   - Phase A: Linear and SVDQuant tests.
   - Phase B: performance report with the required disclosures.

Dependency notes: layout proof and source import are independent and can proceed in parallel, but the op wrapper must not freeze its scale-shape contract until the layout proof completes. The `auto` enablement and the second-stage docs update depend on B200 correctness, which depends on DEC-2 (B200 access).

## Task Breakdown

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|--------------------------|------------|
| task1 | Prove the exact activation FP32 scale-factor layout the kernel consumes, via the TRT-LLM SM100 unit test and `KernelParams`; report whether it equals the existing `row_major` / `deepgemm` layout or needs a new one | AC-3 | analyze | - |
| task2 | Vendor `trtllm_gen` sources from TRT-LLM `v1.3.0rc17` into this repo: `KernelRunner.{cpp,h}`, `trtllmGen_gemm_export/` headers, the 109 `cubins/*.cubin.tar.zst` (git-LFS, with `.gitattributes`), and the lite compat layer; preserve upstream copyright headers | AC-1, AC-7 | coding | - |
| task3 | Build helper: extract the in-repo (git-LFS) `.cubin.tar.zst` (build-time zstd handling), generate the INCBIN aggregator with namespace/symbols matching `KernelMetaInfo.h`; add `setup.py` opt-in gate, `package_data`/`MANIFEST.in`, git-LFS `.gitattributes`, and `-Wa,-I` + `libcuda` wiring | AC-1, AC-7 | coding | task2 |
| task4 | Implement `gemm/trtllm_gen_fp8_blockscale_gemm_op.cpp` (validation, per-call workspace, stream, runner options), registered via `TORCH_LIBRARY_FRAGMENT`/`IMPL` | AC-2 | coding | task1, task3 |
| task5a | Add `_op_is_built` and wire explicit `backend="trtllm_gen"` through the dispatcher with clear error paths (`_format_backend_error`) | AC-4 | coding | task4 |
| task5b | Enable `auto → trtllm_gen` on SM100/103 for BF16 supported shapes | AC-4 | coding | task6, B200 validation |
| task6 | Direct-op tests: dequant-reference correctness, repeated/multi-shape/multi-stream stress, negative scale-layout, dispatcher-policy; all skip markers guarded to be safe on a CUDA-less node | AC-2, AC-3, AC-4 | coding | task5a |
| task7 | Linear and SVDQuant coverage tests with `gemm_backend` in `{auto, trtllm_gen}`, including the cuBLASLt fallback for unsupported dtype | AC-5 | coding | task6 |
| task8 | Performance methodology and report (first-call vs warmed vs full-path vs Linear; median+IQR; cuBLASLt baseline; environment disclosure) | AC-6 | analyze | task6 |
| task9 | Docs/README backend table — staged: first mark `trtllm_gen` experimental/off-by-default; later mark it auto-enabled on SM100/103 after validation. Include the "SM120 cubins embedded but unsupported" note | AC-4 | coding | task5a (first stage); task5b (second stage) |
| task10 | NOTICE / vendoring manifest recording upstream tag, source path, and embedded cubin set | AC-7 | coding | task2 |

## Claude-Codex Deliberation

### Agreements
- The architecture is correct: vendor `TrtllmGenGemmRunner` + the generated export interface + embedded cubins; keep the package standalone; do not hand-list cubin filenames.
- Embed all 109 cubins initially and keep `KernelMetaInfo.h` unmodified; treat subset-trimming as a later size optimization.
- The backend must be opt-in (gate OFF by default) until B200 validation completes; `auto` must not select `trtllm_gen` before correctness and warmed performance are validated.
- The lite public op/Linear path requires `K % 128 == 0` even though the TRT-LLM kernel only needs `K % 16`, because the lite scale API and quantizer are 128-block based.
- The runner's internal A/B swap means Python/the op passes natural argument order; no pre-swap.
- Workspace is allocated per call as a CUDA byte tensor, matching the upstream thop wrapper.

### Resolved Disagreements
- **K contract**: Codex flagged that `K % 16` (TRT-LLM kernel minimum) conflicts with the lite `[M, K/128]` scale API. Resolution: the lite op requires `K % 128 == 0`; the looser kernel minimum is documented but not exposed.
- **AC-3 negative test wording**: Codex noted a wrong layout cannot always raise. Resolution: split into shape-incompatible (must raise) vs shape-compatible-but-wrong (must fail the correctness test).
- **Packaging/provenance**: Codex flagged that `setup.py` packaging of cubins/headers is not automatic. Resolution: added AC-7 (sdist/wheel `package_data`/`MANIFEST.in`, NOTICE/manifest, installed-path test).
- **Build-time zstd**: Resolution: gate-OFF needs no zstd; gate-ON uses a declared `zstandard` build dependency or fails with a clear error; no runtime zstd.
- **No-GPU test hygiene**: Resolution: new skip markers must guard `torch.cuda.get_device_properties()` so collection does not crash on a CUDA-less node.
- **`_op_is_built` usage**: Resolution: the helper is defined and used in the explicit-backend error path, not just returning the backend name.
- **Task 5 dependency**: Resolution: split into task5a (explicit wiring, depends on the op) and task5b (`auto` enablement, depends on B200 correctness); docs staged in two passes.
- **Honest lower bound**: Resolution: the GPU-less floor is the dormant gate-OFF vendoring/build/packaging change; correctness/explicit-works claims require B200.
- **Cubin acquisition / tracking** (DEC-1): the user rejected both a git-submodule of TensorRT-LLM (≈2.9 GB to use ~3.2 MB; needs network/LFS at submodule update) and a build-time read of a co-located `../TensorRT-LLM` sibling (local-only, breaks on other nodes). Resolution: vendor the GEMM export subset + 109 cubins INTO this repo with cubins tracked via git-LFS, pinned to `v1.3.0rc17`; this keeps the backend node-portable and self-contained.

### Convergence Status
- Final Status: `converged` (Codex round 2 returned AGREE with no required changes after two rounds). DEC-1 (cubin acquisition) is now resolved — vendor the cubins into this repo via git-LFS, pinned to `v1.3.0rc17`. DEC-2 (B200 access) is resolved — B200 nodes are reached via the `ssh-gw` gateway. The remaining open item is DEC-3 (tolerance), which proceeds under a documented directional default unless overridden.

## Pending User Decisions

- DEC-1: **cubin acquisition / tracking** — RESOLVED.
  - Decision: vendor the `trtllm-gen` GEMM export subset (runner + headers) and the 109 cubins INTO this repo, with the `.cubin.tar.zst` tracked via git-LFS, pinned to upstream `v1.3.0rc17` (commit `a422420db9`). The build extracts the in-repo cubins and embeds them via INCBIN; there is no git-submodule of TensorRT-LLM and no build-time read of a co-located `../TensorRT-LLM` sibling.
  - Rationale: the cubins are a prebuilt binary dependency not rebuildable from open source (upstream itself commits them as git-LFS blobs); vendoring a ~2.6 MB subset keeps `tllm_linear_lite` standalone and offline-buildable on any node, whereas a submodule drags in a ~2.9 GB tree and a sibling-path read only works on the current box.
  - Fallback: plain `git add` of the cubins (no LFS) is acceptable given the small, rarely-changing payload.
  - Decision Status: `RESOLVED` (vendor-into-repo via git-LFS, pinned to v1.3.0rc17)
- DEC-2: **B200 build / validation access.**
  - Claude Position: Either allocate a B200 node now (via the project GPU workflow) to build and run full validation, or implement the GPU-less gate-OFF floor first and validate later.
  - Codex Position: `N/A - open question`. Notes that without B200 access the only truly shippable lower bound is the dormant gate-OFF vendoring; nothing claiming correctness is shippable without a GPU.
  - Tradeoff Summary: B200 access unblocks AC-2/AC-3-positive/AC-5/AC-6 and `auto` enablement; without it, only the lower bound (AC-1 gate-OFF, AC-7) is reachable on the current node.
  - Access method: B200 nodes are requested and used via the `ssh-gw` gateway (`/home/georgel/.local/bin/ssh-gw`). Gate-on builds and all SM100/103 correctness/performance validation run there.
  - Decision Status: `RESOLVED` (B200 available via ssh-gw; full implementation path unblocked)
- DEC-3: **Numerical tolerance interpretation.**
  - Claude Position: Directional — start with the existing-test dequant-reference max-relative-error `< 5%` as the gate, additionally check TRT-LLM shapes at `atol/rtol=1e-3` on B200, and tighten toward `1e-3` where hardware allows. Baked into AC-2.1 as the assumed default.
  - Codex Position: `N/A - open question` (raised as a metric to confirm).
  - Tradeoff Summary: A hard `1e-3` gate is stricter and matches TRT-LLM's unit test but may be infeasible for broad random distributions; the directional default is safer to start and is refined with real B200 data.
  - Decision Status: `PENDING` (proceeding under the directional default unless overridden)

## Implementation Notes

### Code Style Requirements
- Implementation code and comments MUST NOT contain plan-specific terminology such as "AC-", "Milestone", "Phase", "Step", "task1", or similar workflow markers. These belong in this plan document only.
- Use descriptive, domain-appropriate naming in the codebase (e.g. `trtllm_gen_fp8_blockscale_gemm`, `_op_is_built`, `_trtllm_gen_supported`).
- Follow the project C++/CUDA/Python style rules: preserve vendored upstream copyright headers; keep the compat layer minimal; FP8 op wrappers mirror the existing `cublaslt`/`deep_gemm` op patterns; respond/comment style per the project rule packs.

--- Original Design Draft Start ---

# FP8 BlockScale Blackwell trtllm-gen Backend Design

**Status:** Design proposal. No implementation is included in this document.
**Target repo:** `tllm_linear_lite`
**Target feature:** FP8 1x128 / 128x128 block-scale GEMM backend for Blackwell
SM100/SM103, exposed as `backend="trtllm_gen"`.

This document describes how to add the TensorRT-LLM `trtllm-gen` Blackwell FP8
block-scale GEMM path to `tllm_linear_lite` without depending on the full
TensorRT-LLM Python or C++ runtime.

The short answer is: vendor the generated GEMM export interface plus the
`TrtllmGenGemmRunner` boundary, then expose it through one lite C++ op. Do not
hand-code a list of cubin filenames in the Python dispatcher.

---

## 1. Executive summary

The current `tllm_linear_lite` FP8 path already has a reserved backend name,
`trtllm_gen`, but the branch is still a `NotImplementedError`. On Blackwell,
`auto` falls back to cuBLASLt if the shape is supported. That is functionally
safe but misses the TensorRT-LLM Blackwell generated-kernel path.

TensorRT-LLM does contain cubin payloads for generated GEMM kernels, but the
runtime integration is not "call this cubin file directly". The integration
has three layers:

1. A PyTorch C++ op wrapper validates tensors and constructs
   `TrtllmGenGemmRunnerOptions`.
2. `TrtllmGenGemmRunner` filters generated GEMM configs by dtype, scale mode,
   SM compatibility, and problem shape.
3. `trtllmGen_gemm_export/GemmInterface.h` owns the generated config table,
   workspace query, module cache, `cuModuleLoadData`, and kernel launch.

TRT-LLM's CMake embeds the committed cubin tarballs with INCBIN. For a
standalone lite repo, the maintainable boundary is therefore:

```
tllm_linear_lite Python dispatcher
    -> torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm
        -> adapted Blackwell C++ wrapper
            -> vendored TrtllmGenGemmRunner
                -> vendored trtllmGen_gemm_export interface + embedded cubin payloads
```

The first implementation should cover only regular Linear GEMM:

```
out[M, N] = act_fp8[M, K] @ weight_fp8[N, K]^T
```

It should not initially include MoE, batched GEMM, SM120 GeForce E8M0 paths,
or TRT-LLM's `fp8_swap_ab_gemm` Linear fast path.

---

## 2. Current lite repo state

The existing FP8 code is already structured for a fourth backend.

### Python dispatcher

`tllm_linear_lite/fp8_blockscale_gemm.py` defines:

```python
_BACKENDS = ("cublaslt", "sm89", "deep_gemm", "trtllm_gen")

_BACKEND_SF_LAYOUT = {
    "cublaslt": "row_major",
    "sm89": "deepgemm",
    "deep_gemm": "deepgemm",
    "trtllm_gen": "row_major",
}
```

The `trtllm_gen` branch currently raises:

```python
raise NotImplementedError(
    "backend='trtllm_gen' is reserved for P4 ..."
)
```

The shape-aware `resolve_backend()` policy currently selects:

| Runtime SM | Current `auto` behavior |
|---|---|
| SM89 | `sm89` if supported, otherwise `cublaslt` |
| SM90 | `deep_gemm` for large M if supported, otherwise `cublaslt` |
| other SMs, including SM100/103 | `cublaslt` if supported |

So Blackwell already has a safe fallback path. Adding `trtllm_gen` is a
performance and backend-completeness change, not a correctness unblock.

### Linear module

`FP8BlockScaleDynamicLinear.forward()` already resolves the backend before
activation quantization:

```python
resolved = resolve_backend(
    self.gemm_backend,
    M=x_2d.shape[0],
    N=self.out_features,
    K=self.in_features,
    output_dtype=self.dtype,
)
sf_layout = required_sf_layout(resolved)
act_fp8, act_sf = fp8_blockscale_quantize_act(
    x_2d, sf_layout=sf_layout, use_ue8m0=self.use_ue8m0,
)
```

This ordering is exactly what Blackwell needs. The backend can keep requiring
`row_major` activation scales while SM89/SM90 continue to use the `deepgemm`
layout.

### Build system

`setup.py` currently compiles these FP8 sources:

```python
fp8_sources = [
    "quantize/fp8_blockscale_quantize_op.cu",
    "gemm/cublaslt_fp8_blockscale_gemm.cpp",
    "gemm/sm89_fp8_blockscale_gemm_op.cu",
    "gemm/deep_gemm_fp8_blockscale_gemm_op.cu",
]
```

The new Blackwell backend should add one op wrapper plus the generated export
support sources. It should be build-gated so CUDA 12.x Hopper environments can
still install the package in FP8-only mode without Blackwell generated kernels.

---

## 3. What TensorRT-LLM does

This section records the relevant upstream behavior so the lite integration has
a precise target.

### 3.1 Blackwell regular GEMM wrapper

The relevant TRT-LLM function is:

```
cpp/tensorrt_llm/thop/fp8BlockScalingGemm.cpp
  fp8_block_scale_gemm_blackwell(...)
```

It validates:

| Tensor | Expected dtype | Shape |
|---|---|---|
| `mat1` | `torch.float8_e4m3fn` | `[M, K]` |
| `mat2` | `torch.float8_e4m3fn` | `[N, K]` |
| `mat1Scale` | `torch.float32` | activation scale |
| `mat2Scale` | `torch.float32` | weight scale |
| output | `torch.bfloat16` | `[M, N]` |

The regular Blackwell path requires:

| Constraint | Reason |
|---|---|
| `M`, `N`, `K` fit in int32 | runner API uses int32 dimensions |
| `K % 16 == 0` | generated GEMM kernel requirement |
| `N % 16 == 0` | generated GEMM kernel requirement |
| output dtype is BF16 | this wrapper constructs BF16 output |

The wrapper then constructs:

```cpp
tensorrt_llm::kernels::TrtllmGenGemmRunnerOptions options = {
    .eltTypeA = gemm::trtllm::gen::Dtype::E4m3,
    .outputType = gemm::trtllm::gen::Dtype::Bfloat16,
    .deepSeekFp8 = true,
    .transposeMmaOutput = true,
};
```

and calls:

```cpp
TrtllmGenGemmRunner runner(options);
workspace_bytes = runner.getWorkspaceSizeInBytes(m, n, k);
runner.run(m, n, k, a, aScale, b, bScale, out, nullptr, nullptr,
           workspace, stream, device);
```

### 3.2 SM dispatcher

TRT-LLM's `fp8_block_scaling_gemm` dispatcher routes:

| SM | TRT-LLM route |
|---|---|
| 103 | `fp8_block_scale_gemm_blackwell` |
| 100 | `fp8_block_scale_gemm_blackwell` |
| 90 | Hopper path |
| 89 | Ada path |
| 120 | Blackwell GeForce path with transformed E8M0 scale layout |

The SM120 branch is not the same API. It expects INT32 scale buffers that are
reinterpreted as FP32 and uses a transformed E8M0 scale layout. That should not
be included in the first server-Blackwell implementation.

### 3.3 Gen runner and generated export interface

`TrtllmGenGemmRunner` is the important abstraction boundary. It:

1. Creates a `GemmInterface`.
2. Reads all generated GEMM configs with `getGemmConfigs()`.
3. Filters configs by:
   - input dtype,
   - output dtype,
   - `deepSeekFp8`,
   - `transposeMmaOutput`,
   - optional dtype B,
   - SM compatibility.
4. Selects a config that is valid for `(M, N, K)`.
5. Queries workspace size.
6. Launches through `GemmInterface::run(...)`.

SM compatibility in TRT-LLM is:

| GPU SM | Accepted generated kernel SM |
|---|---|
| 103 | `Sm103a` or `Sm100f` |
| 100 | `Sm100a` or `Sm100f` |
| 90 | `Sm90a` |

For the Blackwell FP8 backend in lite, only the SM100/SM103 case matters.

### 3.4 Are cubins committed?

Yes. TRT-LLM has generated cubin payloads under:

```
cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/
  trtllmGen_gemm_export/cubins/*.cubin.tar.zst
```

In the inspected checkout this tree is about 3.2 MB and contains 109 cubin
archive files.

But this does not mean the lite repo should manually list cubin names in Python
or C++. TRT-LLM's CMake uses `tllm_add_cubin_archive_sources(...)` to generate
an INCBIN aggregator and embed the selected cubin archives into the binary.
`GemmInterface` then launches from the generated config table:

```cpp
cuModuleLoadData(&cuModule, config.mData);
cuModuleGetFunction(&cuFunction, cuModule, config.mFunctionName);
trtllm::gen::launchKernel(...);
```

So the practical takeaway is:

| Question | Answer |
|---|---|
| Does TRT-LLM ship cubin payloads? | Yes. |
| Does the thop wrapper manually call named cubin files? | No. |
| What is the maintainable integration unit? | Generated export interface + runner + embedded payloads. |
| Should lite add only generated cubin artifacts without the runner/interface? | No. |

---

## 4. Recommended lite design

### 4.1 Public API

Add one direct op:

```python
torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm(
    act_fp8,      # [M, K], torch.float8_e4m3fn
    weight_fp8,   # [N, K], torch.float8_e4m3fn
    act_sf,       # FP32, row-major activation scale
    weight_sf,    # FP32, [ceil(N/128), ceil(K/128)]
    output_dtype=None,
) -> Tensor       # [M, N], BF16 for first implementation
```

Then wire the public Python dispatcher:

```python
fp8_blockscale_gemm(..., backend="trtllm_gen")
```

and the Linear module:

```python
FP8BlockScaleDynamicLinear(..., gemm_backend="auto")
```

so `auto` can select `trtllm_gen` on SM100/SM103.

### 4.2 Initial backend constraints

The first version should accept only the shape and dtype domain that TRT-LLM's
regular server-Blackwell path covers.

| Property | Initial support |
|---|---|
| GPU | SM100 / SM103 |
| A dtype | FP8 E4M3 |
| B dtype | FP8 E4M3 |
| scale dtype | FP32 |
| output dtype | BF16 |
| `K` | `K % 16 == 0`; lite quantization still imposes `K % 128 == 0` for the public Linear path |
| `N` | `N % 16 == 0` |
| `M` | no `M % 4` requirement from TRT-LLM Blackwell wrapper |
| bias | post-GEMM add in Python, matching existing lite behavior |
| MoE / BMM | out of scope |
| SM120 | out of scope |

Although the TRT-LLM wrapper only requires `K % 16`, lite's FP8 blockscale
weight and activation quantizers are built around 128-wide blocks. Therefore
the public high-level Linear path should continue to require `K % 128 == 0`.

### 4.3 Scale layout

Keep:

```python
_BACKEND_SF_LAYOUT["trtllm_gen"] = "row_major"
```

Rationale:

1. TRT-LLM's SM100 unit test uses `torch.ops.trtllm.fp8_quantize_1x128(a)` and
   passes that activation scale directly to `fp8_block_scaling_gemm`.
2. The current lite `row_major` activation scale shape is `[M, K/128]`, matching
   the cuBLASLt-style logical layout.
3. The generated Blackwell path sets `transposeMmaOutput=true`; the runner swaps
   A/B internally when populating `GemmData`. That swap is encapsulated in the
   runner and does not require Python to change the public scale layout.

Validation should still include an explicit scale-layout test because a layout
mistake can produce numerically plausible but wrong output.

### 4.4 Auto dispatch policy

Add:

```python
def _trtllm_gen_supported(sm, M, N, K, output_dtype):
    return (
        sm in (100, 103)
        and output_dtype == torch.bfloat16
        and N % 16 == 0
        and K % 128 == 0
        and _op_is_built("trtllm_gen_fp8_blockscale_gemm")
    )
```

Then update `resolve_backend("auto", ...)`:

```text
if sm in {100, 103}:
    if trtllm_gen_supported:
        return "trtllm_gen"
    if cublaslt_supported:
        return "cublaslt"
    raise ValueError(...)
```

The fallback to cuBLASLt is important. It keeps unsupported dtype or missing
extension builds usable on Blackwell.

For explicit `backend="trtllm_gen"`, the resolver should return `trtllm_gen`,
but the actual op call should raise a clear error if the op was not built or the
shape is unsupported.

### 4.5 Build integration

The current repo uses `setuptools` and `torch.utils.cpp_extension.CUDAExtension`,
not CMake. TRT-LLM's `tllm_add_cubin_archive_sources(...)` cannot be copied as a
CMake call without changing the build system. The lite implementation needs one
of these approaches:

#### Recommended: generate an INCBIN aggregator before extension build

Add a small Python build helper that:

1. Locates vendored cubin archives under something like:

   ```
   gemm/trtllm_gen/trtllmGen_gemm_export/cubins/
   ```

2. Filters to the Blackwell GEMM archives needed for this backend:
   - SM100/SM103,
   - E4M3/E4M3,
   - FP32 scale,
   - BF16 output,
   - `dsFp8`,
   - `transOut`.
3. Emits a generated C++ file into the build directory, for example:

   ```
   build/generated/trtllm_gen_gemm_cubin_archive.cpp
   ```

4. That file includes a small lite copy of the INCBIN macro and defines the
   same symbols expected by `GemmInterface`.
5. `setup.py` appends this generated source to `sources`.

This keeps the generated cubin payload embedded in the extension `.so` and
matches TRT-LLM's runtime model.

#### Acceptable but less clean: vendor a pre-generated aggregator source

This avoids adding build-time generation but makes updates noisier. Any time the
upstream cubin set changes, the generated C++ source must be regenerated and
reviewed. It is easier for a first prototype, but worse for long-term sync.

#### Not recommended: runtime file loading from `cubins/`

This would require changing `GemmInterface` or bypassing it, would make wheel
packaging more fragile, and would diverge from TRT-LLM's module-cache path.

### 4.6 Vendored source layout

Suggested tree:

```
gemm/
├── trtllm_gen_fp8_blockscale_gemm_op.cpp
└── trtllm_gen/
    ├── KernelRunner.cpp
    ├── KernelRunner.h
    ├── lite_compat/
    │   ├── assert.h
    │   ├── cuda_utils.h
    │   ├── cubin_incbin.h
    │   └── env_utils.h
    └── trtllmGen_gemm_export/
        ├── Enums.h
        ├── GemmInterface.h
        ├── GemmOptions.h
        ├── KernelMetaInfo.h
        ├── KernelParams.h
        ├── KernelParamsDecl.h
        ├── KernelTraits.h
        ├── TmaDescriptor.h
        ├── config.json
        └── cubins/
            └── *.cubin.tar.zst
```

The compat layer should be intentionally small. It should replace only the
TRT-LLM common utilities used by `KernelRunner` and `GemmInterface`:

| TRT-LLM dependency | Lite replacement |
|---|---|
| `TLLM_CHECK_WITH_INFO` | `TORCH_CHECK` wrapper |
| `tensorrt_llm::common::getSMVersion()` | small CUDA runtime helper |
| `getEnvEnablePDL()` | environment helper, defaulting to TRT-LLM behavior if known |
| `cubinIncbin.h` | minimal INCBIN macros required by generated archive source |
| namespace macros | either preserve upstream namespace or patch to lite namespace consistently |

Avoid copying large unrelated TRT-LLM common directories.

---

## 5. Alternatives considered

### Alternative A: depend on `torch.ops.trtllm.fp8_block_scaling_gemm`

This is the smallest code change, but it makes `tllm_linear_lite` no longer
standalone. The package would require a working TensorRT-LLM install, compatible
`libth_common.so`, matching PyTorch ABI, and matching CUDA runtime.

That conflicts with the existing repo goal stated in `setup.py`: standalone
NVFP4 + FP8 blockscale ops with no TensorRT-LLM dependency.

Verdict: not recommended.

### Alternative B: copy only cubin files and write a custom launcher

This is worse than copying the runner. The generated `GemmInterface` already
knows:

- config metadata,
- function names,
- workspace requirements,
- valid shape checks,
- launch parameter setup,
- module cache behavior,
- split-K workspace handling.

Reimplementing those pieces from cubin filenames would be error-prone and would
make upstream sync harder.

Verdict: not recommended.

### Alternative C: use TRT-LLM CuteDSL Blackwell FP8 path

TRT-LLM also has:

```python
torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(...)
```

This can be useful as an optional backend because the lite repo already has some
CuteDSL-related NVFP4 infrastructure. However, it introduces Python-side JIT,
AutoTuner-style behavior, and extra dependencies such as `nvidia-cutlass-dsl`,
`cuda-core`, and `apache-tvm-ffi`.

In prior local environments, CuteDSL availability was not guaranteed. It is not
the best default path for a standalone Blackwell FP8 backend.

Verdict: possible optional backend later, not the first implementation.

### Alternative D: port TRT-LLM `fp8_swap_ab_gemm`

TRT-LLM Linear often uses this path on SM100 when DeepGEMM is enabled:

```python
torch.ops.trtllm.fp8_swap_ab_gemm(input_bf16, weight_fp8, weight_scale)
```

This path accepts BF16 activation input, selects a quantization tactic, quantizes
inside the runner path, then calls DeepGEMM. It is a different API from the
current lite design, which explicitly quantizes activation first based on the
backend's scale layout.

This may be a good later performance path for Linear, but it should not be the
first `trtllm_gen` backend because it changes the interface boundary and would
not help direct users of `fp8_blockscale_gemm(act_fp8, weight_fp8, ...)`.

Verdict: defer.

---

## 6. Implementation plan

### Phase 0: source import and build skeleton

Add vendored sources but do not route `auto` to the new backend yet.

Tasks:

1. Copy/adapt `KernelRunner.cpp` and `KernelRunner.h`.
2. Copy/adapt `trtllmGen_gemm_export`.
3. Add lite compat headers for checks, SM detection, environment flags, and
   INCBIN.
4. Add a generated or pre-generated INCBIN aggregator source for selected GEMM
   cubin archives.
5. Add `trtllm_gen_fp8_blockscale_gemm_op.cpp`.
6. Update `setup.py` with a build gate, for example:

   ```text
   TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1
   ```

7. Make sure `pip install -e .` still works on non-Blackwell or CUDA 12.x
   systems when the gate is off.

Acceptance criteria:

- Extension builds with the gate off.
- Extension builds with the gate on in a CUDA 13.x Blackwell-capable container.
- Importing `tllm_linear_lite` succeeds.
- `torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm` exists only when
  the backend is built, or the Python layer handles absence cleanly.

### Phase 1: direct op correctness

Keep Python `auto` unchanged. Test the new op directly.

Reference computation should include two levels:

1. Kernel-level reference:

   ```python
   a_ref = dequantize_fp8_with_act_scales(a_fp8, a_sf)
   b_ref = dequantize_fp8_with_weight_scales(b_fp8, b_sf)
   expected = a_ref @ b_ref.T
   ```

   This isolates GEMM backend correctness from quantization error.

2. End-to-end reference:

   ```python
   expected = a_bf16 @ b_bf16.T
   ```

   This matches TRT-LLM's unit-test style when inputs are scaled down so FP8
   quantization error remains small.

Acceptance criteria:

- Direct op passes TRT-LLM unit-test shapes on B200/SM100.
- Output dtype is BF16.
- Direct op fails clearly on unsupported dtype or unsupported SM.
- Scale-layout mismatch tests fail if `act_sf` is deliberately transposed or
  encoded in the wrong layout.

### Phase 2: Python dispatcher integration

Update:

- `_BACKEND_SF_LAYOUT`
- `_format_backend_error`
- `resolve_backend`
- `fp8_blockscale_gemm`
- README/backend table
- tests for resolver policy

Policy:

```text
SM100/103:
  prefer trtllm_gen when output dtype is BF16 and shape is supported
  otherwise fall back to cublaslt if cublaslt supports the shape
```

Acceptance criteria:

- `resolve_backend("auto", sm=100, M=7, N=2112, K=7168, output_dtype=bf16)`
  returns `trtllm_gen`.
- `resolve_backend("auto", sm=100, output_dtype=float16, ...)` returns
  `cublaslt` when cuBLASLt supports the shape.
- Explicit `backend="trtllm_gen"` produces a clear error when the op is not
  built.

### Phase 3: Linear and SVDQuant coverage

No new Linear API should be needed. Existing modules call `resolve_backend()`
before activation quantization.

Verify:

- `FP8BlockScaleDynamicLinear.from_linear(..., gemm_backend="auto")`
- `SVDQuantFP8BlockScaleLinear.from_linear(..., gemm_backend="auto")`
- explicit `gemm_backend="trtllm_gen"`
- fallback to cuBLASLt for unsupported dtype.

Acceptance criteria:

- Direct Linear output agrees with BF16 reference within existing FP8
  tolerances.
- SVDQuant residual branch uses the same backend and still passes its existing
  numerical tests.
- Bias is added once, post-GEMM, matching existing lite behavior.

### Phase 4: performance validation

Benchmark:

- `trtllm_gen`
- `cublaslt`
- optionally TRT-LLM native op in the adjacent checkout as an external baseline

Use CUDA events and enough repeats to report median plus IQR. Include warmup and
one-time module-load behavior separately because the first `cuModuleLoadData`
can dominate small-M measurements.

Acceptance criteria:

- First-run latency and warmed latency are reported separately.
- The report says whether positive percentage means slower or faster.
- For small-M decode shapes, the result explicitly compares against cuBLASLt,
  since cuBLASLt may still be competitive after Gen runner overhead.

---

## 7. Validation matrix

TRT-LLM's unit test covers these regular GEMM shapes:

| `K` | `N` | Why keep it |
|---:|---:|---|
| 7168 | 2112 | LLM projection style |
| 1536 | 24576 | wide output projection |
| 512 | 32768 | small K, very wide N |
| 16384 | 7168 | large K |
| 7168 | 4096 | common hidden projection |
| 2048 | 7168 | medium K |
| 1024 | 1024 | square smoke |

and:

```python
M = [7, 64, 128, 4096]
dtype = torch.bfloat16
```

The lite test should use the same matrix for `backend="trtllm_gen"` on
SM100/103. It should additionally include dispatcher-specific shapes:

| Case | Expected behavior |
|---|---|
| SM100/103, BF16, `M=7`, TRT-LLM shape | selects `trtllm_gen` |
| SM100/103, FP16, cuBLASLt-compatible shape | falls back to `cublaslt` |
| SM100/103, BF16, `N % 16 != 0` | clear unsupported error |
| SM100/103, BF16, `K % 128 != 0` through Linear | rejected by lite quantization |
| SM90 | unchanged `deep_gemm`/`cublaslt` policy |
| SM89 | unchanged `sm89`/`cublaslt` policy |

Recommended commands on a B200 node:

```bash
pytest tests/test_fp8_blockscale_gemm.py -q -s
pytest tests/test_fp8_blockscale_linear.py -q -s
pytest tests/test_svdquant_fp8_linear.py -q -s
```

If adding a dedicated file:

```bash
pytest tests/test_fp8_blackwell_trtllm_gen.py -q -s
```

---

## 8. Numerical expectations

The Blackwell Gen backend should be compared at two levels.

### 8.1 Backend-only correctness

This checks whether the GEMM backend consumes scale buffers correctly.

Procedure:

1. Generate BF16 `a` and `b`.
2. Quantize to FP8 and scales.
3. Dequantize `a_fp8` and `b_fp8` back to BF16/FP32 in Python.
4. Compare backend output to `a_deq @ b_deq.T`.

Expected:

- Very small difference relative to BF16 accumulation and conversion.
- Any large structured error likely means scale layout, A/B order, or
  `transposeMmaOutput` integration is wrong.

### 8.2 End-to-end quantized Linear quality

This checks user-visible behavior.

Procedure:

1. Generate BF16 `a` and `b`, scaled similarly to TRT-LLM tests.
2. Quantize `a` and `b`.
3. Compare backend output to `a @ b.T`.

Expected:

- TRT-LLM uses `diff < 1e-3` and `torch.testing.assert_close(...,
  atol=1e-3, rtol=1e-3)` for its shape matrix.
- The lite tests can start with the same threshold for TRT-LLM shapes.
- If using broader random distributions, thresholds may need to be expressed as
  relative error to the dequantized reference rather than raw BF16 reference.

The dequantized reference is the more diagnostic test. The BF16 reference is
the more user-facing test.

---

## 9. Performance methodology

Performance claims should report:

| Item | Required disclosure |
|---|---|
| Hardware | GPU model, SM, memory configuration if relevant |
| Software | CUDA toolkit, driver, PyTorch, build flags, repo commit |
| Input | `M/N/K`, dtype, scale layout, backend |
| Configuration | warmup count, repeat count, stream behavior |
| Sampling | first-run included or excluded |
| Statistic | median and IQR preferred |
| Baseline | cuBLASLt fallback and optionally TRT-LLM native op |

Measure at least:

1. First call latency.
2. Warmed direct op latency.
3. Full Python path latency:

   ```text
   activation quantize + GEMM + bias
   ```

4. Linear module latency:

   ```text
   FP8BlockScaleDynamicLinear.forward()
   ```

The first call can include `cuModuleLoadData` and module-cache initialization.
For decode-style small M, this distinction matters.

Report percentage deltas explicitly:

```text
trtllm_gen median 0.080 ms vs cuBLASLt median 0.100 ms: 20% faster.
trtllm_gen median 0.120 ms vs cuBLASLt median 0.100 ms: 20% slower.
```

Do not use `+20%` without saying whether it means latency increased or speed
increased.

---

## 10. Risks and mitigations

### Risk 1: Build-system drift from TRT-LLM CMake

TRT-LLM's cubin embedding is implemented in CMake. The lite repo uses
`setup.py`. A direct copy of CMake logic will not work.

Mitigation:

- Implement a small Python generator for the INCBIN aggregator.
- Keep the generated source deterministic.
- Add a build-time check that the expected generated symbols exist.

### Risk 2: Namespace and ABI assumptions

Generated headers may assume TRT-LLM namespace macros or common helpers.

Mitigation:

- Keep upstream namespaces where practical.
- Replace only the small set of common helpers needed by the runner.
- Avoid importing unrelated TRT-LLM common directories.

### Risk 3: Wrong scale layout

A layout mismatch can produce outputs that are wrong but not obviously NaN.

Mitigation:

- Add backend-only dequantized-reference tests.
- Add a negative test with intentionally wrong activation scale layout.
- Keep `trtllm_gen` scale layout explicit in `_BACKEND_SF_LAYOUT`.

### Risk 4: Output dtype mismatch

The TRT-LLM Blackwell wrapper returns BF16. The lite high-level module allows
FP16 for cuBLASLt.

Mitigation:

- `auto` should select `trtllm_gen` only for BF16.
- FP16 should fall back to cuBLASLt where possible.
- Explicit `backend="trtllm_gen"` with FP16 should raise a clear error.

### Risk 5: Package-size and review noise

The generated export tree includes many cubin archives.

Mitigation:

- Keep the vendored tree under one clearly named directory.
- Document that cubins are generated payloads consumed by `GemmInterface`.
- Avoid mixing this import with unrelated FP8 or NVFP4 changes in the same
  commit.

### Risk 6: SM120 path confusion

TRT-LLM has a Blackwell GeForce branch for SM120, but it uses a different scale
representation.

Mitigation:

- Do not include SM120 in the first backend.
- Name constraints as SM100/SM103 server Blackwell.
- Add a clear error for SM120 until a separate E8M0 transformed-scale backend is
  designed.

---

## 11. Recommended commit boundaries

Keep the change reviewable by splitting it into small commits:

1. **Vendor trtllm-gen GEMM export and lite compat layer**
   - no Python dispatch change,
   - build gate off by default if needed.
2. **Add direct Blackwell FP8 blockscale op**
   - direct C++ op,
   - build integration,
   - direct smoke test.
3. **Wire Python backend dispatch**
   - `fp8_blockscale_gemm.py`,
   - `FP8BlockScaleDynamicLinear` tests,
   - docs/README update.
4. **B200 validation artifacts**
   - logs and benchmark report only if the repo convention allows committing
     validation artifacts.

Avoid mixing generated cubin import with SVDQuant/NVFP4 stability changes.

---

## 12. Open questions before implementation

1. Should `TLLM_LINEAR_LITE_BUILD_MODE=full` include `trtllm_gen` by default
   when CUDA >= 13.1, or should there be a separate opt-in flag?
2. Should the first commit vendor all upstream GEMM cubin archives, or only the
   subset needed for BF16 E4M3/E4M3 DeepSeek FP8 transposed-output kernels?
3. Should first-call module load time be hidden by an explicit warmup helper, or
   should users own warmup at the application level?
4. Should `SVDQuantFP8BlockScaleLinear` expose a separate backend preference for
   residual GEMM, or continue to reuse the same `gemm_backend` field?
5. Should a future `fp8_swap_ab` backend be represented as a new backend name
   such as `"trtllm_swap_ab"` rather than overloading `"trtllm_gen"`?

The recommended default answers are:

| Question | Default answer |
|---|---|
| Build flag | separate opt-in until B200 validation is done |
| Cubin subset | start with the smallest BF16 E4M3/E4M3 server-Blackwell subset |
| Warmup | document and benchmark separately first |
| SVDQuant backend field | reuse `gemm_backend` |
| `fp8_swap_ab` naming | use a separate backend name later |

---

## 13. Go / no-go criteria

Proceed with implementation if:

- B200/SM100 node access is available for direct validation.
- The build environment can compile the extension with the generated export
  tree and embedded cubin payloads.
- The first implementation is allowed to be BF16-only.
- The added generated payload size is acceptable for the repo.

Do not switch `auto` to `trtllm_gen` by default until:

- direct op correctness passes the TRT-LLM unit-test shape matrix,
- Linear correctness passes,
- warmed performance is measured against cuBLASLt,
- first-call overhead is documented,
- fallback behavior for unsupported dtype/shape is verified.

---

## 14. Final recommendation

Implement `trtllm_gen` as a minimal server-Blackwell regular GEMM backend:

```text
FP8 act + FP8 weight + FP32 scales -> BF16 output
SM100/SM103 only
row-major activation scales
regular Linear GEMM only
cuBLASLt fallback for unsupported dtype/shape
```

The source boundary should follow TensorRT-LLM's actual architecture:

```text
op wrapper -> TrtllmGenGemmRunner -> GemmInterface -> embedded cubin payloads
```

This keeps `tllm_linear_lite` standalone while avoiding a fragile custom cubin
launcher. It also leaves room for later optional fast paths such as CuteDSL or
`fp8_swap_ab_gemm` without blocking the basic Blackwell FP8 backend.

--- Original Design Draft End ---
