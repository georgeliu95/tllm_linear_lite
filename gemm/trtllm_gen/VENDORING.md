# Vendored trtllm-gen GEMM export (provenance / NOTICE)

This directory contains files vendored **verbatim** from NVIDIA TensorRT-LLM, used to
build the standalone `trtllm_gen` FP8 block-scale GEMM backend in `tllm_linear_lite`.
They are a one-time copy; the build and runtime do **not** read any external
TensorRT-LLM checkout.

## Upstream source

- **Project:** NVIDIA TensorRT-LLM — https://github.com/NVIDIA/TensorRT-LLM
- **Tag:** `v1.3.0rc17`
- **Commit:** `a422420db9`
- **Source path:** `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/`
  (plus `cpp/include/tensorrt_llm/common/{config.h,cubinIncbin.h}`)
- **License:** Apache License 2.0. Upstream copyright headers are preserved in each file.

## Vendored verbatim (unmodified)

- `KernelRunner.h` — the `TrtllmGenGemmRunner` boundary (header, verbatim).
- `trtllmGen_gemm_export/` — generated GEMM export interface:
  - `GemmInterface.h`, `GemmOptions.h`, `KernelMetaInfo.h`, `KernelParams.h`,
    `KernelParamsDecl.h`, `KernelTraits.h`, `Enums.h`, `TmaDescriptor.h`, `config.json`
  - `trtllm/gen/{CommonUtils.h,CudaKernelLauncher.h,DtypeDecl.h,MmaDecl.h,SfLayoutDecl.h}`
  - `cubins/*.cubin.tar.zst` — **109** generated cubin archives (sm100a / sm103a / sm100f),
    ~2.6 MB total, tracked via **git-LFS** (see `.gitattributes`). Integrity manifest:
    `trtllmGen_gemm_export/cubins/CUBINS.sha256`.
- `lite_compat/tensorrt_llm/common/config.h` — upstream namespace macros, verbatim.
- `lite_compat/tensorrt_llm/common/cubinIncbin.h` — upstream `.incbin` macro, verbatim.

## Lite-authored compat shims (NOT from upstream)

These replace the small TRT-LLM common surface the runner uses, so the package stays
standalone (no dependency on TRT-LLM's logging / exception / cuda-utils machinery):

- `lite_compat/tensorrt_llm/common/assert.h` — `TLLM_CHECK` / `TLLM_CHECK_WITH_INFO` → `std::runtime_error`.
- `lite_compat/tensorrt_llm/common/cudaUtils.h` — `tensorrt_llm::common::getSMVersion()`.
- `lite_compat/tensorrt_llm/common/envUtils.h` — `tensorrt_llm::common::getEnvEnablePDL()`.

(`TLLM_CHECK_ERROR` / `TLLM_LOG_*` are self-defined inside `GemmOptions.h` under
`TLLM_GEN_EXPORT_INTERFACE`, so they need no compat shim.)

## Local modifications (correctness fixes on top of upstream)

- `KernelRunner.cpp` — two minimal fixes to the otherwise-verbatim upstream file:
  - Added `#include <algorithm>` for `std::sort` (upstream relied on a transitive include).
  - `selectGemmConfig`'s `std::sort` comparator now returns `false` (was `true`) when two configs
    tie on all sort keys, to satisfy `std::sort`'s strict-weak-ordering requirement (a `true` here
    makes `comp(a, a)` true → undefined behavior). Tied configs are interchangeable for selection,
    so this does not change which kernel is chosen.

## Build

Compiled only when `TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1` (see `setup.py`). The cubins
are embedded into the extension `.so` at build time via INCBIN (`build_support/`),
matching upstream's `tllm_add_cubin_archive_sources` model. No runtime zstd dependency.

## Updating

To re-sync with a newer TensorRT-LLM tag: re-copy the files above from the new tag,
regenerate `CUBINS.sha256`, and update the tag/commit in this file. Keep
`KernelMetaInfo.h` and the cubin set consistent (the table references all cubins).
