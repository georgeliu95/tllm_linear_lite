# Vendored fused SVDQuant NVFP4 CuTe DSL code

## `blockscaled_gemm_sm100.py`
- **What**: the SM100 (Blackwell) dense **block-scaled** GEMM kernel `Sm100BlockScaledDenseGemmKernel`
  and the scale-factor MMA-layout converter `cvt_sf_MKL_to_M32x4xrm_K4xrk_L`.
- **Source**: the public-API CuTeDSL example
  `dense_blockscaled_gemm.py` shipped with `nvidia-cutlass-dsl` (Blackwell examples).
- **License**: BSD-3-Clause (NVIDIA) — header retained verbatim.
- **Why vendored**: so this workspace runs **standalone on the public wheel** with no runtime
  dependency on the `../source/dynamic-kernel-generator` source tree. The file uses only public
  `cutlass.cute` / `cutlass.torch` / `cutlass.utils` APIs — no `ctm`, `cutlass_ir.*`, or internal
  `_mlir` imports (enforced by `tests/test_python_package_architecture.py`).
- **Modifications**: none (copied verbatim). `nvfp4_gemm.py` imports
  `Sm100BlockScaledDenseGemmKernel` and `cvt_sf_MKL_to_M32x4xrm_K4xrk_L` from it.
- **Updating**: re-copy from the upstream public example; keep this note and the import guard in sync.
