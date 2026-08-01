# Repository tree

```text
tllm_linear_lite/
├── 3rdparty/
│   └── cutlass/                         # Git submodule; contents omitted
├── benchmark/
│   └── wan_qk_rope_benchmark.py
├── build_support/
│   ├── build_modes.py
│   └── gen_trtllm_gen_cubin_aggregator.py
├── docs/
│   ├── nsys_fp8_vs_fp16_h20_20260517/
│   │   ├── kernel_summary_all.csv
│   │   ├── kernel_summary_profiles.csv
│   │   └── report.md
│   ├── fp8_blackwell_trtllm_gen_design.md
│   ├── fp8_blackwell_trtllm_gen_plan.md
│   ├── fp8_blockscale_code_review_20260517.md
│   ├── fp8_blockscale_h20_breakdown_20260517.csv
│   ├── fp8_blockscale_h20_breakdown_20260517.json
│   ├── fp8_blockscale_h20_large_m_20260517.csv
│   ├── fp8_blockscale_h20_validation_20260517.csv
│   ├── fp8_blockscale_h20_validation_20260517.json
│   ├── fp8_trtllm_gen_b200_perf.md
│   ├── p1_fp8_blockscale_handoff.md
│   └── svdquant_fp8_blockscale.md
├── elementwise/
│   └── wan_qk_rope_op.cu
├── gemm/
│   ├── ada_blockwise/
│   │   ├── sm89_fp8_gemm_1d1d.cuh
│   │   └── sm89_utils.cuh
│   ├── cutlass_fp4/
│   │   ├── archCondition.h
│   │   ├── cutlass_type_conversion.h
│   │   ├── fp4_gemm.h
│   │   ├── fp4_gemm_bf16.cu
│   │   ├── fp4_gemm_fp16.cu
│   │   ├── fp4_gemm_template.h
│   │   ├── gemm_configs.h
│   │   ├── nvfp4_nvfp4_gemm_template_sm100.h
│   │   ├── nvfp4_nvfp4_gemm_template_sm120.h
│   │   └── trtllm_cutlass_compat.h
│   ├── deep_gemm/
│   │   ├── compiler.cuh
│   │   ├── fp8_gemm.cuh
│   │   ├── fp8_gemm_impl.cuh
│   │   ├── jit_utils.cuh
│   │   ├── lite_compat.h
│   │   ├── mma_utils.cuh
│   │   ├── nvrtc_cutlass.cuh
│   │   ├── nvrtc_std.cuh
│   │   ├── runtime.cuh
│   │   ├── scheduler.cuh
│   │   ├── tma_utils.cuh
│   │   └── utils.cuh
│   ├── trtllm_gen/
│   │   ├── lite_compat/tensorrt_llm/common/
│   │   │   ├── assert.h
│   │   │   ├── config.h
│   │   │   ├── cubinIncbin.h
│   │   │   ├── cudaUtils.h
│   │   │   └── envUtils.h
│   │   ├── trtllmGen_gemm_export/
│   │   │   ├── cubins/                  # CUBINS.sha256 + 109 vendored archives
│   │   │   ├── trtllm/gen/
│   │   │   │   ├── CommonUtils.h
│   │   │   │   ├── CudaKernelLauncher.h
│   │   │   │   ├── DtypeDecl.h
│   │   │   │   ├── MmaDecl.h
│   │   │   │   └── SfLayoutDecl.h
│   │   │   ├── Enums.h
│   │   │   ├── GemmInterface.h
│   │   │   ├── GemmOptions.h
│   │   │   ├── KernelMetaInfo.h
│   │   │   ├── KernelParams.h
│   │   │   ├── KernelParamsDecl.h
│   │   │   ├── KernelTraits.h
│   │   │   ├── TmaDescriptor.h
│   │   │   └── config.json
│   │   ├── KernelRunner.cpp
│   │   ├── KernelRunner.h
│   │   └── VENDORING.md
│   ├── cublaslt_fp4_gemm.cpp
│   ├── cublaslt_fp8_blockscale_gemm.cpp
│   ├── cuda_core_nvfp4_gemm.cu
│   ├── cutlass_fp4_gemm_op.cu
│   ├── deep_gemm_fp8_blockscale_gemm_op.cu
│   ├── sm89_fp8_blockscale_gemm_op.cu
│   ├── trtllm_gen_fp4_gemm_op.cpp
│   └── trtllm_gen_fp8_blockscale_gemm_op.cpp
├── quantize/
│   ├── fp4_quantize_op.cu
│   ├── fp8_blockscale_quantize_op.cu
│   ├── quantization.cu
│   ├── quantization.cuh
│   ├── quantization.h
│   └── tllm_compat.cuh
├── tests/
│   ├── test_fouroversix/
│   │   ├── README.md
│   │   ├── fouroversix.patch
│   │   └── fouroversix_example.py
│   ├── README.md
│   ├── benchmark_sm121_nvfp4_matrix.py
│   ├── nsys_fp8_vs_fp16_profile.py
│   ├── nsys_kernel_summary.py
│   ├── profile_sm121_nvfp4_matrix_nsys.py
│   ├── test_build_modes.py
│   ├── test_cutedsl_runner_contracts.py
│   ├── test_cutedsl_tuner_contracts.py
│   ├── test_flashinfer_backend_contracts.py
│   ├── test_fp8_blackwell_trtllm_gen.py
│   ├── test_fp8_blackwell_trtllm_gen_linear.py
│   ├── test_fp8_blockscale_dispatch.py
│   ├── test_fp8_blockscale_gemm.py
│   ├── test_fp8_blockscale_linear.py
│   ├── test_fp8_blockscale_quantize.py
│   ├── test_nvfp4_autotune.py
│   ├── test_nvfp4_autotune_gpu.py
│   ├── test_nvfp4_backend_contracts.py
│   ├── test_nvfp4_blackwell_trtllm_gen.py
│   ├── test_nvfp4_cutedsl_runtime_contracts.py
│   ├── test_nvfp4_flashinfer.py
│   ├── test_nvfp4_gemm.py
│   ├── test_nvfp4_linear.py
│   ├── test_nvfp4_linear_backend_policy.py
│   ├── test_nvfp4_linear_quantization_policy.py
│   ├── test_prologue.py
│   ├── test_python_package_architecture.py
│   ├── test_quantize.py
│   ├── test_sm120_quantize_contract.py
│   ├── test_sm121_nvfp4_gemm.py
│   ├── test_sm121_runner_segments.py
│   ├── test_sm121_version_lock.py
│   ├── svdquant_fp8_test_helpers.py
│   ├── test_svdquant_fp8_accuracy.py
│   ├── test_svdquant_fp8_backends.py
│   ├── test_svdquant_fp8_conversion.py
│   ├── test_svdquant_fp8_linear.py
│   ├── test_svdquant_implementation_options.py
│   ├── test_svdquant_linear.py
│   ├── test_svdquant_nvfp4_errors.py
│   ├── test_svdquant_nvfp4_linear_contracts.py
│   ├── test_svdquant_nvfp4_linear_gpu.py
│   ├── test_trtllm_gen_cubin_aggregator.py
│   ├── test_wan_qk_rope.py
│   └── validate_svdquant_h100.py
├── tllm_linear_lite/
│   ├── layers/
│   │   ├── elementwise/
│   │   │   ├── __init__.py
│   │   │   └── wan_qk_rope.py
│   │   ├── linear/
│   │   │   ├── __init__.py
│   │   │   ├── fp8_blockscale_dynamic_linear.py
│   │   │   ├── nvfp4_dynamic_linear.py
│   │   │   ├── svdquant_fp8_blockscale_linear.py
│   │   │   ├── svdquant_linear.py
│   │   │   └── svdquant_nvfp4_linear.py
│   │   └── __init__.py
│   ├── ops/
│   │   ├── amax/
│   │   │   ├── __init__.py
│   │   │   ├── cuda.py
│   │   │   └── triton.py
│   │   ├── decomposition/
│   │   │   ├── __init__.py
│   │   │   └── svdquant.py
│   │   ├── elementwise/
│   │   │   ├── __init__.py
│   │   │   └── wan_qk_rope.py
│   │   ├── fused/
│   │   │   ├── svdquant_nvfp4/
│   │   │   │   ├── cutedsl/
│   │   │   │   │   ├── VENDORED.md
│   │   │   │   │   ├── __init__.py
│   │   │   │   │   ├── blockscaled_gemm_sm100.py
│   │   │   │   │   ├── nvfp4_gemm.py
│   │   │   │   │   └── runtime.py
│   │   │   │   ├── __init__.py
│   │   │   │   └── errors.py
│   │   │   └── __init__.py
│   │   ├── gemm/
│   │   │   ├── nvfp4/
│   │   │   │   ├── backends/
│   │   │   │   │   ├── cutedsl/
│   │   │   │   │   │   ├── kernels/
│   │   │   │   │   │   │   ├── __init__.py
│   │   │   │   │   │   │   ├── custom_pipeline.py
│   │   │   │   │   │   │   ├── dense_blockscaled_gemm_persistent.py
│   │   │   │   │   │   │   ├── sm121_blockscaled_gemm_cooperative.py
│   │   │   │   │   │   │   ├── sm121_blockscaled_gemm_dispatch.py
│   │   │   │   │   │   │   ├── sm121_blockscaled_gemm_pingpong.py
│   │   │   │   │   │   │   └── utils.py
│   │   │   │   │   │   ├── __init__.py
│   │   │   │   │   │   ├── runner.py
│   │   │   │   │   │   ├── runtime.py
│   │   │   │   │   │   ├── sm121_config.py
│   │   │   │   │   │   ├── sm121_runner.py
│   │   │   │   │   │   └── tuner.py
│   │   │   │   │   ├── __init__.py
│   │   │   │   │   ├── cublaslt.py
│   │   │   │   │   ├── cuda_core.py
│   │   │   │   │   ├── cutlass.py
│   │   │   │   │   ├── flashinfer.py
│   │   │   │   │   └── trtllm_gen.py
│   │   │   │   ├── __init__.py
│   │   │   │   ├── api.py
│   │   │   │   ├── autotune.py
│   │   │   │   ├── errors.py
│   │   │   │   └── selection.py
│   │   │   ├── __init__.py
│   │   │   ├── fp8_blockscale.py
│   │   │   ├── fp8_blockscale_capabilities.py
│   │   │   ├── fp8_blockscale_errors.py
│   │   │   └── types.py
│   │   ├── quantize/
│   │   │   ├── __init__.py
│   │   │   ├── fp8_blockscale.py
│   │   │   └── nvfp4.py
│   │   ├── __init__.py
│   │   └── _cutedsl.py
│   ├── __init__.py
│   └── sm121_version_lock.py
├── .gitattributes
├── .gitignore
├── .gitmodules
├── MANIFEST.in
├── README.md
├── TREE.md
└── setup.py
```

The tree excludes generated files, caches, build artifacts, `.git/`, `.omo/`,
and the contents of the CUTLASS submodule. The 109 vendored TRTLLMGen cubin
archive filenames are summarized at their directory to keep this document
readable; their complete manifest is `gemm/trtllm_gen/trtllmGen_gemm_export/cubins/CUBINS.sha256`.
