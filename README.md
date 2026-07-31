# tllm_linear_lite

Standalone CUDA operators for quantized Linear and fused elementwise pipelines, extracted from [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) with **no TensorRT-LLM dependency**. Includes FP4 quantization, NVFP4 GEMM (CuTe DSL + CUTLASS + cuBLASLt + CUDA core + optional TRTLLMGen/FlashInfer), FP8 block-scale quantization/GEMM, single-kernel CUDA amax/global_scale prologue, and fused Wan Q/K rotary embedding.

## Provided Ops

### Quantize (CUDA extension)

| Op | Signature | Description |
|----|-----------|-------------|
| `torch.ops.tllm_linear_lite.fp4_quantize` | `(input, globalScale?, sfVecSize, sfUseUE8M0=False, isSfSwizzledLayout=True, kernelVersion=1, scaleRule=0) -> (Tensor, Tensor)` | Block-wise FP4 (E2M1) quantization with FP8 E4M3 scale factors; `AUTO` selects LDG or `TMA_GENERIC` on SM120 by workload size, while `TMA_SM120_OPT` is an explicit profiling/optimization path |
| `torch.ops.tllm_linear_lite.calculate_nvfp4_global_scale` | `(input, tokensPerBatch?) -> Tensor` | Per-token global scale computation for NVFP4 |
| `torch.ops.tllm_linear_lite.calculate_global_amax` | `(input, quantRange=0, eps=1e-12) -> Tensor` | Single-kernel global amax + optional fused global_scale (last-block reduction) |
| `torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128` | `(input, sf_layout=0, use_ue8m0=False) -> (Tensor, Tensor)` | FP8 E4M3 activation quantization with 1x128 FP32 block scales |
| `torch.ops.tllm_linear_lite.fp8_blockscale_quantize_128x128` | `(input) -> (Tensor, Tensor)` | FP8 E4M3 weight quantization with 128x128 FP32 block scales |

### GEMM (CUDA extension)

| Op | Signature | Description |
|----|-----------|-------------|
| `torch.ops.tllm_linear_lite.cutlass_fp4_gemm` | `(a, b, scale_a, scale_b, alpha, out_dtype?) -> Tensor` | CUTLASS 3.x FP4 GEMM, best perf (K%32==0, N%32==0) |
| `torch.ops.tllm_linear_lite.cublaslt_fp4_gemm` | `(a, b, scale_a, scale_b, alpha, bias?, out_dtype?) -> Tensor` | cuBLASLt FP4 BlockScaleGemm, all shapes, supports fused bias epilogue |
| `torch.ops.tllm_linear_lite.cuda_core_nvfp4_gemm` | `(a, b, scale_a, scale_b, alpha, out_dtype?) -> Tensor` | CUDA core FP4 GEMM, M <= 16 (decode phase) |
| `torch.ops.tllm_linear_lite.trtllm_gen_fp4_gemm` | `(a, b, scale_a, scale_b, alpha, out_dtype?) -> Tensor` | Opt-in TRTLLMGen NVFP4 GEMM for SM100/SM103; dynamic M, N%128==0, K%64==0, FP16/BF16/FP32 output |
| `torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm` | `(a, b, scale_a, scale_b, out_dtype?) -> Tensor` | cuBLASLt FP8 BlockScale GEMM, FP16/BF16/FP32 output |
| `torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm` | `(a, b, scale_a, scale_b, out_dtype?) -> Tensor` | SM89 Ada FP8 BlockScale GEMM, BF16 output |
| `torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm` | `(a, b, scale_a, scale_b, out_dtype?) -> Tensor` | SM90 Hopper deep_gemm FP8 BlockScale GEMM, BF16 output |
| `torch.ops.tllm_linear_lite.trtllm_gen_fp8_blockscale_gemm` | `(act_fp8, weight_fp8, act_sf, weight_sf, out_dtype?) -> Tensor` | Blackwell SM100/SM103 trtllm-gen FP8 BlockScale GEMM, BF16 output. **Opt-in build** (`TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1`); once built, `auto` selects it on SM100/103 for BF16 (validated on B200). Activation scale layout is `[ceil(K/128), M]`. (SM120 cubins are embedded but SM120 GeForce is **not** supported.) |

### Elementwise (independent CUDA extension)

| Op | Signature | Description |
|----|-----------|-------------|
| `torch.ops.tllm_linear_lite.wan_qk_rope` | `(query, key, cos_sin_cache) -> (Tensor, Tensor)` | One-kernel Wan interleaved RoPE for contiguous BF16/FP16 Q/K `[B,S,H,128]`; Q/K/cache must be 16-byte aligned for 128-bit loads and stores |

### Python API

| Function | Module | Description |
|----------|--------|-------------|
| `nvfp4_gemm(...)` | `tllm_linear_lite.nvfp4_gemm` | Unified static `heuristic`, empirical `autotune`, and explicit backend dispatch |
| `clear_nvfp4_autotune_cache()` / `get_nvfp4_autotune_selections()` | `tllm_linear_lite.nvfp4_autotune` | Reset or inspect per-device/shape empirical backend selections |
| `fp4_quantize(...)` | `tllm_linear_lite.quantize` | Unified quantize wrapper (`backend="tllm"` or optional `backend="fouroversix"`) |
| `calculate_nvfp4_global_scale(...)` | `tllm_linear_lite.quantize` | Per-token / global NVFP4 scale (Python wrapper over C++ op) |
| `CuteDSLNVFP4Runner` | `tllm_linear_lite.cutedsl.runner` | CuTe DSL JIT runner for datacenter Blackwell SM100/103 (bf16 output) |
| `Sm121NVFP4Runner` | `tllm_linear_lite.cutedsl.sm121_runner` | CuTe DSL JIT runner for consumer Blackwell SM120/121 (bf16 output) |
| `cuda_prologue(...)` | `tllm_linear_lite.amax` | Single-kernel fused amax + global_scale (recommended for all M) |
| `cuda_amax(...)` | `tllm_linear_lite.amax` | Single-kernel global amax (raw, without scale computation) |
| `triton_amax(...)` | `tllm_linear_lite.amax` | Global absolute maximum with autotuning (legacy, slower than cuda_prologue) |
| `triton_amax_partial(...)` | `tllm_linear_lite.amax` | Block-level partial amax (no final reduction) |
| `NVFP4DynamicLinear` | `tllm_linear_lite.nvfp4_linear` | End-to-end W4A4 dynamic-quantized `nn.Linear` replacement with `heuristic`, `autotune`, or an explicit GEMM backend |
| `fp8_blockscale_quantize_act(...)` | `tllm_linear_lite.quantize.fp8_blockscale` | FP8 1x128 activation quantize wrapper with `row_major`, `deepgemm`, or `trtllm_gen` scale layout |
| `fp8_blockscale_quantize_weight(...)` | `tllm_linear_lite.quantize.fp8_blockscale` | FP8 128x128 weight quantize wrapper |
| `fp8_blockscale_gemm(...)` | `tllm_linear_lite.fp8_blockscale_gemm` | Unified FP8 block-scale GEMM dispatch across cuBLASLt, SM89, SM90 deep_gemm, and (experimental, opt-in) Blackwell SM100/103 trtllm-gen |
| `FP8BlockScaleDynamicLinear` | `tllm_linear_lite.fp8_blockscale_linear` | End-to-end FP8 block-scale dynamic-quantized `nn.Linear` replacement |
| `svdquant_decompose(...)` | `tllm_linear_lite.svdquant` | SVDQuant offline decomposition: smoothing + low-rank SVD + residual (functional core) |
| `SVDQuantLinear` / `convert_to_svdquant(...)` | `tllm_linear_lite.svdquant_linear` | Backend-selecting SVDQuant factory: `backend="fp8_blockscale"` or `backend="nvfp4_fused"` |
| `SVDQuantFP8BlockScaleLinear` | `tllm_linear_lite.svdquant_fp8_linear` | SVDQuant + FP8 block-scale `nn.Linear`: 16-bit low-rank branch absorbs outliers, FP8 residual GEMM |
| `SVDQuantNVFP4Linear` | `tllm_linear_lite.svdquant_nvfp4_linear` | SVDQuant + fused NVFP4 Cute DSL `nn.Linear` backend (B200/SM100+, bf16, static activation scale) |
| `convert_to_svdquant_fp8(...)` | `tllm_linear_lite.svdquant_fp8_linear` | One-shot: recursively replace eligible `nn.Linear` in a model with SVDQuant+FP8 (load plain ckpt → quantize in place) |
| `collect_act_scales(...)` / `act_scale_calibration(...)` | `tllm_linear_lite.svdquant_fp8_linear` | Optional calibration: gather per-input-channel activation magnitudes for SmoothQuant smoothing |
| `apply_wan_qk_rotary_embedding(...)` | `tllm_linear_lite.wan_qk_rope` | Validates the batch-one Wan path and frequency layout, prepares/caches the FP32 cosine/sine cache, and invokes the fused Q/K CUDA op |

## Project Structure

```
tllm_linear_lite/
├── setup.py                        # Build script (torch CUDAExtension)
├── 3rdparty/
│   └── cutlass/                    # CUTLASS @ e64a9136 (git submodule, header-only)
├── tllm_linear_lite/               # Python package
│   ├── __init__.py                 # Loads .so, registers ops
│   ├── nvfp4_gemm.py              # Unified built-in and optional GEMM dispatch
│   ├── nvfp4_autotune.py          # Empirical backend policy, timings, and cache
│   ├── nvfp4_cutedsl_runtime.py   # Device-local CuTe DSL runtime cache
│   ├── trtllm_gen_gemm.py         # Vendored TRTLLMGen NVFP4 adapter
│   ├── flashinfer_gemm.py         # Optional FlashInfer NVFP4 adapter
│   ├── sm121_version_lock.py       # Immutable SM121 benchmark/runtime evidence
│   ├── nvfp4_linear.py            # NVFP4DynamicLinear nn.Module (fused quantize + GEMM)
│   ├── nvfp4_linear_backend.py    # Linear backend policy
│   ├── nvfp4_linear_quantization.py # Linear quantization policy
│   ├── fp8_blockscale_gemm.py     # Unified FP8 block-scale GEMM dispatch
│   ├── fp8_blockscale_linear.py   # FP8BlockScaleDynamicLinear nn.Module
│   ├── svdquant.py                # SVDQuant decomposition (smoothing + low-rank SVD + residual)
│   ├── svdquant_linear.py         # Backend-selecting SVDQuant factory
│   ├── svdquant_fp8_linear.py     # SVDQuantFP8BlockScaleLinear nn.Module (low-rank + FP8 residual)
│   ├── svdquant_nvfp4_linear.py   # SVDQuantNVFP4Linear nn.Module (fused NVFP4 residual + low-rank)
│   ├── wan_qk_rope.py             # Wan cache/layout API over the fused elementwise op
│   ├── quantize/                   # FP4 quantize Python API
│   │   ├── __init__.py             # fp4_quantize(), FP8 exports, backend dispatch
│   │   └── fp8_blockscale.py       # FP8 1x128 / 128x128 quantize wrappers
│   ├── cutedsl/                    # Cute DSL backend (Python-only, optional)
│   │   ├── __init__.py             # IS_CUTLASS_DSL_AVAILABLE check
│   │   ├── runner.py               # CuteDSLNVFP4Runner (simplified from TRT-LLM)
│   │   ├── sm121_config.py         # SM120/121 production tactic contracts
│   │   ├── sm121_runner.py         # Shape/L2-aware SM120/121 JIT dispatch
│   │   ├── tuner.py                # SimpleTuner (minimal tactic profiler)
│   │   ├── svdquant/               # Vendored fused SVDQuant+NVFP4 Cute DSL runtime
│   │   └── kernels/                # Datacenter and consumer Blackwell kernels
│   │       ├── __init__.py
│   │       ├── dense_blockscaled_gemm_persistent.py  # Blackwell GEMM kernel (~2000 lines)
│   │       ├── sm121_blockscaled_gemm_cooperative.py  # SM120/121 cooperative kernel
│   │       ├── sm121_blockscaled_gemm_pingpong.py     # SM120/121 ping-pong kernel
│   │       ├── sm121_blockscaled_gemm_dispatch.py     # Warp-MMA dispatch helpers
│   │       ├── custom_pipeline.py  # PipelineTmaUmma, PipelineUmmaAsync
│   │       └── utils.py            # make_ptr, griddepcontrol helpers
│   └── amax/
│       ├── __init__.py
│       ├── cuda_amax.py            # CUDA single-kernel amax/prologue (last-block reduction)
│       └── triton_amax.py          # Triton-based amax kernel (autotuned, legacy)
├── elementwise/
│   └── wan_qk_rope_op.cu          # Vectorized fused Wan Q/K rotary embedding
├── quantize/                       # FP4 quantization CUDA sources
│   ├── tllm_compat.cuh             # Standalone compat header (replaces TRT-LLM common/)
│   ├── quantization.{h,cuh,cu}     # FP4 quantization kernels
│   ├── fp4_quantize_op.cu          # FP4 PyTorch op registration
│   └── fp8_blockscale_quantize_op.cu # FP8 1x128 / 128x128 quantize ops
├── gemm/                           # NVFP4 + FP8 GEMM CUDA sources
│   ├── cublaslt_fp4_gemm.cpp       # cuBLASLt BlockScaleGemm backend
│   ├── cublaslt_fp8_blockscale_gemm.cpp # cuBLASLt FP8 BlockScale backend
│   ├── sm89_fp8_blockscale_gemm_op.cu # Ada SM89 FP8 backend wrapper
│   ├── deep_gemm_fp8_blockscale_gemm_op.cu # Hopper SM90 deep_gemm wrapper
│   ├── cuda_core_nvfp4_gemm.cu     # CUDA core backend (M<=16, uses CUTLASS + CUB)
│   ├── cutlass_fp4_gemm_op.cu      # CUTLASS backend PyTorch op wrapper
│   ├── ada_blockwise/              # Vendored SM89 FP8 CUTLASS/CUTE kernel headers
│   ├── deep_gemm/                  # Vendored SM90 deep_gemm headers + lite compat shim
│   └── cutlass_fp4/                # CUTLASS 3.x FP4 GEMM templates (SM100/103/120)
│       ├── trtllm_cutlass_compat.h # Standalone compat for CUTLASS kernel headers
│       ├── cutlass_type_conversion.h # Minimal dtype conversion (no NvInferRuntime.h)
│       ├── archCondition.h         # SM architecture condition macros
│       ├── gemm_configs.h          # GEMM tile/stage configuration definitions
│       ├── fp4_gemm.h              # CutlassFp4GemmRunner interface
│       ├── fp4_gemm_template.h     # GEMM dispatch logic (NVFP4 only, MXFP8 removed)
│       ├── nvfp4_nvfp4_gemm_template_sm100.h  # SM100/SM103 kernel templates
│       ├── nvfp4_nvfp4_gemm_template_sm120.h  # SM120 kernel templates
│       ├── fp4_gemm_fp16.cu        # Template instantiations (half, 51 kernels)
│       └── fp4_gemm_bf16.cu        # Template instantiations (bf16, 51 kernels)
└── tests/
    ├── test_quantize.py            # Quantize correctness + perf + SM120 tail checks
    ├── test_sm120_quantize_contract.py # SM120 dispatch/bounds source contracts
    ├── test_nvfp4_gemm.py          # GEMM correctness (vs nn.Linear) + perf
    ├── test_sm121_nvfp4_gemm.py    # SM121 dispatch/config unit tests
    ├── test_sm121_runner_segments.py # SM121 scheduler/runner unit tests
    ├── test_sm121_version_lock.py  # SM121 evidence-lock unit tests
    ├── benchmark_sm121_nvfp4_matrix.py # 55-shape CUDA-event matrix
    ├── profile_sm121_nvfp4_matrix_nsys.py # NVTX/Nsys matrix driver
    ├── test_nvfp4_linear.py        # NVFP4DynamicLinear end-to-end correctness
    ├── test_fp8_blockscale_quantize.py # FP8 block-scale quantize correctness
    ├── test_fp8_blockscale_gemm.py     # FP8 block-scale GEMM correctness + dispatch policy
    ├── test_fp8_blockscale_linear.py   # FP8BlockScaleDynamicLinear correctness
    ├── test_svdquant_fp8_linear.py      # SVDQuant+FP8 correctness + accuracy-vs-plain-FP8 benefit
    └── test_fouroversix/           # fouroversix integration example
        ├── fouroversix_example.py  # Quantize + GEMM with fouroversix
        ├── fouroversix.patch       # Patch for QuantizedTensor.to() method
        └── README.md               # Setup instructions + reference results
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.4 (with CUDA support)
- CUDA Toolkit 12.x+ for FP8 blockscale quantize/GEMM.
- CUDA Toolkit **13.1+** and a feature-specific Blackwell target such as
  `sm_100a`, `sm_120a`, or `sm_121a` for the full NVFP4/FP4 build, because FP4 E2M1 paths
  require PTX ISA 9.1 instructions such as `cvt.rn.satfinite.e2m1x2.f16x2`.

## Installation

```bash
cd tllm_linear_lite/

# Init CUTLASS submodule (header-only, needed by cuda_core + CUTLASS backends)
git submodule update --init --depth 1

# Hopper/H20/H100 FP8-only build. This is also the default on CUDA 12.x.
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="9.0" pip install -e . --no-build-isolation

# Full Blackwell NVFP4 + FP8 build on B200/SM100 with CUDA 13.1+.
TLLM_LINEAR_LITE_BUILD_MODE=full TORCH_CUDA_ARCH_LIST="10.0a" pip install -e . --no-build-isolation

# Full Blackwell NVFP4 + FP8 build on RTX PRO Blackwell/SM120.
TLLM_LINEAR_LITE_BUILD_MODE=full TORCH_CUDA_ARCH_LIST="12.0a" pip install -e . --no-build-isolation

# Full Blackwell NVFP4 + FP8 build on DGX Spark/GB10 SM121.
TLLM_LINEAR_LITE_BUILD_MODE=full TORCH_CUDA_ARCH_LIST="12.1a" pip install -e . --no-build-isolation

# Rebuild only fused elementwise kernels while iterating on SM120.
TLLM_LINEAR_LITE_BUILD_MODE=elementwise_only TORCH_CUDA_ARCH_LIST="12.0a" \
    python setup.py build_ext --inplace

# Or with uv
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="9.0" uv pip install -e . --system --break-system-packages --no-build-isolation

# Optional: install Cute DSL backend dependencies
pip install "nvidia-cutlass-dsl[cu13]>=4.6.1" cuda-core apache-tvm-ffi==0.1.12
# Or: pip install -e ".[cutedsl]"

# Optional: install the FlashInfer Python backend
pip install -e ".[flashinfer]"

# Optional: compile the vendored TRTLLMGen FP4/FP8 ops (SM100/SM103)
TLLM_LINEAR_LITE_BUILD_MODE=full \
TLLM_LINEAR_LITE_ENABLE_TRTLLM_GEN=1 \
TORCH_CUDA_ARCH_LIST="10.0a;10.3a" \
    pip install -e ".[trtllm_gen]" --no-build-isolation
```

> **Note**: use the architecture-specific target: `10.0a`/`sm_100a` for
> B200, `12.0a`/`sm_120a` for RTX PRO Blackwell, and `12.1a`/`sm_121a` for
> GB10, not their non-`a` variants. CuTe DSL detects
> an attached SM121 GPU as `sm_121a`, so normally leave `CUTE_DSL_ARCH` unset.
> If it is explicitly overridden, set it to `sm_121a` for the warp-level
> NVFP4 MMA kernel.

`TLLM_LINEAR_LITE_BUILD_MODE` accepts `auto` (default), `fp8_only`, `full`, and
`elementwise_only`. In `auto`,
CUDA 12.x builds only the FP8 blockscale extension sources, while CUDA 13.1+ enables the
full NVFP4/FP4 source set. The elementwise operators always build as the separate
`tllm_linear_lite._elementwise_C` extension. Use `elementwise_only` to rebuild and
iterate fused elementwise kernels without recompiling CUTLASS/cuBLASLt GEMM sources.

## Usage

### Fused Wan Q/K rotary embedding

```python
from tllm_linear_lite.wan_qk_rope import apply_wan_qk_rotary_embedding

# query/key: contiguous, 16-byte-aligned [1, sequence, heads, 128], BF16 or FP16
# freqs_cos/freqs_sin: Wan broadcast layout [1, sequence, 1, 128]
query, key = apply_wan_qk_rotary_embedding(
    query,
    key,
    freqs_cos,
    freqs_sin,
)
```

The Python API owns the prepared-cache lifecycle. Framework integrations such
as xDiT only select the optimized recipe and call this API; they do not depend
on the CUDA implementation or cache layout. The low-level `torch.ops` kernel
accepts any batch size; the Wan pipeline wrapper currently enforces batch size
one to match its validated production call site.

### FP4 Quantization

```python
import torch
import tllm_linear_lite  # loads CUDA extension, registers ops
from tllm_linear_lite.quantize import fp4_quantize

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

# High-level API (auto-computes global_scale if not provided)
fp4_packed, scale_factors = fp4_quantize(x)

# Adaptive 4/6 block scaling (native CUDA, no fouroversix dependency)
fp4_packed, scale_factors = fp4_quantize(x, scale_rule="mse")  # or "mae", "abs_max"

# With fouroversix backend (optional dependency, adaptive block scaling)
# qt = fp4_quantize(x, backend="fouroversix")  # returns QuantizedTensor

# Low-level torch.ops API (explicit parameters)
global_scale = 448.0 * 6.0 / x.abs().amax().float()
fp4_packed, scale_factors = torch.ops.tllm_linear_lite.fp4_quantize(
    x, global_scale, 16, False, True  # sfVecSize=16, sfUseUE8M0=False, swizzled=True
)

# Explicit SM120 TMA optimization path. The default kernelVersion=1 (AUTO)
# keeps the measured production dispatcher; kernelVersion=3
# (TMA_SM120_OPT) opts into the pointer/preload/no-allocate specialization.
fp4_packed_sm120_opt, scale_factors_sm120_opt = torch.ops.tllm_linear_lite.fp4_quantize(
    x, global_scale, 16, False, True, 3, 0
)
```

`kernelVersion` is an ABI-stable integer selector:

| Value | Name | Contract |
|---:|---|---|
| `0` | `ORIGINAL` | Original 8-elements/thread kernel |
| `1` | `AUTO` | Production default. On SM120, standard FP16/BF16 NVFP4 with swizzled scales selects `TMA_GENERIC` at `M >= 1024`, `K % 512 == 0`, 16-byte input alignment, and at least `2^27` input elements; other inputs use the optimized LDG kernel |
| `2` | `TMA_GENERIC` | Explicit Blackwell FP16/BF16 NVFP4 TMA route; `M >= 1024`, `K % 512 == 0`, 16-byte input alignment; linear and swizzled scale layouts supported |
| `3` | `TMA_SM120_OPT` | Explicit SM120-only TMA specialization; same shape/type requirements as value 2 and requires swizzled scale layout |

### NVFP4 GEMM

```python
from tllm_linear_lite.nvfp4_gemm import nvfp4_gemm

# Static heuristic selection:
# - cuda_core: M<=16 and N%2==0 and K%16==0
# - SM100/103/121: CuTe DSL when bf16, K%32==0, and cutlass-dsl is installed
# - SM120: explicit backend="cutedsl" only, pending an SM120 no-regression matrix
# - cutlass: K%32==0 and N%32==0
# - fallback: cublaslt
# - trtllm_gen: explicit/autotune, opt-in build, SM100/103, N%128==0, K%64==0
# - flashinfer: explicit/autotune, optional package, K%32==0, FP16/BF16 output
output = nvfp4_gemm(
    act_fp4, weight_fp4, act_sf, weight_sf, alpha,
    bias=bias,  # fused in cublaslt; post-add in other backends
    output_dtype=torch.bfloat16,
    backend="heuristic",
)
```

Use `backend="autotune"` when the best backend depends on the real workload:

```python
from tllm_linear_lite.nvfp4_autotune import (
    clear_nvfp4_autotune_cache,
    get_nvfp4_autotune_selections,
)

output = nvfp4_gemm(
    act_fp4, weight_fp4, act_sf, weight_sf, alpha,
    bias=bias,
    output_dtype=torch.bfloat16,
    backend="autotune",
)

for selection in get_nvfp4_autotune_selections():
    print(selection.key, selection.backend, selection.measurements)

# Re-run first-use tuning, for example after changing the runtime environment.
clear_nvfp4_autotune_cache()
```

The first call uses two warmups and the median of five CUDA-event timings for
each shape-, dtype-, and architecture-compatible SWIZZLED-scale backend.
Selections are cached by CUDA device, SM, M/N/K, output dtype, bias presence,
and CuTe DSL availability. A failed optional backend is recorded in
`selection.failures` and skipped. `cuda_core` is excluded because it requires
a LINEAR activation-scale layout. An uncached first call during CUDA Graph
capture raises an error; warm the shape before capture. `backend="heuristic"`
performs no cross-backend benchmarking.

### NVFP4DynamicLinear (nn.Module)

```python
import torch
import torch.nn as nn
from tllm_linear_lite.nvfp4_linear import NVFP4DynamicLinear

# Convert a pretrained nn.Linear to NVFP4 (weights quantized, activations dynamic)
linear = nn.Linear(4096, 4096, bias=True, device="cuda", dtype=torch.bfloat16)
nvfp4 = NVFP4DynamicLinear.from_linear(linear)

# Supports N-D input just like nn.Linear
x = torch.randn(2, 128, 4096, device="cuda", dtype=torch.bfloat16)
output = nvfp4(x)  # [2, 128, 4096]

# With adaptive 4/6 block scaling (tllm backend, native CUDA)
nvfp4_mse = NVFP4DynamicLinear.from_linear(linear, scale_rule="mse")

# With fouroversix quantization backend (optional dependency)
# from fouroversix import QuantizationConfig
# nvfp4_f46 = NVFP4DynamicLinear.from_linear(
#     linear, quant_backend="fouroversix",
#     quant_config=QuantizationConfig(scale_rule="mse"),
# )

# Explicit GEMM backend selection
nvfp4_cublaslt = NVFP4DynamicLinear.from_linear(linear, gemm_backend="cublaslt")
nvfp4_trtllm_gen = NVFP4DynamicLinear.from_linear(
    linear, gemm_backend="trtllm_gen"
)
nvfp4_flashinfer = NVFP4DynamicLinear.from_linear(
    linear, gemm_backend="flashinfer"
)
nvfp4_tuned = NVFP4DynamicLinear.from_linear(
    linear, gemm_backend="autotune"
)
```

> **Known limitations**:
> - K must be a multiple of 32 for cutlass/cutedsl backends (`heuristic` falls back to cublaslt otherwise)
> - Only SWIZZLED scale factor layout (cuda_core backend not used by the module)
> - Bias epilogue fusion only on cublaslt backend; other backends use post-GEMM addition
> - Static `heuristic` never selects TRTLLMGen or FlashInfer; empirical
>   `autotune` can consider them when their shape/dtype/SM contracts match
> - TRTLLMGen requires an opt-in full build on SM100/SM103, with N%128==0 and K%64==0
> - FlashInfer requires the optional `flashinfer-python` package, K%32==0,
>   and FP16/BF16 output

### FP8 BlockScale Quantization

```python
import torch
from tllm_linear_lite.quantize.fp8_blockscale import (
    fp8_blockscale_quantize_act,
    fp8_blockscale_quantize_weight,
)

act = torch.randn(128, 5120, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(5120, 5120, device="cuda", dtype=torch.bfloat16)

# cuBLASLt layout: activation scales are [M, K/128].
act_fp8, act_sf = fp8_blockscale_quantize_act(act, sf_layout="row_major")

# deep_gemm / SM89 layout: activation scales are [K/128, pad4(M)].
act_fp8_dg, act_sf_dg = fp8_blockscale_quantize_act(act, sf_layout="deepgemm")

# Weight scales are [ceil(N/128), ceil(K/128)] and are shared by all FP8 backends.
weight_fp8, weight_sf = fp8_blockscale_quantize_weight(weight)
```

### FP8 BlockScale GEMM

```python
from tllm_linear_lite.fp8_blockscale_gemm import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)

M, N, K = 128, 5120, 5120
backend = resolve_backend(
    "auto", M=M, N=N, K=K, output_dtype=torch.bfloat16,
)
sf_layout = required_sf_layout(backend)
act_fp8, act_sf = fp8_blockscale_quantize_act(act, sf_layout=sf_layout)

out = fp8_blockscale_gemm(
    act_fp8, weight_fp8,
    act_sf, weight_sf,
    output_dtype=torch.bfloat16,
    backend=backend,
)
```

Auto dispatch is shape- and dtype-aware:

| Target | Auto policy |
|--------|-------------|
| SM89 | Use `sm89` only for BF16 output, `N%128==0`, `K%128==0`; otherwise fall back to `cublaslt` when supported. |
| SM90 | Use `deep_gemm` for BF16 large-M shapes; use `cublaslt` for small-M shapes when cuBLASLt constraints are met. |
| Other SMs | Use `cublaslt` when dtype and shape constraints are met. |

Current cuBLASLt constraints are `M%4==0`, `N%16==0`, and `K%128==0`.
`sm89` and `deep_gemm` produce BF16 output only. The SM90 small-M threshold is
conservative because H20 profiling showed `deep_gemm` has high end-to-end
wrapper/launch overhead for decode-like shapes even when the GPU kernel itself is fast.

### FP8BlockScaleDynamicLinear (nn.Module)

```python
import torch
import torch.nn as nn
from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear

linear = nn.Linear(5120, 5120, bias=True, device="cuda", dtype=torch.bfloat16)
fp8_linear = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")

x = torch.randn(2, 128, 5120, device="cuda", dtype=torch.bfloat16)
out = fp8_linear(x)
```

`FP8BlockScaleDynamicLinear` supports BF16 and FP16 logical dtypes. With
`gemm_backend="auto"`, FP16 output falls back to cuBLASLt on SM89/SM90 because
the specialized `sm89` and `deep_gemm` backends only support BF16 output.

### SVDQuant Linear Backends

Use the backend-selecting factory when you want one call site that can switch
between the existing FP8 residual path and the fused NVFP4 path:

```python
from tllm_linear_lite.svdquant_linear import SVDQuantLinear, convert_to_svdquant

# Existing behavior: FP8 block-scale residual GEMM.
svd_fp8 = SVDQuantLinear.from_linear(
    linear, rank=32, backend="fp8_blockscale", gemm_backend="auto",
)

# B200/SM100+ fused NVFP4 backend. act_scales are per-channel calibration
# maxima; the module derives the static post-smoothing activation gscale.
svd_nvfp4 = SVDQuantLinear.from_linear(
    linear, rank=32, backend="nvfp4_fused", act_scales=act_scales,
)

convert_to_svdquant(model, rank=32, backend="fp8_blockscale")
convert_to_svdquant(model, rank=32, backend="nvfp4_fused", act_scales=scales)
```

The `nvfp4_fused` backend is intentionally stricter than FP8: source weights
must be CUDA bf16, `K % 16 == 0`, rank must be `32` or `64` (`0` uses the plain
NVFP4 variant), and a static activation scale is required. Passing
`act_scales` from calibration is the usual path; alternatively pass
`activation_amax` for the already-smoothed activation or `gscale_x` directly.
The backend caches one prepared Cute DSL state per observed `M` and clones the
state-owned output by default, so normal PyTorch module use is safe.

### SVDQuant + FP8 BlockScale (SVDQuantFP8BlockScaleLinear)

[SVDQuant](https://arxiv.org/abs/2411.05007) absorbs quantization-hard outliers
into a small 16-bit low-rank branch so the residual quantizes cleanly. Here the
residual is quantized with the FP8 block-scale path above. The decomposition is
`Y = X @ W^T = (X/s) @ L^T + (X/s) @ R^T`, where `W_hat = W*s` is the smoothed
weight, `L = lora_up @ lora_down` is its rank-`r` truncated SVD (kept in
bf16/fp16), and `R = W_hat - L` is FP8-quantized. On a clean weight this matches
plain FP8; on outlier-heavy weights it is markedly more accurate. No new CUDA
kernels — the residual reuses the FP8 ops and the low-rank branch is a skinny
`F.linear` pair.

```python
import torch
import torch.nn as nn
from tllm_linear_lite.svdquant_fp8_linear import SVDQuantFP8BlockScaleLinear

linear = nn.Linear(4096, 4096, bias=True, device="cuda", dtype=torch.bfloat16)

# Zero-calibration drop-in: pure SVD on the weight (no activation smoothing).
svd = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32)

x = torch.randn(2, 128, 4096, device="cuda", dtype=torch.bfloat16)
out = svd(x)  # [2, 128, 4096]

# With calibrated per-input-channel activation magnitudes -> SmoothQuant-style
# outlier migration (alpha balances activation vs weight ranges).
act_scales = x.reshape(-1, 4096).float().abs().amax(dim=0)  # [K]
svd_sq = SVDQuantFP8BlockScaleLinear.from_linear(
    linear, rank=32, act_scales=act_scales, alpha=0.5,
)

# Fast construction for large layers (randomized low-rank SVD instead of exact).
svd_fast = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=32, method="lowrank")
```

**One-shot model conversion** — load an ordinary (non-quantized) checkpoint, then
SVDQuant every eligible `nn.Linear` in place:

```python
from tllm_linear_lite.svdquant_fp8_linear import (
    convert_to_svdquant_fp8, collect_act_scales,
)

model = build_model().cuda().to(torch.bfloat16)
model.load_state_dict(plain_checkpoint)        # ordinary fp16/bf16 weights

# Zero-calibration (pure SVD per layer):
convert_to_svdquant_fp8(model, rank=32)

# Or with SmoothQuant smoothing: calibrate first, then convert.
scales = collect_act_scales(model, calib_data)  # calib_data: iterable of model inputs
convert_to_svdquant_fp8(model, rank=32, act_scales=scales, alpha=0.5)
```

`convert_to_svdquant_fp8` only replaces `nn.Linear` layers that satisfy the FP8
constraints (`in_features % 128 == 0`, `out_features % 16 == 0`, bf16/fp16);
others are left untouched. Use `skip_modules=` or `filter_fn=` to control which
layers convert. For models with non-trivial forward signatures, drive the
calibration yourself with the `act_scale_calibration(model)` context manager.

The functional decomposition is also exposed for offline pipelines:

```python
from tllm_linear_lite.svdquant import svdquant_decompose

# weight is [N, K] (nn.Linear convention); residual is NOT yet FP8-quantized.
smooth, lora_down, lora_up, residual = svdquant_decompose(
    linear.weight.data, act_scales=None, rank=32,
)
```

> **Notes**: `rank=0` disables the low-rank branch (degenerates to plain FP8 on
> the smoothed weight). bf16 is recommended; FP16 falls back to cuBLASLt on
> SM89/SM90. The FP8 residual branch inherits the cuBLASLt `M%4==0`, `N%16==0`,
> `K%128==0` constraints; the low-rank branch has no shape constraints.

### CUDA Prologue (amax + global_scale)

```python
from tllm_linear_lite.amax import cuda_prologue

x = torch.randn(128, 6144, device="cuda", dtype=torch.bfloat16)
amax, global_scale = cuda_prologue(x, quant_range=2688.0)
# Single kernel launch, ~12 us on B200 (2.5x faster than fouroversix)
```

## Testing

```bash
python tests/test_prologue.py                        # prologue (amax) correctness + benchmark
python tests/test_prologue.py --tune                 # sweep M to find optimal implementation
python tests/test_quantize.py                        # quantize correctness + perf
python tests/test_quantize.py --scale-rule mse       # adaptive 4/6 standalone benchmark
python -m unittest tests.test_sm120_quantize_contract # CPU-only SM120 source contracts
compute-sanitizer --tool memcheck python tests/test_quantize.py --tma-linear-tail-check
python -m unittest tests.test_wan_qk_rope            # fused Wan RoPE source + CUDA correctness
python benchmark/wan_qk_rope_benchmark.py --sequence-length 75600 --heads 40 --warmup 5 --iterations 20
python tests/test_nvfp4_gemm.py                      # GEMM multi-backend correctness
python -m pytest -q tests/test_nvfp4_autotune.py tests/test_nvfp4_autotune_gpu.py
python -m pytest -q tests/test_sm121_nvfp4_gemm.py tests/test_sm121_runner_segments.py tests/test_sm121_version_lock.py
python tests/benchmark_sm121_nvfp4_matrix.py --help # SM121 matrix; optional vLLM comparator
python tests/profile_sm121_nvfp4_matrix_nsys.py --help  # SM121 NVTX/Nsys driver
python tests/test_nvfp4_linear.py                    # NVFP4DynamicLinear e2e correctness
python tests/test_fp8_blockscale_quantize.py         # FP8 block-scale quantize correctness
python tests/test_fp8_blockscale_gemm.py             # FP8 block-scale GEMM + resolver policy
python tests/test_fp8_blockscale_linear.py           # FP8BlockScaleDynamicLinear e2e correctness
python tests/test_svdquant_fp8_linear.py             # SVDQuant+FP8 e2e + accuracy-vs-plain-FP8 demo
ncu --set full -o report python tests/test_quantize.py --ncu  # NCU profiling
```

The SM121 Nsys driver uses the `nvtx==0.2.15` Python package. Its module
docstring contains the complete `nsys profile` command; conservative defaults
use one prepare, one warmup, and three measured launches per backend.
Treat its output as a per-`(M,N,K)` regression matrix rather than averaging
unrelated shapes. Cool and repeat any near-1x row with more measured launches
before classifying it as a regression. Version-locked SM121 comparisons also
pin `TORCH_CUDA_ARCH_LIST="12.1a"` and the required `SM121_BENCH_*` evidence.

See [`tests/README.md`](tests/README.md) for full CLI reference, benchmark output format, and sample results.

## What Changed from TensorRT-LLM

### Quantize kernels (`quantize/`)

Derived from `tensorrt_llm/kernels/quantization.*`:
- **Replaced** 8 TRT-LLM internal headers with a single `tllm_compat.cuh`
- **Removed** non-FP4 code (INT8, per-token INT8/FP8, MXFP8)
- **Kept** FP4 block quantization, block scale interleave, per-token global scale
- **Optimized** v1 kernel: 16 elements/thread with an alignment-aware 256-bit input path (native wide load on aligned SM120 input, two 128-bit loads on 16-byte alignment, and a natural-alignment fallback), plus increased ILP to hide L1TEX scoreboard stalls
- **Added** FourOverSix adaptive 4/6 kernel (`opt_quantize_with_block_size_adaptive`): per-block fake-quant at r=6 and r=4, picks lower error (MSE/MAE/ABS_MAX); streaming design, ~40 R32 registers (launch_bounds 512×3)
- **Added** SM120 NVFP4 production dispatch: `AUTO` uses native 256-bit LDG for aligned smaller workloads (with an alignment-safe fallback) and the four-stage, warp-specialized `TMA_GENERIC` kernel for large workloads. Explicit `TMA_SM120_OPT` retains incremental SF/output pointers, two-row preload, and L1 no-allocate packed-value stores for profiling and further tuning without changing the default dispatcher.
- **Added** `computeGlobalAmaxKernel` (single-kernel prologue): last-block reduction pattern — each CTA computes per-block amax via float4 load + `blockReduceMaxV2`, last CTA reduces all partials and writes both amax and `quantRange/amax`. No zero-init, no extra kernels, pre-allocated buffers. ~9 us raw / ~12 us end-to-end on B200 for M=128 K=6144.
- **Added** FP8 block-scale quantize (`fp8_blockscale_quantize_op.cu`): activation 1x128 FP8 E4M3 with row-major or deep_gemm scale layouts, plus weight 128x128 FP8 E4M3 scales shared by all FP8 backends. Host-side checks reject SM<89 before launching the guarded kernels.
- See comment blocks at top of each `.h` / `.cuh` / `.cu` file for detailed diff

### GEMM kernels (`gemm/`)

- **CUTLASS** (`gemm/cutlass_fp4/`): copied from `kernels/cutlass_kernels/fp4_gemm/`, replaced all TRT-LLM headers with `trtllm_cutlass_compat.h`, removed MXFP8 dispatch/instantiations, created minimal `cutlass_type_conversion.h` (no NvInferRuntime.h). Covers SM100, SM103, SM120 with 51 kernel instantiations per dtype.
- **cuBLASLt** (`cublaslt_fp4_gemm.cpp`): self-contained rewrite of `cublasFp4ScaledMM.cpp` + `cublasMMWrapper.cpp`, with inline handle management (no `opUtils.h` dependency)
- **CUDA core** (`cuda_core_nvfp4_gemm.cu`): extracted from `cudaCoreGemmNVFP4.cu` + `cudaNvfp4MM.cpp`, replaced `NvInferRuntime.h`, `SizeType32`, `TllmToCutlassTypeAdapter` with local equivalents
- **FP8 cuBLASLt** (`cublaslt_fp8_blockscale_gemm.cpp`): standalone FP8 BlockScale GEMM using VEC128 activation scales and BLK128x128 weight scales.
- **FP8 SM89** (`sm89_fp8_blockscale_gemm_op.cu`, `ada_blockwise/`): vendored Ada CUTLASS/CUTE kernel wrapper, BF16 output only.
- **FP8 SM90 deep_gemm** (`deep_gemm_fp8_blockscale_gemm_op.cu`, `deep_gemm/`): vendored Hopper deep_gemm NVRTC JIT path with a lite compatibility shim, BF16 output only.

### Cute DSL kernels (`tllm_linear_lite/cutedsl/`)

- **Datacenter kernel** (`kernels/dense_blockscaled_gemm_persistent.py`):
  copied as-is from `_torch/cute_dsl_kernels/blackwell/` -- no TRT-LLM imports
  (only cutlass DSL + cuda-python).
- **SM120/121 kernels** (`kernels/sm121_blockscaled_gemm_*.py`): cooperative
  and ping-pong warp-MMA kernels derived from `NVIDIA/cutlass@e64a9136`, plus
  the pinned upstream block-scaled dispatch helper.
- **Runner** (`runner.py`): simplified from `CuteDSLNVFP4BlackwellLinear`, removed TRT-LLM `TunableRunner` ABC and `AutoTuner` dependency
- **SM120/121 runner** (`sm121_runner.py`): persistent TMA + warp-level
  block-scaled MMA cooperative/ping-pong kernels, derived from
  `NVIDIA/cutlass@e64a9136`. M/N/K are compile-time specialized and cached;
  production dispatch selects L2/topology-aware swizzles and a small-M
  persistent-grid tactic.
  Explicit `backend="cutedsl"` always runs the single pure CuTe DSL
  implementation on SM120/121. CUTLASS and cuBLASLt are benchmark comparators,
  not per-shape fallbacks.
- **Tuner** (`tuner.py`): ~100-line `SimpleTuner` replaces TRT-LLM's 700-line `AutoTuner`

See comment blocks at top of each file for detailed diff from TRT-LLM originals.

## Roadmap

- [x] `fp4_quantize` -- NVFP4 block quantization (CUDA kernel)
- [x] `calculate_nvfp4_global_scale` -- Per-token global scale (CUDA kernel)
- [x] `cuda_prologue` -- Single-kernel fused amax + global_scale (CUDA last-block reduction, ~12 us on B200, replaces triton_amax as default)
- [x] `triton_amax` -- Global amax reduction (Triton kernel, legacy)
- [x] `wan_qk_rope` -- Vectorized fused Wan Q/K rotary embedding in an independently buildable elementwise extension
- [x] `cublaslt_fp4_gemm` -- cuBLASLt NVFP4 GEMM (all shapes)
- [x] `cuda_core_nvfp4_gemm` -- CUDA core NVFP4 GEMM (M<=16, decode)
- [x] `nvfp4_gemm` -- Unified Python dispatch layer
- [x] `cutlass_fp4_gemm` -- CUTLASS 3.x NVFP4 GEMM (SM100/103/120, best perf)
- [x] Cute DSL NVFP4 GEMM -- Python-based Blackwell kernels (SM100/103/120/121, JIT compiled)
- [x] TRTLLMGen NVFP4 GEMM -- opt-in vendored SM100/103 backend with cubin integrity validation
- [x] FlashInfer NVFP4 GEMM -- optional Python adapter for compatible unshuffled 128x4 operands
- [x] NVFP4 backend autotune -- first-use CUDA-event comparison, failure isolation, observable per-shape cache, and CUDA Graph guard
- [x] cuBLASLt bias epilogue -- `nvfp4_gemm(..., bias=...)` uses fused epilogue on cublaslt backend
- [x] Optional fouroversix wrapper -- `tllm_linear_lite.quantize.fp4_quantize(..., backend="fouroversix")`
- [x] **SM120 quantize dispatch** -- `kernelVersion=1` (`AUTO`) selects the native 256-bit LDG kernel or warp-specialized `TMA_GENERIC` by measured workload size; `kernelVersion=2` forces `TMA_GENERIC`, and `kernelVersion=3` selects `TMA_SM120_OPT`; FP16/BF16→FP4 with NVFP4 E4M3 scales
- [x] **FourOverSix adaptive 4/6 in native CUDA** -- `fp4_quantize(x, scale_rule="mse"|"mae"|"abs_max")` runs streaming adaptive kernel (`opt_quantize_with_block_size_adaptive`) that fake-quants each block at r=6 and r=4, picks lower error; uses `encode_scale=1536/amax`; `scaleRule` param plumbed through C++ dispatch and PyTorch op
- [x] End-to-end NVFP4 Linear -- `NVFP4DynamicLinear` fused quantize + GEMM `nn.Module` (tllm + fouroversix quant backends)
- [x] FP8 block-scale quantize -- 1x128 activation scales and 128x128 weight scales
- [x] FP8 block-scale GEMM -- cuBLASLt, SM89, and SM90 deep_gemm backends
- [x] FP8BlockScaleDynamicLinear -- dynamic activation quantize + FP8 GEMM `nn.Module`
- [x] Shape- and dtype-aware FP8 auto dispatch -- avoids unsupported specialized backends and uses cuBLASLt for SM90 small-M fallback
- [x] **SVDQuant + FP8 block-scale** -- `SVDQuantFP8BlockScaleLinear`: smoothing + rank-`r` low-rank SVD branch (bf16) absorbs outliers, FP8-quantized residual GEMM; `svdquant_decompose` functional core; pure Python, reuses existing FP8 ops; optional `act_scales` smoothing and `method="lowrank"` fast SVD
- [x] **One-shot SVDQuant conversion** -- `convert_to_svdquant_fp8(model, rank, act_scales=?)` recursively swaps eligible `nn.Linear` (load plain ckpt → quantize in place); `collect_act_scales` / `act_scale_calibration` gather per-channel activation magnitudes for SmoothQuant smoothing
- [x] **SVDQuant backend factory** -- `SVDQuantLinear.from_linear(..., backend=...)` and `convert_to_svdquant(..., backend=...)` select the existing FP8 path or the fused NVFP4 path without changing legacy APIs
- [x] **SVDQuant + fused NVFP4 backend** -- `SVDQuantNVFP4Linear`: B200/SM100+ Cute DSL runtime, static activation scale, cached fixed-`M` state, safe output clone by default
- [ ] Bias epilogue fusion for non-cuBLASLt backends (cutlass/cuda_core/cutedsl)
- [ ] FP8 trtllm-gen backend for SM100/103

## License

CUDA kernel code is derived from TensorRT-LLM, licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
