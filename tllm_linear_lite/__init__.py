# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
tllm_linear_lite: Standalone NVFP4 and FP8 block-scale quantize / GEMM ops.

After building, the following PyTorch ops are available:
    torch.ops.tllm_linear_lite.fp4_quantize(input, globalScale, sfVecSize,
        sfUseUE8M0=False, isSfSwizzledLayout=True, kernelVersion=1, scaleRule=0)
    torch.ops.tllm_linear_lite.calculate_nvfp4_global_scale(input, tokensPerBatch)
    torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128(
        input, sf_layout=0, use_ue8m0=False) -> (Tensor, Tensor)
    torch.ops.tllm_linear_lite.fp8_blockscale_quantize_128x128(input)
        -> (Tensor, Tensor)
    torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm(
        a, b, scale_a, scale_b, out_dtype=None) -> Tensor
    torch.ops.tllm_linear_lite.sm89_fp8_blockscale_gemm(
        a, b, scale_a, scale_b, out_dtype=None) -> Tensor      # P2 Ada-only
    torch.ops.tllm_linear_lite.deep_gemm_fp8_blockscale_gemm(
        a, b, scale_a, scale_b, out_dtype=None) -> Tensor      # P3 Hopper-only
    torch.ops.tllm_linear_lite.wan_qk_rope(query, key, cos_sin_cache)
        -> (Tensor, Tensor)

High-level Python APIs (import directly from submodules):
    from tllm_linear_lite.nvfp4_linear import NVFP4DynamicLinear
    from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear
    from tllm_linear_lite.svdquant_linear import SVDQuantLinear, convert_to_svdquant
    from tllm_linear_lite.svdquant_fp8_linear import SVDQuantFP8BlockScaleLinear
    from tllm_linear_lite.svdquant_nvfp4_linear import SVDQuantNVFP4Linear
    from tllm_linear_lite.svdquant_fp8_linear import convert_to_svdquant_fp8  # one-shot model conversion
    from tllm_linear_lite.svdquant_fp8_linear import collect_act_scales       # optional smoothing calibration
    from tllm_linear_lite.svdquant import svdquant_decompose
    from tllm_linear_lite.wan_qk_rope import apply_wan_qk_rotary_embedding
"""

import os
import glob

import torch

# Load every compiled CUDA extension .so that registers ops via TORCH_LIBRARY.
# Elementwise kernels are intentionally split from the quantize/GEMM extension
# so they can be rebuilt and iterated independently.
_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_dir)
_so_files: list[str] = []
for _pattern in ("_C*.so", "_elementwise_C*.so"):
    _matches = sorted(glob.glob(os.path.join(_dir, _pattern)))
    if not _matches:
        _matches = sorted(glob.glob(os.path.join(_parent, _pattern)))
    _so_files.extend(_matches)

if _so_files:
    for _so_file in _so_files:
        torch.ops.load_library(_so_file)
else:
    raise ImportError(
        "tllm_linear_lite CUDA extension not found. "
        "Build with: cd tllm_linear_lite && TORCH_CUDA_ARCH_LIST='10.0a' pip install -e . --no-build-isolation"
    )
