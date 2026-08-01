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
tllm_linear_lite.ops.quantize.fp8_blockscale: FP8 1x128 / 128x128 block-scale
quantize wrappers around the native CUDA op.

Two scale-factor layouts are exposed via `sf_layout`:

  - "row_major" (default, value=0)
      activation scale shape [M, K/128] row-major, FP32.
      Matches cuBLASLt CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F.
  - "deepgemm" (value=1)
      activation scale shape [K/128, pad4(M)] row-major, FP32.
      Matches TRT-LLM deep_gemm SM90 path.
  - "trtllm_gen"
      activation scale shape [ceil(K/128), M] row-major, FP32, contiguous, with
      no M padding. This is the layout the Blackwell trtllm-gen DeepSeek-FP8
      (transposed-MMA-output) kernel consumes. Derived from the "deepgemm"
      layout by slicing off the pad4(M) padding, mirroring TRT-LLM's
      fp8_quantize_1x128 SM100 post-process.

The 128x128 weight kernel always writes [N/128, K/128] row-major, which is
compatible with cuBLASLt, deep_gemm, and the trtllm-gen weight-scale layout.
"""

from __future__ import annotations

from typing import Tuple

import torch

import tllm_linear_lite  # noqa: F401  -- loads _C.so

# Layout identifiers (must match fp8_blockscale_quantize_op.cu).
SF_LAYOUT_ROW_MAJOR = 0
SF_LAYOUT_DEEPGEMM = 1

_SF_LAYOUT_MAP = {
    "row_major": SF_LAYOUT_ROW_MAJOR,
    "deepgemm": SF_LAYOUT_DEEPGEMM,
}


def fp8_blockscale_quantize_act(
    x: torch.Tensor,
    *,
    sf_layout: str = "row_major",
    use_ue8m0: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a bf16/fp16 activation tensor to FP8 with 1x128 block scaling.

    Args:
        x:          [M, K] tensor in bfloat16 or float16, CUDA, contiguous.
        sf_layout:  Scale layout. "row_major" (cuBLASLt) or "deepgemm"
                    (TRT-LLM deep_gemm). Default: "row_major".
        use_ue8m0:  Round dequant scale to UE8M0 (power-of-two) and re-encode
                    back to FP32. Used by some adaptive quantization flows.
                    Default: False.

    Returns:
        Tuple (fp8, scales):
          - fp8:    [M, K] FP8 E4M3 tensor
          - scales: FP32 tensor, shape depends on `sf_layout`:
                    - "row_major":   [M,        K/128]
                    - "deepgemm":    [K/128, pad4(M)]
                    - "trtllm_gen":  [K/128, M]  (deepgemm with M padding removed)
    """
    if sf_layout == "trtllm_gen":
        # The Blackwell trtllm-gen kernel wants [ceil(K/128), M] contiguous FP32
        # with no M padding. The native "deepgemm" path emits [K/128, pad4(M)];
        # drop the padding columns (matches TRT-LLM fp8_quantize_1x128 on SM100).
        fp8, scales = torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128(
            x, SF_LAYOUT_DEEPGEMM, use_ue8m0,
        )
        m = x.shape[0]
        return fp8, scales[:, :m].contiguous()

    layout_int = _SF_LAYOUT_MAP.get(sf_layout)
    if layout_int is None:
        raise ValueError(
            f"Unknown sf_layout: {sf_layout!r}. "
            f"Choose from {list(_SF_LAYOUT_MAP.keys()) + ['trtllm_gen']}."
        )
    return torch.ops.tllm_linear_lite.fp8_blockscale_quantize_1x128(
        x, layout_int, use_ue8m0,
    )


def fp8_blockscale_quantize_weight(
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a bf16/fp16 weight tensor to FP8 with 128x128 block scaling.

    Args:
        w: [N, K] tensor in bfloat16 or float16, CUDA, contiguous.

    Returns:
        Tuple (fp8, scales):
          - fp8:    [N, K] FP8 E4M3 tensor
          - scales: [ceil(N/128), ceil(K/128)] FP32 row-major

    Note:
        The output scale layout matches both cuBLASLt BLK128x128_32F and
        TRT-LLM deep_gemm, so it can be reused across backends.
    """
    return torch.ops.tllm_linear_lite.fp8_blockscale_quantize_128x128(w)


__all__ = [
    "SF_LAYOUT_ROW_MAJOR",
    "SF_LAYOUT_DEEPGEMM",
    "fp8_blockscale_quantize_act",
    "fp8_blockscale_quantize_weight",
]
