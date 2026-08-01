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

"""Unified dispatch for built-in, optional, and empirically tuned NVFP4 GEMMs."""

import torch

import tllm_linear_lite  # noqa: F401 - loads _C.so, registers ops
import tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl.runtime as _cutedsl_runtime
from tllm_linear_lite.ops.gemm.nvfp4.autotune import (
    Nvfp4AutotuneBackend,
    Nvfp4AutotuneKey,
    autotune_nvfp4_backend,
    nvfp4_autotune_output_dtype,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cublaslt import run as run_cublaslt
from tllm_linear_lite.ops.gemm.nvfp4.backends.cuda_core import (
    run as run_cuda_core,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl import (
    IS_CUTLASS_DSL_AVAILABLE,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutedsl import (
    run as run_cutedsl,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.cutlass import (
    run as run_cutlass,
)
from tllm_linear_lite.ops.gemm.nvfp4.backends.flashinfer import run as run_flashinfer
from tllm_linear_lite.ops.gemm.nvfp4.backends.trtllm_gen import run as run_trtllm_gen
from tllm_linear_lite.ops.gemm.nvfp4.errors import (
    Nvfp4BackendSelectionError,
    Nvfp4OutputDtypeError,
)
from tllm_linear_lite.ops.gemm.nvfp4.selection import (
    NVFP4_GEMM_BACKENDS,
    Nvfp4GemmBackend,
    Nvfp4GemmSelectionRequest,
    resolve_nvfp4_gemm_backend,
)
from tllm_linear_lite.ops.gemm.types import (
    Nvfp4GemmOperands,
    Nvfp4GemmRequest,
    Nvfp4GemmShape,
)

_get_sm_version = _cutedsl_runtime.get_sm_version
_is_blackwell_sm = _cutedsl_runtime.is_blackwell_sm


def nvfp4_gemm(
    act_fp4: torch.Tensor,
    weight_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    backend: Nvfp4GemmBackend = "heuristic",
) -> torch.Tensor:
    """Compute ``alpha * (act_fp4 @ weight_fp4.T) + bias``.

    ``heuristic`` uses the built-in zero-benchmark policy. ``autotune``
    benchmarks compatible SWIZZLED-scale backends once per problem key.
    Concrete backend names force that backend. ``cuda_core`` alone expects a
    LINEAR activation scale layout.
    """
    if backend not in NVFP4_GEMM_BACKENDS:
        raise Nvfp4BackendSelectionError(
            backend=backend,
            available=NVFP4_GEMM_BACKENDS,
        )
    selected_backend = backend

    if output_dtype is None:
        output_dtype = torch.bfloat16

    out_scalar_type = {
        torch.float16: torch.float16,
        torch.bfloat16: torch.bfloat16,
        torch.float32: torch.float32,
    }.get(output_dtype)
    if out_scalar_type is None:
        raise Nvfp4OutputDtypeError(output_dtype)

    M = act_fp4.shape[0]
    N = weight_fp4.shape[0]
    K = act_fp4.shape[1] * 2
    shape = Nvfp4GemmShape(m=M, n=N, k=K)
    sm_version = _get_sm_version() if IS_CUTLASS_DSL_AVAILABLE else None
    request = Nvfp4GemmRequest(
        operands=Nvfp4GemmOperands(
            act_fp4=act_fp4,
            weight_fp4=weight_fp4,
            act_sf=act_sf,
            weight_sf=weight_sf,
            alpha=alpha,
        ),
        shape=shape,
        output_dtype=out_scalar_type,
        bias=bias,
    )

    selected_backend = resolve_nvfp4_gemm_backend(
        Nvfp4GemmSelectionRequest(
            requested_backend=selected_backend,
            shape=shape,
            output_dtype=out_scalar_type,
            cutedsl_available=IS_CUTLASS_DSL_AVAILABLE,
            cutedsl_automatic=(
                _is_blackwell_sm(sm_version) if sm_version is not None else False
            ),
            sm_version=sm_version,
        ),
    )

    if selected_backend == "autotune":
        resolved_sm = _get_sm_version() if sm_version is None else sm_version
        key = Nvfp4AutotuneKey(
            device_index=torch.cuda.current_device(),
            sm_version=resolved_sm,
            shape=shape,
            output_dtype=nvfp4_autotune_output_dtype(out_scalar_type),
            has_bias=bias is not None,
            cutedsl_available=IS_CUTLASS_DSL_AVAILABLE,
        )

        def run_candidate(
            candidate_backend: Nvfp4AutotuneBackend,
        ) -> torch.Tensor:
            return nvfp4_gemm(
                act_fp4,
                weight_fp4,
                act_sf,
                weight_sf,
                alpha,
                output_dtype=out_scalar_type,
                bias=bias,
                backend=candidate_backend,
            )

        selection = autotune_nvfp4_backend(key, run_candidate)
        return run_candidate(selection.backend)

    if selected_backend == "cutedsl":
        return run_cutedsl(request, sm_version=sm_version)
    if selected_backend == "cutlass":
        return run_cutlass(request)
    if selected_backend == "cuda_core":
        return run_cuda_core(request)
    if selected_backend == "cublaslt":
        return run_cublaslt(request)
    if selected_backend == "trtllm_gen":
        return run_trtllm_gen(request)
    if selected_backend == "flashinfer":
        return run_flashinfer(request)

    raise Nvfp4BackendSelectionError(
        backend=selected_backend,
        available=NVFP4_GEMM_BACKENDS,
    )
