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

from typing import Final, Literal

import torch

import tllm_linear_lite  # noqa: F401 - loads _C.so, registers ops
import tllm_linear_lite.nvfp4_cutedsl_runtime as _cutedsl_runtime
from tllm_linear_lite.cutedsl import IS_CUTLASS_DSL_AVAILABLE
from tllm_linear_lite.flashinfer_gemm import flashinfer_nvfp4_gemm
from tllm_linear_lite.gemm_types import Nvfp4GemmOperands, Nvfp4GemmShape
from tllm_linear_lite.nvfp4_autotune import (
    Nvfp4AutotuneBackend,
    Nvfp4AutotuneKey,
    autotune_nvfp4_backend,
    nvfp4_autotune_output_dtype,
)
from tllm_linear_lite.nvfp4_gemm_errors import (
    Nvfp4BackendConstraintError,
    Nvfp4BackendSelectionError,
    Nvfp4OutputDtypeError,
)
from tllm_linear_lite.trtllm_gen_gemm import trtllm_gen_nvfp4_gemm

Nvfp4CuteDslRequest = _cutedsl_runtime.Nvfp4CuteDslRequest
_get_sm_version = _cutedsl_runtime.get_sm_version
_is_blackwell_sm = _cutedsl_runtime.is_blackwell_sm
_run_cutedsl = _cutedsl_runtime.run_cutedsl

# Maximum M for cuda_core backend
_CUDA_CORE_MAX_M: Final = 16

Nvfp4GemmBackend = Literal[
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "cuda_core",
    "trtllm_gen",
    "flashinfer",
]

# The static heuristic never chooses the optional external backends.
_BACKENDS: Final[tuple[Nvfp4GemmBackend, ...]] = (
    "heuristic",
    "autotune",
    "cutedsl",
    "cutlass",
    "cublaslt",
    "cuda_core",
    "trtllm_gen",
    "flashinfer",
)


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
    if backend not in _BACKENDS:
        raise Nvfp4BackendSelectionError(
            backend=backend,
            available=_BACKENDS,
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

    # Check cutedsl eligibility
    _cutedsl_eligible = (
        IS_CUTLASS_DSL_AVAILABLE
        and K % 32 == 0
        and out_scalar_type == torch.bfloat16
        and sm_version in (100, 103, 120, 121)
    )

    # Backend selection
    if selected_backend == "heuristic":
        if M <= _CUDA_CORE_MAX_M and N % 2 == 0 and K % 16 == 0:
            selected_backend = "cuda_core"
        elif _cutedsl_eligible and _is_blackwell_sm(sm_version):
            selected_backend = "cutedsl"
        elif K % 32 == 0 and N % 32 == 0:
            selected_backend = "cutlass"
        else:
            selected_backend = "cublaslt"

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
        if not IS_CUTLASS_DSL_AVAILABLE:
            raise Nvfp4BackendConstraintError(
                backend="cutedsl",
                detail=(
                    "cutedsl backend requires nvidia-cutlass-dsl. "
                    "Install with: pip install "
                    "'nvidia-cutlass-dsl[cu13]>=4.6.1' "
                    "cuda-core apache-tvm-ffi==0.1.12"
                ),
            )
        if not _cutedsl_eligible:
            raise Nvfp4BackendConstraintError(
                backend="cutedsl",
                detail=(
                    "cutedsl backend requires SM100/103/120/121, "
                    f"bfloat16 output, and K%32==0; got SM{sm_version}, "
                    f"output={output_dtype}, K={K}"
                ),
            )
        resolved_cutedsl_sm = (
            _get_sm_version() if sm_version is None else sm_version
        )
        out = _run_cutedsl(
            Nvfp4CuteDslRequest(
                operands=Nvfp4GemmOperands(
                    act_fp4=act_fp4,
                    weight_fp4=weight_fp4,
                    act_sf=act_sf,
                    weight_sf=weight_sf,
                    alpha=alpha,
                ),
                shape=shape,
                sm_version=resolved_cutedsl_sm,
            ),
        )
        if bias is not None:
            out = out + bias  # post-GEMM bias (no epilogue fusion for cutedsl yet)
        return out

    elif selected_backend == "cutlass":
        if K % 32 != 0 or N % 32 != 0:
            raise Nvfp4BackendConstraintError(
                backend="cutlass",
                detail=(
                    "cutlass backend requires K%32==0 and N%32==0, "
                    f"got K={K}, N={N}"
                ),
            )
        # CUTLASS expects SWIZZLED layout for both scale factors
        out = torch.ops.tllm_linear_lite.cutlass_fp4_gemm(
            act_fp4, weight_fp4, act_sf, weight_sf, alpha,
            out_scalar_type,
        )
        if bias is not None:
            out = out + bias  # post-GEMM bias (no epilogue fusion for cutlass yet)
        return out

    elif selected_backend == "cuda_core":
        if M > _CUDA_CORE_MAX_M:
            raise Nvfp4BackendConstraintError(
                backend="cuda_core",
                detail=(
                    f"cuda_core backend requires M <= {_CUDA_CORE_MAX_M}, "
                    f"got M={M}"
                ),
            )
        # cuda_core expects LINEAR layout for act_sf
        out = torch.ops.tllm_linear_lite.cuda_core_nvfp4_gemm(
            act_fp4, weight_fp4, act_sf, weight_sf, alpha,
            out_scalar_type,
        )
        if bias is not None:
            out = out + bias  # post-GEMM bias (no epilogue fusion for cuda_core)
        return out

    elif selected_backend == "cublaslt":
        # cuBLASLt expects SWIZZLED layout for both scale factors
        # Bias is fused in cuBLASLt epilogue when provided
        return torch.ops.tllm_linear_lite.cublaslt_fp4_gemm(
            act_fp4, weight_fp4, act_sf, weight_sf, alpha,
            bias,  # fused in epilogue (None if not provided)
            out_scalar_type,
        )

    elif selected_backend == "trtllm_gen":
        return trtllm_gen_nvfp4_gemm(
            Nvfp4GemmOperands(
                act_fp4=act_fp4,
                weight_fp4=weight_fp4,
                act_sf=act_sf,
                weight_sf=weight_sf,
                alpha=alpha,
            ),
            out_scalar_type,
            bias,
        )

    elif selected_backend == "flashinfer":
        return flashinfer_nvfp4_gemm(
            Nvfp4GemmOperands(
                act_fp4=act_fp4,
                weight_fp4=weight_fp4,
                act_sf=act_sf,
                weight_sf=weight_sf,
                alpha=alpha,
            ),
            out_scalar_type,
            bias,
        )

    else:
        raise Nvfp4BackendSelectionError(
            backend=selected_backend,
            available=_BACKENDS,
        )
