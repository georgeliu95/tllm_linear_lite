// Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// trtllm_gen FP8 block-scale GEMM op (Blackwell SM100/SM103).
//
// Thin PyTorch wrapper over the vendored TensorRT-LLM trtllm-gen GEMM runner.
// Computes out[M, N] = act_fp8[M, K] @ weight_fp8[N, K]^T with FP8 E4M3 inputs,
// FP32 block scales, BF16 output. The runner sets transposeMmaOutput=true and
// internally swaps A/B, so we pass operands in natural (act, weight) order.
//
// Scale-factor layouts (proven against the TRT-LLM SM100 path, not assumed):
//   - act_sf:    [ceil(K/128), M]      FP32, row-major, contiguous, unpadded
//   - weight_sf: [ceil(N/128), K/128]  FP32, row-major, contiguous

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <limits>
#include <optional>

#include "KernelRunner.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "trtllmGen_gemm_export/trtllm/gen/DtypeDecl.h"

namespace
{
namespace tg = gemm::trtllm::gen;

constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

/// @brief Blackwell FP8 1x128 / 128x128 block-scale GEMM via trtllm-gen cubins.
///
/// @param act_fp8    [M, K] FP8 E4M3 activation, contiguous.
/// @param weight_fp8 [N, K] FP8 E4M3 weight, contiguous.
/// @param act_sf     [ceil(K/128), M] FP32 row-major activation block scale.
/// @param weight_sf  [ceil(N/128), K/128] FP32 row-major weight block scale.
/// @param out_dtype  Optional output dtype; only BFloat16 is supported.
/// @return           [M, N] BF16 output tensor.
/// @throws c10::Error on unsupported SM / dtype / shape / non-contiguous inputs.
/// @throws std::runtime_error if the runner finds no kernel for the problem.
at::Tensor trtllm_gen_fp8_blockscale_gemm(at::Tensor const& act_fp8, at::Tensor const& weight_fp8,
    at::Tensor const& act_sf, at::Tensor const& weight_sf, std::optional<c10::ScalarType> out_dtype)
{
    // --- Device / dtype / contiguity ---
    TORCH_CHECK(act_fp8.is_cuda() && weight_fp8.is_cuda() && act_sf.is_cuda() && weight_sf.is_cuda(),
        "trtllm_gen_fp8_blockscale_gemm: all tensors must be CUDA tensors");
    TORCH_CHECK(weight_fp8.device() == act_fp8.device() && act_sf.device() == act_fp8.device()
            && weight_sf.device() == act_fp8.device(),
        "trtllm_gen_fp8_blockscale_gemm: all tensors must be on the same CUDA device (got act=",
        act_fp8.device(), ", weight=", weight_fp8.device(), ", act_sf=", act_sf.device(),
        ", weight_sf=", weight_sf.device(), ")");
    TORCH_CHECK(act_fp8.is_contiguous() && weight_fp8.is_contiguous(), "act_fp8 and weight_fp8 must be contiguous");
    TORCH_CHECK(act_fp8.scalar_type() == at::ScalarType::Float8_e4m3fn, "act_fp8 must be FP8 E4M3");
    TORCH_CHECK(weight_fp8.scalar_type() == at::ScalarType::Float8_e4m3fn, "weight_fp8 must be FP8 E4M3");
    TORCH_CHECK(act_sf.scalar_type() == at::ScalarType::Float, "act_sf must be float32");
    TORCH_CHECK(weight_sf.scalar_type() == at::ScalarType::Float, "weight_sf must be float32");
    TORCH_CHECK(act_fp8.dim() == 2 && weight_fp8.dim() == 2, "act_fp8 and weight_fp8 must be 2D");
    TORCH_CHECK(act_fp8.sizes()[1] == weight_fp8.sizes()[1], "act_fp8.shape[1] (", act_fp8.sizes()[1],
        ") must equal weight_fp8.shape[1] (", weight_fp8.sizes()[1], ")");

    int64_t const m = act_fp8.sizes()[0];
    int64_t const n = weight_fp8.sizes()[0];
    int64_t const k = act_fp8.sizes()[1];

    // --- Shape constraints (lite imposes K%128 because its scale API is 128-block) ---
    TORCH_CHECK(k % 128 == 0, "K must be a multiple of 128, got ", k);
    TORCH_CHECK(n % 16 == 0, "N must be a multiple of 16, got ", n);
    TORCH_CHECK(m <= kInt32Max && n <= kInt32Max && k <= kInt32Max, "M, N, K must fit in int32 (M=", m, ", N=", n,
        ", K=", k, ")");

    // --- Blackwell server SM only ---
    int const sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm == 100 || sm == 103,
        "trtllm_gen backend requires Blackwell server SM100/SM103, got sm=", sm,
        ". Use backend='cublaslt' on other architectures.");

    // --- Output dtype: BF16 only (the generated wrapper constructs BF16 output) ---
    at::ScalarType const dtype = out_dtype.value_or(at::ScalarType::BFloat16);
    TORCH_CHECK(dtype == at::ScalarType::BFloat16, "trtllm_gen backend only supports bfloat16 output, got ", dtype);

    // --- Scale-factor shapes (proven layout) ---
    int64_t const k_blocks = k / 128;
    int64_t const n_blocks = (n + 127) / 128;
    TORCH_CHECK(act_sf.dim() == 2 && act_sf.sizes()[0] == k_blocks && act_sf.sizes()[1] == m,
        "act_sf must have shape [ceil(K/128), M]=[", k_blocks, ", ", m, "], got ", act_sf.sizes());
    TORCH_CHECK(weight_sf.dim() == 2 && weight_sf.sizes()[0] == n_blocks && weight_sf.sizes()[1] == k_blocks,
        "weight_sf must have shape [ceil(N/128), K/128]=[", n_blocks, ", ", k_blocks, "], got ", weight_sf.sizes());
    TORCH_CHECK(act_sf.is_contiguous() && weight_sf.is_contiguous(), "scale tensors must be contiguous");

    at::cuda::CUDAGuard device_guard(act_fp8.device());
    int const device = act_fp8.get_device();
    auto stream = at::cuda::getCurrentCUDAStream(device).stream();

    at::Tensor out = at::empty({m, n}, act_fp8.options().dtype(at::ScalarType::BFloat16));

    // DeepSeek-FP8 transposed-MMA-output recipe; the runner swaps A/B internally.
    tensorrt_llm::kernels::TrtllmGenGemmRunnerOptions options;
    options.eltTypeA = tg::Dtype::E4m3;
    options.outputType = tg::Dtype::Bfloat16;
    options.deepSeekFp8 = true;
    options.transposeMmaOutput = true;

    tensorrt_llm::kernels::TrtllmGenGemmRunner runner(options);

    int32_t const mi = static_cast<int32_t>(m);
    int32_t const ni = static_cast<int32_t>(n);
    int32_t const ki = static_cast<int32_t>(k);

    int64_t const workspace_bytes = static_cast<int64_t>(runner.getWorkspaceSizeInBytes(mi, ni, ki));
    at::Tensor workspace = at::empty({workspace_bytes}, act_fp8.options().dtype(at::ScalarType::Char));

    runner.run(mi, ni, ki, act_fp8.const_data_ptr(), act_sf.data_ptr<float>(), weight_fp8.const_data_ptr(),
        weight_sf.data_ptr<float>(), out.data_ptr(), /* cScale */ nullptr, /* cScalePtr */ nullptr,
        workspace.data_ptr(), stream, device);

    return out;
}
} // namespace

// ============================================================================
// Op registration
// ============================================================================
TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def(
        "trtllm_gen_fp8_blockscale_gemm(Tensor act_fp8, Tensor weight_fp8, Tensor act_sf, Tensor weight_sf, "
        "ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("trtllm_gen_fp8_blockscale_gemm", &trtllm_gen_fp8_blockscale_gemm);
}
