// Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Direct TRTLLMGen NVFP4 GEMM for Blackwell SM100/SM103.
//
// The op consumes the same packed E2M1 values and R128c4 E4M3 scale-factor
// payload emitted by fp4_quantize(..., swizzled=True). The static heuristic
// never selects it; empirical autotuning may benchmark it for compatible
// shapes.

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

int64_t expectedScaleBytes(int64_t rows, int64_t k)
{
    int64_t const paddedRows = ((rows + 127) / 128) * 128;
    int64_t const sfColumns = k / 16;
    int64_t const paddedColumns = ((sfColumns + 3) / 4) * 4;
    return paddedRows * paddedColumns;
}

void checkAligned(at::Tensor const& tensor, char const* name)
{
    auto const address = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
    TORCH_CHECK(address % 16 == 0, "trtllm_gen_fp4_gemm: ", name, " must be 16-byte aligned");
}

tg::Dtype toTrtllmGenDtype(at::ScalarType dtype)
{
    switch (dtype)
    {
    case at::ScalarType::Half: return tg::Dtype::Fp16;
    case at::ScalarType::BFloat16: return tg::Dtype::Bfloat16;
    case at::ScalarType::Float: return tg::Dtype::Fp32;
    default:
        TORCH_CHECK(false, "trtllm_gen_fp4_gemm: output dtype must be float16, bfloat16, or float32, got ", dtype);
    }
}

at::Tensor trtllmGenFp4Gemm(at::Tensor const& actFp4, at::Tensor const& weightFp4, at::Tensor const& actSf,
    at::Tensor const& weightSf, at::Tensor const& alpha, std::optional<c10::ScalarType> outDtype)
{
    TORCH_CHECK(actFp4.is_cuda() && weightFp4.is_cuda() && actSf.is_cuda() && weightSf.is_cuda() && alpha.is_cuda(),
        "trtllm_gen_fp4_gemm: all tensors must be CUDA tensors");
    TORCH_CHECK(weightFp4.device() == actFp4.device() && actSf.device() == actFp4.device()
            && weightSf.device() == actFp4.device() && alpha.device() == actFp4.device(),
        "trtllm_gen_fp4_gemm: all tensors must be on the same CUDA device");
    TORCH_CHECK(actFp4.scalar_type() == at::ScalarType::Byte && weightFp4.scalar_type() == at::ScalarType::Byte,
        "trtllm_gen_fp4_gemm: act_fp4 and weight_fp4 must be packed E2M1 values stored as uint8");
    TORCH_CHECK(actSf.scalar_type() == at::ScalarType::Byte && weightSf.scalar_type() == at::ScalarType::Byte,
        "trtllm_gen_fp4_gemm: act_sf and weight_sf must be raw E4M3 values stored as uint8");
    TORCH_CHECK(alpha.scalar_type() == at::ScalarType::Float,
        "trtllm_gen_fp4_gemm: alpha must be a float32 tensor");
    TORCH_CHECK(actFp4.is_contiguous() && weightFp4.is_contiguous() && actSf.is_contiguous()
            && weightSf.is_contiguous() && alpha.is_contiguous(),
        "trtllm_gen_fp4_gemm: all tensors must be contiguous");
    TORCH_CHECK(actFp4.dim() == 2 && weightFp4.dim() == 2,
        "trtllm_gen_fp4_gemm: act_fp4 and weight_fp4 must be 2D");
    TORCH_CHECK(actFp4.sizes()[1] == weightFp4.sizes()[1],
        "trtllm_gen_fp4_gemm: packed K dimensions must match");
    TORCH_CHECK(alpha.numel() == 1, "trtllm_gen_fp4_gemm: alpha must contain exactly one value");

    int64_t const m = actFp4.sizes()[0];
    int64_t const n = weightFp4.sizes()[0];
    int64_t const k = actFp4.sizes()[1] * 2;
    TORCH_CHECK(m > 0 && n > 0 && k > 0, "trtllm_gen_fp4_gemm: M, N, and K must be positive");
    TORCH_CHECK(m <= kInt32Max && n <= kInt32Max && k <= kInt32Max,
        "trtllm_gen_fp4_gemm: M, N, and K must fit in int32");
    TORCH_CHECK(k % 64 == 0, "trtllm_gen_fp4_gemm: K must be a multiple of 64, got ", k);
    TORCH_CHECK(n % 128 == 0,
        "trtllm_gen_fp4_gemm: the throughput contract requires N to be a multiple of 128, got N=", n);

    int64_t const expectedActSf = expectedScaleBytes(m, k);
    int64_t const expectedWeightSf = expectedScaleBytes(n, k);
    TORCH_CHECK(actSf.numel() == expectedActSf,
        "trtllm_gen_fp4_gemm: act_sf must contain ", expectedActSf, " R128c4 bytes, got ", actSf.numel());
    TORCH_CHECK(weightSf.numel() == expectedWeightSf,
        "trtllm_gen_fp4_gemm: weight_sf must contain ", expectedWeightSf, " R128c4 bytes, got ", weightSf.numel());

    checkAligned(actFp4, "act_fp4");
    checkAligned(weightFp4, "weight_fp4");
    checkAligned(actSf, "act_sf");
    checkAligned(weightSf, "weight_sf");

    at::cuda::CUDAGuard deviceGuard(actFp4.device());
    int const sm = tensorrt_llm::common::getSMVersion();
    TORCH_CHECK(sm == 100 || sm == 103,
        "trtllm_gen_fp4_gemm requires Blackwell server SM100/SM103, got sm=", sm);

    at::ScalarType const dtype = outDtype.value_or(at::ScalarType::BFloat16);
    tg::Dtype const outputType = toTrtllmGenDtype(dtype);

    int const device = actFp4.get_device();
    auto const stream = at::cuda::getCurrentCUDAStream(device).stream();
    at::Tensor out = at::empty({m, n}, actFp4.options().dtype(dtype));

    tensorrt_llm::kernels::TrtllmGenGemmRunnerOptions options;
    options.eltTypeA = tg::Dtype::E2m1;
    options.eltTypeB = tg::Dtype::E2m1;
    options.outputType = outputType;
    options.deepSeekFp8 = false;
    options.transposeMmaOutput = false;
    tensorrt_llm::kernels::TrtllmGenGemmRunner runner(options);

    int32_t const mi = static_cast<int32_t>(m);
    int32_t const ni = static_cast<int32_t>(n);
    int32_t const ki = static_cast<int32_t>(k);
    int64_t const workspaceBytes = static_cast<int64_t>(runner.getWorkspaceSizeInBytes(mi, ni, ki));
    at::Tensor workspace = at::empty({workspaceBytes}, actFp4.options().dtype(at::ScalarType::Char));

    runner.run(mi, ni, ki, actFp4.const_data_ptr(), actSf.const_data_ptr(), weightFp4.const_data_ptr(),
        weightSf.const_data_ptr(), out.data_ptr(), alpha.data_ptr<float>(), /* cScalePtr */ nullptr,
        workspace.data_ptr(), stream, device);
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def(
        "trtllm_gen_fp4_gemm(Tensor act_fp4, Tensor weight_fp4, Tensor act_sf, Tensor weight_sf, Tensor alpha, "
        "ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("trtllm_gen_fp4_gemm", &trtllmGenFp4Gemm);
}
