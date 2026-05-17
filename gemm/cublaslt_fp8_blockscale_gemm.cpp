/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Standalone cuBLASLt FP8 block-scaled GEMM for tllm_linear_lite.
 *
 * Provides:
 *   torch.ops.tllm_linear_lite.cublaslt_fp8_blockscale_gemm(
 *       a, b, scale_a, scale_b, out_dtype?) -> Tensor
 *
 * Computes: C[m, n] = A_fp8[m, k] @ B_fp8[n, k]^T,
 *   - A_fp8     : FP8 E4M3, shape [m, k]
 *   - B_fp8     : FP8 E4M3, shape [n, k]
 *   - scale_a   : FP32, shape [m, k/128], row-major 1x128 per-token block scale
 *   - scale_b   : FP32, shape [n/128, k/128], row-major 128x128 block scale
 *
 * Output dtype defaults to bfloat16; fp16 and fp32 are also accepted.
 *
 * Requires cuBLASLt 12.x with VEC128_32F / BLK128x128_32F scale modes.
 * The implementation follows the same row-major -> column-major swap idiom as
 * cublaslt_fp4_gemm.cpp.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Error checking macros
// ============================================================================

#define CUBLAS_CHECK(call)                                                     \
    do                                                                         \
    {                                                                          \
        cublasStatus_t status = (call);                                        \
        if (status != CUBLAS_STATUS_SUCCESS)                                   \
        {                                                                      \
            throw std::runtime_error(                                          \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +       \
                " cuBLAS error: " + std::to_string(static_cast<int>(status))); \
        }                                                                      \
    } while (0)

#define CUDA_CHECK(call)                                                       \
    do                                                                         \
    {                                                                          \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess)                                                \
        {                                                                      \
            throw std::runtime_error(                                          \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +       \
                " CUDA error: " + cudaGetErrorString(err));                    \
        }                                                                      \
    } while (0)

static constexpr size_t WORKSPACE_SIZE = 33554432; // 32 MB

// ============================================================================
// Thread-local handle / workspace / beta=0 pointer
// ============================================================================

namespace
{

std::shared_ptr<cublasLtHandle_t> getCublasLtHandle()
{
    thread_local std::unordered_map<int, std::shared_ptr<cublasLtHandle_t>> handles;
    int device;
    cudaGetDevice(&device);

    auto it = handles.find(device);
    if (it != handles.end())
        return it->second;

    auto handle = std::shared_ptr<cublasLtHandle_t>(new cublasLtHandle_t, [](cublasLtHandle_t* h)
        {
            cublasLtDestroy(*h);
            delete h;
        });
    CUBLAS_CHECK(cublasLtCreate(handle.get()));
    handles[device] = handle;
    return handle;
}

at::Tensor const& getWorkspaceTensor(c10::Device device)
{
    thread_local std::unordered_map<int, at::Tensor> workspaces;
    int device_id = device.index();

    auto it = workspaces.find(device_id);
    if (it == workspaces.end())
    {
        workspaces[device_id] = torch::empty(
            WORKSPACE_SIZE, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    }
    return workspaces[device_id];
}

float const* getBetaDevicePointer()
{
    thread_local std::unordered_map<int, float*> betas;
    int device;
    cudaGetDevice(&device);

    auto it = betas.find(device);
    if (it != betas.end())
        return it->second;

    float* d_beta;
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_beta, 0, sizeof(float)));
    betas[device] = d_beta;
    return d_beta;
}

float const* getAlphaDevicePointer()
{
    thread_local std::unordered_map<int, float*> alphas;
    int device;
    cudaGetDevice(&device);

    auto it = alphas.find(device);
    if (it != alphas.end())
        return it->second;

    float* d_alpha;
    CUDA_CHECK(cudaMalloc(&d_alpha, sizeof(float)));
    float one = 1.0f;
    CUDA_CHECK(cudaMemcpy(d_alpha, &one, sizeof(float), cudaMemcpyHostToDevice));
    alphas[device] = d_alpha;
    return d_alpha;
}

cudaDataType_t toCudaDataType(at::ScalarType dtype)
{
    switch (dtype)
    {
    case at::ScalarType::Half: return CUDA_R_16F;
    case at::ScalarType::BFloat16: return CUDA_R_16BF;
    case at::ScalarType::Float: return CUDA_R_32F;
    default:
        throw std::runtime_error("Unsupported output dtype. Supported: Float16, BFloat16, Float32");
    }
}

at::Tensor makeCublasLtVec128Scale(at::Tensor const& row_major_scale)
{
    // cuBLASLt VEC128 scale layout is K-block-major with the output-row dimension contiguous.
    return row_major_scale.transpose(0, 1).contiguous();
}

at::Tensor makeCublasLtBlk128Scale(at::Tensor const& row_major_scale, int64_t k_blocks)
{
    // cuBLASLt BLK128x128 scale layout keeps each matrix 128-row block contiguous
    // and pads that block's K-scale vector to a multiple of 4.
    int64_t n_blocks = row_major_scale.sizes()[0];
    int64_t padded_k_blocks = ((k_blocks + 3) / 4) * 4;
    if (padded_k_blocks == k_blocks)
    {
        return row_major_scale;
    }
    at::Tensor converted = at::zeros({n_blocks, padded_k_blocks}, row_major_scale.options());
    converted.slice(1, 0, k_blocks).copy_(row_major_scale);
    return converted;
}

} // anonymous namespace

// ============================================================================
// cuBLASLt FP8 block-scaled GEMM impl
// ============================================================================

namespace
{

/// Compute C[m, n] = A_fp8[m, k] @ B_fp8[n, k]^T with 1x128/128x128 FP32 block scales.
///
/// The cuBLASLt convention is column-major. We use the "swap A and B" trick:
/// expose B (n x k) as the "first" operand transposed and A (m x k) as the
/// "second" operand non-transposed, so cuBLASLt sees a (n x m) column-major
/// result, which is exactly the (m x n) row-major output.
///
/// Scale mode bindings after the swap (matching cublaslt_fp4_gemm.cpp idiom):
///   - First operand  = B (weight)     -> A_SCALE -> BLK128x128_32F
///   - Second operand = A (activation) -> B_SCALE -> VEC128_32F
///
/// scale_b and scale_a are already converted to cuBLASLt's scale storage
/// layouts before this helper is called.
void cublaslt_fp8_blockscale_gemm_impl(at::Tensor& out, at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& scale_a, at::Tensor const& scale_b)
{
    int32_t m = static_cast<int32_t>(a.sizes()[0]);
    int32_t n = static_cast<int32_t>(b.sizes()[0]);
    int32_t k = static_cast<int32_t>(a.sizes()[1]);

    at::cuda::CUDAGuard deviceGuard(a.device());
    auto ltHandle = getCublasLtHandle();
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();

    cudaDataType_t outType = toCudaDataType(out.scalar_type());

    cublasLtMatmulDesc_t operationDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;

    // FP8 GEMM: A/B are CUDA_R_8F_E4M3, compute in FP32.
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // After swap: first operand is B^T, second operand is A.
    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

    // Use device pointer mode for alpha/beta (FP8 block-scale path expects device scalars).
    cublasLtPointerMode_t pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));

    // Disable fast-accumulation (FP8 block-scaled path).
    int8_t fastAcc = 0;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAcc, sizeof(fastAcc)));

    // Matrix layouts (after swap).
    //   "A_desc" is the first operand seen by cuBLASLt = B (weight), [n, k] row-major
    //   viewed as a [k, n] column-major matrix with leading dim k (i.e., transposed).
    //   "B_desc" is the second operand = A (activation), [m, k] row-major viewed as
    //   [k, m] column-major with leading dim k.
    //   Output D in cuBLASLt is [n, m] column-major (leading dim n), which is [m, n]
    //   row-major from PyTorch's point of view.
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8F_E4M3, k, n, k)); // weight (T)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8F_E4M3, k, m, k)); // activation (N)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Cdesc, outType, n, m, n));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Ddesc, outType, n, m, n));

    // Scale pointers (swap matches the A/B swap above).
    void* a_sf_ptr = const_cast<void*>(reinterpret_cast<void const*>(scale_b.data_ptr())); // weight scale -> "A"
    void* b_sf_ptr = const_cast<void*>(reinterpret_cast<void const*>(scale_a.data_ptr())); // act scale    -> "B"
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf_ptr, sizeof(void*)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf_ptr, sizeof(void*)));

    cublasLtMatmulMatrixScale_t weightScaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F; // -> A slot
    cublasLtMatmulMatrixScale_t actScaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;       // -> B slot
    cublasLtMatmulMatrixScale_t scaleModeScalar = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &weightScaleMode, sizeof(weightScaleMode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &actScaleMode, sizeof(actScaleMode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_C_SCALE_MODE, &scaleModeScalar, sizeof(scaleModeScalar)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_D_SCALE_MODE, &scaleModeScalar, sizeof(scaleModeScalar)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &scaleModeScalar, sizeof(scaleModeScalar)));

    // C/D scale pointers = nullptr (no output scaling needed).
    void const* null_ptr = nullptr;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_C_SCALE_POINTER, &null_ptr, sizeof(null_ptr)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &null_ptr, sizeof(null_ptr)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operationDesc, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &null_ptr, sizeof(null_ptr)));

    // Heuristic algorithm selection.
    cublasLtMatmulAlgo_t default_algo;
    cublasLtMatmulAlgo_t const* selected_algo = nullptr;
    {
        cublasLtMatmulPreference_t preference;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        CUBLAS_CHECK(cublasLtMatmulPreferenceInit(preference));
        uint64_t ws_size = WORKSPACE_SIZE;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

        std::vector<cublasLtMatmulHeuristicResult_t> heuristics(64);
        int return_count = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(*ltHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference,
            heuristics.size(), heuristics.data(), &return_count));
        cublasLtMatmulPreferenceDestroy(preference);

        if (return_count == 0)
        {
            cublasLtMatrixLayoutDestroy(Ddesc);
            cublasLtMatrixLayoutDestroy(Cdesc);
            cublasLtMatrixLayoutDestroy(Bdesc);
            cublasLtMatrixLayoutDestroy(Adesc);
            cublasLtMatmulDescDestroy(operationDesc);
            throw std::runtime_error(
                "cuBLASLt FP8 BlockScale: no algorithm returned by heuristic. "
                "Check that the cuBLAS runtime supports FP8 1x128/128x128 block scaling "
                "and that M, N, K satisfy the alignment requirements "
                "(M%4==0, N%16==0, K%128==0).");
        }

        default_algo = heuristics[0].algo;
        selected_algo = &default_algo;
    }

    float const* alpha_ptr = getAlphaDevicePointer();
    float const* beta_ptr = getBetaDevicePointer();
    auto const& workspace = getWorkspaceTensor(a.device());

    // After swap: first slot = b (weight), second slot = a (activation).
    CUBLAS_CHECK(cublasLtMatmul(
        *ltHandle, operationDesc,
        alpha_ptr,
        b.data_ptr(), Adesc, // weight in A slot
        a.data_ptr(), Bdesc, // activation in B slot
        beta_ptr,
        out.data_ptr(), Cdesc,
        out.data_ptr(), Ddesc,
        selected_algo,
        workspace.data_ptr(), WORKSPACE_SIZE,
        stream));

    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatmulDescDestroy(operationDesc);
}

} // anonymous namespace

// ============================================================================
// PyTorch op
// ============================================================================

/// cuBLASLt FP8 block-scaled GEMM.
///
/// @param a          [M, K] FP8 E4M3 activation
/// @param b          [N, K] FP8 E4M3 weight
/// @param scale_a    [M, K/128] FP32 row-major (1x128 act block scale)
/// @param scale_b    [N/128, K/128] FP32 row-major (128x128 weight block scale)
/// @param out_dtype  Optional output dtype (default: bfloat16). Supports Half/BFloat16/Float.
/// @return           [M, N] output tensor
at::Tensor cublaslt_fp8_blockscale_gemm(at::Tensor const& a, at::Tensor const& b, at::Tensor const& scale_a,
    at::Tensor const& scale_b, std::optional<c10::ScalarType> out_dtype)
{
    TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(scale_a.is_cuda(), "scale_a must be a CUDA tensor");
    TORCH_CHECK(scale_b.is_cuda(), "scale_b must be a CUDA tensor");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(a.scalar_type() == at::ScalarType::Float8_e4m3fn, "a must be FP8 E4M3");
    TORCH_CHECK(b.scalar_type() == at::ScalarType::Float8_e4m3fn, "b must be FP8 E4M3");
    TORCH_CHECK(scale_a.scalar_type() == at::ScalarType::Float, "scale_a must be float32");
    TORCH_CHECK(scale_b.scalar_type() == at::ScalarType::Float, "scale_b must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D");
    TORCH_CHECK(a.sizes()[1] == b.sizes()[1], "a.shape[1] (", a.sizes()[1],
        ") must equal b.shape[1] (", b.sizes()[1], ")");

    int64_t m = a.sizes()[0];
    int64_t n = b.sizes()[0];
    int64_t k = a.sizes()[1];
    TORCH_CHECK(k % 128 == 0, "K must be a multiple of 128, got ", k);
    TORCH_CHECK(m % 4 == 0, "M must be a multiple of 4 for cuBLASLt FP8 BlockScale, got ", m);
    TORCH_CHECK(n % 16 == 0, "N must be a multiple of 16, got ", n);

    int64_t k_blocks = k / 128;
    int64_t n_blocks = (n + 127) / 128;
    TORCH_CHECK(scale_a.dim() == 2 && scale_a.sizes()[0] == m && scale_a.sizes()[1] == k_blocks,
        "scale_a must have shape [M, K/128]=[", m, ", ", k_blocks, "], got ",
        scale_a.sizes());
    TORCH_CHECK(scale_b.dim() == 2 && scale_b.sizes()[0] == n_blocks && scale_b.sizes()[1] == k_blocks,
        "scale_b must have shape [ceil(N/128), K/128]=[", n_blocks, ", ", k_blocks, "], got ",
        scale_b.sizes());
    TORCH_CHECK(scale_a.is_contiguous() && scale_b.is_contiguous(), "scale tensors must be contiguous");

    at::ScalarType dtype = out_dtype.value_or(at::ScalarType::BFloat16);
    at::Tensor out = at::empty({m, n}, a.options().dtype(dtype));

    at::Tensor cublaslt_scale_a = makeCublasLtVec128Scale(scale_a);
    at::Tensor cublaslt_scale_b = makeCublasLtBlk128Scale(scale_b, k_blocks);
    cublaslt_fp8_blockscale_gemm_impl(out, a, b, cublaslt_scale_a, cublaslt_scale_b);

    return out;
}

// ============================================================================
// Op registration
// ============================================================================

TORCH_LIBRARY_FRAGMENT(tllm_linear_lite, m)
{
    m.def("cublaslt_fp8_blockscale_gemm(Tensor a, Tensor b, Tensor scale_a, Tensor scale_b, "
          "ScalarType? out_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(tllm_linear_lite, CUDA, m)
{
    m.impl("cublaslt_fp8_blockscale_gemm", &cublaslt_fp8_blockscale_gemm);
}
