"""Source contracts for the opt-in fused NVFP4 quantization path."""

from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]
CUDA_OP_SOURCE = (ROOT / "quantize" / "fp4_quantize_op.cu").read_text(
    encoding="utf-8"
)
DISPATCH_SOURCE = (ROOT / "quantize" / "quantization.cu").read_text(
    encoding="utf-8"
)
HEADER_SOURCE = (ROOT / "quantize" / "quantization.h").read_text(
    encoding="utf-8"
)
KERNEL_SOURCE = (ROOT / "quantize" / "quantization.cuh").read_text(
    encoding="utf-8"
)
PYTHON_API_SOURCE = (
    ROOT / "tllm_linear_lite" / "ops" / "quantize" / "__init__.py"
).read_text(encoding="utf-8")
ACTIVATION_POLICY_SOURCE = (
    ROOT / "tllm_linear_lite" / "ops" / "quantize" / "nvfp4.py"
).read_text(encoding="utf-8")


class FusedQuantizeSourceContractTests(unittest.TestCase):
    def test_fused_cuda_op_is_explicitly_registered(self) -> None:
        self.assertIn('m.def(\n        "fp4_quantize_fused(', CUDA_OP_SOURCE)
        self.assertIn('m.impl("fp4_quantize_fused", &fp4_quantize_fused)', CUDA_OP_SOURCE)
        self.assertIn("def fp4_quantize_fused(", PYTHON_API_SOURCE)
        self.assertIn('"fp4_quantize_fused"', PYTHON_API_SOURCE)

    def test_default_python_quantize_remains_split(self) -> None:
        default_quantize = PYTHON_API_SOURCE.partition("def fp4_quantize(")[2].partition(
            "\ndef "
        )[0]
        self.assertIn("torch.ops.tllm_linear_lite.fp4_quantize(", default_quantize)
        self.assertNotIn("fp4_quantize_fused", default_quantize)

    def test_dynamic_activation_policy_remains_split(self) -> None:
        activation_quantize = ACTIVATION_POLICY_SOURCE.partition(
            "def quantize_nvfp4_activation("
        )[2].partition("\n\n__all__")[0]
        self.assertIn("cuda_prologue(", activation_quantize)
        self.assertIn("fp4_quantize(", activation_quantize)
        self.assertNotIn("fp4_quantize_fused", activation_quantize)

    def test_cuda_ops_use_tensor_device_for_context_and_sm_count(self) -> None:
        default_op = CUDA_OP_SOURCE.partition(
            "std::tuple<at::Tensor, at::Tensor> fp4_quantize("
        )[2].partition("// calculate_nvfp4_global_scale")[0]
        fused_op = CUDA_OP_SOURCE.partition(
            "std::tuple<at::Tensor, at::Tensor, at::Tensor> fp4_quantize_fused("
        )[2].partition("// Op registration")[0]

        for op_source in (default_op, fused_op):
            self.assertIn("at::cuda::CUDAGuard deviceGuard(self.device())", op_source)
            self.assertIn("cudaDevAttrMultiProcessorCount", op_source)
            self.assertIn("self.get_device()", op_source)
            self.assertNotIn("thread_local int const mMultiProcessorCount", op_source)

    def test_fused_launchers_are_blackwell_gated(self) -> None:
        self.assertIn("invokeFusedPrologueQuantization(", HEADER_SOURCE)
        self.assertIn("invokeFusedPrologueQuantizationV2(", HEADER_SOURCE)
        self.assertIn("if (!isSM100Plus())", DISPATCH_SOURCE)
        self.assertIn("fused_prologue_quantize_v1", KERNEL_SOURCE)
        self.assertIn("fused_prologue_quantize_v2", KERNEL_SOURCE)


if __name__ == "__main__":
    unittest.main()
