"""Source-level contracts for SM120 NVFP4 quantization boundary handling."""

from pathlib import Path
import unittest


KERNEL_SOURCE = (
    Path(__file__).parents[1] / "quantize" / "quantization.cuh"
).read_text(encoding="utf-8")
DISPATCH_SOURCE = (
    Path(__file__).parents[1] / "quantize" / "quantization.cu"
).read_text(encoding="utf-8")
HEADER_SOURCE = (
    Path(__file__).parents[1] / "quantize" / "quantization.h"
).read_text(encoding="utf-8")


class Sm120QuantizeSourceContractTests(unittest.TestCase):
    def test_linear_sf_tail_is_rejected_before_offset_calculation(self) -> None:
        linear_branch = KERNEL_SOURCE.partition(
            "else if (layout == QuantizationSFLayout::LINEAR)"
        )[2].partition("else")[0]

        guard = "rowIdx >= numRows.value()"
        offset = "int64_t SFOffset"
        self.assertIn(guard, linear_branch)
        self.assertIn(offset, linear_branch)
        self.assertLess(linear_branch.index(guard), linear_branch.index(offset))

    def test_sm120_load_keeps_v8_hot_path_and_natural_alignment_fallback(
        self,
    ) -> None:
        load_router = KERNEL_SOURCE.partition(
            "__device__ __forceinline__ void load_256bit_for_pointer"
        )[2].partition("/*\n * Optimized (v1)")[0]

        self.assertIn("(address & 31U) == 0", load_router)
        self.assertIn("load_256bit_v8(dst, src)", load_router)
        self.assertIn(
            "load_256bit_128_or_naturally_aligned(dst, src)",
            load_router,
        )

        natural_load = KERNEL_SOURCE.partition(
            "__device__ __forceinline__ void load_256bit_naturally_aligned"
        )[2].partition(
            "template <class T>\n__device__ __forceinline__ void load_256bit_for_pointer"
        )[0]
        self.assertIn("ld.global.u16", natural_load)

        fallback_router = KERNEL_SOURCE.partition(
            "__device__ __forceinline__ void load_256bit_128_or_naturally_aligned"
        )[2].partition(
            "template <class T>\n__device__ __forceinline__ void load_256bit_for_pointer"
        )[0]
        self.assertIn("(address & 15U) == 0", fallback_router)
        self.assertIn("load_256bit(dst, src)", fallback_router)
        self.assertIn(
            "load_256bit_naturally_aligned(dst, src)",
            fallback_router,
        )

    def test_v1_kernel_routes_all_input_loads_through_alignment_check(
        self,
    ) -> None:
        v1_kernel = KERNEL_SOURCE.partition(
            "__launch_bounds__(512, 3) opt_quantize_with_block_size_v1"
        )[2].partition("/*\n * TMA quantizer")[0]

        self.assertIn("load_256bit_for_pointer(", v1_kernel)
        self.assertNotIn("load_256bit_v8(", v1_kernel)

    def test_adaptive_kernel_keeps_v4_hot_path_with_safe_fallback(self) -> None:
        adaptive_kernel = KERNEL_SOURCE.partition(
            "__launch_bounds__(512, 3) opt_quantize_with_block_size_adaptive"
        )[2].partition("/*\n * Method G:")[0]

        self.assertIn(
            "load_256bit_128_or_naturally_aligned(",
            adaptive_kernel,
        )
        self.assertNotIn("load_256bit_v8(", adaptive_kernel)

    def test_kernel_version_abi_values_are_stable(self) -> None:
        enum_body = HEADER_SOURCE.partition(
            "enum class FP4QuantizationKernel : int"
        )[2].partition("};")[0]

        self.assertIn("ORIGINAL = 0", enum_body)
        self.assertIn("AUTO = 1", enum_body)
        self.assertIn("TMA_GENERIC = 2", enum_body)
        self.assertIn("TMA_SM120_OPT = 3", enum_body)

    def test_auto_workload_threshold_includes_batches(self) -> None:
        policy = DISPATCH_SOURCE.partition(
            "constexpr bool hasTmaWorkloadSize"
        )[2].partition("} // namespace")[0]

        self.assertIn("int b, int m, int n", policy)
        self.assertIn("static_cast<uint64_t>(b)", policy)
        self.assertIn("hasTmaWorkloadSize(b, m, n)", DISPATCH_SOURCE)


if __name__ == "__main__":
    unittest.main()
