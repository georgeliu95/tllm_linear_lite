"""GPU behavior tests for the opt-in fused NVFP4 quantization API."""

import pytest
import torch

import tllm_linear_lite  # noqa: F401
from tllm_linear_lite.ops.amax import cuda_prologue
from tllm_linear_lite.ops.quantize import fp4_quantize, fp4_quantize_fused


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_rule", ["static_6", "mse", "mae", "abs_max"])
def test_explicit_fused_matches_split_when_configuration_is_supported(
    dtype: torch.dtype,
    scale_rule: str,
) -> None:
    # Given: a supported NVFP4 activation shape and scale rule.
    activation = torch.randn(128, 6144, dtype=dtype, device="cuda")

    # When: the explicit fused API and existing split API quantize the same input.
    fused_values, fused_scales, absolute_maximum, global_scale = (
        fp4_quantize_fused(activation, scale_rule=scale_rule, swizzled=True)
    )
    split_values, split_scales = fp4_quantize(
        activation,
        global_scale=global_scale.reshape(1),
        scale_rule=scale_rule,
        swizzled=True,
    )

    # Then: quantized values and scales are bit-exact and amax is correct.
    assert torch.equal(fused_values, split_values)
    assert torch.equal(fused_scales, split_scales)
    assert absolute_maximum.item() == pytest.approx(
        activation.abs().amax().float().item(),
        rel=1e-6,
    )


def test_fused_cuda_op_falls_back_when_residency_is_insufficient() -> None:
    # Given: a shape whose full fused grid cannot fit at one block per SM.
    activation = torch.randn(4096, 6144, dtype=torch.bfloat16, device="cuda")
    absolute_maximum, global_scale = cuda_prologue(
        activation,
        quant_range=2688.0,
        eps=1e-12,
    )

    # When: the test occupancy override forces the C++ fused op to fall back.
    values, scales, amax_scale = torch.ops.tllm_linear_lite.fp4_quantize_fused(
        activation,
        16,
        False,
        True,
        0,
        2688.0,
        1e-12,
        1,
        0,
    )
    expected_values, expected_scales = fp4_quantize(
        activation,
        global_scale=global_scale,
        swizzled=True,
    )

    # Then: fallback preserves the existing split result and scalar outputs.
    assert torch.equal(values, expected_values)
    assert torch.equal(scales, expected_scales)
    assert amax_scale[0].item() == pytest.approx(absolute_maximum.item(), rel=1e-6)


def test_explicit_fused_handles_zero_input() -> None:
    # Given: an activation whose true amax is zero.
    activation = torch.zeros(128, 6144, dtype=torch.bfloat16, device="cuda")

    # When: it is quantized through the explicit fused API.
    values, scales, absolute_maximum, global_scale = fp4_quantize_fused(activation)

    # Then: epsilon clamping keeps all outputs finite and values remain zero.
    assert torch.count_nonzero(values).item() == 0
    assert torch.isfinite(scales.float()).all().item()
    assert absolute_maximum.item() == pytest.approx(1e-12, abs=1e-20)
    assert torch.isfinite(global_scale).item()


def test_explicit_fused_is_stable_across_repeated_calls() -> None:
    # Given: one activation reused on a single CUDA stream.
    activation = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
    expected_values, expected_scales, _, _ = fp4_quantize_fused(activation)

    # When: the self-resetting barrier workspace is reused repeatedly.
    for _ in range(100):
        values, scales, _, _ = fp4_quantize_fused(activation)

    # Then: the final result remains deterministic after the repeated launches.
    torch.cuda.synchronize()
    assert torch.equal(values, expected_values)
    assert torch.equal(scales, expected_scales)


def test_explicit_fused_keeps_stream_workspaces_independent() -> None:
    # Given: distinct activations and CUDA streams.
    first = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
    second = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
    first_stream = torch.cuda.Stream()
    second_stream = torch.cuda.Stream()

    # When: each stream invokes the explicit fused API with its own input.
    with torch.cuda.stream(first_stream):
        first_values, first_scales, _, first_global_scale = fp4_quantize_fused(first)
    with torch.cuda.stream(second_stream):
        second_values, second_scales, _, second_global_scale = fp4_quantize_fused(
            second
        )
    first_stream.synchronize()
    second_stream.synchronize()

    first_expected_values, first_expected_scales = fp4_quantize(
        first,
        global_scale=first_global_scale.reshape(1),
    )
    second_expected_values, second_expected_scales = fp4_quantize(
        second,
        global_scale=second_global_scale.reshape(1),
    )

    # Then: neither stream observes the other stream's workspace state.
    assert torch.equal(first_values, first_expected_values)
    assert torch.equal(first_scales, first_expected_scales)
    assert torch.equal(second_values, second_expected_values)
    assert torch.equal(second_scales, second_expected_scales)
