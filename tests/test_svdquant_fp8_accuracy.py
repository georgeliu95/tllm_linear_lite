"""SVDQuant FP8 accuracy benefits from smoothing and low-rank correction."""

from __future__ import annotations

import torch

from svdquant_fp8_test_helpers import (
    device,
    make_linear,
    relative_error,
    spiked_weight,
)
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import (
    FP8BlockScaleDynamicLinear,
)
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import (
    SVDQuantFP8BlockScaleLinear,
)


def test_svdquant_beats_plain_fp8_on_outliers(device):
    rows = columns = 512
    dtype = torch.bfloat16
    weight = spiked_weight(rows, columns, device, dtype)
    linear = make_linear(columns, rows, False, dtype, device, weight=weight)

    svd = SVDQuantFP8BlockScaleLinear.from_linear(
        linear, rank=32, gemm_backend="auto",
    )
    plain = FP8BlockScaleDynamicLinear.from_linear(
        linear, gemm_backend="auto",
    )

    torch.manual_seed(1)
    inputs = torch.randn(64, columns, dtype=dtype, device=device)
    reference = linear(inputs)
    svd_error = relative_error(svd(inputs), reference)
    plain_error = relative_error(plain(inputs), reference)

    assert svd_error < plain_error
    assert svd_error < 0.5 * plain_error, (
        f"expected >2x improvement, svd={svd_error:.4f} plain={plain_error:.4f}"
    )


def test_low_rank_correction_reduces_error(device):
    rows = columns = 512
    dtype = torch.bfloat16
    weight = spiked_weight(rows, columns, device, dtype)
    linear = make_linear(columns, rows, False, dtype, device, weight=weight)

    torch.manual_seed(2)
    inputs = torch.randn(64, columns, dtype=dtype, device=device)
    reference = linear(inputs)
    errors = []
    for rank in (0, 4, 16, 64):
        layer = SVDQuantFP8BlockScaleLinear.from_linear(
            linear,
            rank=rank,
            gemm_backend="auto",
        )
        errors.append(relative_error(layer(inputs), reference))

    assert all(corrected < errors[0] for corrected in errors[1:]), (
        f"low-rank correction did not improve rank-0 error: {errors}"
    )


def test_smoothing_helps_with_act_outliers(device):
    rows = columns = 512
    dtype = torch.bfloat16
    torch.manual_seed(5)
    weight = (
        torch.randn(rows, columns, device=device) * (columns ** -0.5)
    ).to(dtype)
    linear = make_linear(columns, rows, False, dtype, device, weight=weight)

    inputs = torch.randn(128, columns, dtype=dtype, device=device)
    channel_mask = torch.zeros(columns, device=device)
    channel_mask[::32] = 1.0
    inputs = inputs * (1.0 + 20.0 * channel_mask).to(dtype)
    reference = linear(inputs)
    act_scales = inputs.float().abs().amax(dim=0)

    unsmoothed = SVDQuantFP8BlockScaleLinear.from_linear(linear, rank=16)
    smoothed = SVDQuantFP8BlockScaleLinear.from_linear(
        linear,
        rank=16,
        act_scales=act_scales,
    )
    unsmoothed_error = relative_error(unsmoothed(inputs), reference)
    smoothed_error = relative_error(smoothed(inputs), reference)
    assert smoothed_error <= unsmoothed_error + 1e-3, (
        f"smoothing hurt: no={unsmoothed_error:.4f} sm={smoothed_error:.4f}"
    )
