from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tllm_linear_lite.layers.linear import SVDQuantNVFP4Linear


def _is_sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(
    not _is_sm100(),
    reason="fused SVDQuant NVFP4 requires an SM100 GPU",
)


def _assert_correlated(actual: torch.Tensor, expected: torch.Tensor) -> None:
    cosine = F.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    assert torch.isfinite(actual).all()
    assert cosine.item() > 0.9


@pytest.mark.parametrize("rank", [32, 64])
def test_fused_svdquant_forward_reuses_state(rank: int) -> None:
    torch.manual_seed(17)
    in_features, out_features = 512, 256
    source = nn.Linear(
        in_features,
        out_features,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    calibration = torch.randn(
        32, in_features, device="cuda", dtype=torch.bfloat16
    )
    act_scales = calibration.abs().amax(dim=0).float()
    layer = SVDQuantNVFP4Linear.from_linear(
        source,
        rank=rank,
        act_scales=act_scales,
    )
    inputs = torch.randn(8, in_features, device="cuda", dtype=torch.bfloat16)

    expected = source(inputs)
    actual = layer(inputs)
    repeated = layer(inputs)

    assert actual.shape == expected.shape
    assert layer._use_pre_quant_scale
    assert len(layer._state_cache) == 1
    torch.testing.assert_close(repeated, actual, rtol=0.0, atol=0.0)
    _assert_correlated(actual, expected)


def test_fused_plain_nvfp4_handles_nd_input() -> None:
    torch.manual_seed(23)
    in_features, out_features = 512, 256
    source = nn.Linear(
        in_features,
        out_features,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    layer = SVDQuantNVFP4Linear.from_linear(
        source,
        rank=0,
        activation_amax=3.0,
    )
    inputs = torch.randn(2, 4, in_features, device="cuda", dtype=torch.bfloat16)

    expected = source(inputs)
    actual = layer(inputs)

    assert actual.shape == expected.shape
    assert not layer._use_pre_quant_scale
    assert len(layer._state_cache) == 1
    _assert_correlated(actual, expected)


def test_fused_svdquant_wide_output_uses_2cta() -> None:
    torch.manual_seed(29)
    in_features, out_features = 256, 2048
    source = nn.Linear(
        in_features,
        out_features,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    layer = SVDQuantNVFP4Linear.from_linear(
        source,
        rank=32,
        activation_amax=3.0,
    )
    inputs = torch.randn(256, in_features, device="cuda", dtype=torch.bfloat16)

    expected = source(inputs)
    actual = layer(inputs)

    state = next(iter(layer._state_cache.values()))
    assert state["use_2cta"]
    assert actual.shape == expected.shape
    _assert_correlated(actual, expected)
