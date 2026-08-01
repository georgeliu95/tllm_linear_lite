"""One-shot SVDQuant FP8 model conversion and activation calibration tests."""

from __future__ import annotations

import torch
import torch.nn as nn

from svdquant_fp8_test_helpers import device, relative_error
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import (
    SVDQuantFP8BlockScaleLinear,
    act_scale_calibration,
    collect_act_scales,
    convert_to_svdquant_fp8,
)


class MLP(nn.Module):
    def __init__(self, dims=(512, 1024, 512)):
        super().__init__()
        self.fc1 = nn.Linear(dims[0], dims[1])
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dims[1], dims[2])
        self.head = nn.Linear(dims[2], 130)

    def forward(self, inputs):
        return self.head(self.fc2(self.act(self.fc1(inputs))))


def test_convert_to_svdquant_fp8_replaces_eligible_linears(device):
    torch.manual_seed(3)
    model = MLP().to(device).to(torch.bfloat16)
    checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
    reference = MLP().to(device).to(torch.bfloat16)
    reference.load_state_dict(checkpoint)

    convert_to_svdquant_fp8(model, rank=32)

    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.fc2, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.head, nn.Linear)
    assert model.fc1.rank == 32

    inputs = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    output, expected = model(inputs), reference(inputs)
    assert output.shape == expected.shape
    assert relative_error(output, expected) < 0.1


def test_convert_respects_skip_and_filter(device):
    model = MLP().to(device).to(torch.bfloat16)
    convert_to_svdquant_fp8(model, rank=16, skip_modules={"fc2"})
    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(model.fc2, nn.Linear)

    filtered = MLP().to(device).to(torch.bfloat16)
    convert_to_svdquant_fp8(
        filtered,
        rank=16,
        filter_fn=lambda name, module: name == "fc1",
    )
    assert isinstance(filtered.fc1, SVDQuantFP8BlockScaleLinear)
    assert isinstance(filtered.fc2, nn.Linear)


def test_collect_act_scales_shapes_and_keys(device):
    model = MLP().to(device).to(torch.bfloat16)
    calibration = [
        torch.randn(32, 512, dtype=torch.bfloat16, device=device)
        for _ in range(3)
    ]
    scales = collect_act_scales(model, calibration)

    assert "fc1" in scales and "fc2" in scales
    assert scales["fc1"].shape == (512,)
    assert scales["fc2"].shape == (1024,)
    assert torch.isfinite(scales["fc1"]).all()
    single_batch = calibration[0].float().abs().amax(dim=0)
    assert torch.all(scales["fc1"] >= single_batch - 1e-3)


def test_calibrate_then_convert_end_to_end(device):
    torch.manual_seed(4)
    model = MLP().to(device).to(torch.bfloat16)
    reference = MLP().to(device).to(torch.bfloat16)
    reference.load_state_dict(model.state_dict())

    calibration = [
        torch.randn(32, 512, dtype=torch.bfloat16, device=device)
        for _ in range(4)
    ]
    scales = collect_act_scales(model, calibration)
    convert_to_svdquant_fp8(model, rank=32, act_scales=scales, alpha=0.5)

    assert isinstance(model.fc1, SVDQuantFP8BlockScaleLinear)
    inputs = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    assert relative_error(model(inputs), reference(inputs)) < 0.1


def test_act_scale_calibration_context_manager(device):
    model = MLP().to(device).to(torch.bfloat16)
    hooks_before = sum(len(module._forward_pre_hooks) for module in model.modules())

    with act_scale_calibration(model) as scales:
        model(torch.randn(8, 512, dtype=torch.bfloat16, device=device))
        assert "fc1" in scales

    hooks_after = sum(len(module._forward_pre_hooks) for module in model.modules())
    assert hooks_after == hooks_before
