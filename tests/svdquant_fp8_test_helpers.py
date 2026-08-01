"""Shared fixtures and deterministic data builders for SVDQuant FP8 tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def sm_version() -> int:
    props = torch.cuda.get_device_properties(0)
    return props.major * 10 + props.minor


def make_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype,
    device: torch.device,
    weight: torch.Tensor | None = None,
) -> nn.Linear:
    torch.manual_seed(7)
    linear = nn.Linear(
        in_features,
        out_features,
        bias=bias,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        if weight is not None:
            linear.weight.copy_(weight.to(device=device, dtype=dtype))
        else:
            linear.weight.copy_(
                torch.randn_like(linear.weight) * (in_features ** -0.5)
            )
        if bias:
            linear.bias.copy_(torch.randn_like(linear.bias) * 0.1)
    return linear


def relative_error(output: torch.Tensor, reference: torch.Tensor) -> float:
    return (output.float() - reference.float()).abs().max().item() / (
        reference.float().abs().max().item() + 1e-6
    )


def spiked_weight(
    rows: int,
    columns: int,
    device: torch.device,
    dtype: torch.dtype,
    outlier_scale: float = 50.0,
    seed: int = 11,
) -> torch.Tensor:
    """Build a weight whose dominant singular directions inflate block amax."""
    generator = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(
        rows,
        columns,
        generator=generator,
        device=device,
        dtype=torch.float32,
    ) * (columns ** -0.5)
    spike = torch.zeros(rows, columns, device=device, dtype=torch.float32)
    base_rms = base.pow(2).mean().sqrt().item()
    for _ in range(3):
        left = torch.randn(rows, 1, generator=generator, device=device)
        right = torch.randn(1, columns, generator=generator, device=device)
        spike += (left @ right) * (outlier_scale * base_rms)
    return (base + spike).to(dtype)


__all__ = [
    "device",
    "make_linear",
    "relative_error",
    "sm_version",
    "spiked_weight",
]
