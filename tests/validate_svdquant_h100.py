#!/usr/bin/env python3
"""H100 validation for SVDQuant + FP8 block-scale Linear.

This is an evidence script, not a pytest:
  1. Check the pure PyTorch SVDQuant algebra before FP8 quantization.
  2. Compare the actual SVDQuantFP8BlockScaleLinear output against dense BF16.
  3. Rebuild the forward path manually from low-rank PyTorch ops plus the
     low-level FP8 block-scale GEMM call, and compare it with the module.
  4. Dequantize the FP8 inputs in PyTorch and compare that pure GEMM reference
     with the CUDA GEMM output.

Run on an SM90/H100 node from the repo root:
    python tests/validate_svdquant_h100.py --json validation_logs/svdquant_h100.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tllm_linear_lite  # noqa: F401 - loads the native extension
from tllm_linear_lite.ops.gemm.fp8_blockscale import (
    fp8_blockscale_gemm,
    required_sf_layout,
    resolve_backend,
)
from tllm_linear_lite.layers.linear.fp8_blockscale_dynamic_linear import FP8BlockScaleDynamicLinear
from tllm_linear_lite.ops.quantize.fp8_blockscale import fp8_blockscale_quantize_act
from tllm_linear_lite.ops.decomposition.svdquant import svdquant_decompose
from tllm_linear_lite.layers.linear.svdquant_fp8_blockscale_linear import SVDQuantFP8BlockScaleLinear


@dataclass
class ErrorStats:
    max_abs: float
    mean_abs: float
    rel_max: float


@dataclass
class CaseResult:
    name: str
    backend: str
    m: int
    n: int
    k: int
    rank: int
    theory_vs_dense: ErrorStats
    svdquant_vs_dense: ErrorStats
    plain_fp8_vs_dense: ErrorStats
    module_vs_manual_gemm: ErrorStats
    cuda_gemm_vs_torch_dequant_gemm: ErrorStats
    svdquant_improvement_vs_plain: float


def _stats(actual: torch.Tensor, expected: torch.Tensor) -> ErrorStats:
    diff = (actual.float() - expected.float()).abs()
    denom = expected.float().abs().max().item() + 1.0e-6
    return ErrorStats(
        max_abs=float(diff.max().item()),
        mean_abs=float(diff.mean().item()),
        rel_max=float(diff.max().item() / denom),
    )


def _make_spiked_weight(n: int, k: int, device: torch.device, outlier_scale: float) -> torch.Tensor:
    base = torch.randn(n, k, device=device, dtype=torch.float32) * (k ** -0.5)
    spike = torch.zeros(n, k, device=device, dtype=torch.float32)
    base_rms = base.pow(2).mean().sqrt()
    for _ in range(3):
        u = torch.randn(n, 1, device=device)
        v = torch.randn(1, k, device=device)
        spike += (u @ v) * (outlier_scale * base_rms)
    return base + spike


def _make_linear(
    n: int,
    k: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    spiked: bool,
    bias: bool = True,
) -> nn.Linear:
    linear = nn.Linear(k, n, bias=bias, device=device, dtype=dtype)
    with torch.no_grad():
        if spiked:
            weight = _make_spiked_weight(n, k, device, outlier_scale=50.0)
        else:
            weight = torch.randn(n, k, device=device, dtype=torch.float32) * (k ** -0.5)
        linear.weight.copy_(weight.to(dtype))
        if bias:
            linear.bias.copy_((torch.randn(n, device=device) * 0.03).to(dtype))
    return linear


def _make_input(m: int, k: int, device: torch.device, dtype: torch.dtype, *, act_outliers: bool) -> torch.Tensor:
    x = torch.randn(m, k, device=device, dtype=dtype)
    if act_outliers:
        multiplier = torch.ones(k, device=device, dtype=torch.float32)
        multiplier[::32] = 24.0
        x = (x.float() * multiplier).to(dtype)
    return x


def _theory_reference(
    x: torch.Tensor,
    linear: nn.Linear,
    rank: int,
    act_scales: Optional[torch.Tensor],
) -> torch.Tensor:
    """Pure PyTorch SVDQuant decomposition before FP8 quantization."""
    weight_f = linear.weight.detach().float()
    bias_f = linear.bias.detach().float() if linear.bias is not None else None
    smooth, lora_down, lora_up, residual = svdquant_decompose(
        weight_f,
        act_scales=act_scales.float() if act_scales is not None else None,
        rank=rank,
    )
    x_hat = x.float() / smooth.unsqueeze(0)
    y = F.linear(F.linear(x_hat, lora_down.float()), lora_up.float())
    y = y + F.linear(x_hat, residual.float(), bias_f)
    return y


def _dequantize_act(act_fp8: torch.Tensor, act_sf: torch.Tensor, layout: str) -> torch.Tensor:
    m, k = act_fp8.shape
    block_idx = torch.arange(k, device=act_fp8.device) // 128
    if layout == "row_major":
        scale = act_sf[:, block_idx]
    elif layout == "deepgemm":
        scale = act_sf[block_idx, :m].transpose(0, 1)
    else:
        raise ValueError(f"unknown activation scale layout: {layout}")
    return act_fp8.float() * scale


def _dequantize_weight(weight_fp8: torch.Tensor, weight_sf: torch.Tensor) -> torch.Tensor:
    n, k = weight_fp8.shape
    n_block = torch.arange(n, device=weight_fp8.device) // 128
    k_block = torch.arange(k, device=weight_fp8.device) // 128
    scale = weight_sf[n_block[:, None], k_block[None, :]]
    return weight_fp8.float() * scale


def _manual_gemm_path(
    module: SVDQuantFP8BlockScaleLinear,
    x: torch.Tensor,
) -> Dict[str, torch.Tensor | str]:
    x_2d = x.reshape(-1, module.in_features)
    if x_2d.dtype != module.dtype:
        x_2d = x_2d.to(module.dtype)
    x_2d = x_2d.contiguous()
    x_hat = (x_2d * module.inv_smooth.to(x_2d.dtype)).contiguous()

    backend = resolve_backend(
        module.gemm_backend,
        M=x_hat.shape[0],
        N=module.out_features,
        K=module.in_features,
        output_dtype=module.dtype,
    )
    sf_layout = required_sf_layout(backend)
    act_fp8, act_sf = fp8_blockscale_quantize_act(x_hat, sf_layout=sf_layout)
    gemm_out = fp8_blockscale_gemm(
        act_fp8,
        module.weight_fp8,
        act_sf,
        module.weight_sf,
        output_dtype=module.dtype,
        bias=None,
        backend=backend,
    )

    if module.rank > 0:
        y_lr = F.linear(F.linear(x_hat, module.lora_down), module.lora_up)
        manual = gemm_out + y_lr
    else:
        manual = gemm_out
    if module.bias is not None:
        manual = manual + module.bias

    a_deq = _dequantize_act(act_fp8, act_sf, sf_layout)
    w_deq = _dequantize_weight(module.weight_fp8, module.weight_sf)
    torch_gemm = (a_deq @ w_deq.T).to(module.dtype)
    return {
        "backend": backend,
        "manual": manual,
        "gemm_out": gemm_out,
        "torch_gemm": torch_gemm,
    }


def run_case(
    name: str,
    *,
    m: int,
    n: int,
    k: int,
    rank: int,
    spiked: bool,
    act_outliers: bool,
    backend: str,
    device: torch.device,
) -> CaseResult:
    dtype = torch.bfloat16
    linear = _make_linear(n, k, device, dtype, spiked=spiked, bias=True)
    x = _make_input(m, k, device, dtype, act_outliers=act_outliers)
    act_scales = x.float().abs().amax(dim=0) if act_outliers else None

    with torch.no_grad():
        dense = linear(x)
        dense_theory = F.linear(
            x.float(),
            linear.weight.detach().float(),
            linear.bias.detach().float() if linear.bias is not None else None,
        )
        theory = _theory_reference(x, linear, rank, act_scales)
        svd = SVDQuantFP8BlockScaleLinear.from_linear(
            linear,
            rank=rank,
            act_scales=act_scales,
            gemm_backend=backend,
        )
        plain = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend=backend)
        svd_out = svd(x)
        plain_out = plain(x)
        manual = _manual_gemm_path(svd, x)

    svd_stats = _stats(svd_out, dense)
    plain_stats = _stats(plain_out, dense)
    return CaseResult(
        name=name,
        backend=str(manual["backend"]),
        m=m,
        n=n,
        k=k,
        rank=rank,
        theory_vs_dense=_stats(theory, dense_theory),
        svdquant_vs_dense=svd_stats,
        plain_fp8_vs_dense=plain_stats,
        module_vs_manual_gemm=_stats(svd_out, manual["manual"]),
        cuda_gemm_vs_torch_dequant_gemm=_stats(manual["gemm_out"], manual["torch_gemm"]),
        svdquant_improvement_vs_plain=float(plain_stats.rel_max / (svd_stats.rel_max + 1.0e-12)),
    )


def _assert_result(result: CaseResult) -> None:
    if result.theory_vs_dense.rel_max > 2.0e-3:
        raise AssertionError(f"{result.name}: theory path drifted from dense: {result.theory_vs_dense}")
    if result.svdquant_vs_dense.rel_max > 1.5e-1:
        raise AssertionError(f"{result.name}: SVDQuant FP8 error too high: {result.svdquant_vs_dense}")
    if result.module_vs_manual_gemm.max_abs != 0.0:
        raise AssertionError(
            f"{result.name}: module forward differs from manual GEMM path: "
            f"{result.module_vs_manual_gemm}"
        )
    if result.cuda_gemm_vs_torch_dequant_gemm.rel_max > 6.0e-2:
        raise AssertionError(
            f"{result.name}: CUDA GEMM differs from PyTorch dequant GEMM: "
            f"{result.cuda_gemm_vs_torch_dequant_gemm}"
        )
    if "outlier" in result.name and result.svdquant_improvement_vs_plain < 1.8:
        raise AssertionError(
            f"{result.name}: SVDQuant did not beat plain FP8 enough: "
            f"improvement={result.svdquant_improvement_vs_plain:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None, help="Optional path to write JSON results.")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "cublaslt", "sm89", "deep_gemm"),
        help="Residual FP8 GEMM backend to validate.",
    )
    parser.add_argument("--no-assert", action="store_true", help="Print results without failing thresholds.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    sm = props.major * 10 + props.minor
    if sm != 90:
        raise SystemExit(f"Expected SM90/H100-class GPU, got {props.name} sm={sm}")

    torch.manual_seed(1234)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False

    cases = [
        dict(name="clean_small_cublaslt", m=128, n=512, k=512, rank=32, spiked=False, act_outliers=False),
        dict(name="outlier_small_cublaslt", m=128, n=512, k=512, rank=32, spiked=True, act_outliers=False),
        dict(name="outlier_large_m", m=512, n=512, k=512, rank=32, spiked=True, act_outliers=False),
        dict(name="act_outlier_smoothing", m=128, n=512, k=512, rank=32, spiked=False, act_outliers=True),
    ]
    results: List[CaseResult] = [
        run_case(device=device, backend=args.backend, **case)
        for case in cases
    ]

    payload = {
        "gpu": props.name,
        "sm": sm,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cwd": os.getcwd(),
        "results": [asdict(r) for r in results],
    }

    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.json is not None:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")

    if not args.no_assert:
        for result in results:
            _assert_result(result)
        print("SVDQuant H100 validation passed.")


if __name__ == "__main__":
    main()
