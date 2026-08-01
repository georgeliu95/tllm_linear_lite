"""Shared value objects for low-level GEMM operators."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Nvfp4GemmOperands:
    """Canonical packed NVFP4 operands shared by external GEMM adapters."""

    act_fp4: torch.Tensor
    weight_fp4: torch.Tensor
    act_sf: torch.Tensor
    weight_sf: torch.Tensor
    alpha: torch.Tensor


@dataclass(frozen=True, slots=True)
class Nvfp4GemmShape:
    """Logical unpacked dimensions of one NVFP4 GEMM."""

    m: int
    n: int
    k: int

    def aligned(self, *, k: int, n: int) -> bool:
        """Return whether K and N satisfy the requested alignments."""
        return self.k % k == 0 and self.n % n == 0


@dataclass(frozen=True, slots=True)
class Nvfp4GemmRequest:
    """Validated operands and output semantics passed to one backend."""

    operands: Nvfp4GemmOperands
    shape: Nvfp4GemmShape
    output_dtype: torch.dtype
    bias: torch.Tensor | None
