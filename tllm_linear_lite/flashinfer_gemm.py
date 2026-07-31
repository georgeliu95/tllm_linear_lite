from __future__ import annotations

from dataclasses import dataclass

import torch

from tllm_linear_lite.gemm_types import Nvfp4GemmOperands


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class FlashInferUnavailableError(RuntimeError):
    """The optional FlashInfer runtime is not importable."""

    package_name: str = "flashinfer-python"

    def __str__(self) -> str:
        return (
            "backend='flashinfer' requires the optional "
            f"{self.package_name!r} package. Install with "
            "`pip install -e '.[flashinfer]'`."
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class FlashInferOutputDtypeError(ValueError):
    """FlashInfer dense NVFP4 GEMM received an unsupported output dtype."""

    output_dtype: torch.dtype

    def __str__(self) -> str:
        return (
            "backend='flashinfer' supports float16 and bfloat16 output, "
            f"got {self.output_dtype}."
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class FlashInferScaleLayoutError(ValueError):
    """An R128c4 scale tensor does not match its packed FP4 operand."""

    tensor_name: str
    actual_numel: int
    expected_shape: tuple[int, int]

    def __str__(self) -> str:
        expected_numel = self.expected_shape[0] * self.expected_shape[1]
        return (
            f"{self.tensor_name} has {self.actual_numel} scale bytes, "
            f"expected {expected_numel} for R128c4 shape "
            f"{self.expected_shape}."
        )


@dataclass(slots=True)  # noqa: MUTABLE_OK -- BaseException mutates traceback state.
class FlashInferInputShapeError(ValueError):
    """A packed FP4 operand violates FlashInfer's dense GEMM alignment."""

    k: int

    def __str__(self) -> str:
        return (
            "backend='flashinfer' requires K to be a multiple of 32, "
            f"got K={self.k}."
        )


def _r128c4_scale_view(
    scale: torch.Tensor,
    rows: int,
    k: int,
    tensor_name: str,
) -> torch.Tensor:
    """Expose a flat TRT-LLM R128c4 payload in FlashInfer's 2-D form."""
    padded_rows = ((rows + 127) // 128) * 128
    scale_columns = (k // 16 + 3) // 4 * 4
    expected_shape = (padded_rows, scale_columns)
    if scale.numel() != expected_shape[0] * expected_shape[1]:
        raise FlashInferScaleLayoutError(
            tensor_name=tensor_name,
            actual_numel=scale.numel(),
            expected_shape=expected_shape,
        )
    return scale.view(expected_shape)


def flashinfer_nvfp4_gemm(
    operands: Nvfp4GemmOperands,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run FlashInfer's dense NVFP4 GEMM with unshuffled 128x4 operands."""
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise FlashInferOutputDtypeError(output_dtype=output_dtype)

    try:
        from flashinfer import mm_fp4
    except ImportError as exc:
        raise FlashInferUnavailableError() from exc

    k = operands.act_fp4.shape[1] * 2
    if k % 32:
        raise FlashInferInputShapeError(k=k)
    act_sf = _r128c4_scale_view(
        operands.act_sf,
        rows=operands.act_fp4.shape[0],
        k=k,
        tensor_name="act_sf",
    )
    weight_sf = _r128c4_scale_view(
        operands.weight_sf,
        rows=operands.weight_fp4.shape[0],
        k=k,
        tensor_name="weight_sf",
    )
    out = mm_fp4(
        operands.act_fp4,
        operands.weight_fp4.T,
        act_sf,
        weight_sf.T,
        operands.alpha,
        out_dtype=output_dtype,
        block_size=16,
        use_8x4_sf_layout=False,
        backend="auto",
        use_nvfp4=True,
    )
    return out if bias is None else out + bias


__all__ = [
    "FlashInferInputShapeError",
    "FlashInferOutputDtypeError",
    "FlashInferScaleLayoutError",
    "FlashInferUnavailableError",
    "flashinfer_nvfp4_gemm",
]
