"""Typed host-side errors for the fused SVDQuant NVFP4 runtime."""

from __future__ import annotations

from dataclasses import dataclass


class _SVDQuantNVFP4ValueError(ValueError):
    """Preserve the standard ValueError message in ``args``."""

    def __post_init__(self) -> None:
        ValueError.__init__(self, str(self))


@dataclass(frozen=True, slots=True)
class UnsupportedTwoCtaShapeError(_SVDQuantNVFP4ValueError):
    """An explicit 2-CTA request does not satisfy its shape contract."""

    tokens: int
    input_features: int
    output_features: int

    def __str__(self) -> str:
        ratio = self.output_features / self.input_features
        return (
            "use_2cta=True requires the wide-O 2-CTA preconditions "
            "(O/I>=8 and M%%256==0); "
            f"got M={self.tokens} I={self.input_features} "
            f"O={self.output_features} (O/I={ratio:.2f})."
        )


@dataclass(frozen=True, slots=True)
class InputFeatureAlignmentError(_SVDQuantNVFP4ValueError):
    """The main NVFP4 K loop cannot cover an input-feature tail."""

    input_features: int
    tile_size: int

    def __str__(self) -> str:
        return (
            "svdquant-nvfp4: I (contraction) must be a multiple of "
            f"{self.tile_size}, got I={self.input_features}; "
            "the NVFP4 main K-loop has no K-tail predication "
            "(only the M-tail is handled)."
        )


@dataclass(frozen=True, slots=True)
class OutputFeatureAlignmentError(_SVDQuantNVFP4ValueError):
    """The fused main cannot cover an output-feature tail."""

    output_features: int
    tile_size: int

    def __str__(self) -> str:
        return (
            "svdquant-nvfp4: O (output) must be a multiple of "
            f"{self.tile_size}, got O={self.output_features}; "
            "an O-tail needs operand padding (out of scope) -- "
            "only the M-tail is handled."
        )


@dataclass(frozen=True, slots=True)
class UnsupportedRankError(_SVDQuantNVFP4ValueError):
    """The low-rank MMA depth is outside the validated set."""

    rank: int
    supported_ranks: tuple[int, ...]

    def __str__(self) -> str:
        return (
            "svdquant-nvfp4: rank r must be one of "
            f"{self.supported_ranks}, got r={self.rank} "
            "(r=0 disables the low-rank branch upstream)."
        )


@dataclass(frozen=True, slots=True)
class ActivationShapeError(_SVDQuantNVFP4ValueError):
    """An activation does not match the prepared CUDA state."""

    expected_shape: tuple[int, int]
    actual_shape: tuple[int, ...]
    device: str

    def __str__(self) -> str:
        tokens, input_features = self.expected_shape
        return (
            "mm_fp4_svdquant: activation must be a CUDA "
            f"[{tokens}, {input_features}] tensor, "
            f"got {self.actual_shape} on {self.device} "
            "(caller reshapes to [M, I] first)"
        )
