"""CuTe DSL tactic contracts for SM121 NVFP4 GEMM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Sm121Schedule(str, Enum):
    """CuTe DSL persistent mainloop schedule."""

    COOPERATIVE = "cooperative"
    PINGPONG = "pingpong"


@dataclass(frozen=True, slots=True)
class Sm121Tactic:
    """Compile-time tile configuration for an SM121 CuTe DSL kernel."""

    tile_shape_mnk: tuple[int, int, int]
    epi_tile: tuple[int, int]
    schedule: Sm121Schedule = Sm121Schedule.COOPERATIVE
    mainloop_stages: int | None = None
    epilogue_stages: int | None = None
    use_full_grid_scheduler: bool = False
    persistent_grid_clusters: int | None = None

    def __post_init__(self) -> None:
        tile_m, tile_n, tile_k = self.tile_shape_mnk
        epi_m, epi_n = self.epi_tile
        if tile_m % 128 or tile_n % 128 or tile_k % 64:
            raise ValueError(
                "SM121 tiles require M/N multiples of 128 and "
                "K a multiple of 64"
            )
        if epi_m <= 0 or epi_n <= 0 or tile_m % epi_m or tile_n % epi_n:
            raise ValueError("epilogue tile must divide the CTA M/N tile")
        if epi_m % 32 or epi_n % 32:
            raise ValueError("epilogue tile dimensions must be multiples of 32")
        if self.mainloop_stages is not None and self.mainloop_stages < 2:
            raise ValueError("mainloop_stages must be at least 2")
        if self.epilogue_stages is not None and self.epilogue_stages < 1:
            raise ValueError("epilogue_stages must be positive")
        if (
            self.persistent_grid_clusters is not None
            and self.persistent_grid_clusters < 1
        ):
            raise ValueError("persistent_grid_clusters must be positive")
        if (
            self.persistent_grid_clusters is not None
            and self.use_full_grid_scheduler
        ):
            raise ValueError(
                "persistent_grid_clusters is incompatible with "
                "use_full_grid_scheduler"
            )


SM121_NVFP4_TACTIC = Sm121Tactic(
    (128, 128, 128),
    (64, 64),
    schedule=Sm121Schedule.COOPERATIVE,
    mainloop_stages=5,
    epilogue_stages=1,
)

SM121_NVFP4_SMALL_M_TACTIC = Sm121Tactic(
    (128, 128, 128),
    (64, 64),
    schedule=Sm121Schedule.COOPERATIVE,
    mainloop_stages=4,
    epilogue_stages=2,
)

SM121_NVFP4_CROSS_ATTENTION_TACTIC = Sm121Tactic(
    (128, 128, 128),
    (64, 64),
    schedule=Sm121Schedule.COOPERATIVE,
    mainloop_stages=4,
    epilogue_stages=2,
    persistent_grid_clusters=40,
)

DEFAULT_SM121_TACTICS: tuple[Sm121Tactic, ...] = (
    SM121_NVFP4_TACTIC,
)
