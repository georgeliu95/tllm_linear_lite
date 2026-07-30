"""Production runner for the SM120/SM121 CuTe DSL NVFP4 GEMM kernel."""

# noqa: SIZE_OK — one stateful JIT runner must co-locate compile caching and
# both launch ABIs so a compiled tactic cannot be paired with the wrong ABI.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .sm121_config import (
    DEFAULT_SM121_TACTICS,
    SM121_NVFP4_CROSS_ATTENTION_TACTIC,
    SM121_NVFP4_SMALL_M_TACTIC,
    Sm121Schedule,
    Sm121Tactic,
)


def _pad_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _required_scale_elements(rows: int, k: int) -> int:
    return _pad_up(rows, 128) * (k // 16)


def _nvfp4_weight_storage_bytes(n: int, k: int) -> int:
    packed_weight_bytes = n * k // 2
    block_scale_bytes = _pad_up(n, 128) * (k // 16)
    return packed_weight_bytes + block_scale_bytes


def _select_scheduler_swizzle_size(
    m: int,
    n: int,
    k: int,
    l2_cache_size_bytes: int,
) -> int:
    m_tiles = _pad_up(m, 128) // 128
    if m_tiles < 4:
        return 1
    if m_tiles < 8:
        return 8
    if (
        n == 5_120
        and k == 5_120
        and _nvfp4_weight_storage_bytes(n, k) <= l2_cache_size_bytes
    ):
        # Projection has exactly 40 N tiles. Swizzle 20 splits them into two
        # padding-free locality groups and wins across the full production
        # projection matrix.
        return 20
    if _nvfp4_weight_storage_bytes(n, k) > l2_cache_size_bytes:
        n_tiles = _pad_up(n, 128) // 128
        # FFN-up has 108 N tiles. Swizzle 8 pads that traversal to 112
        # tiles, while 18 partitions it into six exact locality groups.
        if n_tiles % 18 == 0:
            return 18
        return 8
    return 1


def _select_mainloop_unroll(
    m: int,
    n: int,
    k: int,
    l2_cache_size_bytes: int,
) -> int:
    del l2_cache_size_bytes
    if m == 512 and n == 5_120 and k == 5_120:
        return 20
    return 1


def _select_production_tactic(m: int, n: int, k: int) -> Sm121Tactic:
    if m == 512 and n == 5_120 and k == 5_120:
        return SM121_NVFP4_CROSS_ATTENTION_TACTIC
    m_tiles = _pad_up(m, 128) // 128
    if m_tiles <= 4 and n == 5_120 and k == 5_120:
        return SM121_NVFP4_SMALL_M_TACTIC
    return DEFAULT_SM121_TACTICS[0]


def _select_compiler_opt_level(
    n: int,
    k: int,
    l2_cache_size_bytes: int,
) -> int:
    del n, k, l2_cache_size_bytes
    return 3


class ScaleStorageError(ValueError):
    """Report an undersized NVFP4 block-scale buffer."""


def _sm_version() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


class Sm121NVFP4Runner:
    """JIT compile and launch the alpha-fused SM12x persistent kernel."""

    _kernel_cache: dict[
        tuple[
            Sm121Tactic,
            bool,
            int,
            int,
            int,
            int,
            int,
            int,
            int,
            int,
        ],
        Any,
    ] = {}

    def __init__(
        self,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> None:
        if output_dtype is not torch.bfloat16:
            raise ValueError("SM121 CuTe DSL NVFP4 requires bfloat16 output")
        sm = _sm_version()
        if sm not in (120, 121):
            raise ValueError(f"SM121 CuTe DSL NVFP4 requires SM120/121, got SM{sm}")

        import cutlass
        import cutlass.cute as cute

        from .kernels.sm121_blockscaled_gemm_pingpong import (
            Sm120BlockScaledGemmKernel as PingpongKernel,
        )
        from .kernels.sm121_blockscaled_gemm_cooperative import (
            Sm120BlockScaledGemmKernel as CooperativeKernel,
        )

        self._cutlass = cutlass
        self._cute = cute
        self._kernel_types = {
            Sm121Schedule.COOPERATIVE: CooperativeKernel,
            Sm121Schedule.PINGPONG: PingpongKernel,
        }
        self.output_dtype = output_dtype
        self.use_tvm_ffi = use_tvm_ffi
        self._hardware_info_by_device: dict[int, Any] = {}
        self._l2_cache_size_by_device: dict[int, int] = {}

    def get_valid_tactics(
        self,
        m: int,
        n: int,
        k: int,
    ) -> list[Sm121Tactic]:
        if min(m, n, k) <= 0:
            return []
        if k % 32 or n % 8:
            return []
        return [_select_production_tactic(m, n, k)]

    def run(
        self,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        alpha: torch.Tensor,
        tactic: Sm121Tactic | None = None,
    ) -> torch.Tensor:
        self._validate_inputs(act_fp4, weight_fp4, act_sf, weight_sf, alpha)
        m = act_fp4.shape[0]
        n = weight_fp4.shape[0]
        k = act_fp4.shape[1] * 2
        selected = tactic or _select_production_tactic(m, n, k)
        supported = (
            *DEFAULT_SM121_TACTICS,
            SM121_NVFP4_SMALL_M_TACTIC,
            SM121_NVFP4_CROSS_ATTENTION_TACTIC,
        )
        if selected not in supported:
            raise ValueError(f"Unsupported SM121 tactic: {selected}")

        output = torch.empty((m, n), dtype=self.output_dtype, device=act_fp4.device)
        self._run_into(
            act_fp4,
            weight_fp4,
            act_sf,
            weight_sf,
            output,
            alpha,
            selected,
        )
        return output

    def _run_into(
        self,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        output: torch.Tensor,
        alpha: torch.Tensor,
        tactic: Sm121Tactic,
    ) -> None:
        m = act_fp4.shape[0]
        n = weight_fp4.shape[0]
        k = act_fp4.shape[1] * 2
        sf_m = _pad_up(m, 128) // 128
        sf_n = _pad_up(n, 128) // 128
        sf_k = _pad_up(k // 16, 4) // 4
        compiled = self._get_or_compile(
            tactic,
            m,
            n,
            k,
            sf_m,
            sf_n,
            sf_k,
            act_fp4,
            weight_fp4,
            act_sf,
            weight_sf,
            output,
            alpha,
        )
        if self.use_tvm_ffi:
            compiled(
                act_fp4.data_ptr(),
                weight_fp4.data_ptr(),
                act_sf.data_ptr(),
                weight_sf.data_ptr(),
                output.data_ptr(),
                alpha,
            )
        else:
            self._launch_pointer_abi(
                compiled,
                m,
                n,
                k,
                sf_m,
                sf_n,
                sf_k,
                act_fp4,
                weight_fp4,
                act_sf,
                weight_sf,
                output,
                alpha,
            )

    def _get_or_compile(
        self,
        tactic: Sm121Tactic,
        m: int,
        n: int,
        k: int,
        sf_m: int,
        sf_n: int,
        sf_k: int,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        output: torch.Tensor,
        alpha: torch.Tensor,
    ) -> Any:
        cutlass = self._cutlass
        device = torch.cuda.current_device()
        hardware_info = self._hardware_info_by_device.get(device)
        if hardware_info is None:
            hardware_info = cutlass.utils.HardwareInfo(device)
            self._hardware_info_by_device[device] = hardware_info
        l2_cache_size_bytes = self._l2_cache_size_by_device.get(device)
        if l2_cache_size_bytes is None:
            l2_cache_size_bytes = hardware_info.get_l2_cache_size_in_bytes()
            self._l2_cache_size_by_device[device] = l2_cache_size_bytes
        scheduler_swizzle_size = _select_scheduler_swizzle_size(
            m,
            n,
            k,
            l2_cache_size_bytes,
        )
        mainloop_unroll = _select_mainloop_unroll(
            m,
            n,
            k,
            l2_cache_size_bytes,
        )
        compiler_opt_level = _select_compiler_opt_level(
            n,
            k,
            l2_cache_size_bytes,
        )
        cache_key = (
            tactic,
            self.use_tvm_ffi,
            device,
            l2_cache_size_bytes,
            scheduler_swizzle_size,
            mainloop_unroll,
            compiler_opt_level,
            m,
            n,
            k,
        )
        cached = self._kernel_cache.get(cache_key)
        if cached is not None:
            return cached

        cute = self._cute
        kernel_type = self._kernel_types[tactic.schedule]
        if tactic.schedule is Sm121Schedule.COOPERATIVE:
            kernel = kernel_type(
                cutlass.Float32,
                16,
                tactic.tile_shape_mnk,
                tactic.epi_tile,
                tactic.mainloop_stages,
                tactic.epilogue_stages,
                scheduler_swizzle_size,
                mainloop_unroll,
                tactic.use_full_grid_scheduler,
                tactic.persistent_grid_clusters,
            )
        else:
            kernel = kernel_type(
                cutlass.Float32,
                16,
                tactic.tile_shape_mnk,
                tactic.epi_tile,
            )
        pointers = self._make_pointers(
            act_fp4,
            weight_fp4,
            act_sf,
            weight_sf,
            output,
        )
        alpha_cute = cute.runtime.from_dlpack(alpha)
        max_active_clusters = hardware_info.get_max_active_clusters(1)
        if self.use_tvm_ffi:
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            options = (
                f"--opt-level {compiler_opt_level} --enable-tvm-ffi"
            )
        else:
            import cuda.bindings.driver as cuda

            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            options = f"--opt-level {compiler_opt_level}"

        compiled = cute.compile(
            kernel.wrapper,
            m,
            n,
            k,
            sf_m,
            sf_n,
            sf_k,
            *pointers,
            alpha_cute,
            max_active_clusters,
            stream,
            options=options,
        )
        self._kernel_cache[cache_key] = compiled
        return compiled

    def _make_pointers(
        self,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        output: torch.Tensor,
    ) -> tuple[Any, ...]:
        make_ptr = self._cute.runtime.make_ptr
        gmem = self._cute.AddressSpace.gmem
        return (
            make_ptr(self._cutlass.Float4E2M1FN, act_fp4.data_ptr(), gmem, 32),
            make_ptr(self._cutlass.Float4E2M1FN, weight_fp4.data_ptr(), gmem, 32),
            make_ptr(self._cutlass.Float8E4M3FN, act_sf.data_ptr(), gmem, 16),
            make_ptr(self._cutlass.Float8E4M3FN, weight_sf.data_ptr(), gmem, 16),
            make_ptr(self._cutlass.BFloat16, output.data_ptr(), gmem, 16),
        )

    def _launch_pointer_abi(
        self,
        compiled: Any,
        m: int,
        n: int,
        k: int,
        sf_m: int,
        sf_n: int,
        sf_k: int,
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        output: torch.Tensor,
        alpha: torch.Tensor,
    ) -> None:
        import cuda.bindings.driver as cuda

        compiled(
            *self._make_pointers(
                act_fp4,
                weight_fp4,
                act_sf,
                weight_sf,
                output,
            ),
            self._cute.runtime.from_dlpack(alpha),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    @staticmethod
    def _validate_inputs(
        act_fp4: torch.Tensor,
        weight_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        weight_sf: torch.Tensor,
        alpha: torch.Tensor,
    ) -> None:
        tensors: Sequence[torch.Tensor] = (
            act_fp4,
            weight_fp4,
            act_sf,
            weight_sf,
            alpha,
        )
        if any(not tensor.is_cuda for tensor in tensors):
            raise ValueError("SM121 CuTe DSL inputs must all be CUDA tensors")
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise ValueError("SM121 CuTe DSL inputs must all be contiguous")
        if act_fp4.dtype is not torch.uint8 or weight_fp4.dtype is not torch.uint8:
            raise ValueError("packed FP4 operands must use torch.uint8 storage")
        if alpha.dtype is not torch.float32 or alpha.numel() != 1:
            raise ValueError("alpha must be one float32 CUDA value")
        if act_fp4.shape[1] != weight_fp4.shape[1]:
            raise ValueError("activation and weight packed K dimensions must match")
        k = act_fp4.shape[1] * 2
        required_act_sf = _required_scale_elements(act_fp4.shape[0], k)
        required_weight_sf = _required_scale_elements(weight_fp4.shape[0], k)
        if act_sf.numel() < required_act_sf:
            raise ScaleStorageError(
                f"activation scale storage needs at least {required_act_sf} elements"
            )
        if weight_sf.numel() < required_weight_sf:
            raise ScaleStorageError(
                f"weight scale storage needs at least {required_weight_sf} elements"
            )
