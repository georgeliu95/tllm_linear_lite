#!/usr/bin/env python3
"""
NVFP4 staging helpers plus a GPU/oracle correctness ladder for fused SVDQuant.

Drives a tcgen05 NVFP4 block-scaled GEMM in TRUE-NVFP4 mode — E2M1 4-bit elements with
per-block-of-16 E4M3 block scales times a per-tensor FP32 global scale — so the GPU result
reproduces reference_svdquant_nvfp4.native_nvfp4(X, R). The block-scaled MMA computes
    C_block[m,n] = sum_k (Aval[m,k] * sf_a[m, k//16]) * (Bval[n,k] * sf_b[n, k//16])
and the per-tensor global scale is folded back as a single scalar:
    native_nvfp4(X, R) == (global_scale_x * global_scale_w) * C_block.
So injecting the oracle's own (E2M1 values, E4M3 block scales) and recovering the global
scale validates the two-level scale-factor layout — the #1 bug source for this kernel.

The SM100 block-scaled GEMM kernel + the SF MMA-layout converter are vendored into this
workspace (kernels/blockscaled_gemm_sm100.py; public cutlass.cute only — no private/internal
modules, no DKG-source-tree runtime dependency) so this program runs standalone on the public
wheel. Run on GB200 inside the CuteDSL venv:
    PYFILE=kernels/nvfp4_gemm.py bash experiments/dkg/launch.sh py        # default ladder
    (CLI: --validate M I O  |  --time M I O variant)
"""
import os
import sys
import argparse

import torch
import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
from cutlass.cute.runtime import from_dlpack

# --- vendored, public-wheel-only SM100 block-scaled GEMM kernel (see kernels/VENDORED.md) ---
# No dependency on the DKG source tree at runtime; uses only public cutlass.cute / cutlass.torch.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from . import blockscaled_gemm_sm100 as _base  # noqa: E402

BlockScaledGemm = _base.Sm100BlockScaledDenseGemmKernel
_cvt_sf_to_mma = _base.cvt_sf_MKL_to_M32x4xrm_K4xrk_L

# --- the numeric oracle (harness/parity ONLY; the runtime operand builders above never use `ref`) ---
# Tolerant import so a byte-identical copy of this file imports cleanly as the flashinfer mirror, where
# the in-repo reference oracle is absent. In-repo the import always succeeds, so behavior is unchanged;
# under flashinfer `ref` is None and only the (uncalled) harness/parity helpers would notice.
_REF = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
if _REF not in sys.path:
    sys.path.insert(0, _REF)
try:
    import reference_svdquant_nvfp4 as ref  # noqa: E402
except ImportError:  # deployed as the flashinfer mirror — runtime path never references `ref`
    ref = None

ELEM_DTYPE = cutlass.Float4E2M1FN     # E2M1 4-bit elements
SF_DTYPE = cutlass.Float8E4M3FN       # E4M3 block scales (NOT the E8M0/MX default)
SF_VEC = 16                            # block size
_ATOM_M = (32, 4)
_ATOM_K = 4


def _ceil_div(a, b):
    return (a + b - 1) // b


def _make_sf_mma_tensor(values_2d, mn, k):
    """Build the swizzled MMA-layout E4M3 scale-factor cute tensor.

    values_2d[mn, sf_k] (optional) are the per-block E4M3 scales to inject; when None the
    scratch keeps random values (for data-independent timing). Mirrors the example's
    scale-factor construction so the M(32x4)xK(4) MMA layout is exactly what the kernel reads.
    """
    l = 1
    sf_k = _ceil_div(k, SF_VEC)
    ref_shape = (l, mn, sf_k)
    mma_shape = (
        l,
        _ceil_div(mn, _ATOM_M[0] * _ATOM_M[1]),
        _ceil_div(sf_k, _ATOM_K),
        _ATOM_M[0],
        _ATOM_M[1],
        _ATOM_K,
    )
    ref_cpu = cutlass_torch.create_and_permute_torch_tensor(
        ref_shape, torch.float32, permute_order=(1, 2, 0),
        init_type=cutlass_torch.TensorInitType.RANDOM,
        init_config=cutlass_torch.RandomInitConfig(min_val=1, max_val=3),
    )  # shape (mn, sf_k, l)
    if values_2d is not None:
        ref_cpu[:, :, 0] = values_2d.to(torch.float32)
    mma_cpu = cutlass_torch.create_and_permute_torch_tensor(
        mma_shape, torch.float32, permute_order=(3, 4, 1, 5, 2, 0),
        init_type=cutlass_torch.TensorInitType.RANDOM,
        init_config=cutlass_torch.RandomInitConfig(min_val=0, max_val=1),
    )
    _cvt_sf_to_mma(from_dlpack(ref_cpu), from_dlpack(mma_cpu))  # ref MKL -> MMA swizzle
    mma_cuda = mma_cpu.cuda()
    cute_tensor, cute_torch = cutlass_torch.cute_tensor_like(
        mma_cpu, SF_DTYPE, is_dynamic_layout=True, assumed_align=16
    )
    cute_tensor = cutlass_torch.convert_cute_tensor(
        mma_cuda, cute_tensor, SF_DTYPE, is_dynamic_layout=True
    )
    return cute_tensor, cute_torch


def _fp4_from_packed(mode0, k, packed_2d):
    """A (m,k,l) or B (n,k,l) Float4E2M1FN cute tensor built directly from the raw packed NVFP4
    bytes (2 E2M1 nibbles/byte, K fastest) — no f32 round-trip, no dequantized float. The kernel
    stores fp4 packed 2/byte, all mode0*k elements row-major into the first mode0*k/2 contiguous
    storage bytes of the int8 staging buffer (verified byte-identical to the f32->FP4 path by
    probe_fp4_encoding). packed_2d: uint8 [mode0, k//2] from pack_nvfp4 / pack_with_gscale."""
    l = 1
    ref0 = cutlass_torch.matrix(l, mode0, k, False, cutlass.Float32)  # (mode0,k,l) k-major strides
    buf = torch.empty_like(ref0, dtype=torch.int8, device="cuda")     # storage offset i*k+j
    buf.zero_()
    flat = buf.as_strided((mode0 * k,), (1,))                         # linear view of storage
    flat[: mode0 * k // 2] = packed_2d.reshape(-1).to(torch.int8).cuda()
    t = from_dlpack(buf, assumed_align=16)
    t.element_type = ELEM_DTYPE
    t = t.mark_layout_dynamic(leading_dim=cutlass_torch.get_leading_dim(buf))
    t.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=32)
    return t, buf


def _build_gemm_tensors(m, n, k, a_vals, b_vals, sfa_vals, sfb_vals, c_dtype,
                        a_packed=None, b_packed=None):
    """Create A/B/SFA/SFB/C cute tensors. *_vals (E2M1 grid values / E4M3 scales) are injected;
    None keeps random data for timing. a_packed/b_packed (uint8 [mode0,k//2]) feed A/B from the raw
    packed NVFP4 bytes with no f32 convert. NVFP4 requires A,B k-major; C n-major.

    A raw-packed A/B tensor is a DLPack view that does NOT own its int8 staging buffer's storage, so each
    such buffer is collected into `raw_backing` and returned for the caller to hold alive through
    compile + launch + sync (cf. Kernel B keeping its `_fp4_from_packed` buffer in the row ctx)."""
    l = 1
    c_ref = cutlass_torch.matrix(l, m, n, False, c_dtype)          # (m,n,l) n-major
    raw_backing = []                                               # raw-packed staging buffers to keep alive

    if a_packed is not None:
        a_tensor, a_buf = _fp4_from_packed(m, k, a_packed)         # raw packed Xq, no f32 convert
        raw_backing.append(a_buf)                                  # DLPack view -> pin its storage alive
    else:
        a_ref = cutlass_torch.matrix(l, m, k, False, cutlass.Float32)  # (m,k,l) k-major
        if a_vals is not None:
            a_ref[:, :, 0] = a_vals.to(torch.float32)
        a_tensor, _ = cutlass_torch.cute_tensor_like(a_ref, ELEM_DTYPE, True, 16)
        a_tensor.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=32)

    if b_packed is not None:
        b_tensor, b_buf = _fp4_from_packed(n, k, b_packed)         # raw packed Rq, no f32 convert
        raw_backing.append(b_buf)                                  # DLPack view -> pin its storage alive
    else:
        b_ref = cutlass_torch.matrix(l, n, k, False, cutlass.Float32)  # (n,k,l) k-major
        if b_vals is not None:
            b_ref[:, :, 0] = b_vals.to(torch.float32)
        b_tensor, _ = cutlass_torch.cute_tensor_like(b_ref, ELEM_DTYPE, True, 16)
        b_tensor.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=32)

    c_tensor, c_torch = cutlass_torch.cute_tensor_like(c_ref, c_dtype, True, 16)
    c_tensor.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=16)

    sfa_tensor, _ = _make_sf_mma_tensor(sfa_vals, m, k)
    sfb_tensor, _ = _make_sf_mma_tensor(sfb_vals, n, k)
    return a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, c_torch, raw_backing


def _compile(m, n, k, a_vals, b_vals, sfa_vals, sfb_vals, c_dtype, mma_tiler_mn, cluster_shape_mn,
             a_packed=None, b_packed=None):
    tensors = _build_gemm_tensors(m, n, k, a_vals, b_vals, sfa_vals, sfb_vals, c_dtype,
                                  a_packed=a_packed, b_packed=b_packed)
    a_t, b_t, sfa_t, sfb_t, c_t, c_torch, raw_backing = tensors
    gemm = BlockScaledGemm(SF_VEC, mma_tiler_mn, cluster_shape_mn)
    stream = cutlass_torch.default_stream()
    compiled = cute.compile(gemm, a_t, b_t, sfa_t, sfb_t, c_t, stream)
    # raw_backing pins the raw-packed A/B DLPack staging buffers; the caller MUST hold it alive until after
    # the launch + sync, or the packed A/B operands can reference freed/reused memory.
    return compiled, (a_t, b_t, sfa_t, sfb_t, c_t), c_torch, stream, raw_backing


def _gemm_block(M, O, I, a_vals, b_vals, sf_x, sf_w, a_packed=None, b_packed=None,
                mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1), on_device=False):
    """Run the block-scaled GEMM (Float32 C) and return C_block [M,O] f32 (no global scale).
    on_device=True keeps the result on CUDA (for the GPU-resident forward); else copies to CPU."""
    compiled, packed, c_torch, stream, raw_backing = _compile(
        M, O, I, a_vals, b_vals, sf_x, sf_w, cutlass.Float32, mma_tiler_mn, cluster_shape_mn,
        a_packed=a_packed, b_packed=b_packed)
    compiled(*packed, stream)            # raw_backing stays referenced across the launch + sync below: it
    torch.cuda.synchronize()             # pins the raw-packed A/B staging storage (safe to free after sync)
    out = c_torch[:, :, 0].float()        # CUDA f32 [M,O]
    return out if on_device else out.cpu()


def _compare(label, oracle, c_block, gscale_x, gscale_w, sqnr_floor=40.0, expect_pass=True):
    """Fold the global scale onto C_block and compare to the oracle. Returns whether the rung
    behaved as expected (a negative rung is 'ok' when it FAILS the SQNR floor)."""
    recon = c_block * (gscale_x * gscale_w)
    max_abs = (recon - oracle).abs().max().item()
    rel = max_abs / oracle.abs().max().clamp_min(1e-30).item()
    sqnr = ref.sqnr_db(oracle, recon)
    passed = sqnr >= sqnr_floor
    ok = (passed == expect_pass)
    note = "" if ok else "   <-- UNEXPECTED"
    print(f"[{label}] max|Δ|={max_abs:.3e} rel={rel:.2e} SQNR={sqnr:7.2f} dB -> "
          f"{'PASS' if passed else 'FAIL'} (want {'pass' if expect_pass else 'fail'}){note}")
    return ok


def validate_native_nvfp4(M, I, O, seed=0, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1),
                          sqnr_floor=40.0):
    """Value path: GPU native NVFP4 GEMM (E4M3 + per-tensor global scale) vs oracle native_nvfp4(X,R)."""
    # R = W (zero-LoRA layer) -> no SVD needed; native parity is independent of the LoRA split.
    X, W, R, _, _ = ref.make_svdquant_layer(M, I, O, 32, seed=seed, zero_lora=True)
    oracle = ref.native_nvfp4(X, R)                                   # [M,O] f32
    a_vals, sf_x, gscale_x = ref.nvfp4_value_parts(X)                 # X[M,I]
    b_vals, sf_w, gscale_w = ref.nvfp4_value_parts(R)                 # R[O,I]
    c_block = _gemm_block(M, O, I, a_vals, b_vals, sf_x, sf_w,
                          mma_tiler_mn=mma_tiler_mn, cluster_shape_mn=cluster_shape_mn)
    ok = _compare(f"value  {M}x{I}x{O}", oracle, c_block, gscale_x, gscale_w, sqnr_floor, True)
    return {"ok": ok}


def validate_raw_packed_r(M, I, O, seed=0, corrupt=None, sqnr_floor=40.0):
    """Feed R as the raw packed NVFP4 export (Rq bytes from pack_nvfp4), not a dequantized float.
    corrupt: None (positive), 'swap_nibbles' or 'transpose' (negatives that must break parity)."""
    X, W, R, _, _ = ref.make_svdquant_layer(M, I, O, 32, seed=seed, zero_lora=True)
    oracle = ref.native_nvfp4(X, R)                                  # parity target uses the true R
    a_vals, sf_x, gscale_x = ref.nvfp4_value_parts(X)
    r_fed = R.t().contiguous() if corrupt == "transpose" else R      # wrong Rᵀ/K-major convention
    Rq, sf_w_bytes, gscale_w = ref.pack_nvfp4(r_fed)                  # the raw packed export
    sf_w = sf_w_bytes.view(torch.float8_e4m3fn).float().cpu()         # host-stage the SF (uniform with _main_nvfp4_bf16; R is CPU here so this is a no-op, but keeps the contract explicit)
    if corrupt == "swap_nibbles":
        Rq = (((Rq & 0xF) << 4) | ((Rq >> 4) & 0xF)).to(torch.uint8)  # swap hi/lo -> wrong nibble order
    expect = corrupt is None
    label = f"raw-R  {M}x{I}x{O}" + (f" [{corrupt}]" if corrupt else "")
    c_block = _gemm_block(M, O, I, a_vals, None, sf_x, sf_w, b_packed=Rq.cuda())
    return _compare(label, oracle, c_block, gscale_x, gscale_w, sqnr_floor, expect)


def validate_online_x(M, I, O, seed=0, gscale_factor=1.0, sqnr_floor=40.0):
    """Online-quantize X **on device** against a PROVIDED gscale_x (static) → raw packed Xq + E4M3
    sf_x, feed the packed A bytes (no f32 round-trip), then GEMM vs oracle. The provided gscale_x is
    what the epilogue folds. gscale_factor!=1 is the negative: sf_x is computed against a wrong global
    scale while the (correct) provided gscale_x is still folded, so every block is mis-scaled."""
    X, W, R, _, _ = ref.make_svdquant_layer(M, I, O, 32, seed=seed, zero_lora=True)
    oracle = ref.native_nvfp4(X, R)
    b_vals, sf_w, gscale_w = ref.nvfp4_value_parts(R)
    gscale_x = (X.abs().amax() / (ref.FP4_E2M1_MAX * ref.E4M3_MAX)).item()   # provided/calibrated
    Xq, sf_x_bytes = ref.pack_with_gscale(X.cuda(), gscale_x * gscale_factor)  # device-side quant+pack
    sf_x = sf_x_bytes.view(torch.float8_e4m3fn).float().cpu()
    expect = (gscale_factor == 1.0)
    label = f"online-X {M}x{I}x{O}" + ("" if expect else f" [sf gscale x{gscale_factor:g}]")
    c_block = _gemm_block(M, O, I, None, b_vals, sf_x, sf_w, a_packed=Xq)     # packed Xq as A
    return _compare(label, oracle, c_block, gscale_x, gscale_w, sqnr_floor, expect)  # fold provided scale


def _main_nvfp4_bf16(X, R, gscale_x):
    """Native NVFP4 main GEMM on packed Xq/Rq with the per-tensor global scale folded -> bf16 [M,O]
    **on CUDA**. X is online-quantized on device against the provided gscale_x; R is prepacked offline."""
    M, I = X.shape
    O = R.shape[0]
    Xq, sf_x_bytes = ref.pack_with_gscale(X.cuda(), gscale_x)        # online quant (device), packed Xq
    sf_x = sf_x_bytes.view(torch.float8_e4m3fn).float().cpu()        # SF staging is built CPU->CUDA
    Rq, sf_w_bytes, gscale_w = ref.pack_nvfp4(R)                     # prepacked weights
    sf_w = sf_w_bytes.view(torch.float8_e4m3fn).float().cpu()        # mirror sf_x: host-stage before the CPU SF swizzle
    c_block = _gemm_block(M, O, I, None, None, sf_x, sf_w, a_packed=Xq, b_packed=Rq, on_device=True)
    return (c_block * (gscale_x * gscale_w)).to(torch.bfloat16)      # CUDA bf16 [M,O]


def svdquant_forward_gpu(X, R, L1, L2, gscale_x):
    """Unfused GPU SVDQuant forward: native NVFP4 main + bf16 low-rank down/up + add -> bf16 Y.
    The low-rank matmuls (D = X@L2ᵀ, U = D@L1ᵀ), the add, and the main NVFP4 output are all on
    CUDA. NOT yet fully device-resident: the block scale-factor staging still round-trips through
    the host (see _main_nvfp4_bf16 / _make_sf_mma_tensor) — the fused activation quantizer makes
    the scale-factor path device-side later. D and U are bf16 (the unfused baseline; the
    heterogeneous dual-TMEM fusion is a later step). Returns a CUDA tensor."""
    main = _main_nvfp4_bf16(X, R, gscale_x)                          # CUDA bf16 [M,O]
    Xb = X.to(device="cuda", dtype=torch.bfloat16)
    L2t = L2.t().to(device="cuda", dtype=torch.bfloat16)
    L1t = L1.t().to(device="cuda", dtype=torch.bfloat16)
    D = Xb @ L2t                                                    # CUDA bf16 [M,r] (down)
    U = D @ L1t                                                     # CUDA bf16 [M,O] (up)
    return (main + U).to(torch.bfloat16)                            # CUDA bf16


def _provided_gscale_x(X):
    return (X.abs().amax() / (ref.FP4_E2M1_MAX * ref.E4M3_MAX)).item()


def _fast_lora_layer(M, I, O, r, seed=0):
    """A representative SVDQuant layer built **on CUDA without a CPU SVD** (for the GPU SQNR
    fidelity test): X with outlier channels, residual R, random low-rank L1/L2. Fidelity of the
    fused bf16 path vs the fp32 reference is independent of whether L1/L2 are the true SVD."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    X = torch.randn(M, I, generator=g, device="cuda")
    W = torch.randn(O, I, generator=g, device="cuda") / (I ** 0.5)
    oc = torch.randperm(I, generator=g, device="cuda")[: max(1, I // 64)]
    X[:, oc] *= 20.0
    W[:, oc] *= 20.0
    L1 = torch.randn(O, r, generator=g, device="cuda") / (r ** 0.5)
    L2 = torch.randn(r, I, generator=g, device="cuda") / (I ** 0.5)
    return X, W, (W - L1 @ L2), L1, L2


def validate_zero_lora_bitmatch(M, I, O, rank, seed=0):
    """Zero-LoRA exactness: with L1=L2=0 the fused path reproduces the kernel's own native main
    bit-exactly (deterministic schedule, no split-K/atomics for these shapes -> max|Δ| must be 0)."""
    X, W, R, L1, L2 = ref.make_svdquant_layer(M, I, O, rank, seed=seed, zero_lora=True)
    gx = _provided_gscale_x(X)
    native = _main_nvfp4_bf16(X, R, gx)                              # native main only
    fused = svdquant_forward_gpu(X, R, L1, L2, gx)                  # main + (X@0)@0 == main
    delta = (fused.float() - native.float()).abs().max().item()
    ok = (delta == 0.0)
    print(f"[zero-LoRA {M}x{I}x{O} r{rank}] max|fused-native| = {delta:.3e} -> "
          f"{'PASS (bit-exact)' if ok else 'FAIL'}")
    return ok


def validate_lora_sqnr(M, I, O, rank, seed=0, sqnr_floor=40.0):
    """Nonzero-LoRA fidelity: SQNR(fused bf16, fp32 reference svdquant_forward) >= 40 dB. The fp32
    reference and the fused path both run on GPU (no prohibitive CPU matmuls); a representative
    low-rank layer is used so no CPU SVD is needed."""
    X, W, R, L1, L2 = _fast_lora_layer(M, I, O, rank, seed=seed)     # CUDA tensors
    y_ref, _, _ = ref.svdquant_forward(X, R, L1, L2)                 # fp32 reference, on GPU
    gx = _provided_gscale_x(X)
    fused = svdquant_forward_gpu(X, R, L1, L2, gx).float()           # GPU bf16 -> f32 for SQNR
    sqnr = ref.sqnr_db(y_ref, fused)
    ok = sqnr >= sqnr_floor
    print(f"[nonzero-LoRA {M}x{I}x{O} r{rank}] SQNR(fused bf16, reference) = {sqnr:.2f} dB -> "
          f"{'PASS' if ok else 'FAIL'} (floor {sqnr_floor:.0f} dB)")
    return ok


def probe_fp4_bytes():
    """Verbose byte-level dump of the FP4 storage so the raw-code path can match it exactly."""
    n, k = 2, 32
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    row = grid + [-g for g in grid[1:]] + [0.0]          # 16 distinct E2M1 values
    vals = torch.zeros(n, k, dtype=torch.float32)
    vals[0, :16] = torch.tensor(row)
    vals[1, :16] = torch.tensor(row)
    codes = ref.e2m1_code(vals)                          # my encoding
    qpacked, _, _ = ref.pack_nvfp4(vals)                 # my 2-nibbles/byte packing
    l = 1
    b_ref = cutlass_torch.matrix(l, n, k, False, cutlass.Float32)
    b_ref[:, :, 0] = vals
    _, buf_val = cutlass_torch.cute_tensor_like(b_ref, ELEM_DTYPE, True, 16)
    torch.cuda.synchronize()
    bv = buf_val[:, :, 0].cpu().view(torch.uint8)        # [n,k] bytes
    print(f"[probe-bytes] buf_val shape={tuple(buf_val.shape)} numel={buf_val.numel()} (k={k})")
    print(f"[probe-bytes] vals[0,:16] = {[round(v,1) for v in vals[0,:16].tolist()]}")
    print(f"[probe-bytes] my codes[0,:16] = {codes[0,:16].tolist()}")
    print(f"[probe-bytes] my packed[0]    = {qpacked[0].tolist()}")
    print(f"[probe-bytes] buf_val[0] ({bv.shape[-1]} bytes) = {bv[0].tolist()}")
    print(f"[probe-bytes] buf_val[1] = {bv[1].tolist()}")


def probe_fp4_encoding(seed=0):
    """Confirm the raw-packed B operand is byte-identical (in the packed storage region) to the
    f32->FP4 value path, so the raw path really exercises the kernel's FP4 storage."""
    n, k = 128, 256
    _, _, R, _, _ = ref.make_svdquant_layer(8, k, n, 32, seed=seed, zero_lora=True)  # R[n,k]
    vals, _, _ = ref.nvfp4_value_parts(R)
    Rq, _, _ = ref.pack_nvfp4(R)
    l = 1
    b_ref = cutlass_torch.matrix(l, n, k, False, cutlass.Float32)
    b_ref[:, :, 0] = vals
    _, buf_val = cutlass_torch.cute_tensor_like(b_ref, ELEM_DTYPE, True, 16)  # convert path buffer
    _, buf_raw = _fp4_from_packed(n, k, Rq.cuda())                            # raw-packed path buffer
    torch.cuda.synchronize()                                                  # convert is async
    half = n * k // 2                                                         # packed region only
    a = buf_val.as_strided((n * k,), (1,))[:half].cpu()
    b = buf_raw.as_strided((n * k,), (1,))[:half].cpu()
    same = torch.equal(a, b)
    print(f"[probe] FP4 packed storage (first {half} bytes): value-path vs raw-packed -> "
          f"{'IDENTICAL' if same else 'DIFFER'}")
    return same


FUSED_LEVEL = "unfused_lora"   # native main NVFP4 GEMM + separate bf16 down/up + add (the unfused baseline)

# In-process compiled-GEMM cache keyed on (M, O, I, c_dtype, tiler, cluster). The main NVFP4 GEMM is
# data-independent, so one compile per shape is reused across ranks/variants and across sweep rows —
# turning the full latency sweep's ~120 timings into ~30 JIT compiles in a single live process
# (vs the old subprocess-per-row sweep that re-JIT-compiled every row).
_GEMM_CACHE = {}


def _compile_cached(M, I, O, c_dtype, mma_tiler_mn, cluster_shape_mn):
    key = (M, O, I, str(c_dtype), mma_tiler_mn, cluster_shape_mn)
    if key not in _GEMM_CACHE:
        # The cached path always passes None packed -> raw_backing is empty; drop it and cache the SAME
        # 4-tuple so every cached consumer (time_native_nvfp4 etc.) stays byte-identical.
        compiled, packed, c_torch, stream, _ = _compile(M, O, I, None, None, None, None, c_dtype,
                                                         mma_tiler_mn, cluster_shape_mn)
        _GEMM_CACHE[key] = (compiled, packed, c_torch, stream)
    return _GEMM_CACHE[key]


def time_native_nvfp4(M, I, O, rank, variant, warmup=10, iters=50,
                      c_dtype=cutlass.BFloat16, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1)):
    """JIT-excluded median timing. Both variants include the activation NVFP4 quantization (the
    native and fused timings run the same quant, so the overhead isolates the low-rank branch):
      native = quant(X) + main NVFP4 GEMM;
      fused  = quant(X) + main NVFP4 GEMM + bf16 down (X@L2ᵀ) + bf16 up (D@L1ᵀ) + add.
    The quant here is the torch device quantizer (a stand-in for the fused Kernel A). Timing is
    data-independent, so random operands are used."""
    compiled, packed, c_torch, stream = _compile_cached(M, I, O, c_dtype, mma_tiler_mn, cluster_shape_mn)
    a_t, b_t, sfa_t, sfb_t, c_t = packed
    fused = (variant == "fused")
    Xsrc = torch.randn(M, I, device="cuda")                               # activation (quantized in both)
    gx = (Xsrc.abs().amax() / (ref.FP4_E2M1_MAX * ref.E4M3_MAX)).item()
    if fused:
        Xb = Xsrc.to(torch.bfloat16)
        L2t = torch.randn(I, rank, dtype=torch.bfloat16, device="cuda")    # L2ᵀ
        L1t = torch.randn(rank, O, dtype=torch.bfloat16, device="cuda")    # L1ᵀ
        c_bf = c_torch[:, :, 0]                                            # [M,O] bf16 main output

    def _one():
        ref.pack_with_gscale(Xsrc, gx)            # activation NVFP4 quant — in native AND fused (same denom)
        compiled(a_t, b_t, sfa_t, sfb_t, c_t, stream)
        if fused:
            d = Xb @ L2t            # down -> [M,r]
            u = d @ L1t             # up   -> [M,O]
            torch.add(c_bf, u)      # add-combine (result unused; just for honest timing)

    for _ in range(warmup):
        _one()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _one()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0)   # ms -> us
    samples.sort()
    us = samples[len(samples) // 2]
    tflops = (2.0 * M * I * O) / (us * 1e-6) / 1e12
    return us, tflops


def validate_all():
    """Full strict ladder: value path (oracle parity), raw-packed R consumption + negatives,
    online-X quantization given a provided global scale + negative, and the FP4-encoding probe.
    Returns True iff every rung behaved as expected (positives pass, negatives fail)."""
    rungs = []
    print("=== probe: FP4 storage encoding (raw codes must match the f32->FP4 value path) ===")
    rungs.append(probe_fp4_encoding())
    print("\n=== value path: GPU block-scaled GEMM x global vs oracle native_nvfp4 ===")
    rungs.append(validate_native_nvfp4(512, 256, 256)["ok"])
    rungs.append(validate_native_nvfp4(4608, 24576, 6144)["ok"])      # single_linear2
    print("\n=== raw-packed R: consume Rq nibbles directly (not a dequantized float) + negatives ===")
    rungs.append(validate_raw_packed_r(512, 4096, 512))
    rungs.append(validate_raw_packed_r(512, 4096, 512, corrupt="swap_nibbles"))
    rungs.append(validate_raw_packed_r(256, 256, 256, corrupt="transpose"))
    print("\n=== online-X: quantize X with a provided gscale_x + wrong-gscale negative ===")
    rungs.append(validate_online_x(512, 4096, 512))
    rungs.append(validate_online_x(512, 4096, 512, gscale_factor=2.0))
    ok = all(rungs)
    print(f"\n[validate-all] {sum(rungs)}/{len(rungs)} rungs behaved as expected -> "
          f"{'OK ✅' if ok else 'FAILED ❌'}")
    return ok


# the two dominant single-stream FLUX.2 shapes — used by the small in-process latency table: (name, M, I, O)
_DOMINANT = [("single_linear1", 4608, 6144, 55296), ("single_linear2", 4608, 24576, 6144)]


def _flux_shapes():
    """All six FLUX.2 shapes from bench/problem_sizes.yaml as (name, M, I, O). The SVDQuant
    low-rank factors are external preprocessing — this loop never runs an SVD; it feeds
    representative/precomputed R/L1/L2 per shape."""
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(_HERE), "bench", "problem_sizes.yaml")))
    return [(s["name"], s["M"], s["I"], s["O"]) for s in cfg["shapes"]]


def validate_lora_coverage():
    """Zero-LoRA bit-match + nonzero-LoRA SQNR on ALL SIX FLUX.2 shapes at ranks 32 AND 64 (the
    full coverage, not just the dominant pair). Any failing (shape, rank) row fails the whole
    check, so validate.sh exits nonzero — no silent skip. R/L1/L2 are precomputed/representative
    (the SVD decomposition is external preprocessing, never run here)."""
    shapes = _flux_shapes()
    rungs = []
    print(f"=== zero-LoRA bit-match: fused(L1=L2=0) == native main, max|Δ| must be 0 "
          f"({len(shapes)} shapes x ranks 32,64) ===")
    for name, M, I, O in shapes:
        for r in (32, 64):
            print(f"  {name:<15}", end="")
            rungs.append(validate_zero_lora_bitmatch(M, I, O, r))
    print(f"\n=== nonzero-LoRA SQNR: SQNR(fused bf16, fp32 reference) >= 40 dB "
          f"({len(shapes)} shapes x ranks 32,64) ===")
    for name, M, I, O in shapes:
        for r in (32, 64):
            print(f"  {name:<15}", end="")
            rungs.append(validate_lora_sqnr(M, I, O, r))
    ok = all(rungs)
    print(f"\n[validate-lora] {sum(rungs)}/{len(rungs)} rungs OK -> {'OK ✅' if ok else 'FAILED ❌'}")
    return ok


def latency_table():
    """Small in-process native-vs-unfused latency table on the dominant shapes at ranks 32/64
    (the activation quant is included in both — the same-quant denominator). The full sweep is later; this is
    evidence the denominator is honest. Overhead is reported, not gated (unfused baseline)."""
    print(f"{'shape':<16}{'M':>6}{'rank':>5}{'native_us':>12}{'fused_us':>11}{'overhead%':>11}")
    for name, M, I, O in _DOMINANT:
        for r in (32, 64):
            nat, _ = time_native_nvfp4(M, I, O, r, "native")
            fus, _ = time_native_nvfp4(M, I, O, r, "fused")
            ov = (fus - nat) / nat * 100.0
            print(f"{name:<16}{M:>6}{r:>5}{nat:>12.2f}{fus:>11.2f}{ov:>+11.2f}")
    return True


def latency_sweep(out_dir=None, warmup=10, iters=50,
                  c_dtype=cutlass.BFloat16, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1)):
    """Full in-process native-vs-unfused latency sweep: ALL six FLUX.2 shapes × M_sweep × ranks
    {32,64} × variants {native_zero_lora (quant + main NVFP4 GEMM), native_unfused_lora (+ bf16
    down/up/add)}. The compiled main GEMM is cached per (M,I,O) and reused across ranks/variants, so
    the whole sweep JIT-compiles in ONE live process (no per-row subprocess). Writes a CSV (columns
    shape,M,I,O,rank,variant,us,tflops) under out_dir + prints the overhead table, and FAILS
    (returns False) if any expected (shape,M,rank) row is missing. overhead% vs LoRA%+1 is REPORTED,
    not hard-gated — the unfused baseline is expected to exceed it; the hard overhead gate fires only
    for a real fused kernel."""
    import csv as _csv
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(_HERE), "bench", "problem_sizes.yaml")))
    M_sweep = cfg.get("M_sweep", [4608])
    ranks = (cfg.get("defaults", {}) or {}).get("ranks", [32, 64])
    shapes = _flux_shapes()
    out_dir = out_dir or os.path.join(os.path.dirname(_HERE), "experiments", "bench", "output", "latency_sweep")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "latency_sweep.csv")

    rows, missing = [], []
    print(f"{'shape':<16}{'M':>6}{'rank':>5}{'zero_us':>11}{'unfused_us':>12}"
          f"{'overhead%':>11}{'LoRA%+1':>9}{'within?':>8}")
    for name, _m0, I, O in shapes:
        for M in M_sweep:
            for rank in ranks:
                try:
                    zl_us, zl_tf = time_native_nvfp4(M, I, O, rank, "native", warmup, iters,
                                                     c_dtype, mma_tiler_mn, cluster_shape_mn)
                    ul_us, ul_tf = time_native_nvfp4(M, I, O, rank, "fused", warmup, iters,
                                                     c_dtype, mma_tiler_mn, cluster_shape_mn)
                except Exception as exc:                 # record the gap; never abort the whole sweep
                    missing.append((name, M, rank, repr(exc)))
                    continue
                budget = rank * (I + O) / (I * O) * 100.0 + 1.0
                overhead = (ul_us - zl_us) / zl_us * 100.0
                within = "yes" if overhead <= budget else "no"
                rows.append((name, M, I, O, rank, "native_zero_lora", f"{zl_us:.3f}", f"{zl_tf:.2f}"))
                rows.append((name, M, I, O, rank, "native_unfused_lora", f"{ul_us:.3f}", f"{ul_tf:.2f}"))
                print(f"{name:<16}{M:>6}{rank:>5}{zl_us:>11.2f}{ul_us:>12.2f}"
                      f"{overhead:>+11.2f}{budget:>9.2f}{within:>8}")

    with open(csv_path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["shape", "M", "I", "O", "rank", "variant", "us", "tflops"])
        w.writerows(rows)

    expected = len(shapes) * len(M_sweep) * len(ranks)
    timed = len(rows) // 2
    ok = (not missing) and timed == expected
    print(f"\n[latency-sweep] {timed}/{expected} (shape,M,rank) rows timed -> {csv_path}")
    for nm, mm, rk, why in missing:
        print(f"  MISSING {nm} M={mm} r{rk}: {why}")
    print(f"[latency-sweep] {'OK ✅' if ok else 'FAILED ❌ (missing rows)'} — overhead vs LoRA%+1 is "
          f"reported, NOT hard-gated (unfused baseline; the hard overhead gate fires only for a fused kernel)")
    return ok


def _main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", nargs=3, type=int, metavar=("M", "I", "O"), default=None)
    ap.add_argument("--validate-all", dest="validate_all", action="store_true",
                    help="run the full strict NVFP4 ladder (value / raw-packed R / online-X + negatives)")
    ap.add_argument("--validate-lora", dest="validate_lora", action="store_true",
                    help="zero-LoRA bit-match + nonzero-LoRA SQNR on all six FLUX shapes at ranks 32 and 64")
    ap.add_argument("--latency-table", dest="latency_table", action="store_true",
                    help="small in-process native-vs-unfused latency table on the dominant shapes (quant in both)")
    ap.add_argument("--latency-sweep", dest="latency_sweep_dir", nargs="?", const="", default=None,
                    metavar="OUTDIR",
                    help="full in-process native-vs-unfused latency sweep (all six FLUX shapes × M_sweep × ranks 32/64) -> CSV + overhead table")
    ap.add_argument("--time", nargs=4, metavar=("M", "I", "O", "VARIANT"), default=None)
    ap.add_argument("--probe", action="store_true", help="dump FP4 storage byte layout")
    ap.add_argument("--rank", type=int, default=32)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU required (run via experiments/dkg/launch.sh on a GB200 node).")
    if a.probe:
        probe_fp4_bytes()
        return
    if a.validate_lora:
        raise SystemExit(0 if validate_lora_coverage() else 1)
    if a.latency_table:
        raise SystemExit(0 if latency_table() else 1)
    if a.latency_sweep_dir is not None:
        raise SystemExit(0 if latency_sweep(a.latency_sweep_dir or None) else 1)
    if a.time:
        M, I, O, variant = int(a.time[0]), int(a.time[1]), int(a.time[2]), a.time[3]
        us, tf = time_native_nvfp4(M, I, O, a.rank, variant)
        print(f"RESULT shape=adhoc M={M} I={I} O={O} rank={a.rank} variant={variant} us={us:.3f} tflops={tf:.2f}")
        return
    if a.validate:
        M, I, O = a.validate
        raise SystemExit(0 if validate_native_nvfp4(M, I, O)["ok"] else 1)
    raise SystemExit(0 if validate_all() else 1)   # default: the full strict ladder


if __name__ == "__main__":
    _main()
