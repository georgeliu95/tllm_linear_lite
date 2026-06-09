# SVDQuant + FP8 BlockScale — Design & Handoff

**Status:** Code complete. Pure-Python feature layered on the existing P1–P3 FP8
block-scale ops; **no new CUDA kernels**. Verified on H100 NVL (SM90), CUDA 13.1.

This document describes the SVDQuant + FP8 block-scale scheme added on top of the
FP8 block-scale pipeline documented in
[`p1_fp8_blockscale_handoff.md`](p1_fp8_blockscale_handoff.md).

---

## 1. What & why

Plain FP8 block-scale quantization adapts one FP32 scale per 128×128 weight tile
and per 1×128 activation row. That already handles inter-block range well, but a
weight with a **heavy-tailed singular spectrum** (a few dominant directions, or
structured outlier rows/columns) still inflates the amax of *every* block those
directions touch, blowing up the per-element ULP for the remaining
small-magnitude content.

**SVDQuant** (Li et al., ICLR 2025, *Absorbing Outliers by Low-Rank Components
for 4-Bit Diffusion Models*, arXiv:2411.05007) removes the dominant directions
into an exact 16-bit low-rank branch, leaving a well-conditioned residual that
quantizes cleanly. The original paper targets 4-bit; here the residual is
quantized with the package's **FP8 block-scale** path instead.

Result: on a clean weight, accuracy matches plain `FP8BlockScaleDynamicLinear`;
on outlier-heavy weights, error drops substantially (>2× in the spiked-weight
test) for the cost of one extra skinny bf16 GEMM per forward.

---

## 2. Math (nn.Linear convention: `W` is `[N, K]`, `Y = X @ W^T`)

1. **Smoothing** — per-input-channel vector `s ∈ R^K`:
   - With calibrated `act_scales` (`[K]`, e.g. `max|X[:,j]|`):
     `s_j = act_j**alpha / wcol_j**(1-alpha)`, `wcol_j = max_n |W[n,j]|`,
     `alpha=0.5`. `act`/`wcol` floored by `eps`; `s` clamped to `[1/clip, clip]`
     (`clip=100`) so `X/s` cannot overflow FP8 E4M3 (max 448).
   - Without `act_scales`: `s = 1` (pure SVD).
   - Invariant: `W_hat = W * s[None,:]`, `(X / s) @ W_hat^T == X @ W^T` exactly.
2. **Low-rank SVD** — `W_hat = U diag(S) Vh` (float32), `r = min(rank, N, K)`:
   - `lora_down = Vh[:r,:]` `[r,K]`, `lora_up = U[:,:r] * S[:r]` `[N,r]`.
   - `L = lora_up @ lora_down` `[N,K]`.
3. **Residual** — `R = W_hat - L`, FP8-quantized (128×128).

Inference: `Y = (X/s) @ L^T + (X/s) @ R^T`, the first in bf16/fp16, the second
via FP8 block-scale GEMM. Bias is added once, post-sum.

---

## 3. Data flow

```
nn.Linear --from_linear(rank, act_scales?, alpha, method)--> SVDQuantFP8BlockScaleLinear
   __init__: buffers weight_fp8[N,K], weight_sf[⌈N/128⌉,⌈K/128⌉],
             lora_down[r,K], lora_up[N,r], inv_smooth[K]
   _quantize_weight:
       svdquant_decompose(W, act_scales, rank, alpha, method)   # svdquant.py
         -> smooth[K], lora_down[r,K], lora_up[N,r], residual[N,K]
       fp8_blockscale_quantize_weight(residual) -> weight_fp8, weight_sf
       inv_smooth = 1 / smooth

forward(x [...,K]):
   x_hat = x * inv_smooth                                  # smoothed activation (logical dtype)
   y_lr  = F.linear(F.linear(x_hat, lora_down), lora_up)   # [M,N] low-rank, 16-bit (skipped if rank==0)
   resolved  = resolve_backend("auto"|backend, M, N, K, output_dtype)
   sf_layout = required_sf_layout(resolved)
   act_fp8, act_sf = fp8_blockscale_quantize_act(x_hat, sf_layout)
   y_q   = fp8_blockscale_gemm(act_fp8, weight_fp8, act_sf, weight_sf, backend=resolved, bias=None)
   out   = y_q + y_lr + bias
   out.reshape(*x.shape[:-1], N)
```

The backend is resolved **before** activation quantization so the correct
activation-scale layout is produced — same ordering as
`FP8BlockScaleDynamicLinear` (`fp8_blockscale_linear.py:203-213`).

---

## 4. Files

```
tllm_linear_lite/
├── tllm_linear_lite/
│   ├── __init__.py                 MODIFIED  -- docstring lists 2 new high-level APIs
│   ├── svdquant.py                 NEW       -- functional core: compute_smoothing, svdquant_decompose
│   └── svdquant_fp8_linear.py      NEW       -- SVDQuantFP8BlockScaleLinear nn.Module
│                                              + convert_to_svdquant_fp8 / collect_act_scales / act_scale_calibration
├── tests/
│   └── test_svdquant_fp8_linear.py NEW       -- decompose exactness, e2e, benefit-vs-FP8, dispatch, roundtrip
├── README.md                       MODIFIED  -- Python API row, usage, roadmap, test line
└── docs/
    └── svdquant_fp8_blockscale.md  THIS FILE
```

Reused unchanged: `quantize/fp8_blockscale.py` (`fp8_blockscale_quantize_act/weight`),
`fp8_blockscale_gemm.py` (`fp8_blockscale_gemm`, `resolve_backend`,
`required_sf_layout`). No `setup.py` / CUDA source change.

---

## 5. Public API

```python
from tllm_linear_lite.svdquant import compute_smoothing, svdquant_decompose
from tllm_linear_lite.svdquant_fp8_linear import SVDQuantFP8BlockScaleLinear

svdquant_decompose(weight, act_scales=None, *, rank=32, alpha=0.5,
                   method="svd", clip=100.0, eps=1e-12, niter=2)
    -> (smooth[K], lora_down[r,K], lora_up[N,r], residual[N,K])   # residual NOT yet FP8

SVDQuantFP8BlockScaleLinear.from_linear(linear, *, rank=32, act_scales=None,
    alpha=0.5, method="svd", gemm_backend="auto", use_ue8m0=False)
```

`method="svd"` is exact `torch.linalg.svd`; `method="lowrank"` is randomized
`torch.svd_lowrank` (faster on large layers, approximate, not bit-reproducible).

### One-shot conversion + calibration

```python
from tllm_linear_lite.svdquant_fp8_linear import (
    convert_to_svdquant_fp8, collect_act_scales, act_scale_calibration,
)

convert_to_svdquant_fp8(model, *, rank=32, act_scales=None, alpha=0.5,
    method="svd", gemm_backend="auto", use_ue8m0=False,
    filter_fn=None, skip_modules=None) -> model      # in-place

collect_act_scales(model, calib_data, *, target_modules=(nn.Linear,), names=None)
    -> {qualified_name: [in_features] f32}            # for act_scales=

act_scale_calibration(model, ...)                      # context manager (signature-agnostic)
```

`convert_to_svdquant_fp8` collects targets first (replacing during
`named_modules()` traversal is unsafe), then swaps each via `from_linear`. A
layer is eligible iff it is `nn.Linear`, bf16/fp16, `in_features % 128 == 0` and
`out_features % 16 == 0`; ineligible layers are left as `nn.Linear`. `act_scales`
keys must match the *pre-conversion* `named_modules()` names (which is exactly
what `collect_act_scales` returns). Intended flow: **build model → load plain
float ckpt → (optional) `collect_act_scales` → `convert_to_svdquant_fp8`**.

---

## 6. Constraints & limitations

- `K % 128 == 0` required (FP8 weight quant + all backends). Enforced in `__init__`.
- FP8 residual branch inherits backend constraints: cuBLASLt `M%4==0, N%16==0,
  K%128==0`; sm89 `N%128==0`; deep_gemm (SM90) used for `M>=512`. The **low-rank
  branch has no shape constraints** (plain `F.linear`).
- `M % 4 != 0` on a cuBLASLt-resolved shape raises (via `resolve_backend`) — same
  limitation as `FP8BlockScaleDynamicLinear`; not padded. deep_gemm large-M has
  no `M%4` constraint.
- bf16 recommended. `sm89` / `deep_gemm` are bf16-only; fp16 auto-falls-back to
  cuBLASLt. For fp16 with very large singular values the bf16/fp16 low-rank
  branch could in principle overflow — bf16 is the safe default.
- `rank` is not stored in the state_dict; construct the loading module with a
  matching `rank` (or rely on `_load_from_state_dict`, which resizes the lora
  buffers and syncs `self.rank` from the checkpoint's `lora_down` rows).
- SVD cost is one-time at construction (~hundreds of ms for 4096² in fp32 on
  H100); use `method="lowrank"` to cut it for large models.

---

## 7. Verification

Built FP8-only on this box: `CUDA_HOME=/usr/local/cuda
TLLM_LINEAR_LITE_BUILD_MODE=fp8_only TORCH_CUDA_ARCH_LIST="9.0"
python setup.py build_ext --inplace` (the original prebuilt `.so` linked CUDA 12;
this box has CUDA 13.1).

```bash
pytest tests/test_svdquant_fp8_linear.py -v
python tests/test_svdquant_fp8_linear.py     # prints rel-err vs plain FP8 across ranks
```

Key tests: `svdquant_decompose` algebraic exactness; e2e vs `nn.Linear` < 10%;
`test_svdquant_beats_plain_fp8_on_outliers` (SVDQuant error < 0.5× plain FP8 on a
spiked weight); `test_rank_zero_degenerates_to_plain_fp8` (bit-exact match to
`FP8BlockScaleDynamicLinear`); state-dict round-trip; small-M (cuBLASLt) and
M=512 (deep_gemm) coverage.
```
