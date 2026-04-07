"""
test_fused_quantize.py — Tests for the fused prologue + FP4 quantization kernel.

Covers:
  - Bit-exact FP4/SF output match vs separate prologue + quantize
  - amax/global_scale correctness and boundary cases
  - Stress test (repeated calls, no deadlock)
  - Occupancy gate fallback via testMaxActiveBlocks
  - Multi-stream correctness (fused and fallback paths)
  - Backward compatibility of fp4_quantize()
"""

import torch
import pytest

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)

import tllm_linear_lite  # noqa: F401, E402
from tllm_linear_lite.quantize import fp4_quantize, fp4_quantize_with_amax, resolve_quantize_path  # noqa: E402
from tllm_linear_lite.amax.cuda_amax import cuda_prologue  # noqa: E402


SHAPES = [(1, 6144), (128, 6144), (1024, 6144), (4096, 6144), (14400, 6144)]
DTYPES = [torch.bfloat16, torch.float16]


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", SHAPES, ids=[f"{m}x{n}" for m, n in SHAPES])
def test_bitexact_fp4_and_sf(shape, dtype):
    """AC-1, AC-2: Fused output must be bit-exact vs cuda_prologue + fp4_quantize."""
    m, n = shape
    x = torch.randn(m, n, dtype=dtype, device="cuda")

    # Reference: separate prologue + quantize
    amax_ref, gs_ref = cuda_prologue(x, quant_range=2688.0)
    packed_ref, sf_ref = fp4_quantize(x, global_scale=gs_ref.unsqueeze(0))

    # Fused path
    packed_fused, sf_fused, amax_fused, gs_fused = fp4_quantize_with_amax(x)

    assert torch.equal(packed_ref, packed_fused), f"FP4 mismatch at shape {shape}, {dtype}"
    assert torch.equal(sf_ref, sf_fused), f"SF mismatch at shape {shape}, {dtype}"
    assert torch.equal(amax_ref, amax_fused), f"amax mismatch at shape {shape}, {dtype}"


def test_amax_global_scale_precision():
    """AC-3: amax and global_scale match within float32 precision."""
    x = torch.randn(256, 6144, dtype=torch.bfloat16, device="cuda")
    _, _, amax, gs = fp4_quantize_with_amax(x)

    amax_ref, gs_ref = cuda_prologue(x, quant_range=2688.0)
    assert abs(amax.item() - amax_ref.item()) < 1e-6
    assert abs(gs.item() - gs_ref.item()) < 1e-6


def test_zero_input_eps_clamp():
    """AC-3: All-zero input should trigger eps clamping."""
    x = torch.zeros(128, 6144, dtype=torch.bfloat16, device="cuda")
    _, _, amax, gs = fp4_quantize_with_amax(x)

    assert amax.item() > 0, "amax should be > 0 (eps-clamped)"
    assert not torch.isinf(gs), "global_scale should not be inf"
    assert amax.item() == pytest.approx(1e-12, abs=1e-20)


def test_extreme_value():
    """AC-3: Extreme input value handled correctly."""
    x = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 10000.0
    _, _, amax, gs = fp4_quantize_with_amax(x)

    assert amax.item() >= 9984.0  # bf16 rounds 10000 to 9984
    assert gs.item() > 0


def test_stress_no_deadlock():
    """AC-4: 1000 consecutive calls without deadlock."""
    x = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    for _ in range(1000):
        torch.ops.tllm_linear_lite.fp4_quantize_fused(
            x, 16, False, True, 0, 2688.0, 1e-12, 0
        )
    torch.cuda.synchronize()


def test_fallback_via_test_param():
    """AC-6: testMaxActiveBlocks=1 forces fallback, results still correct."""
    x = torch.randn(256, 6144, dtype=torch.bfloat16, device="cuda")

    # Force fallback
    packed_fb, sf_fb, amax_fb = torch.ops.tllm_linear_lite.fp4_quantize_fused(
        x, 16, False, True, 0, 2688.0, 1e-12, 1
    )

    # Reference
    amax_ref, gs_ref = cuda_prologue(x, quant_range=2688.0)
    packed_ref, sf_ref = fp4_quantize(x, global_scale=gs_ref.unsqueeze(0))

    assert torch.equal(packed_fb, packed_ref), "Fallback FP4 mismatch"
    assert torch.equal(sf_fb, sf_ref), "Fallback SF mismatch"


def test_multistream_fused():
    """AC-7: Concurrent fused calls on different streams with distinct inputs."""
    # Distinct inputs per stream to detect cross-stream workspace aliasing.
    x1 = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    x2 = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    with torch.cuda.stream(s1):
        for _ in range(50):
            p1, sf1, a1, g1 = fp4_quantize_with_amax(x1)

    with torch.cuda.stream(s2):
        for _ in range(50):
            p2, sf2, a2, g2 = fp4_quantize_with_amax(x2)

    s1.synchronize()
    s2.synchronize()

    # Each stream's result must match its own reference.
    amax_ref1, gs_ref1 = cuda_prologue(x1, quant_range=2688.0)
    packed_ref1, sf_ref1 = fp4_quantize(x1, global_scale=gs_ref1.unsqueeze(0))
    amax_ref2, gs_ref2 = cuda_prologue(x2, quant_range=2688.0)
    packed_ref2, sf_ref2 = fp4_quantize(x2, global_scale=gs_ref2.unsqueeze(0))

    assert torch.equal(p1, packed_ref1), "Stream 1 FP4 mismatch"
    assert torch.equal(sf1, sf_ref1), "Stream 1 SF mismatch"
    assert torch.equal(p2, packed_ref2), "Stream 2 FP4 mismatch"
    assert torch.equal(sf2, sf_ref2), "Stream 2 SF mismatch"
    # Verify the two inputs actually produce different outputs (sanity check).
    assert not torch.equal(p1, p2), "Distinct inputs should produce distinct outputs"


def test_multistream_fallback():
    """AC-7: Concurrent fallback calls on different streams with distinct inputs."""
    x1 = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    x2 = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    with torch.cuda.stream(s1):
        for _ in range(50):
            p1, sf1, _ = torch.ops.tllm_linear_lite.fp4_quantize_fused(
                x1, 16, False, True, 0, 2688.0, 1e-12, 1)

    with torch.cuda.stream(s2):
        for _ in range(50):
            p2, sf2, _ = torch.ops.tllm_linear_lite.fp4_quantize_fused(
                x2, 16, False, True, 0, 2688.0, 1e-12, 1)

    s1.synchronize()
    s2.synchronize()

    amax_ref1, gs_ref1 = cuda_prologue(x1, quant_range=2688.0)
    packed_ref1, sf_ref1 = fp4_quantize(x1, global_scale=gs_ref1.unsqueeze(0))
    amax_ref2, gs_ref2 = cuda_prologue(x2, quant_range=2688.0)
    packed_ref2, sf_ref2 = fp4_quantize(x2, global_scale=gs_ref2.unsqueeze(0))

    assert torch.equal(p1, packed_ref1), "Fallback stream 1 FP4 mismatch"
    assert torch.equal(sf1, sf_ref1), "Fallback stream 1 SF mismatch"
    assert torch.equal(p2, packed_ref2), "Fallback stream 2 FP4 mismatch"
    assert torch.equal(sf2, sf_ref2), "Fallback stream 2 SF mismatch"
    assert not torch.equal(p1, p2), "Distinct inputs should produce distinct outputs"


def test_backward_compat_fp4_quantize():
    """AC-1: Existing fp4_quantize() API unchanged and works."""
    x = torch.randn(256, 6144, dtype=torch.bfloat16, device="cuda")
    packed, sf = fp4_quantize(x, scale_rule="static_6")
    assert packed.shape == (256, 3072)
    assert sf.ndim == 1


def test_scale_rule_guard():
    """fp4_quantize_with_amax rejects non-static_6 scale rules."""
    x = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="only supports scale_rule='static_6'"):
        fp4_quantize_with_amax(x, scale_rule="mse")


def test_fp4_quantize_internal_fused():
    """AC-5/AC-6: Large tensors route to fused path (verified via resolve_quantize_path)."""
    x = torch.randn(4096, 6144, dtype=torch.bfloat16, device="cuda")
    assert resolve_quantize_path(x) == "fused", "Large tensor should route to fused"
    packed_default, sf_default = fp4_quantize(x, scale_rule="static_6")
    packed_fused, sf_fused, _, _ = fp4_quantize_with_amax(x, scale_rule="static_6")
    assert torch.equal(packed_default, packed_fused), "fp4_quantize should use fused path internally"
    assert torch.equal(sf_default, sf_fused), "SF mismatch between fp4_quantize and fused"


def test_fp4_quantize_small_uses_split():
    """AC-5: Small tensors below threshold route to split path (verified via resolve_quantize_path)."""
    x = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    assert resolve_quantize_path(x) == "split", "Small tensor should route to split"
    packed, sf = fp4_quantize(x, scale_rule="static_6")
    amax_ref, gs_ref = cuda_prologue(x, quant_range=2688.0)
    packed_ref, sf_ref = fp4_quantize(x, global_scale=gs_ref.unsqueeze(0))
    assert torch.equal(packed, packed_ref)
    assert torch.equal(sf, sf_ref)


@pytest.mark.parametrize("shape", SHAPES, ids=[f"{m}x{n}" for m, n in SHAPES])
def test_dispatch_path_correctness(shape):
    """AC-5/AC-6: Verify dispatch routing is consistent with threshold for all shapes."""
    m, n = shape
    x = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    path = resolve_quantize_path(x)
    expected = "fused" if m * n >= 20 * 1024 * 1024 else "split"
    assert path == expected, f"Shape ({m},{n}): expected {expected}, got {path}"


def benchmark_fused_vs_split(warmup=20, repeat=100):
    """Benchmark fused vs split raw-op for all plan shapes. Not a pytest test."""
    print("=" * 80)
    print("Fused vs Split Benchmark (raw C++ op, bf16)")
    print("=" * 80)
    header = f"{'Shape':>15} {'Split(us)':>12} {'Fused(us)':>12} {'Speedup':>9} {'Route':>8}"
    print(header)
    print("-" * 80)

    for m, n in SHAPES:
        x = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
        path = resolve_quantize_path(x)

        for _ in range(warmup):
            torch.ops.tllm_linear_lite.calculate_global_amax(x, 2688.0, 1e-12)
            torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
        torch.cuda.synchronize()

        se = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        gs_t = torch.tensor(500.0, dtype=torch.float32, device="cuda")
        for i in range(repeat):
            se[i].record()
            buf = torch.ops.tllm_linear_lite.calculate_global_amax(x, 2688.0, 1e-12)
            torch.ops.tllm_linear_lite.fp4_quantize(x, buf[1:2], 16, False, True, 1, 0)
            ee[i].record()
        torch.cuda.synchronize()
        split_us = sum(s.elapsed_time(e) for s, e in zip(se, ee)) / repeat * 1000

        sf = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        ef = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        for i in range(repeat):
            sf[i].record()
            torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
            ef[i].record()
        torch.cuda.synchronize()
        fused_us = sum(s.elapsed_time(e) for s, e in zip(sf, ef)) / repeat * 1000

        speedup = split_us / fused_us
        print(f"({m:>5},{n})  {split_us:>10.1f}  {fused_us:>10.1f}  {speedup:>8.2f}x  {path:>8}")

    print("=" * 80)


if __name__ == "__main__":
    import sys
    if "--benchmark" in sys.argv:
        benchmark_fused_vs_split()
    else:
        pytest.main([__file__, "-v"])
