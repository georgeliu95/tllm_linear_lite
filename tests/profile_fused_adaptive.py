"""ncu/nsys profiling script: fused adaptive vs split adaptive for optimization analysis.

Usage:
  # Full ncu profiling (all metrics):
  ncu --metrics \
    sm__warps_active.avg.pct_of_peak_sustained_active,\
    sm__warps_active.avg.per_cycle_active,\
    l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
    l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
    lts__t_sectors_srcunit_tex_op_read.sum,\
    lts__t_sectors_srcunit_tex_op_read_hit_rate.pct,\
    dram__bytes_read.sum,\
    sm__sass_thread_inst_executed_op_local_ld.sum,\
    sm__sass_thread_inst_executed_op_local_st.sum,\
    sm__inst_executed_pipe_alu.sum,\
    sm__inst_executed_pipe_fma.sum,\
    smsp__warps_issue_stalled_long_scoreboard.avg.pct_of_peak,\
    smsp__warps_issue_stalled_wait.avg.pct_of_peak,\
    smsp__warps_issue_stalled_barrier.avg.pct_of_peak,\
    smsp__warps_issue_stalled_membar.avg.pct_of_peak,\
    smsp__warps_issue_stalled_not_selected.avg.pct_of_peak,\
    gpu__time_duration.sum \
    -- python tests/profile_fused_adaptive.py --rule mse

  # Quick nsys timeline (verify PDL gap, kernel durations):
  nsys profile --trace=cuda,nvtx python tests/profile_fused_adaptive.py --rule mse

  # Profile MAE specifically (e.g. to diagnose (14400,6144) regression):
  nsys profile --trace=cuda,nvtx python tests/profile_fused_adaptive.py --rule mae
"""
import argparse
import sys

import torch
import tllm_linear_lite  # noqa: F401

RULE_MAP = {
    "none": 0,
    "mse": 1,
    "mae": 2,
    "abs_max": 3,
}

parser = argparse.ArgumentParser(description="Profile fused vs split adaptive quantize kernels")
parser.add_argument(
    "--rule", type=str, default="mse",
    help=f"Adaptive scale rule: {', '.join(RULE_MAP.keys())} (default: mse)",
)
args = parser.parse_args()

rule_name = args.rule.lower()
if rule_name not in RULE_MAP:
    print(f"Error: unknown rule '{args.rule}'. Valid rules: {', '.join(RULE_MAP.keys())}", file=sys.stderr)
    sys.exit(1)

torch.cuda.init()

# Shapes covering all performance regimes:
# small (fused loses big), medium (parity), sweet spot (fused wins),
# L2 boundary (fused loses), large (fused loses)
SHAPES = [
    (128, 6144),    # 786K elems, 1.5 MB  — small, barrier-dominated
    (4096, 6144),   # 25.2M elems, 48 MB  — medium, near parity
    (6144, 6144),   # 37.7M elems, 72 MB  — L2 sweet spot
    (8192, 6144),   # 50.3M elems, 96 MB  — L2 boundary
    (14400, 6144),  # 88.5M elems, 169 MB — large, L2 exceeded
]

RULE_INT = RULE_MAP[rule_name]
QR = 6.0 * 448.0 if RULE_INT == 0 else 6.0 * 256.0
EPS = 1e-12
WARMUP = 5
REPEAT = 3     # ncu replays anyway; small repeat to keep profile time reasonable

print(f"Profiling rule={rule_name} (int={RULE_INT}), quant_range={QR}")


def run_split_amax(x):
    """Split path Phase 1: amax kernel only."""
    return torch.ops.tllm_linear_lite.calculate_global_amax(x, QR, EPS)


def run_split_quant(x, gs_buf):
    """Split path Phase 2: quantize kernel only."""
    torch.ops.tllm_linear_lite.fp4_quantize(x, gs_buf, 16, False, True, 1, RULE_INT)


def run_split(x):
    """Split path: separate amax kernel + adaptive quantize kernel."""
    buf = run_split_amax(x)
    run_split_quant(x, buf[1:2])


def run_fused(x):
    """Fused path: single kernel with Phase 1 (amax) + Phase 2 (quantize)."""
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, RULE_INT, QR, EPS, 0)


# Warmup all paths (trigger JIT, cache occupancy queries, etc.)
x_warmup = torch.randn(128, 6144, dtype=torch.bfloat16, device="cuda")
for _ in range(WARMUP):
    run_split(x_warmup)
    run_fused(x_warmup)
torch.cuda.synchronize()

# Profiled regions — each shape gets per-kernel NVTX ranges for ncu/nsys filtering
for m, n in SHAPES:
    tag = f"{m}x{n}"
    x = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")

    # --- Split amax kernel ---
    torch.cuda.nvtx.range_push(f"split_amax_{tag}")
    for _ in range(REPEAT):
        buf = run_split_amax(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    # --- Split quant kernel ---
    torch.cuda.nvtx.range_push(f"split_quant_{tag}")
    for _ in range(REPEAT):
        run_split_quant(x, buf[1:2])
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    # --- Fused kernel ---
    torch.cuda.nvtx.range_push(f"fused_{tag}")
    for _ in range(REPEAT):
        run_fused(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

print(f"Done. Profiled rule={rule_name}. Use ncu or nsys to analyze the profile.")
