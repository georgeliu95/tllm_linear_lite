"""Minimal profiling script: split vs fused for nsys/ncu."""
import torch
import tllm_linear_lite  # noqa: F401
torch.cuda.init()

x_small = torch.randn(1, 6144, dtype=torch.bfloat16, device="cuda")
x_large = torch.randn(14400, 6144, dtype=torch.bfloat16, device="cuda")

# Trigger op registration
torch.ops.tllm_linear_lite.fp4_quantize_fused(x_small, 16, False, True, 0, 2688.0, 1e-12, 0)

# Warmup (outside profiling region)
for _ in range(10):
    torch.ops.tllm_linear_lite.calculate_global_amax(x_small, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x_small, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()

# Profiled region
torch.cuda.nvtx.range_push("split_small")
for _ in range(20):
    buf = torch.ops.tllm_linear_lite.calculate_global_amax(x_small, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize(x_small, buf[1:2], 16, False, True, 1, 0)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()

torch.cuda.nvtx.range_push("fused_small")
for _ in range(20):
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x_small, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()

torch.cuda.nvtx.range_push("split_large")
for _ in range(20):
    buf = torch.ops.tllm_linear_lite.calculate_global_amax(x_large, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize(x_large, buf[1:2], 16, False, True, 1, 0)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()

torch.cuda.nvtx.range_push("fused_large")
for _ in range(20):
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x_large, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()

print("Done")
