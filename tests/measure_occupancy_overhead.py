"""Measure host-side overhead of cudaOccupancyMaxActiveBlocksPerMultiprocessor."""
import torch
import tllm_linear_lite  # noqa
import time

# Trigger op registration
x = torch.randn(1, 6144, dtype=torch.bfloat16, device="cuda")
torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()

# Measure: event-based timing of a single fused call (includes host overhead)
warmup = 50
repeat = 200

for _ in range(warmup):
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()

# Method 1: CUDA event timing (GPU-side, includes stream idle from host overhead)
starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
for i in range(repeat):
    starts[i].record()
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
    ends[i].record()
torch.cuda.synchronize()
event_times = sorted(s.elapsed_time(e) * 1000 for s, e in zip(starts, ends))
print(f"Event timing (1,6144) fused: median={event_times[repeat//2]:.1f}us, p10={event_times[repeat//10]:.1f}us, p90={event_times[repeat*9//10]:.1f}us")

# Method 2: Wall-clock timing per call (host-side, shows if host is the bottleneck)
times_wall = []
for i in range(repeat):
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
    # Don't sync here - we want to measure just the host-side enqueue time
    t1 = time.perf_counter_ns()
    times_wall.append((t1 - t0) / 1000)  # ns -> us
torch.cuda.synchronize()
times_wall.sort()
print(f"Host enqueue time (1,6144) fused: median={times_wall[repeat//2]:.1f}us, p10={times_wall[repeat//10]:.1f}us, p90={times_wall[repeat*9//10]:.1f}us")

# Method 3: Compare with split path host enqueue
for _ in range(warmup):
    buf = torch.ops.tllm_linear_lite.calculate_global_amax(x, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize(x, buf[1:2], 16, False, True, 1, 0)
torch.cuda.synchronize()

times_split = []
for i in range(repeat):
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    buf = torch.ops.tllm_linear_lite.calculate_global_amax(x, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize(x, buf[1:2], 16, False, True, 1, 0)
    t1 = time.perf_counter_ns()
    times_split.append((t1 - t0) / 1000)
torch.cuda.synchronize()
times_split.sort()
print(f"Host enqueue time (1,6144) split: median={times_split[repeat//2]:.1f}us, p10={times_split[repeat//10]:.1f}us, p90={times_split[repeat*9//10]:.1f}us")

# Method 4: Batch fused calls then sync (amortizes host overhead if GPU is bottleneck)
torch.cuda.synchronize()
t0 = time.perf_counter_ns()
for _ in range(repeat):
    torch.ops.tllm_linear_lite.fp4_quantize_fused(x, 16, False, True, 0, 2688.0, 1e-12, 0)
torch.cuda.synchronize()
t1 = time.perf_counter_ns()
batch_us = (t1 - t0) / 1000 / repeat
print(f"Batch fused (sync once): {batch_us:.1f}us/call")

torch.cuda.synchronize()
t0 = time.perf_counter_ns()
for _ in range(repeat):
    buf = torch.ops.tllm_linear_lite.calculate_global_amax(x, 2688.0, 1e-12)
    torch.ops.tllm_linear_lite.fp4_quantize(x, buf[1:2], 16, False, True, 1, 0)
torch.cuda.synchronize()
t1 = time.perf_counter_ns()
batch_split_us = (t1 - t0) / 1000 / repeat
print(f"Batch split (sync once): {batch_split_us:.1f}us/call")
