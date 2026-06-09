# FP8 BlockScale Code Review - 2026-05-17

## 背景

本 review 针对当前工作区里的 FP8 blockscale 增量实现，范围包括：

- `tllm_linear_lite/fp8_blockscale_gemm.py`
- `tllm_linear_lite/fp8_blockscale_linear.py`
- `tllm_linear_lite/quantize/fp8_blockscale.py`
- `quantize/fp8_blockscale_quantize_op.cu`
- `gemm/cublaslt_fp8_blockscale_gemm.cpp`
- `gemm/sm89_fp8_blockscale_gemm_op.cu`
- `gemm/deep_gemm_fp8_blockscale_gemm_op.cu`
- `tests/test_fp8_blockscale_*.py`
- `docs/nsys_fp8_vs_fp16_h20_20260517/report.md`

当前 repo 状态里，FP8 blockscale 相关源码、测试和文档大多还是 untracked；`README.md`、`setup.py`、`tllm_linear_lite/__init__.py`、`tllm_linear_lite/quantize/__init__.py` 有 staged 之外的普通修改。后续 agent 修复时应基于整个 worktree，而不是只看 `git diff`。

本地 shell 的默认 `python` 没有 `torch`，所以这次 review 未复跑 pytest。判断依据是源码和已有 H20 profiling 文档。

## Finding 1: `auto` 分发没有考虑 dtype 和 shape 约束

Severity: P1

相关位置：

- `tllm_linear_lite/fp8_blockscale_gemm.py:168`
- `tllm_linear_lite/fp8_blockscale_gemm.py:190`
- `tllm_linear_lite/fp8_blockscale_linear.py:109`
- `tllm_linear_lite/fp8_blockscale_linear.py:202`
- `gemm/sm89_fp8_blockscale_gemm_op.cu:126`
- `gemm/deep_gemm_fp8_blockscale_gemm_op.cu:174`

问题描述：

`fp8_blockscale_gemm.resolve_backend("auto")` 只根据 SM 选择后端：

- SM89 -> `sm89`
- SM90 -> `deep_gemm`
- 其他 -> `cublaslt`

但专用后端还有额外约束：

- `sm89` 只支持 BF16 output，且 `N % 128 == 0`
- `deep_gemm` 只支持 BF16 output
- `cublaslt` 支持 FP16/BF16/FP32 output，且要求 `M % 4 == 0`、`K % 128 == 0`、`N % 16 == 0`

现在 `FP8BlockScaleDynamicLinear` 允许 `dtype=torch.float16`，但 forward 里先调用 `resolve_backend(self.gemm_backend)`，在 SM90 上会固定得到 `deep_gemm`，随后 C++ 后端因为非 BF16 output 报错。SM89 上如果 `N % 16 == 0` 但 `N % 128 != 0`，`auto` 会选 `sm89`，实际 `sm89` 会拒绝，而 `cublaslt` 本来可以跑。

建议修复：

1. 把 `auto` resolution 改成 dtype/shape-aware。
2. 对直接调用 `fp8_blockscale_gemm(...)` 的场景，`_resolve_backend` 应能看到 `M/N/K/output_dtype`。
3. 对 `FP8BlockScaleDynamicLinear.forward()`，在 quantize activation 之前就需要知道最终 backend 和对应 scale layout，因此 public `resolve_backend(...)` 也需要接收至少 `M/N/K/output_dtype`，或者在 Linear 内部单独实现一致的 resolver。
4. resolver 规则建议：
   - 先检查所有 backend 的基本 GEMM shape 约束。
   - 若 `output_dtype != torch.bfloat16`，不要选择 `sm89` 或 `deep_gemm`。
   - SM89 只有在 `N % 128 == 0` 且 dtype BF16 时选 `sm89`，否则尝试 `cublaslt`。
   - SM90 只有在 dtype BF16 且满足 deep_gemm 约束且 M policy 允许时选 `deep_gemm`，否则尝试 `cublaslt`。
   - 如果没有可用 backend，报一个包含 M/N/K/dtype/backend 的明确 `ValueError`。

建议测试：

- `fp8_blockscale_gemm(..., backend="auto", output_dtype=torch.float16)` 在 SM90 应 fallback 到 `cublaslt`，不应选 `deep_gemm`。
- `FP8BlockScaleDynamicLinear.from_linear(fp16_linear, gemm_backend="auto")` 在 SM90 应能 forward。
- SM89 环境下，`out_features=256` 可走 `sm89`，`out_features=144/272` 这类 `N % 16 == 0` 但 `N % 128 != 0` 的 shape 应 fallback 到 `cublaslt`。

## Finding 2: SM90 small-M 默认走 `deep_gemm`，与已有 profiling 结论冲突

Severity: P1/P2

相关位置：

- `tllm_linear_lite/fp8_blockscale_gemm.py:190`
- `tllm_linear_lite/fp8_blockscale_linear.py:202`
- `docs/nsys_fp8_vs_fp16_h20_20260517/report.md:65`
- `docs/nsys_fp8_vs_fp16_h20_20260517/report.md:89`

问题描述：

当前 SM90 上 `auto` 固定解析为 `deep_gemm`。但已有 H20 NSYS 报告显示，small-M 场景下 `deep_gemm` GPU kernel 很快，但端到端 CUDA event 时间非常慢：

- M=128, N=5120, K=5120:
  - `fp8_cublaslt_gemm_f16`: CUDA event avg 0.055844 ms
  - `fp8_deep_full_bf16`: CUDA event avg 1.840825 ms

报告结论也写明：small-M issue likely host dispatch / wrapper overhead / launch-path behavior；在该问题修复前，SM90 small-M 更应优先 `cublaslt`。

当前默认行为会让 `FP8BlockScaleDynamicLinear(..., gemm_backend="auto")` 在 decode/small batch 路径选择已知慢很多的后端。

建议修复：

1. 在 SM90 auto policy 中加入 M threshold。
2. threshold 可先保守设置，例如 `M < 512` 或 `M < 1024` 走 `cublaslt`，大 M 才走 `deep_gemm`。
3. 更稳妥的方式是把 threshold 做成常量，例如 `_DEEP_GEMM_MIN_M = 512`，并在注释中引用 H20 profiling 结论。
4. 如果未来修复了 deep_gemm host overhead，再调整 threshold 或引入 tuner。

建议测试：

- 在 SM90 上，`resolve_backend("auto", M=128, N=5120, K=5120, output_dtype=bf16)` 应返回 `cublaslt`。
- 在 SM90 上，`resolve_backend("auto", M=8192, N=5120, K=5120, output_dtype=bf16)` 可返回 `deep_gemm`。
- 增加一个 unit test 覆盖 resolver policy；如果 CI 没有 SM90，可以把 SM 读取逻辑抽成可 monkeypatch 的 helper。

## Finding 3: quantize kernel body 有 arch guard，但 host 侧没有 runtime SM 检查

Severity: P2

相关位置：

- `quantize/fp8_blockscale_quantize_op.cu:92`
- `quantize/fp8_blockscale_quantize_op.cu:192`
- `quantize/fp8_blockscale_quantize_op.cu:305`
- `quantize/fp8_blockscale_quantize_op.cu:378`

问题描述：

`scale_1x128_kernel` 和 `scale_128x128_kernel` 的 device body 被包在：

```cpp
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
```

但 host op 没有检查 runtime SM，也没有在 launch 后检查 `cudaGetLastError()`。如果将来有人在低于 SM89 的 GPU 上 build/run，这些 kernel 可能什么都不写，然后直接返回 `at::empty(...)` 分配的未初始化 fp8/scales，造成 silent wrong result。

建议修复：

1. 在 host op 入口加 runtime SM 检查：`getSMVersion() >= 89`。
2. launch 后补 `cudaGetLastError()` 检查，失败时抛明确错误。
3. 对 `fp8_blockscale_quantize_1x128` 和 `fp8_blockscale_quantize_128x128` 都加。

建议测试：

- 如果有低于 SM89 的环境，验证 quantize op 会明确报错。
- 没有低架构环境时，至少增加 host helper 单测或在 C++ 错误信息中覆盖该路径。

## 其他建议

### `.gitignore` 过窄

当前 `.gitignore` 只忽略：

```text
__pycache__/
*.so
*.nsys-rep
*.ncu-rep
*.txt
```

因此 `build/`、`*.egg-info/`、`.pytest_cache/`、NSYS exported `*.sqlite` 都出现在 untracked 列表里。建议扩展 `.gitignore`，避免后续 agent 误提交构建产物和 profiling 数据库。

建议至少增加：

```text
build/
*.egg-info/
.pytest_cache/
*.sqlite
```

如果 docs 里的 profiling artifacts 要保留，应明确只保留 `csv/json/md`，不要提交 `.sqlite` 或 `.nsys-rep`。

### 文档注释有过期表述

`FP8BlockScaleDynamicLinear` 注释仍写着 “Linear path produces row-major activation scales; deep_gemm-layout output is not produced here”，但 forward 实际会根据 resolved backend 调 `required_sf_layout(resolved)`，能产生 `deepgemm` layout。建议同步注释，避免后续 agent 误判数据流。

## 建议修复顺序

1. 先修 resolver：统一 dtype/shape-aware auto policy，并把 Linear 和 direct GEMM 调用走同一套规则。
2. 加 small-M threshold，默认避免 SM90 small batch 走 `deep_gemm`。
3. 补 tests：FP16 auto、SM90 small-M policy、SM89 N fallback、Linear from FP16。
4. 补 quantize host SM check 和 launch error check。
5. 清理 `.gitignore`，避免误提交构建/分析产物。

## 推荐验证命令

在有 PyTorch + CUDA 的目标环境中运行：

```bash
cd /home/scratch.georgel_gpu/projects/tllm_linear/tllm_linear_lite
python -m pytest tests/test_fp8_blockscale_quantize.py tests/test_fp8_blockscale_gemm.py tests/test_fp8_blockscale_linear.py -q -s
```

如果目标是 H20/SM90，还建议额外做两组 smoke：

```bash
python - <<'PY'
import torch
from tllm_linear_lite.fp8_blockscale_linear import FP8BlockScaleDynamicLinear

for dtype in (torch.float16, torch.bfloat16):
    linear = torch.nn.Linear(5120, 5120, bias=True, device="cuda", dtype=dtype)
    mod = FP8BlockScaleDynamicLinear.from_linear(linear, gemm_backend="auto")
    x = torch.randn(128, 5120, device="cuda", dtype=dtype)
    y = mod(x)
    print(dtype, y.shape, y.dtype)
PY
```

以及确认 resolver policy：

```bash
python - <<'PY'
import torch
from tllm_linear_lite.fp8_blockscale_gemm import resolve_backend

print("SM", torch.cuda.get_device_properties(0).major * 10 + torch.cuda.get_device_properties(0).minor)
# Adjust this snippet after resolver accepts shape/dtype arguments.
print(resolve_backend("auto"))
PY
```
