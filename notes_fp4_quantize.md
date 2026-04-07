# FP4 Quantize 实现笔记

## 1. 量化方式总览

### Scale Rule（缩放策略）

| 策略 | `scale_rule` | scaleRule int | 说明 |
|------|-------------|---------------|------|
| Static 6 | `"static_6"` | 0 | 默认，所有 block 使用 E2M1 max=6，quant_range=2688 |
| Static 4 | `"static_4"` | 0 | 所有 block 使用 scale=4 |
| MSE | `"mse"` | 1 | 自适应，per-block 选 4 或 6，最小化均方误差 |
| MAE | `"mae"` | 2 | 自适应，per-block 最小化平均绝对误差 |
| ABS_MAX | `"abs_max"` | 3 | 自适应，per-block 最小化最大绝对误差 |

### Backend（量化后端）

- **TLLM（默认）** — 自研 CUDA kernel，支持所有 scale rule
- **FourOverSix（第三方库）** — `backend="fouroversix"`，需 `pip install fouroversix`，核心实现不在本 repo

Native TLLM CUDA kernel 已覆盖 fouroversix 的核心功能（自适应 4/6 选择），且性能约 2.5x faster。fouroversix 更多作为对照/验证保留。

---

## 2. 代码阅读顺序

1. **Python 入口** — `tllm_linear_lite/quantize/__init__.py` → `fp4_quantize()` 函数
2. **C++/CUDA 绑定** — `quantize/fp4_quantize_op.cu` → PyTorch custom op 注册
3. **Kernel launcher** — `quantize/quantization.cu` → `invokeFP4Quantization<T>()` dispatch
4. **核心 kernel（重点）** — `quantize/quantization.cuh`：
   - `opt_quantize_with_block_size_v1` — 静态 scale 优化 kernel
   - `fake_quant_e2m1_8()` — **关键函数**，E2M1 fake quant + 自适应 4/6 选择
   - `opt_quantize_with_block_size_adaptive` — 自适应 kernel v1
   - `opt_quantize_with_block_size_adaptive_v2` — 自适应 kernel v2（低寄存器压力）
5. **辅助定义** — `quantize/quantization.h` — 数据结构、enum 定义
6. **测试** — `tests/test_quantize.py` — 含 PyTorch reference 实现和 E2M1 decode table

---

## 3. NVFP4 两级量化结构

### 量化公式

```
fp4_value = round_to_e2m1(x × outputScale)

其中:
  global_scale = quant_range / tensor_amax        （标量，基于整个 tensor 的 amax）
  SF = global_scale × (vecMax / 6.0)              （per-block，16 元素一个）
  SF_fp8 = fp8_e4m3_cast(SF)                      （cast 到 FP8 存储）
  outputScale = global_scale / SF_fp8             （实际用于量化的 scale）
```

### 反量化公式

```
x_reconstructed = fp4_value × SF_fp8 / global_scale
```

### 数学上 global_scale 会约掉，为什么还需要它？

在精确数学上：

```
fp4_value = x × global_scale / SF_fp8
          = x × global_scale / (global_scale × vecMax / 6.0)
          = x × 6.0 / vecMax
```

global_scale 约掉了。但实际中 **SF 要 cast 成 FP8 E4M3（只有 8 bit）**：

```c++
__nv_fp8_e4m3 sf_6_e4m3 = __nv_fp8_e4m3(sf_hp);  // quantization.cuh:1115
```

SF_fp8 ≠ SF（有 rounding error），global_scale 的作用是**控制 SF 在 FP8 数轴上的位置**。

**例子**：tensor_amax=100，某 block vecMax=0.01：

- 无 global_scale：SF = 0.01/6 = 0.00167，E4M3 最小正常数约 0.00195，会被 flush → 精度灾难
- 有 global_scale（=26.88）：SF = 26.88 × 0.01/6 = 0.0448，在 E4M3 正常范围内

**结论**：global_scale 把所有 block 的 SF 归一化到 E4M3 能良好表示的范围，GEMM 时再用 global_scale 还原。

---

## 4. 为什么自适应模式 quant_range 是 1536 而非 2688

### quant_range 的构成

```
quant_range = E2M1_max × E4M3_effective_max
```

| 模式 | E2M1 max | E4M3 effective max | quant_range |
|------|----------|-------------------|-------------|
| Static | 6.0 | 448.0 | **2688** |
| Adaptive | 6.0 | 256.0 | **1536** |

### 原因：r=4 的 SF 是 r=6 的 1.5 倍

自适应模式中，r=4 的 block scale factor 计算（`quantization.cuh:1116`）：

```c++
__nv_fp8_e4m3 sf_4_e4m3 = __nv_fp8_e4m3(sf_hp * 1.5f);
```

如果 r=6 的 SF_max 仍然用 448：

```
SF_r4_max = 448 × 1.5 = 672 > 448  → E4M3 溢出！
```

因此需要降低 SF_max，使 r=4 也不溢出：

```
SF_r6_max × 1.5 ≤ 448
SF_r6_max ≤ 298
→ 选择 256（2^8，E4M3 精确表示）
```

验证（见代码注释 quantization.cuh:1084）：

```
SF_r6_max = 256       → OK (< 448)
SF_r4_max = 256 × 1.5 = 384  → OK (< 448)
```

### 为什么 r=4 时 SF 要乘 1.5

r=6：E2M1 映射范围 [-6, 6]，SF = global_scale × vecMax / 6.0
r=4：E2M1 映射范围 [-4, 4]，SF = global_scale × vecMax / 4.0 = (global_scale × vecMax / 6.0) × 1.5

r=4 用更少的量化级别（不使用 4→6 区间，避免 gap=2 的粗糙量化），代价是 SF 值更大。

---

## 5. opt_quantize_with_block_size_v1 详解

静态 scale 的优化 kernel，每个 thread 处理 16 个 FP16/BF16 元素，输出 16 个 E2M1（打包 `uint64_t`）+ 1 个 FP8 E4M3 SF。

### Launch 配置

```
__launch_bounds__(512, 4)   // 512 threads/block, 4 blocks/SM
                            // 寄存器预算 = 65536 / (512×4) = 32 regs/thread
```

### 执行流程

1. **初始化**：读 `SFScaleVal = SFScale[0]`（global_scale 标量），计算 padding 维度
2. **三层循环**：`rowIdx`(blockIdx.x) × `batchIdx` × `colIdx`(threadIdx.x, stride=512)
3. **Padding 处理**：有效区域外输出和 SF 写零
4. **256-bit 加载**：`load_256bit` 用两条 `ld.global.v4.u32`（各 128 bit）加载 32 字节
5. **核心量化 `cvt_warp_fp16_to_fp4_impl_opt`**：
   - 求 block 内 vecMax（16 个元素的绝对值最大值）
   - 算 SF：`SF = SFScaleVal × vecMax / 6.0` → cast FP8 E4M3
   - 算 outputScale：`= 1 / (SF_fp8 / SFScaleVal)`
   - 每个元素 half→float，乘 outputScale
   - `fp32_vec_to_e2m1`：PTX `cvt.rn.satfinite.e2m1x2.f32` 转 E2M1
6. **写回**：`uint64_t`（16 个 FP4）写到 out，SF 写 1 byte 到 SFout

### v1 vs v0

| | v0 | v1 |
|---|---|---|
| 元素/thread | 8 | **16** |
| Load 宽度 | 128 bit | **256 bit**（2×128） |
| 输出类型 | uint32_t | **uint64_t** |
| SF 协作(SF_VEC_SIZE=16) | 2 thread/SF | **1 thread/SF**，无 shuffle |

核心思路：增加每次 memory load 后的计算量，隐藏 L1TEX scoreboard stall（约 7 cycle，占 CPI ~40%）。

---

## 6. opt_quantize_with_block_size_adaptive 详解

自适应 4/6 选择 kernel。外层结构（三层循环、256-bit load、padding 处理）与 v1 完全相同，
唯一区别是调用 `cvt_warp_fp16_to_fp4_adaptive` 替代 `cvt_warp_fp16_to_fp4_impl_opt`。

### Launch 配置

```
__launch_bounds__(512, 3)   // 比 v1 少 1 block/SM
                            // 寄存器预算 = 65536 / (512×3) = 42 regs/thread
                            // 实际编译 ~40 regs，8 STL/LDL spill（可接受）
                            // 若强制 (512,4) 即 32 regs：spill +250%，延迟 +7%
```

### Kernel 外层（第 1224-1289 行）

与 v1 相同的三层循环：

```c++
asm volatile("griddepcontrol.wait;");  // SM100：等前序 kernel
for (rowIdx = blockIdx.x; rowIdx < numPaddedRowsForSf; rowIdx += gridDim.x)   // 行
  for (batchIdx = 0; batchIdx < numbatches; batchIdx++)                         // batch
    for (colIdx = threadIdx.x; colIdx < numColThreadsForSf; colIdx += blockDim.x)  // 列(每thread 16元素)
```

每个 thread 的工作：
1. `cvt_quant_get_sf_out_offset` — 根据 SWIZZLED/LINEAR layout 算 SF 写入地址
2. padding 区域：输出和 SF 写零
3. 有效区域：`load_256bit` 加载 32 字节 → `cvt_warp_fp16_to_fp4_adaptive` → 写回 `uint64_t`

### `cvt_warp_fp16_to_fp4_adaptive` 核心实现（第 1089-1196 行）

#### Step 1: 求 vecMax（第 1095-1111 行）

```c++
auto localMax = cuda_abs(vec.elts[0]);
for (i = 1..7)
    localMax = cuda_max(localMax, cuda_abs(vec.elts[i]));
// SF_VEC_SIZE=32 时跨 thread 归约：
if constexpr (CVT_NUM_THREADS_PER_SF == 2)
    localMax = cuda_max(__shfl_xor_sync(-1, localMax, 1), localMax);
float vecMax = float(cuda_max(localMax.x, localMax.y));
```

对 8 个 half2（16 个元素）逐分量取绝对值并求 max。`localMax` 是 half2，最后取 x/y 的 max 得 float 标量。

#### Step 2: 计算两个 SF 候选（第 1114-1118 行）

```c++
float sf_hp = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));  // r=6 的 SF（精确 float）
__nv_fp8_e4m3 sf_6_e4m3 = __nv_fp8_e4m3(sf_hp);          // cast FP8
__nv_fp8_e4m3 sf_4_e4m3 = __nv_fp8_e4m3(sf_hp * 1.5f);   // r=4 的 SF = r=6 × 1.5
float rcp_SFScale = reciprocal_approximate_ftz(SFScaleVal); // 1/global_scale，后面复用
```

#### Step 3: 准备输入引用（第 1123-1126 行）

```c++
using Arr4Ref = HalfVecT const (&)[4];
Arr4Ref lo = reinterpret_cast<Arr4Ref>(vec.elts[0]);  // 前 8 个元素（零拷贝）
Arr4Ref hi = reinterpret_cast<Arr4Ref>(vec.elts[4]);  // 后 8 个元素（零拷贝）
```

16 个元素拆成 lo/hi 各 8 个，因为 `fake_quant_e2m1_8` 一次处理 8 个（控制寄存器峰值）。

#### Step 4: r=6 fake-quant + 误差（第 1131-1145 行）

```c++
float best_err = 0.0f;
uint32_t e2m1_lo, e2m1_hi;
__nv_fp8_e4m3 sf_best = sf_6_e4m3;     // 先假设 r=6 胜出
{   // ← 作用域开始：sf_f/decodeScale/outputScale 在 } 处死亡，释放 ~3 regs
    float sf_f = static_cast<float>(sf_6_e4m3);              // FP8 读回 float
    float decodeScale = sf_f * rcp_SFScale;                   // SF_fp8 / global_scale（反量化用）
    float outputScale = vecMax != 0
        ? reciprocal_approximate_ftz(decodeScale) : 0.0f;     // global_scale / SF_fp8（量化用）
    e2m1_lo = fake_quant_e2m1_8<Rule>(lo, outputScale, decodeScale, best_err);  // 前 8 个
    e2m1_hi = fake_quant_e2m1_8<Rule>(hi, outputScale, decodeScale, best_err);  // 后 8 个
}   // ← sf_f, decodeScale, outputScale 寄存器释放
```

`best_err` 通过引用在两次调用中累加（16 个元素的总误差）。

#### `fake_quant_e2m1_8` 内部（第 970-1072 行）

对 8 个元素做 **量化 → 反量化 → 误差计算**：

**量化（half 精度路径）**：
```c++
HalfType scale_vec = __float2half2_rn(outputScale);
HalfType sq0 = __hmul2(h2[0], scale_vec);   // 1 条 HMUL2 指令/pair
HalfType sq1 = __hmul2(h2[1], scale_vec);   // （比 v1 的 float 路径省指令）
HalfType sq2 = __hmul2(h2[2], scale_vec);
HalfType sq3 = __hmul2(h2[3], scale_vec);
// PTX：直接 f16x2 → e2m1x2（无需经过 float）
asm("cvt.rn.satfinite.e2m1x2.f16x2 byte0, sq0;");
asm("cvt.rn.satfinite.e2m1x2.f16x2 byte1, sq1;");
asm("cvt.rn.satfinite.e2m1x2.f16x2 byte2, sq2;");
asm("cvt.rn.satfinite.e2m1x2.f16x2 byte3, sq3;");
asm("mov.b32 %0, {byte0, byte1, byte2, byte3};");  // → uint32_t e2m1_packed
```

**反量化 + 误差（对 byte0..byte3 各展开一次）**：
```c++
// 反量化
asm("cvt.rn.f16x2.e2m1x2 %0, b0;" ...);   // e2m1 → f16x2
// 误差
float2 orig = __half22float2(h2[IDX]);      // 原始值
float2 dq_f = __half22float2(dq_h);         // 反量化值
dq_f.x *= decodeScale;                       // 还原到原始 scale
dq_f.y *= decodeScale;
float dx = dq_f.x - orig.x;
float dy = dq_f.y - orig.y;
if (Rule == MSE)      err += dx*dx + dy*dy;
if (Rule == MAE)      err += fabsf(dx) + fabsf(dy);
if (Rule == ABS_MAX)  err = fmaxf(err, fmaxf(fabsf(dx), fabsf(dy)));
```

`DEQUANT_BYTE` 和 `ERROR_PAIR` 宏交替展开，编译器可 interleave 反量化与误差计算提高 ILP。

#### Step 5: r=4 fake-quant + 误差（第 1149-1157 行）

```c++
float err_4 = 0.0f;
uint32_t e2m1_4_lo, e2m1_4_hi;
{
    float sf_f = static_cast<float>(sf_4_e4m3);
    float decodeScale = sf_f * rcp_SFScale;
    float outputScale = vecMax != 0 ? reciprocal_approximate_ftz(decodeScale) : 0.0f;
    e2m1_4_lo = fake_quant_e2m1_8<Rule>(lo, outputScale, decodeScale, err_4);
    e2m1_4_hi = fake_quant_e2m1_8<Rule>(hi, outputScale, decodeScale, err_4);
}
```

与 Step 4 对称，用 `sf_4_e4m3`（映射范围 [-4,4]），独立误差累加器 `err_4`。

#### Step 6: 跨 thread 误差归约（第 1160-1172 行，仅 SF_VEC_SIZE=32）

```c++
if constexpr (CVT_NUM_THREADS_PER_SF == 2) {
    if constexpr (Rule == ABS_MAX) {
        best_err = fmaxf(best_err, __shfl_xor_sync(-1, best_err, 1));
        err_4    = fmaxf(err_4,    __shfl_xor_sync(-1, err_4, 1));
    } else {  // MSE or MAE
        best_err += __shfl_xor_sync(-1, best_err, 1);
        err_4    += __shfl_xor_sync(-1, err_4, 1);
    }
}
```

两个 thread 各算了 16 个元素的误差，需归约到一致结论。MSE/MAE 加法归约，ABS_MAX 取 max。

#### Step 7: 选胜出者 + 写回（第 1177-1192 行）

```c++
if (err_4 < best_err) {       // r=4 误差更小 → 覆盖
    e2m1_lo = e2m1_4_lo;
    e2m1_hi = e2m1_4_hi;
    sf_best = sf_4_e4m3;
}
if (SFout) *SFout = sf_best.__x;   // 写 1 byte FP8 SF
// 两个 uint32_t 打包成 uint64_t
asm volatile("mov.b64 %0, {%1, %2};" : "=l"(e2m1_out) : "r"(e2m1_lo), "r"(e2m1_hi));
return e2m1_out;
```

默认 r=6 胜出（Step 4 已存入）。若 r=4 更优则覆盖。decoder 无需知道选了哪个 r——
SF 已经编码了这个信息，反量化统一用 `x = e2m1_val × sf_fp8 / global_scale`。

### 与 v1 的关键差异总结

| | v1 (static) | adaptive |
|---|---|---|
| `__launch_bounds__` | (512, 4), 32 regs | **(512, 3), 42 regs** |
| 量化次数 | 1 次（r=6） | **2 次**（r=6 + r=4） |
| fake-quant 精度 | float 路径 | **half 路径**（省指令，精度够用于误差比较） |
| 寄存器管理 | 无需特殊处理 | **`{}` 作用域 + lo/hi 拆分**控制寄存器生命周期 |
| 额外计算 | 无 | **反量化 + 误差累加 + 跨 thread 归约 + 比较选择** |

---

## 7. GEMM 执行后端

量化后的 FP4 矩阵乘法按优先级选择（`nvfp4_gemm.py`）：

1. **CuteDSL** — Blackwell (SM100/103) 专用，JIT 编译，性能最优
2. **CUTLASS** — 需要 K%32==0, N%32==0，swizzled scale layout
3. **cuBLASLt** — 通用 fallback，swizzled scale layout
4. **CUDA Core** — 小 M（≤16）decode 场景，linear scale layout
