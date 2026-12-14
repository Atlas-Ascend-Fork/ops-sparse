# aclsparseAxpyi

稀疏向量加：把 `alpha * xVal[k]` 累加到 `y[xInd[k] - idxBase]`。仅触碰非零元对应的 `y` 位置，不做全量 `y` 扫描。

## 1 产品支持

| 产品 | 架构目录 | 状态 |
| --- | --- | --- |
| Atlas A2 训练/推理系列（Ascend 910B） | `arch22/` | 已实现，真机 **10/10** 通过；性能 1/8 点达预算（2026-12-07 重测） |
| Atlas A3 系列 | `arch35/` | 规划中（A3 提供原生 `Scatter`，可去掉标量写回） |

数据类型：`float32`、`float16`、`bfloat16` 均支持。bf16 无向量化 Cast 通路（`Cast<float, bfloat16_t>` 与 `Cast<int32_t,int16_t>` 均被 bisheng 拒绝），改由标量位运算完成转换、并强制走 `SlowPath`，**正确但不是性能路径**（见第 7 节）。

## 2 接口

```c
aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t      handle,
                                 int64_t                nnz,
                                 const void            *alpha,
                                 const void            *xVal,
                                 const void            *xInd,
                                 void                  *y,
                                 int64_t                yLen,
                                 aclsparseIndexBase_t   idxBase,
                                 aclDataType            valueType);
```

> 签名以 `include/cann_ops_sparse.h` 为准；上表按 host 侧 `ValidateAxpyiParams` 的参数序整理。

### 参数

| 参数 | 方向 | 说明 |
| --- | --- | --- |
| `handle` | in | 稀疏句柄，不可为 `nullptr` |
| `nnz` | in | 非零元个数，须 `>= 0` |
| `alpha` | in | host 侧标量指针（与 cuSPARSE host pointer mode 一致），不可为空；**其 C 类型随 `valueType`**（FP32 为 4 字节 float，FP16/BF16 为 2 字节），host 侧解码为 float 后下发 kernel |
| `xVal` | in | 非零元值数组，长度 `nnz`，类型由 `valueType` 指定 |
| `xInd` | in | 非零元下标数组，长度 `nnz`，`int32_t`，取值域 `[idxBase, idxBase + yLen)` |
| `y` | in/out | 稠密向量，长度 `yLen`，原地累加 |
| `yLen` | in | `y` 的长度，须 `>= 0` |
| `idxBase` | in | 下标基址，`ACL_SPARSE_INDEX_BASE_ZERO` 或 `ACL_SPARSE_INDEX_BASE_ONE` |
| `valueType` | in | `xVal` / `y` 的元素类型 |

### 返回值

`ACL_SPARSE_STATUS_SUCCESS` 表示成功。参数非法时返回对应的 `ACL_SPARSE_STATUS_*` 并在 `stderr` 打印一行可定位的说明（如 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）。

## 3 语义

对每个 `k in [0, nnz)`：

```
i = xInd[k] - idxBase
y[i] = y[i] + alpha * xVal[k]
```

`nnz == 0` 时不做任何事，直接返回成功。

### 边界约定

| 情形 | 行为 |
| --- | --- |
| `nnz == 0` | 成功返回，`y` 不变 |
| `yLen == 0` 且 `nnz > 0` | 参数非法（下标必越界），host 侧拦截，返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 下标越界（`i < 0` 或 `i >= yLen`） | **由 kernel 逐 tile 的 min/max 预检拦截**：该 tile 整体跳过、不写回，避免脏写；host 侧不做 D2H 校验 |
| 下标重复 | 任务书定义为未定义行为，由调用方保证不重复；kernel 不做去重。同一 tile 内重复取「最后一次覆盖」，跨 tile 为读改写累加；SlowPath 逐元素读改写为「依次累加」。差异均属 UB 范畴，不得依赖 |
| 下标有序 | 不要求。有序时每个 tile 的跨度≈`tn`，可稳定落在 FastPath；乱序或跨度过大会落入 SlowPath，性能显著下降 |

**host 侧不下发 D2H 拷贝**，因此索引值域、是否重复、是否有序均不在 host 校验范围内——这是为了不让一次校验把 host 开销推到 µs 级以上。

## 4 参数校验顺序（与任务书 §2.5 一致）

1. `handle` 非空
2. `nnz`、`yLen` 非负
3. `alpha` 非空
4. `xVal` / `xInd` / `y` 按规模活跃性判空（`nnz > 0` 才要求 `xVal` / `xInd` 非空；`yLen > 0` 才要求 `y` 非空）
5. `valueType`、`idxBase` 枚举合法性

## 5 实现结构（arch22 / A2）

### 5.1 分核

`nnz` 按核均分（`nnzPerCore = ceil(nnz / coreNum)`，且不小于 `AXPYI_MIN_NNZ_PER_CORE`），每核从 `nnzStart = blockIdx * nnzPerCore` 起处理 `nnzCount` 个元素。

### 5.2 分块与分支

每核以 `AXPYI_TILE_LENGTH = 1024` 为一块，块内**按固定顺序四路择一**，前一路成功即不再下探：

| 序 | 路径 | 触发条件 | 做法 |
| --- | --- | --- | --- |
| ① | **SpanSweep** | fp32、等步长、`s ≥ 2`、`tn ≥ 32` | 按 16 KB 块整段读入 UB → 块内标量改命中位 → 整段写回；描述符数≈`2×⌈span/16KB⌉` |
| ② | **StridedWrite** | fp32、等步长，且 `s = 1`（稠密窗口）或 `s ≥ 8` | 一条跨步描述符发 `tn` 个 4 B 块（`s = 1` 时改为 2 条整段描述符） |
| ③ | **FastPath** | `span <= AXPYI_GATHER_SPAN_MAX`（8000）**且非 bf16** | 整段 `DataCopyPad` 读 `y[minIdx .. maxIdx]`；`Gather` 取数、向量加乘；**逐元素 32B 槽写回** |
| ④ | **SlowPath** | 其余（含 `valueType == ACL_BF16`、非等步长、`span > 8000`） | 逐元素 32B 槽读-改-写（每 `AXPYI_SCALAR_BATCH = 1024` 个元素建一次同步链）；bf16 在此路径用标量位运算转换 |

为何要 ①②：在等步长 `s = 10–100` 的基准点上，单元素 4 B 块实测约 **34 ns/块**（固定开销主导，与字节量无关），而连续 16 KB 块可跑到 GB/s 量级；故「多搬字节、少发描述符」是净赚。`s = 10` 时一条 16 KB 块只含 410 个命中位，仍有 2.5× 以上收益。

`AXPYI_GATHER_SPAN_MAX = 8000`（`span * 4 B = 32 KB`）是**硬约束**，不是调优参数：A2 上单块 128 KB（`span = 32000`）的 `DataCopyPad` 会导致 kernel 挂死，128→64 KB 可复现地解除挂死，64→32 KB 为留余量取的值。此限制仅约束③FastPath，不影响①；①的分块上限另由 `AXPYI_SPAN_CHUNK` 控制。

> **版本说明（2026-12-07 晚）**：① SpanSweep 与② StridedWrite 为本日新增，已编译（`rc=0`）并在容器 `7223b600488c` 真机 **12/12 通过**；同时删除了早前的 `bOrdered` 整段回写分支（D-1 根因）。本地 `03_代码` 副本与远端逐文件 MD5 一致。
>
> **版本说明（2026-12-08）**：SpanSweep 的**整段回写**被评审指出会覆盖他核已累加结果（与 D-1 同类），已复现（旧码 12/13，`TC13` 报 `idx 9542` 错值）并改为**只写命中位置**；新增编译期开关 `AXPYI_ASSUME_SORTED_IDX`（默认 0）。代价：同机 P8 249.40→329.50 µs、P7 131.62→168.28 µs。详见 `docs/design.md` §6.8。

### 5.3 写回

A2 的 `Scatter` 在 `dav_c220/kernel_operator_vec_scatter_impl.h` 中为空桩（仅 `ASCEND_REPORT_NOT_SUPPORT`），**不可用**。此外 `SetAtomicAdd` 对 `DataCopyPad` 静默无效（不报错、不生效），故不能用原子加绕过读回。因此写回有三条路：

- **SpanSweep（①）**：16 KB 块整段读回 → 块内标量改 → 整段写回；读-改-写窗口连续，不存在跨核覆盖（每个 y 位置只被一个 tile 命中）。
- **StridedWrite（②）**：跨步多块描述符一次下发，只写命中元素；`s = 1` 时读回→向量乘加→整段写。
- **槽写回（③④）**：逐元素 32 B 槽落位（`StoreSlots`）。原「连续索引快速路径」（`span == tn` 时整段 `DataCopyPad`，省去 `tn` 次标量写）已于 2026-12-06 删除——正是它造成跨核整段覆盖（D-1）。

### 5.4 关键常量

| 宏 | 值 | 含义 |
| --- | --- | --- |
| `AXPYI_TILE_LENGTH` | 1024 | 单块元素数 |
| `AXPYI_MIN_NNZ_PER_CORE` | **16** | 单核最少处理元素数；`nnzPerCore` 低于此值按此值计。取 16 是因每核 16 元素已足够摊平启动开销；早期取 512 会让 1K 规模只开到 2 个核（P1 实测慢约 30×）。host 侧直接引用本宏，不得写裸字面量 |
| `AXPYI_GATHER_SPAN_MAX` | 8000 | FastPath 允许的最大下标跨度（硬限制） |
| `AXPYI_SCALAR_SLOT_BYTES` | 32 | SlowPath 单元素槽字节数（`DataCopyPad` 的 UB 侧对齐要求） |
| `AXPYI_SCALAR_BATCH` | **1024** | SlowPath 每批处理的元素数（原 64；事件开销摊薄后实测更快） |
| `AXPYI_SCAN_VEC` | **1** | 向量化下标扫描（`Cast`+`Reduce`+`ArithProgression`）；置 0 退回逐元素 `ScalarScan`，结果一致 |
| `AXPYI_STRIDED_WRITE` | **1** | 启用跨步多块写回；置 0 回落 FastPath/SlowPath |
| `AXPYI_SPAN_SWEEP` | **1** | 启用整段连续扫写；置 0 直接用跨步写回 |
| `AXPYI_ASSUME_SORTED_IDX` | **0** | 允许扫写整段回写（须调用方保证 `xInd` 非递减）；默认 0 = 只写命中位置，安全 |
| `AXPYI_SPAN_CHUNK` | **4096** | 扫写分块元素数上限（4096 × 4 B = 16 KB） |

## 6 测试

```bash
bash build.sh --ops=axpyi --soc=ascend910b3
export LD_LIBRARY_PATH=$PWD/build_out/lib64:$LD_LIBRARY_PATH
./build/test/axpyi/axpyi_test
```

覆盖：`fp32` 基本、`idxBase=1`、`alpha=0`、`fp16`、**`bf16`**、`nnz=0`、尾块 37 元素、`yLen=1`、错误路径（含 `yLen==0 && nnz>0`）、**D-1 跨核 span 重叠回归（TC10）**、**满稠密（TC11）**、**等步长 20 / span > 8000（TC12）**、**扫写跨核覆盖回归（TC13）**、**fp16/bf16 `alpha` 解码回归（TC14/TC15）**。当前 **15/15 通过**（CANN 9.1.0 与 9.2.2 两环境各自从零 clone 复编，结果一致）。

### 性能（实测，wall-clock，含 host 开销）

容器 `7223b600488c`（＝HiDevLab WebIDE 同一容器），bene CANN 26.2 rc1 / Ascend910 ×2；`--bench`（旧版为环境变量 `AXPYI_BENCH=1`，下表数据均以旧开关采集）；官方评测使用 `msprof` 设备时间，与下表口径不同。

> **口径变更（2026-12-07 晚）**：下表为**同一机器上的 v6→当前版对照**，取代此前其它实例的数据。绝对 µs 随机器漂移很大（同一份 v6 在实例 `7808831aca1a` 上 P8 = 857 µs，在本容器上 = 3418.7 µs，相差 4 倍），**因此只能同机对比，不得与其它机器的数字混写**。

| 点 | yLen | nnz | v6 µs | 当前 µs | 提速 | 预算 µs | 比值 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | 100K | 1K | 22.14 | **13.42** | 1.65× | 23.3 | **0.58×** | 达标 |
| P2 | 10K | 100K | 126.58 | **35.20** | 3.60× | 19.3 | 1.82× | 超预算 |
| P3 | 1M | 10K | 76.41 | **37.14** | 2.06× | 19.3 | 1.92× | 超预算 |
| P4 | 1M | 50K | 352.23 | **113.14** | 3.11× | 21.3 | 5.31× | 超预算 |
| P5 | 1M | 100K | 691.35 | **232.43** | 2.97× | 26.7 | 8.71× | 超预算 |
| P6 | 5M | 50K | 358.35 | **133.48** | 2.68× | 21.3 | 6.27× | 超预算 |
| P7 | 5M | 250K | 1720.90 | **518.22** | 3.32× | 40.0 | 12.96× | 超预算 |
| P8 | 10M | 500K | 3418.70 | **1019.97** | **3.35×** | 83.3 | 12.24× | 超预算 |

**1 点达标（P1），但全点位相对 v6 提速 2.68×–3.60×。** P8 三次重复 1016.33/1017.46/1019.97（偏差 0.2%）。

> **2026-12-08 复测（容器 `31cc51fcf0d8`，修复跨核覆盖之后）**：上表是 `7223b600488c` 的**修复前**数据，与新机器不可比（同码 P8 旧容器 1019.97 µs、新容器修复前 249.40 µs）。新机同机前后对照：P5 56.79→83.73 µs、P6 46.62→48.62、P7 131.62→168.28、P8 249.40→329.50（单次采样）。即 P7/P8 各慢约 28%/32%，换来的是扫写在乱序下标下的正确性（`docs/design.md` §6.8、自测报告 §0.8）。绝对达标情况不变：P8 仍为预算 83.3 µs 的 3.96 倍。

**可达上限（消融实测）**：把扫写的读回与累加整段去掉、只保留写描述符，P8 仍有 **818.6/821.6 µs = 9.8× 预算**——即读侧归零也不达标。

## 7 已知限制

1. **性能未全达标**：P2–P8 超预算 1.82×–12.96×；已相对 v6 同机提速 2.68×–3.60×（P8 3418.7 → 1019.97 µs）。已排除的原因：tile 长度、`V_S` 冗余同步、标量写回次数（三者实测影响均 ≤4%）。**按 `y` 分段重构已于 2026-12-07 实现、上机、证伪并回滚**：结果为 5/8 通过、P2–P8 恶化到 89×–1258×。根因是 A2 无 `Scatter`，UB 内分散累加只能走标量通路，实测 **~230 ns/元素**，而逐元素 DMA 为 **~1.7 ns/元素**（慢 135 倍）。另已实测：**读侧归零后 P8 仍需 819 µs（9.8× 预算）**，故达标受硬件约束阻断，不是参数未调优。
2. **`SlowPath` 已被真实覆盖**：`TC05_bf16_basic` 强制走 SlowPath；`TC12_fp32_stride20`（`span ≈ 20460 > 8000`）已补上 fp32 大跨度用例并通过。基准 P2–P8 亦命中该分支（`hI[i] = i % yLen`）。
   - **2026-12-06 确证**：基准数据实测为 `hI[i] = i % yLen`，凡 `yLen > 8000` 的点**确定**有 tile 落入该分支（P3 单点 96 个、P2–P8 共 256 个），与「一次未执行」不相容；且该结果与 9.38 µs 的读数矛盾，详见自测报告 §4.5。该项已不再是待核项，而是**性能数据作废重测的理由**。
3. **`SlowPath` 性能差**：每元素两次单元素 DMA，每 64 个元素一次 `PipeBarrier<PIPE_ALL>`。若真实矩阵大量落入该分支，耗时会到毫秒级。
4. **`bf16` 已支持但无向量通路**：`Cast<float, bfloat16_t>` 报 `not support bf16 type cast`，`Cast<int32_t, int16_t>` 报 `no matching CastIntrinsicsImpl`，故转换改为标量位运算（bf16 与 fp32 高 16 位同构；回写用 RNE）并强制走 SlowPath。**正确但慢**，且 8 个基准点均为 fp32，不影响性能表口径。
5. **~~整段写回假设核间跨度不重叠~~ 已修复并真机验证（2026-12-07，12/12 通过，含 TC10 专测）**：FastPath 已删除整段回写，改为只写回本 tile 命中的 `tn` 个元素。地址级模拟（索引唯一 + 跨核 span 重叠）修复前为 **11.3% 元素错误**，修复后 **0 错误**。
   - 残留风险：重复下标仍属 UB，跨核并发读改写结果不确定，由调用方保证不重复。
   - **2026-12-08 补完扫写路径**：同一缺陷在 `SpanSweep` 中仍存在（整段回写），由评审指出、已复现（旧码 12/13）并修复为只写命中位置；`TC13` 回归通过。**引用「整段扫写」的性能收益必须同时写这条代价**（P7/P8 慢约 30%）。
6. **下标重复为未定义行为**：两条路径对重复下标的处理不一致（见 §3），由调用方保证不重复。

## 8 目录

```
sparse/axpyi/
├── README.md                 本文件
└── arch22/
    ├── axpyi_tiling_data.h   tiling 结构与常量
    ├── axpyi_kernel.h        kernel 类声明
    ├── axpyi_kernel.cpp      kernel 实现（FastPath / SlowPath / 写回）
    └── axpyi_host.cpp        host 侧校验、tiling、下发
```