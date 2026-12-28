# Axpyi算子

> developer-doc 依据算子代码编写，面向使用者。

## 算子概述

`aclsparseAxpyi` 算子把稀疏向量 `X` 按标量 `alpha` 缩放后，累加到稠密向量 `Y` 的对应索引位置，原地更新 `Y`。对 `X` 中每个非零元素执行：

```text
Y[X.indices[i]] = alpha * X.values[i] + Y[X.indices[i]],  i ∈ [0, X.nnz)
```

该接口为 Generic API（描述符模式），对标 cuSPARSE `cusparseAxpyi` / Sparse BLAS Level-1 `cblas_?axpyi`，典型场景是共轭梯度法（CG）、BiCGStab、GMRES 等稀疏迭代求解器中的残差与搜索方向向量更新。

关键语义说明：

- **idxBase 处理**：当 `X.idxBase = ACL_SPARSE_INDEX_BASE_ONE` 时，`indices` 基于 1，内部访问 `Y` 时减 1 调整；`X.idxBase = ACL_SPARSE_INDEX_BASE_ZERO` 时直接使用。`aclsparseAxpyi` 的 `idxBase` 形参须与 `X.idxBase` 一致，否则返回参数错误。
- **索引排序**：允许 `indices` 未排序，算子不依赖排序假设。
- **索引唯一**：`indices` 两两互异是 API 契约。索引互异 ⇒ 各核写入的地址互不重叠 ⇒ 读-改-写无需原子；若出现重复索引，多核并发写同一地址，结果不确定（重复索引属未定义行为，与 cuSPARSE 一致）。
- **索引越界**：算子不做运行时索引值校验（host 侧无法读取 device 内存）。调用方需保证 `indices[i] - idxBase ∈ [0, Y.nums)`，越界访问行为未定义。
- **精度**：累加在 FP32 上完成，末端按 `valueType` 单次舍入。FP32 目的地址走「核内缩放 + 32B 槽展开 + 只散写增量 + 原子加」，一次 FP32 加法即单次舍入；同 dtype 的 FP16/BF16 目的地址读回原值后在 FP32 上加，末端舍入一次。
- **混合累加路径（可选）**：`vecX.valueType ∈ {FP16, BF16}` 且 `vecY.valueType == ACL_FLOAT` 时，核内把 `x_val` 升为 FP32 后累加到 FP32 的 `Y`（`alpha` 按 FP32 读取）。
- **alpha = 0**：直接返回成功，不启动 kernel，`Y` 与输入逐位一致（不会出现 `-0.0 + 0.0` 的符号翻转）。该行为按任务书“`alpha = 0` 结果与输入 `y` 逐位一致”的契约实现，属于与严格 IEEE 逐元素语义（`y + 0 * x`，如 cuSPARSE 在 `X.values` 含 NaN/Inf 时会传播 NaN）的已知语义差异：`X.values` 含 NaN/Inf 时本算子仍返回 `Y` 的逐位副本，由用例 `degenerate/alpha_zero_nonfinite` 固化该约定。
- **alpha 指针模式**：`alpha` 按 Host 指针解引用，仅支持 `ACL_SPARSE_POINTER_MODE_HOST`；`handle` 设为 DEVICE 指针模式时返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- **stream 前置条件**：调用前须通过 `aclsparseSetStream` 为 `handle` 绑定非空 stream，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- **nnz = 0**：直接返回成功，不启动 kernel，`Y` 保持原值。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclsparseAxpyi | 稀疏向量按 alpha 缩放后累加到稠密向量的指定索引位置，原地更新 Y |

## 算子执行接口

### aclsparseAxpyi

#### 产品支持情况

- Ascend 950PR&950DT系列产品（arch35）：支持
- Atlas A3系列产品（arch22）：支持
- Atlas A2系列产品（arch22）：支持

#### 函数原型

```cpp
aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t handle, const void* alpha,
                                 aclsparseConstSpVecDescr_t vecX, aclsparseDnVecDescr_t vecY,
                                 aclsparseIndexBase_t idxBase)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄，携带 stream 等信息，不可为 nullptr，须先调用 `aclsparseSetStream` 绑定 stream，Host 内存 |
| alpha | 输入 | const void* | 标量缩放系数，**Host 指针**（`ACL_SPARSE_POINTER_MODE_HOST`），其元素类型与 `vecX.valueType` 一致（FP32 / FP16 / BF16 各按对应宽度读取；混合累加路径按 FP32 读取），Host 内存 |
| vecX | 输入 | aclsparseConstSpVecDescr_t | 稀疏向量描述符（const，只读）。含 size、nnz、indices[nnz]、values[nnz]、idxType、idxBase、valueType；`nnz <= size <= vecY.nums`；Host(descr) / Device(data) 内存 |
| vecY | 输入/输出 | aclsparseDnVecDescr_t | 稠密向量描述符，其 values[nums] 被 `X` 原地累加写入。`valueType` 须与 `vecX.valueType` 一致，或为混合累加路径 `ACL_FLOAT`；`stride` 必须为 1；Host(descr) / Device(data) 内存 |
| idxBase | 输入 | aclsparseIndexBase_t | 索引基址，须与 `vecX.idxBase` 一致（ZERO / ONE），Host 内存 |

> vecX 的 `indices` 与 `values` 为 Device 内存指针，由描述符创建时（`aclsparseCreateConstSpVec` / `aclsparseCreateSpVec`）传入；vecY 的 `values` 同理由 `aclsparseCreateDnVec` 传入。

#### 支持的数据类型

| 数据类型 | aclDataType | 说明 |
|----------|-------------|------|
| FP32 | ACL_FLOAT | 单精度浮点，valSize = 4 bytes |
| FP16 | ACL_FLOAT16 | 半精度浮点，valSize = 2 bytes |
| BF16 | ACL_BF16 | bfloat16，valSize = 2 bytes |

| 索引类型 | aclsparseIndexType_t | 说明 |
|----------|----------------------|------|
| I32 | ACL_SPARSE_INDEX_32I | 32 位有符号整数 |
| I64 | ACL_SPARSE_INDEX_64I | 64 位有符号整数 |

| 索引基址 | aclsparseIndexBase_t | 说明 |
|----------|----------------------|------|
| ZERO | ACL_SPARSE_INDEX_BASE_ZERO | 0-based 索引，`indices[i]` 直接用作 Y 偏移 |
| ONE | ACL_SPARSE_INDEX_BASE_ONE | 1-based 索引，内部访问 Y 时减 1 |

> arch22 与 arch35 支持的 dtype / 索引类型范围一致；差异在实现路径上，见下节。

#### 约束说明

**shape 约束**：

- `vecX.nnz >= 0`、`vecX.size >= 0`、`vecY.nums >= 0`。
- `vecX.nnz <= vecX.size <= vecY.nums`（稀疏向量须落在稠密向量内），违反返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `vecX.nnz` 不得超过 `UINT32_MAX`（受多核切分参数类型限制）。

**dtype 约束**：

- `vecX.valueType` 必须为 `ACL_FLOAT` / `ACL_FLOAT16` / `ACL_BF16` 之一，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- `vecX.idxType` 必须为 `ACL_SPARSE_INDEX_32I` / `ACL_SPARSE_INDEX_64I` 之一，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- `vecX.idxBase` / `idxBase` 必须为 `ACL_SPARSE_INDEX_BASE_ZERO` / `ACL_SPARSE_INDEX_BASE_ONE` 之一且两者一致，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `vecX.valueType == vecY.valueType`，或混合累加路径 `vecX.valueType ∈ {FP16, BF16}` 且 `vecY.valueType == ACL_FLOAT`；其他组合返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- `handle` 的指针模式须为 `ACL_SPARSE_POINTER_MODE_HOST`（`alpha` 在 Host 上解引用）；DEVICE 模式返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- `vecY.stride == 1`，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。

**指针约束**：

- `handle` 不可为 nullptr，否则返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；且须先调用 `aclsparseSetStream` 绑定 stream，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `alpha` 不可为 nullptr（Host 指针模式），否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `vecX`、`vecY` 描述符不可为 nullptr，且描述符签名须分别匹配 SpVec / DnVec（传入错型或损坏的描述符返回 `ACL_SPARSE_STATUS_INVALID_VALUE`）。
- `nnz > 0` 时，`vecX.indices`、`vecX.values`、`vecY.values` 均不可为 nullptr，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `nnz == 0` 或 `alpha == 0` 时，不访问数据指针，快速返回成功。

**输入数据契约（调用方前置条件）**：`vecX.indices[i] - idxBase ∈ [0, vecY.nums)` 且两两互异。算子不对索引值域与唯一性做运行时校验（host 侧无法读取 device 内存），越界或重复的后果由调用方承担，与 cuSPARSE 行为一致。

**异步执行**：函数异步执行，kernel 入队到 `handle` 关联的 stream 后立即返回，结果可能尚未就绪。调用后需通过 `aclrtSynchronizeStream(stream)` 同步后再读取 `vecY.values`。

**workspace**：本算子无需 workspace，无额外 Device 内存分配。

**实现路径差异（arch22）**：FP32 目的地址（含混合累加路径）按 1024 entry 分块：MTE2 搬入本 tile 的索引与值（2 字节值在 UB 内 `Cast` 升为 FP32），一次 `Muls` 完成整块缩放，`Brcb` 把每个缩放值展开到独立 32B 槽，再由 MTE3 `SetAtomicAdd` 逐 entry 散写增量（每个 entry 一次 DMA，单次 FP32 加法即单次舍入）；分核配额 32 entry/核，小规模自动铺开。同 dtype 的 FP16/BF16 目的地址（C 接口与 PyTorch 封装层共用）采用读-改-写（gather → FP32 加 → 按目的类型一次舍入 → store，每个 entry 两次 DMA），无需整向量 cast。两条 kernel 路径都基于 AIV 核的 Ascend C kernel。

**实现路径差异（arch35）**：Kernel 使用 SIMT（`__simt_vf__` + `asc_vf_call`，每块 256 线程，grid-stride 循环），每个线程完成一次「`asc_ldcg` 读回 → FP32 累加 → 单次舍入写回」；索引与值、目的值均经 `asc_ldcg` 读取，偏移按 64 位计算；2 字节转换用位操作完成，索引互异 ⇒ 无需原子。

#### 支持的稀疏格式

- 稀疏向量格式：`aclsparseConstSpVecDescr_t`（size / nnz / indices / values / idxType / idxBase / valueType），即 COO 语义的一维稀疏向量；`nnz <= size`。
- 稠密向量格式：`aclsparseDnVecDescr_t`，一维、`stride == 1`。
- 不支持带 stride 的稠密向量（如列主序切片），调用前请自行 `.contiguous()`。

#### 返回值

| 返回值 | 含义 |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | 执行成功（含 `nnz == 0` / `alpha == 0` 快速返回路径） |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | `handle` 为 nullptr |
| ACL_SPARSE_STATUS_INVALID_VALUE | `alpha` / `vecX` / `vecY` 为 nullptr；`vecX` / `vecY` 描述符签名非 SpVec / DnVec（错型或损坏描述符）；`idxBase` 非法或与 `vecX.idxBase` 不一致；`vecX.size > vecY.nums`；`vecX.nnz > vecX.size`；`nnz > 0` 时 `indices` / `values` / `vecY.values` 为 nullptr；stream 未绑定 |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | `valueType` 不在 {FP32, FP16, BF16} 范围；`idxType` 不在 {I32, I64} 范围；`vecX`/`vecY` 的 `valueType` 既不相同也不属于混合累加路径；`vecY.stride != 1` |
| ACL_SPARSE_STATUS_INTERNAL_ERROR | `GetAivCoreCount()` 返回 0（设备异常） |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | kernel 下发失败 |

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparse.h"

int main()
{
    // 1. 初始化 ACL 与 ops-sparse 句柄，绑定 stream
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    aclsparseHandle_t handle = nullptr;
    aclsparseCreate(&handle);
    aclsparseSetStream(handle, stream);

    // 2. 准备数据：X.indices = [0, 2, 5, 7]，X.values = [1, 2, 3, 4]，y 全 10，alpha = 2
    //    预期 y = [12, 10, 14, 10, 10, 16, 10, 18]
    const int64_t size = 8;
    const int64_t nnz = 4;
    const float alpha = 2.0f;
    std::vector<int32_t> hIndices = {0, 2, 5, 7};
    std::vector<float> hValues = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> hY(size, 10.0f);

    void *dIndices = nullptr;
    void *dValues = nullptr;
    void *dY = nullptr;
    aclrtMalloc(&dIndices, nnz * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dValues, nnz * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dIndices, nnz * sizeof(int32_t), hIndices.data(), nnz * sizeof(int32_t),
                ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dValues, nnz * sizeof(float), hValues.data(), nnz * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dY, size * sizeof(float), hY.data(), size * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    // 3. 创建描述符（const 稀疏向量 + 稠密向量）
    aclsparseConstSpVecDescr_t vecX = nullptr;
    aclsparseCreateConstSpVec(&vecX, size, nnz, dIndices, dValues,
                              ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    aclsparseDnVecDescr_t vecY = nullptr;
    aclsparseCreateDnVec(&vecY, size, dY, ACL_FLOAT);

    // 4. 执行：y[idx[k]] += alpha * x_val[k]
    aclsparseStatus_t ret = aclsparseAxpyi(handle, &alpha, vecX, vecY, ACL_SPARSE_INDEX_BASE_ZERO);
    if (ret != ACL_SPARSE_STATUS_SUCCESS) {
        printf("aclsparseAxpyi failed: %d\n", static_cast<int>(ret));
        return 1;
    }
    aclrtSynchronizeStream(stream);

    // 5. 回读并校验
    std::vector<float> hResult(size, 0.0f);
    aclrtMemcpy(hResult.data(), size * sizeof(float), dY, size * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    for (int64_t i = 0; i < size; ++i) {
        printf("%.1f ", hResult[i]);
    }
    printf("\n");

    // 6. 释放
    aclsparseDestroySpVec(vecX);
    aclsparseDestroyDnVec(vecY);
    aclsparseDestroy(handle);
    aclrtFree(dIndices);
    aclrtFree(dValues);
    aclrtFree(dY);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```

预期输出如下：

```text
12.0 10.0 14.0 10.0 10.0 16.0 10.0 18.0
```

#### 对标说明

本算子对标 cuSPARSE `cusparseAxpyi`，对齐其语义与行为约定：

| 对标维度 | cuSPARSE `cusparseAxpyi` | 本算子 `aclsparseAxpyi` |
|----------|--------------------------|-------------------------|
| 接口风格 | Generic API（描述符模式：alpha + SpVec + DnVec） | Generic API（描述符模式，另显式传入 idxBase） |
| 核心语义 | `Y[X.indices[i]] += alpha * X.values[i]` | `Y[X.indices[i]] += alpha * X.values[i]` |
| idxBase 处理 | ONE 时内部减 1 | ONE 时内部减 1（统一用 `indices[i] - idxBase`） |
| 索引排序 / 重复 | 允许未排序；重复为未定义行为 | 允许未排序；重复为未定义行为 |
| 索引越界 | 不做运行时校验 | 不做运行时校验 |
| alpha = 0 | 按逐元素语义计算（`0 * NaN/Inf = NaN`，会传播 NaN） | 快速返回，不启动 kernel，`Y` 逐位一致；不传播 `0 * NaN/Inf`（已声明的语义差异） |
| workspace | 无 | 无 |
| 值类型 | FP32 / FP64 / FP16 / BF16 / Complex 等 | FP32 / FP16 / BF16（核心子集） |
| 索引类型 | I32 / I64 | I32 / I64 |

**差异说明**：FP64 / Complex64 暂不实现；精度上本算子在 FP32 上累加、末端单次舍入，与 cuSPARSE 的逐元素累加一致；`alpha = 0` 按任务书要求返回 `Y` 的逐位副本、不发射 kernel，当 `X.values` 含 NaN/Inf 时不传播 NaN，与严格执行 `y + 0 * x` 的 cuSPARSE 存在已知差异（见 `degenerate/alpha_zero_nonfinite` 用例）。

## PyTorch 层适配

`torch_extension` 提供 `torch_npu.sparse.aclsparse_axpyi`（见 `sparse/axpyi/torch_extension/`），签名为：

```python
def aclsparse_axpyi(alpha: float, x_val: torch.Tensor, x_ind: torch.Tensor, y: torch.Tensor) -> torch.Tensor
```

- 按值返回新张量，**不修改**调用方传入的 `y`；非连续张量自动 `.contiguous()`。
- `alpha == 0` / `nnz == 0` 直接返回 `y` 的副本，保证逐位一致且不发射 kernel（`x_val` 含 NaN/Inf 时同样不传播，见上文 `alpha = 0` 语义差异说明）。
- 所有 dtype 均单次 launch、O(nnz) 工作量：arch35（Ascend 950）走 SIMT 核；arch22 的 FP32 走原子累加路径，FP16/BF16 走同 dtype 原地读-改-写路径（FP32 加、末端单次舍入），不做整向量升精度/降精度转换。
- 索引值域校验按张量版本缓存：首次调用做一次范围检查，后续未修改的同一索引张量复用缓存结论；越界抛 `RuntimeError`。
- 前向专用，不注册 autograd；`requires_grad=True` 的输入会显式报错，请先对输入调用 `.detach()` 或传入 `requires_grad=False` 的张量（`torch.no_grad()` 不会清除张量已有的 `requires_grad`）。
