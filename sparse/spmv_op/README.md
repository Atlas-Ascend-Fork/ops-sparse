# aclsparseSpMVOp 算子文档

## 算子概述

**稀疏矩阵-向量乘法（带独立输出向量 + 可定制 epilogue）**。

计算如下表达式：

$$
\mathbf{Z}_i = \text{epilogue}\!\left(\alpha \sum_k \text{op}(A_{ik}) \cdot X_k + \beta \cdot Y_i\right)
$$

其中：
- $A$ 是 $m \times k$ 的稀疏矩阵（CSR 格式）
- $X$ 是长度 $k$ 的稠密向量（输入）
- $Y$ 是长度 $m$ 的稠密向量（额外的加法输入，与标准 SpMV 中"输出"角色不同）
- $Z$ 是长度 $m$ 的稠密向量（输出，可与 $Y$ 别名实现 in-place）
- $\alpha$, $\beta$ 是标量，可为 HOST 或 DEVICE 指针
- $\text{epilogue}$ 为自定义 elementwise 函数（NPU 侧固定为 identity，即不附加操作）

本算子对标 cuSPARSE `cusparseSpMVOp()` [EXPERIMENTAL]，主要特性：
- **确定性（bit-wise 可重复）**：ALG1/ALG2 均保证
- **FP32 运算**：arch35 保留 Priest 双重补偿点积；低精度存储在加载后提升到 FP32，epilogue 后转换到输出类型。arch22 使用其独立的补偿累加后端。
- **支持异步执行**：全部 7 个 API 函数均异步返回
- **支持未排序索引**
- **支持值更新（ALG1）**：可在不重建 descr/plan 的情况下更新 CSR 值数组

## 接口列表

| 接口名 | 说明 |
|--------|------|
| `aclsparseSpMVOp_bufferSize` | 获取 workspace 大小 |
| `aclsparseSpMVOp_createDescr` | 创建描述符并执行预处理 |
| `aclsparseSpMVOp_destroyDescr` | 销毁描述符 |
| `aclsparseSpMVOp_createPlan` | 创建执行计划 |
| `aclsparseSpMVOp_destroyPlan` | 销毁执行计划 |
| `aclsparseSpMVOp_setGlobalUserData` | 设置 epilogue 用户数据（NPU 侧为 no-op） |
| `aclsparseSpMVOp` | 执行计算 |

## 产品支持情况

| 产品系列 | 支持情况 |
|---------|---------|
| Ascend 950PR&950DT系列产品（arch35） | FP32 / FP16 / BF16 实现 |
| Atlas A2 / A3系列产品（arch22） | FP32 / FP16 / BF16 实现 |

## 接口详情

### aclsparseSpMVOp_bufferSize

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    size_t *bufferSize);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse 句柄 | Host |
| opA | IN | `aclsparseOperation_t` | op(A)，仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE` | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR 稀疏矩阵描述符 | Host |
| vecX | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 X（可为 NULL） | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 Y（可为 NULL） | Host |
| vecZ | IN | `aclsparseDnVecDescr_t` | 稠密向量 Z（可为 NULL） | Host |
| computeType | IN | `aclDataType` | 计算类型，仅 `ACL_FLOAT` | Host |
| alg | IN | `aclsparseSpMVOpAlg_t` | 算法选择 | Host |
| bufferSize | OUT | `size_t *` | 返回所需 workspace 字节数 | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| ALG1/DEFAULT | `bufferSize` 返回 0（无需 workspace） |
| ALG2 | `bufferSize` 返回 header + reorder + tmpReorder + scratch + tmpScratch + bin_edge 六块总大小（按 64 字节对齐） |
| matA 格式 | 必须为 CSR |
| matA 值类型 | FP32 (`ACL_FLOAT`)、FP16 (`ACL_FLOAT16`) 或 BF16 (`ACL_BF16`)；已传入的非空 X/Y/Z 描述符须与 A 同型且 stride 为 1，允许省略描述符或延迟绑定数据 |
| colInd 类型 | 必须为 int32 |
| rowOffsets 类型 | int32 或 int64 |

---

### aclsparseSpMVOp_createDescr

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_createDescr(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t *descr,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    void *buffer);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse 句柄 | Host |
| descr | OUT | `aclsparseSpMVOpDescr_t *` | 输出描述符 | Host |
| opA | IN | `aclsparseOperation_t` | op(A) | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR 稀疏矩阵描述符 | Host |
| vecX | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 X | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 Y | Host |
| vecZ | IN | `aclsparseDnVecDescr_t` | 稠密向量 Z | Host |
| computeType | IN | `aclDataType` | 计算类型 | Host |
| alg | IN | `aclsparseSpMVOpAlg_t` | 算法选择 | Host |
| buffer | IN | `void *` | workspace buffer（ALG2 必需） | Device |

#### 约束说明

| 约束 | 说明 |
|------|------|
| ALG2 必需 buffer | ALG2 算法时 buffer 不可为 NULL，且 ≥ bufferSize 返回值 |
| buffer 生命周期 | buffer 必须在 descr 销毁前保持有效 |
| 可选向量描述符 | X/Y/Z 可省略；已传入者须与 A 同型且 stride 为 1，校验先于预处理；此阶段不读取向量数据 |
| 异步 launch | ALG2 预处理在 handle 关联的 stream 上异步执行 |
| 预处理到执行的顺序 | ALG2 执行须使用预处理的同一 stream；跨流时由调用方通过 event wait 或同步预处理 stream 显式建立依赖，两种架构均适用 |

---

### aclsparseSpMVOp_destroyDescr

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_destroyDescr(aclsparseSpMVOpDescr_t descr);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| descr | IN | `aclsparseSpMVOpDescr_t` | 要销毁的描述符 | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| 幂等语义 | descr 为 nullptr 时直接返回 SUCCESS |

---

### aclsparseSpMVOp_createPlan

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t descr,
    aclsparseSpMVOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse 句柄 | Host |
| descr | IN | `aclsparseSpMVOpDescr_t` | 来自 createDescr 的描述符（非 const，对标 cuSPARSE） | Host |
| plan | OUT | `aclsparseSpMVOpPlan_t *` | 输出执行计划 | Host |
| epilogueLTOBuffer | IN | `const void *` | epilogue LTO-IR（NPU 侧必须为 NULL） | Host |
| epilogueLTOBufferSize | IN | `size_t` | LTO-IR 大小（NPU 侧必须为 0） | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| epilogue 不支持 | NPU 侧使用 identity epilogue；传入非 NULL LTO-IR 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` |

---

### aclsparseSpMVOp_destroyPlan

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_destroyPlan(aclsparseSpMVOpPlan_t plan);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| plan | IN | `aclsparseSpMVOpPlan_t` | 要销毁的执行计划 | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| 幂等语义 | plan 为 nullptr 时直接返回 SUCCESS |

---

### aclsparseSpMVOp_setGlobalUserData

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse 句柄 | Host |
| plan | IN | `aclsparseSpMVOpPlan_t` | 执行计划 | Host |
| epilogueDataName | IN | `const char *` | epilogue 数据变量名 | Host |
| epilogueData | IN | `void *` | epilogue 数据（非 const，对标 cuSPARSE） | Host |
| epilogueDataSize | IN | `size_t` | 数据字节数 | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| NPU 侧校验后 no-op | identity epilogue 无需辅助数据；仍校验 `handle` 非空（否则返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）、`plan` 非空以及 `epilogueData == nullptr` 与 `epilogueDataSize == 0` 同步成立（否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`），通过后返回 `ACL_SPARSE_STATUS_SUCCESS` |

---

### aclsparseSpMVOp（主执行入口）

#### 函数原型

```c
aclsparseStatus_t aclsparseSpMVOp(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse 句柄 | Host |
| plan | IN | `aclsparseSpMVOpPlan_t` | 执行计划 | Host |
| alpha | IN | `const void *` | 标量 α（FP32 类型，HOST 或 DEVICE 指针，由 handle pointerMode 决定） | Host/Device |
| beta | IN | `const void *` | 标量 β（FP32 类型，HOST 或 DEVICE 指针） | Host/Device |
| vecX | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 X | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | 稠密向量 Y | Host |
| vecZ | IN/OUT | `aclsparseDnVecDescr_t` | 稠密向量 Z（输出） | Host |

#### 约束说明

| 约束 | 说明 |
|------|------|
| alpha/beta 指针类型 | 由 `aclsparseSetPointerMode` 设置，HOST 时直接解引用，DEVICE 时从 Device 内存读 |
| vecZ 别名 | vecZ 可与 vecY 共享 Device 内存（in-place 语义） |
| 异步返回 | 调用后 kernel 入队到 handle 关联的 stream，函数立即返回 |
| ALG2 workspace 依赖 | 执行读取 createDescr 异步产生的分区；与预处理同 stream，或由调用方显式建立跨流依赖，库不自动同步其他 stream |
| 确定性 | ALG1/ALG2 均提供 bit-wise 可重复结果 |

## 存储与计算类型

A/X/Y/Z 采用相同的 FP32、FP16 或 BF16 存储类型；混合存储组合返回
`ACL_SPARSE_STATUS_NOT_SUPPORTED`。`computeType` 和 alpha/beta 始终为 FP32
(`ACL_FLOAT`)，包括 DEVICE pointer mode。累加及 `alpha * A * X + beta * Y`
在 FP32 中完成，最后转换到 Z 的存储类型。FP16/BF16 输出采用最近偶数舍入。
不支持转置或自定义 epilogue。

Y 是独立只读输入；Z 可与 Y 使用同一数据地址。beta 为零时不读取 Y 的数据，
Y descriptor 仍必需，其数据指针可为 NULL。DEVICE scalar 在设备上读取；
调用者必须保证同 stream 生产依赖和标量存储生命周期。先等待 stream 上的操作
完成，再销毁 plan、descr、workspace 和数据；plan 保留对 descr 的引用。
ALG1 值更新指修改原 CSR values 缓冲内容，不承诺替换数据指针或结构。

两后端分别验证精度和同配置的逐 bit 确定性，不承诺跨架构输出逐 bit 一致。

## 构建与运行测试

### 依赖与环境

- 已安装并加载与目标 SoC 匹配的 CANN 环境：

  ```bash
  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
  ```

- **Eigen3（>= 3.3）**：`test/spmv_op/CMakeLists.txt` 声明了 `EIGEN_REQUIRED`，构建 `spmv_op_test` 需要 Eigen3 头文件（header-only）。常用安装方式：
  - Ubuntu / Debian：`sudo apt-get install -y libeigen3-dev`（头文件位于 `/usr/include/eigen3`）
  - CentOS / openEuler / RHEL：`sudo yum install -y eigen3-devel`（或 `dnf`）
  - 离线环境：将仓库指定的 Eigen 3.4.0 归档预置为 `${CANN_3RD_LIB_PATH}/eigen-3.4.0.tar.gz`，或配置时通过 `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` 指定头文件目录；本地既无头文件又无归档时，CMake 会尝试从 GitCode 下载。
  - 未安装 Eigen3 且无本地归档/无法联网时，配置阶段会因找不到 Eigen3 而失败（表现为编译/构建报错）。

### 编译与运行

```bash
# 按实际设备选择 --soc：Atlas A2 用 ascend910b，Atlas A3 用 ascend910_93，Ascend 950 用 ascend950
bash build.sh --soc=ascend910b --ops=spmv_op --run
```

> `--soc` 必须与实际设备匹配（build.sh 支持 `ascend910b` / `ascend910_93` / `ascend950` / `ascend310p`，`ascend910` 不是合法取值）；未传 `--soc` 时 `build.sh` 默认使用 `ascend910b3`。

`--run` 会编译并运行测试，结束后输出 `Test Summary:` 汇总，例如：

```text
Test Summary:
  Passed:  1 - spmv_op
  Skipped: 0 -
  Failed:  0 -
```

也可以进入包含 `spmv_op_test.csv` 的测试产物目录（如 `build/test/spmv_op`）直接运行 `./spmv_op_test`；直接运行只输出 GoogleTest 自身结果，不打印 `build.sh` 的 `Test Summary:` 汇总。使用 `--gtest_list_tests` 查看当前构建收集的用例，使用 `--gtest_output=json:correctness.json` 保存回归结果。可选性能采样需显式启用：

```bash
SPMV_OP_BENCHMARK=1 ./spmv_op_test --gtest_filter='SpMVOpBenchmark.*' \
  --gtest_output=json:benchmark.json > benchmark.log 2>&1
```

Event 执行采样复用 plan 和输入，排除 H2D/D2H 与预处理；
预处理、同步墙钟和首次使用耗时按各自范围单独记录。
测量时记录实际芯片、SDK、编译器和源码/二进制版本；候选结果见对应 PR 描述。

型号、SDK、实际构建和真机覆盖必须以候选交付记录为准；源码支持表不能代替验证结果。

## 支持的稀疏格式

| 格式 | 支持 | 说明 |
|------|------|------|
| CSR | ✅ | 唯一支持的格式；colIndType 必须为 int32，rowOffsetsType 可为 int32 或 int64 |
| COO | ❌ | |
| CSC | ❌ | |
| BSR | ❌ | |
| Blocked-ELL | ❌ | |
| Sliced-ELL | ❌ | |

## 支持的算法

| 算法 | 说明 |
|------|------|
| `ACL_SPARSE_SPMVOP_ALG_DEFAULT` | 默认算法，当前等同于 ALG1 |
| `ACL_SPARSE_SPMVOP_ALG1` | 确定性算法；支持不重建 descr/plan 的情况下更新 CSR 值数组 |
| `ACL_SPARSE_SPMVOP_ALG2` | 确定性算法；按 nnz 负载均衡切分，性能可能更高，但不支持值更新且需要更大 workspace |

arch22 的 ALG2 根据 CSR 行偏移形成 `nnz + 行数` 的工作量前缀，划分连续的原始行区间；执行阶段按组连续读取 Y、写回 Z，并保留原 CSR 行内的补偿累加顺序。既有 workspace 布局不变，行映射元数据保留为恒等映射，临时区域继续预留。arch35 保留原有行长排序与分核实现。

arch22 的宽矩阵 Gather 在有效列落于同一个 X 窗口时直接按原 CSR 位置收集；跨窗口仍按窗口合并数据，再按原 CSR 顺序累加。两条路径均保留尾块掩码。

## 返回值 / 错误码

| 返回值 | 含义 |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | 操作成功完成 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle` 为 nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 描述符/计划/指针参数非法、维度不匹配或 epilogue 数据指针与长度不一致 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 不支持的稀疏格式、数据类型、索引类型、计算类型、算法、矩阵转置选项、非空 epilogue LTO-IR 或行数 `m > INT32_MAX` |
| `ACL_SPARSE_STATUS_ALLOC_FAILED` | 描述符或计划对象内存分配失败 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | 设备平台信息或核数查询失败等内部错误 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel 入队失败（`aclrtPeekAtLastError` 非 `ACL_SUCCESS`） |

## 调用示例

```cpp
#include <stdio.h>
#include <stdlib.h>
#include "cann_ops_sparse.h"
#include "acl/acl.h"

// 错误宏：简化返回值检查
#define CHECK_STATUS(call)                                                      \
    do {                                                                        \
        aclsparseStatus_t _st = (call);                                         \
        if (_st != ACL_SPARSE_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "ERROR: %s failed at line %d, status=%d\n",         \
                    #call, __LINE__, static_cast<int>(_st));                     \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_ALLOC(ptr)                                                        \
    do {                                                                        \
        if ((ptr) == nullptr) {                                                 \
            fprintf(stderr, "ERROR: allocation failed at line %d\n", __LINE__); \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_ACL_RT(call)                                                      \
    do {                                                                        \
        aclError _st = (call);                                                  \
        if (_st != ACL_SUCCESS) {                                               \
            fprintf(stderr, "ERROR: %s failed at line %d, status=%d\n",         \
                    #call, __LINE__, static_cast<int>(_st));                     \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

int main() {
    aclrtStream stream = nullptr;  // 此处省略 stream 创建
    int64_t rows = 4, cols = 4, nnz = 5;

    // ...此处省略设备内存分配...
    int32_t *csrRowOffsets = nullptr;  // Device pointer
    int32_t *csrColInd = nullptr;       // Device pointer
    float *csrValues = nullptr;         // Device pointer
    float *x = nullptr, *y = nullptr, *z = nullptr;  // Device pointers

    // 1. 创建 handle
    aclsparseHandle_t handle = nullptr;
    CHECK_STATUS(aclsparseCreate(&handle));
    CHECK_STATUS(aclsparseSetStream(handle, stream));

    // 2. 创建 CSR 稀疏矩阵描述符 matA
    aclsparseConstSpMatDescr_t matA;
    CHECK_STATUS(aclsparseCreateConstCsr(&matA, rows, cols, nnz,
        csrRowOffsets, csrColInd, csrValues,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT));

    // 3. 创建稠密向量描述符
    aclsparseConstDnVecDescr_t vecX, vecY;
    aclsparseDnVecDescr_t vecZ;
    CHECK_STATUS(aclsparseCreateConstDnVec(&vecX, cols, x, ACL_FLOAT));
    CHECK_STATUS(aclsparseCreateConstDnVec(&vecY, rows, y, ACL_FLOAT));
    CHECK_STATUS(aclsparseCreateDnVec(&vecZ, rows, z, ACL_FLOAT));

    // 4. 获取 workspace 大小
    size_t bufferSize = 0;
    CHECK_STATUS(aclsparseSpMVOp_bufferSize(handle, ACL_SPARSE_OP_NON_TRANSPOSE,
        matA, vecX, vecY, vecZ, ACL_FLOAT, ACL_SPARSE_SPMVOP_ALG_DEFAULT, &bufferSize));

    // 5. 分配 workspace（ALG1 时 bufferSize=0，可传 nullptr）
    void *buffer = nullptr;
    if (bufferSize > 0) {
        CHECK_ACL_RT(aclrtMalloc(&buffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 6. 创建描述符（ALG2 时执行异步预处理 kernel）
    aclsparseSpMVOpDescr_t descr = nullptr;
    CHECK_STATUS(aclsparseSpMVOp_createDescr(handle, &descr, ACL_SPARSE_OP_NON_TRANSPOSE,
        matA, vecX, vecY, vecZ, ACL_FLOAT, ACL_SPARSE_SPMVOP_ALG_DEFAULT, buffer));

    // 7. 创建执行计划（identity epilogue: NULL, 0）
    aclsparseSpMVOpPlan_t plan = nullptr;
    CHECK_STATUS(aclsparseSpMVOp_createPlan(handle, descr, &plan, nullptr, 0));

    // 8. 执行（Z = alpha * A * X + beta * Y）
    float alpha = 1.0f, beta = 0.0f;
    CHECK_STATUS(aclsparseSpMVOp(handle, plan, &alpha, &beta, vecX, vecY, vecZ));

    // 9. 同步
    CHECK_ACL_RT(aclrtSynchronizeStream(stream));

    // 10. 清理（按创建顺序逆序销毁）
    aclsparseSpMVOp_destroyPlan(plan);
    aclsparseSpMVOp_destroyDescr(descr);
    if (buffer) aclrtFree(buffer);
    aclsparseDestroyDnVec(vecZ);
    aclsparseDestroyDnVec(vecY);
    aclsparseDestroyDnVec(vecX);
    aclsparseDestroySpMat(matA);
    aclsparseDestroy(handle);

    return 0;
}

```

### Element strides and delayed CSR binding

SpMVOp supports unit CSR row-offset/column/value strides and unit X/Y/Z strides only. Non-unit strides return NOT_SUPPORTED at bufferSize/createDescr and at execute for vector descriptors. Optional vector descriptors may remain null during bufferSize.

ALG2 creation reads CSR row offsets asynchronously, so they must be bound when m > 0, including nnz == 0. Nonempty execution requires row offsets, column indices and values; missing data returns INVALID_VALUE before enqueue. SpMVOp descriptors capture the CSR pointers at creation: after binding or rebinding a source CSR descriptor, create a new SpMVOp descriptor/plan. Metadata-only bufferSize queries continue to allow delayed-bound CSR data.
