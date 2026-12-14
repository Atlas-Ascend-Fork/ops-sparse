# 复数五对角线性方程组批量求解算子（Interleaved Batch）

## 算子概述

cgpsv_interleaved_batch 算子用于批量求解多个独立的复数（complex64）五对角线性方程组。给定 `batchCount` 个五对角矩阵 **A^(k)** 和对应的右端向量 **b^(k)**，求解：

**A^(k) · x^(k) = b^(k)**, k = 0, 1, ..., batchCount - 1

其中每个五对角矩阵 **A^(k)** 为 m × m 复数方阵，由五条对角线表示：

- `ds`：下第二对角线（距主对角线 -2）
- `dl`：下对角线（距主对角线 -1）
- `d`：主对角线
- `du`：上对角线（距主对角线 +1）
- `dw`：上第二对角线（距主对角线 +2）

采用 **row-major interleaved** 数据布局，逻辑 shape 为 `[m][batchCount]`，同一行索引的所有 batch 数据在内存中连续存放：

```
data[row][batch] = data[row * batchCount + batch]
```

求解结果原地覆盖右端项。对标 cuSPARSE `cusparseCgpsvInterleavedBatch`，算法固定为 QR 分解（algo=0，基于 Givens 旋转），流程分为两步：

1. **前向 Givens 旋转**：逐行通过酉旋转消除 `ds` 和 `dl`，得到上三角带状矩阵 R = Q^H · A，同时得到 b' = Q^H · b
2. **后向回代**：从最后一行向上求解 R · x = b'，除法采用 Smith 复数除法

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclsparseCgpsvInterleavedBatch | 批量求解复数五对角线性方程组（complex64），QR 分解算法（Givens 旋转） |
| aclsparseCgpsvInterleavedBatch_bufferSizeExt | 查询 aclsparseCgpsvInterleavedBatch 所需工作区大小 |

## 数据类型

本接口使用公共头中已有的复数类型 `aclsparseComplex64`，布局为 `{ float real; float imag; }`：`real` 为实部、`imag` 为虚部，大小 8 字节，字段偏移分别为 0 和 4，与 `cuComplex` 及 `std::complex<float>` 二进制兼容。公共头中带有布局断言。

## 算子执行接口

### aclsparseCgpsvInterleavedBatch

#### 产品支持情况

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：不支持
- Atlas A2系列产品：不支持

#### 函数原型

```cpp
aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    aclsparseComplex64 *ds, aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *dw, aclsparseComplex64 *x,
    int batchCount, void *pBuffer);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|----------|---------|------|---------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄，携带 stream，必须由 `aclsparseCreate` 创建 | Host 内存 |
| algo | 输入 | int | 算法选择：仅支持 0（QR 分解，Givens 旋转） | Host 内存 |
| m | 输入 | int | 线性系统阶数（行数 = 列数），1 ≤ m ≤ INT_MAX | Host 内存 |
| ds | 输入 | aclsparseComplex64* | 下第二对角线，`m * batchCount` 个元素（row-major interleaved）。第 0、1 行对应列越界，调用前必须置 0 | Device 内存 |
| dl | 输入 | aclsparseComplex64* | 下对角线，`m * batchCount` 个元素。第 0 行对应列越界，调用前必须置 0 | Device 内存 |
| d | 输入 | aclsparseComplex64* | 主对角线，`m * batchCount` 个元素 | Device 内存 |
| du | 输入 | aclsparseComplex64* | 上对角线，`m * batchCount` 个元素。第 m-1 行对应列越界，调用前必须置 0 | Device 内存 |
| dw | 输入 | aclsparseComplex64* | 上第二对角线，`m * batchCount` 个元素。第 m-2、m-1 行对应列越界，调用前必须置 0 | Device 内存 |
| x | 输入/输出 | aclsparseComplex64* | 右端项 b（输入）/ 解 x（输出），`m * batchCount` 个元素。求解后原地覆盖为解，逻辑 shape `[m][batchCount]` | Device 内存 |
| batchCount | 输入 | int | 批次数（独立方程组个数），1 ≤ batchCount ≤ INT_MAX | Host 内存 |
| pBuffer | 输入 | void* | 工作区。m=1 时可传 nullptr；m>1 时必须非空、128 字节对齐，且大小不小于 bufferSizeExt 的返回值 | Device 内存 |

#### 约束说明

- 仅支持 `algo = 0`（QR）。`algo = 1` 或 `2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，其它取值返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- m ≥ 1，batchCount ≥ 1。
- ds、dl、d、du、dw、x 均不可为 nullptr。
- 端点零约束（调用方 responsibility）：对每个批次 k，
  - `ds[k] = ds[batchCount + k] = 0`（第 0、1 行）
  - `dl[k] = 0`（第 0 行）
  - `du[(m-1)*batchCount + k] = 0`
  - `dw[(m-2)*batchCount + k] = dw[(m-1)*batchCount + k] = 0`（对应行存在时）
- 五个系数数组在求解前后逐位不变；求解只更新 x。
- 数组之间不允许重叠别名。交错布局是唯一支持的布局，不支持转置、分组独立尺寸、广播或每批次多个右端项。
- 接口在 handle 绑定的 stream 上异步执行，内部不做设备全局同步；调用方通过流同步读取结果并检查设备异步执行状态。
- 普通有限值输入要求矩阵非奇异且适合 QR 求解。矩阵奇异或数值困难时，回代的 IEEE-754 除法会在该批次的解中产生 Inf/NaN。特殊值（NaN/Inf）按 IEEE-754 复数算术传播，且只影响所在的批次。

### aclsparseCgpsvInterleavedBatch_bufferSizeExt

#### 产品支持情况

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：不支持
- Atlas A2系列产品：不支持

#### 函数原型

```cpp
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *ds, const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    const aclsparseComplex64 *dw, const aclsparseComplex64 *x,
    int batchCount, size_t *pBufferSizeInBytes);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|----------|---------|------|---------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄，必须由 `aclsparseCreate` 创建 | Host 内存 |
| algo | 输入 | int | 算法选择：仅支持 0（QR 分解，Givens 旋转） | Host 内存 |
| m | 输入 | int | 线性系统阶数，1 ≤ m ≤ INT_MAX | Host 内存 |
| ds | 输入 | const aclsparseComplex64* | 下第二对角线指针（查询不读取，可传 nullptr） | Device 内存 |
| dl | 输入 | const aclsparseComplex64* | 下对角线指针（查询不读取，可传 nullptr） | Device 内存 |
| d | 输入 | const aclsparseComplex64* | 主对角线指针（查询不读取，可传 nullptr） | Device 内存 |
| du | 输入 | const aclsparseComplex64* | 上对角线指针（查询不读取，可传 nullptr） | Device 内存 |
| dw | 输入 | const aclsparseComplex64* | 上第二对角线指针（查询不读取，可传 nullptr） | Device 内存 |
| x | 输入 | const aclsparseComplex64* | 右端项指针（查询不读取，可传 nullptr） | Device 内存 |
| batchCount | 输入 | int | 批次数，1 ≤ batchCount ≤ INT_MAX | Host 内存 |
| pBufferSizeInBytes | 输出 | size_t* | 返回所需工作区字节数（128 的整数倍），必须可写、不可为 nullptr | Host 内存 |

#### 约束说明

- m ≥ 1，batchCount ≥ 1；algo 的取值约束与求解接口相同。
- pBufferSizeInBytes 不可为 nullptr。

#### 工作区大小公式

工作区保存 R 因子的 5 条上对角线，每个（行, 批次）占 5 个 complex64（40 字节）。一次下发求解 `B_tile` 个批次，它的 5 条对角线各占 `m * B_tile` 个元素，并向上取整到 16 个元素（128 字节）：

```
B_tile = min(max(floor(2726297 / m), 1), batchCount)      # 2726297 = floor(104 MiB / 40)；取整后超过上限时减 1
S      = ceil(m * B_tile / 16) * 16                       # 每条对角线的元素数
工作区字节数 = 0                                    （m == 1）
             = 5 * sizeof(aclsparseComplex64) * S = 40 * S   （m > 1）
```

- 只要单个批次的工作区不超过 104 MiB，单次下发的工作区就不超过 104 MiB；当 `batchCount > B_tile` 时，求解接口在同一个 stream 上按批次分多次下发并复用同一工作区，结果与单次下发一致。
- 当单个批次的 R 因子本身超过 104 MiB（`40 * ceil(m / 16) * 16 > 104 MiB`，即 m 大于约 272 万）时，`B_tile = 1`，工作区为 `40 * ceil(m / 16) * 16` 字节，不受该上限约束。
- 每个线程处理一个批次，且每个批次的 R 因子须整体留在工作区，所以 m 越大，每次下发能够并行处理的批次越少。
- 最大合法规模：m、batchCount 均可取到 INT_MAX，尺寸乘法与工作区字节计算均用 64 位并带溢出检查，不会回绕。例如 m = batchCount = INT_MAX 时工作区为 85,899,345,920 字节。

示例：m=4、batchCount=2 时工作区为 5 × 8 × 16 = 640 字节；m=1024、batchCount=64 时为 2,621,440 字节；m=1024、batchCount=4096 时为 108,933,120 字节（分 2 次下发）。

#### 并发与资源约束

- 接口没有内部全局状态。在不同 stream 上使用各自的数据、工作区（句柄可共用或各自持有）可以并发执行；在同一个 stream 上的多次调用按入队顺序执行，可以共用同一块工作区。
- 工作区容量由上层封装保证。求解接口只接收指针，无法获知调用者实际分配的容量，因此不能检测出工作区不足；传入小于查询值的工作区会导致越界写，结果不可预期。
- 设备内存不足、kernel 下发失败时返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`；入队成功后的设备异步执行错误由调用方同步 stream 时观察。

## 返回值 / 错误码

| 返回值 | 适用接口与场景 |
|--------|----------------|
| `ACL_SPARSE_STATUS_SUCCESS` | 查询或求解成功（求解为异步，表示已成功入队） |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | 任一接口的 handle 为 nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | handle 不是本库创建的句柄；algo 取值不是 0、1、2；m < 1 或 batchCount < 1；求解接口的 ds、dl、d、du、dw、x 为 nullptr；m > 1 时 pBuffer 为 nullptr 或未按 128 字节对齐；工作区大小计算溢出；查询接口的 pBufferSizeInBytes 为 nullptr |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | algo 为 1 或 2 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | 求解接口获取 AIV 核数失败或结果为 0 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | 求解接口检测到 kernel 入队失败 |

工作区大小查询接口同步写回查询结果。求解接口异步返回，调用方通过流同步检查设备异步执行结果。

## 精度

以独立的 CPU complex128 QR 求解为参考，解的实部和虚部分别按 FLOAT32 混合容差比较：`atol = rtol = 2^-13`，逐点满足 `|actual - golden| <= atol + rtol * |golden|` 的比例不低于 0.99，且最大有限绝对误差不超过 `max(1e-2, 32 * ULP(g))`，g 为最大误差位置按舍入到最近偶数收窄到 float 的参考值。

QR 过程中的范数计算使用 2 的幂次缩放，避免平方项的中间上溢或下溢；回代使用 Smith 复数除法，避免分母分量的平方。因此在 1e-20 到 1e30 的整体缩放下，解保持一致（见单元测试 `ScaledSystemsCoverHypotAndSmithRanges`）。

## 支持的稀疏格式

| 格式 | 支持 | 说明 |
|------|------|------|
| CSR | 否 | 不适用（该算子为五对角求解器，不使用 CSR 格式） |
| COO | 否 | 不适用（该算子为五对角求解器，不使用 COO 格式） |
| CSC | 否 | 不适用（该算子为五对角求解器，不使用 CSC 格式） |
| 五对角（Pentadiagonal） | 是 | 使用五条对角线（ds, dl, d, du, dw）的密集数组表示，row-major interleaved 布局 |

## 多精度版本列表

| 精度前缀 | 数据类型 | 支持情况 |
|---------|---------|---------|
| S | float（FP32） | 不支持（实数版本见 [gpsv_interleaved_batch](../gpsv_interleaved_batch/README.md)） |
| D | double（FP64） | 不支持 |
| C | complex64（FP32 复数） | 支持 |
| Z | complex128（FP64 复数） | 不支持 |

## 调用示例

示例代码如下，仅供参考，具体编译和运行过程请参考[编译与运行样例](../../docs/zh/install/quick_install.md)。

```cpp
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparse.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

int aclsparseCgpsvInterleavedBatchTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-sparse 句柄
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. 准备 Host 数据
    //    示例：m=4, batchCount=2，求解 2 个 4x4 复数五对角方程组
    //
    //    方程组 0:                         方程组 1:
    //    [ 4  1  1  0] [x0]   [ 6]         [ 5  1  1  0] [x0]   [ 7]
    //    [ 1  4  1  1] [x1] = [ 7]         [ 1  5  1  1] [x1] = [ 8]
    //    [ 1  1  4  1] [x2]   [ 7]         [ 1  1  5  1] [x2] = [ 8]
    //    [ 0  1  1  4] [x3]   [ 6]         [ 0  1  1  5] [x3]   [ 7]
    //
    //    系数以 complex64 存储（实部为上表的值，虚部为 0），右端项取各行元素之和，解为 (1 + 0i)。
    //    row-major interleaved: data[row * batchCount + batch]

    const int m = 4;
    const int batchCount = 2;
    const int totalElems = m * batchCount;  // 8

    const aclsparseComplex64 kZero{0.0f, 0.0f};
    const aclsparseComplex64 kOne{1.0f, 0.0f};

    // ds: 下第二对角线，第 0、1 行越界，必须为 0
    std::vector<aclsparseComplex64> hDs(totalElems, kZero);
    hDs[2 * batchCount + 0] = kOne;  // ds[2][0]
    hDs[2 * batchCount + 1] = kOne;  // ds[2][1]
    hDs[3 * batchCount + 0] = kOne;  // ds[3][0]
    hDs[3 * batchCount + 1] = kOne;  // ds[3][1]

    // dl: 下对角线，第 0 行越界，必须为 0
    std::vector<aclsparseComplex64> hDl(totalElems, kZero);
    for (int row = 1; row < m; ++row) {
        hDl[row * batchCount + 0] = kOne;
        hDl[row * batchCount + 1] = kOne;
    }

    // d: 主对角线
    std::vector<aclsparseComplex64> hD(totalElems, kZero);
    for (int row = 0; row < m; ++row) {
        hD[row * batchCount + 0] = aclsparseComplex64{4.0f, 0.0f};
        hD[row * batchCount + 1] = aclsparseComplex64{5.0f, 0.0f};
    }

    // du: 上对角线，第 m-1 行越界，必须为 0
    std::vector<aclsparseComplex64> hDu(totalElems, kZero);
    for (int row = 0; row < m - 1; ++row) {
        hDu[row * batchCount + 0] = kOne;
        hDu[row * batchCount + 1] = kOne;
    }

    // dw: 上第二对角线，第 m-2、m-1 行越界，必须为 0
    std::vector<aclsparseComplex64> hDw(totalElems, kZero);
    for (int row = 0; row < m - 2; ++row) {
        hDw[row * batchCount + 0] = kOne;
        hDw[row * batchCount + 1] = kOne;
    }

    // x: 右端项 b [m][batchCount]（输入），求解后被覆盖为解
    std::vector<aclsparseComplex64> hX(totalElems, kZero);
    hX[0 * batchCount + 0] = aclsparseComplex64{6.0f, 0.0f};   // b[0][0]
    hX[0 * batchCount + 1] = aclsparseComplex64{7.0f, 0.0f};   // b[0][1]
    hX[1 * batchCount + 0] = aclsparseComplex64{7.0f, 0.0f};   // b[1][0]
    hX[1 * batchCount + 1] = aclsparseComplex64{8.0f, 0.0f};   // b[1][1]
    hX[2 * batchCount + 0] = aclsparseComplex64{7.0f, 0.0f};   // b[2][0]
    hX[2 * batchCount + 1] = aclsparseComplex64{8.0f, 0.0f};   // b[2][1]
    hX[3 * batchCount + 0] = aclsparseComplex64{6.0f, 0.0f};   // b[3][0]
    hX[3 * batchCount + 1] = aclsparseComplex64{7.0f, 0.0f};   // b[3][1]

    // 3. 申请 Device 内存并拷贝数据
    const size_t dataSize = static_cast<size_t>(totalElems) * sizeof(aclsparseComplex64);

    void *dDs = nullptr, *dDl = nullptr, *dD = nullptr, *dDu = nullptr, *dDw = nullptr, *dX = nullptr;
    auto aclRet = aclrtMalloc(&dDs, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for ds failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dDl, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dl failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dD, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for d failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dDu, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for du failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dDw, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dw failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dX, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed\n"); return aclRet);

    aclrtMemcpy(dDs, dataSize, hDs.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDl, dataSize, hDl.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dD, dataSize, hD.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDu, dataSize, hDu.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDw, dataSize, hDw.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dX, dataSize, hX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. 查询所需 buffer 大小（查询不读取数据指针）
    size_t bufferSize = 0;
    sparseRet = aclsparseCgpsvInterleavedBatch_bufferSizeExt(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        0,  // algo = 0, QR/Givens
        m,
        static_cast<const aclsparseComplex64*>(dDs),
        static_cast<const aclsparseComplex64*>(dDl),
        static_cast<const aclsparseComplex64*>(dD),
        static_cast<const aclsparseComplex64*>(dDu),
        static_cast<const aclsparseComplex64*>(dDw),
        static_cast<const aclsparseComplex64*>(dX),
        batchCount,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 5. 分配工作区 buffer（m > 1 时需要工作区保存 R 因子，地址须 128 字节对齐）
    void *pBuffer = nullptr;
    if (bufferSize > 0) {
        aclRet = aclrtMalloc(&pBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc for pBuffer failed\n"); return aclRet);
    }

    // 6. 调用算子求解（异步，解原地写回 dX）
    sparseRet = aclsparseCgpsvInterleavedBatch(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        0,  // algo = 0, QR/Givens
        m,
        static_cast<aclsparseComplex64*>(dDs),
        static_cast<aclsparseComplex64*>(dDl),
        static_cast<aclsparseComplex64*>(dD),
        static_cast<aclsparseComplex64*>(dDu),
        static_cast<aclsparseComplex64*>(dDw),
        static_cast<aclsparseComplex64*>(dX),
        batchCount,
        pBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgpsvInterleavedBatch failed. ERROR: %d\n", sparseRet);
              if (pBuffer) aclrtFree(pBuffer); return sparseRet);

    // 7. 同步并读取结果
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclsparseComplex64> hResult(totalElems, kZero);
    aclRet = aclrtMemcpy(hResult.data(), dataSize, dX, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy result failed. ERROR: %d\n", aclRet); return aclRet);

    // 打印解向量
    for (int k = 0; k < batchCount; k++) {
        LOG_PRINT("Batch %d solution:\n", k);
        for (int i = 0; i < m; i++) {
            const aclsparseComplex64 value = hResult[i * batchCount + k];
            LOG_PRINT("  x[%d][%d] = (%f, %f)\n", i, k, value.real, value.imag);
        }
    }

    // 8. 清理
    if (pBuffer) aclrtFree(pBuffer);
    aclrtFree(dDs);
    aclrtFree(dDl);
    aclrtFree(dD);
    aclrtFree(dDu);
    aclrtFree(dDw);
    aclrtFree(dX);

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCgpsvInterleavedBatchTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgpsvInterleavedBatchTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

预期输出如下：

```
Batch 0 solution:
  x[0][0] = (1.000000, 0.000000)
  x[1][0] = (1.000000, 0.000000)
  x[2][0] = (1.000000, 0.000000)
  x[3][0] = (1.000000, 0.000000)
Batch 1 solution:
  x[0][1] = (1.000000, 0.000000)
  x[1][1] = (1.000000, 0.000000)
  x[2][1] = (1.000000, 0.000000)
  x[3][1] = (1.000000, 0.000000)
```

## 附录：算法说明

### QR 分解（Givens 旋转）用于复数五对角带状矩阵

对一个 m × m 的复数五对角矩阵 **A**，非零元素分布为：

```
A[i][i-2] = ds[i]   (i ≥ 2)
A[i][i-1] = dl[i]   (i ≥ 1)
A[i][i]   = d[i]    (0 ≤ i < m)
A[i][i+1] = du[i]   (0 ≤ i < m-1)
A[i][i+2] = dw[i]   (0 ≤ i < m-2)
```

**复数 Givens 旋转**：对主元 p 和待消去的元素 t，取实数余弦 c 和复数正弦 s（|c|² + |s|² = 1）：

```
n = sqrt(|p|^2 + |t|^2)
c = |p| / n
s = (p / |p|) * conj(t) / n          （p = 0 时取 c = 0，s = conj(t) / |t|）

[ c        s ] [ p ]   [ (p / |p|) * n ]
[ -conj(s) c ] [ t ] = [       0       ]
```

实现中令 q = 1 / (|p| · n)，则 c = |p|² · q，s = p · conj(t) · q，新主元 = p · (n² · q)，每次旋转只需一次开方类运算。p、t 的量级超出常规范围时，先按 2 的幂次缩放再计算。

**前向消元**：对第 i 行（从第 2 行开始）依次执行：

1. 对第 i-2 行和第 i 行施加旋转，消除 `ds[i]`
2. 对第 i-1 行和第 i 行施加旋转，消除 `dl[i]`

旋转完成后得到上三角带状矩阵 **R** = Q^H · A 和 b' = Q^H · b。由于 fill-in，R 有 5 条上对角线：

- `d'[i]`：R 的主对角线
- `du'[i]`：R[i, i+1]
- `dw'[i]`：R[i, i+2]
- `d4'[i]`：R[i, i+3]，仅 i ≤ m-4 时参与回代
- `d5'[i]`：R[i, i+4]，仅 i ≤ m-5 时参与回代

**后向回代**（除法为 Smith 复数除法）：

```
x[i] = (b'[i] - du'[i]*x[i+1] - dw'[i]*x[i+2] - d4'[i]*x[i+3] - d5'[i]*x[i+4]) / d'[i]   （超出 m-1 的 x 取 0）
```

**实现方式**：采用 SIMT 编程模型，每个线程独立处理一个批次，批次之间不共享数据。R 的 5 条上对角线保存在工作区中，b' 原地保存在 x 中；五个系数数组只读。
