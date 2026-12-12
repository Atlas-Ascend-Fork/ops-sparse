# 复数三对角线性方程组批量求解算子（Interleaved Batch）

## 算子概述

cgtsv_interleaved_batch 算子用于批量求解多个独立的复数（complex64）三对角线性方程组。给定 `batchCount` 个三对角矩阵 **A^(k)** 和对应的右端向量 **b^(k)**，求解：

**A^(k) · x^(k) = b^(k)**, k = 0, 1, ..., batchCount - 1

其中每个三对角矩阵 **A^(k)** 为 m × m 方阵，由三条对角线表示：

- `dl`：下对角线（sub-diagonal）
- `d`：主对角线（main diagonal）
- `du`：上对角线（super-diagonal）

采用 **row-major interleaved** 数据布局，即将每条对角线视为 `[m][batchCount]` 的二维数组，同一行索引的所有 batch 数据在内存中连续存放：

```text
data[row][batch] = data[row * batchCount + batch]
```

由 `algo` 选择求解算法，三种算法各自实现，`algo` 的取值不会被替换为其它算法：

| algo | 算法 | 说明 |
|------|------|------|
| 0 | Thomas | 无主元的 LU 消元（前向消元 + 后向回代），仅对对角占优或良态矩阵数值稳定 |
| 1 | LU | 带部分选主元的 LU 分解（行 i 与行 i+1 按模长比较交换），回代时多出一条第二上对角 |
| 2 | QR | 逐列复数 Givens 旋转的正交三角化，回代上三角带 |

复数除法采用 Smith 分情况缩放：被除数与除数的模长在 `2^-60 ~ 2^60` 之内时直接成形 `|z|^2`，否则按较大分量缩放后再除，避免中间量溢出或下溢；求模（选主元与 Givens 旋转）同理。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclsparseCgtsvInterleavedBatch | 批量求解复数三对角线性方程组（complex64），Thomas / LU / QR 三种算法 |
| aclsparseCgtsvInterleavedBatch_bufferSizeExt | 查询 aclsparseCgtsvInterleavedBatch 所需工作区大小 |

## 算子执行接口

### aclsparseCgtsvInterleavedBatch

#### 产品支持情况

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：不支持
- Atlas A2系列产品：不支持

#### 函数原型

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace);
```

`aclsparseComplex64` 为公共头定义的复数类型，含 `real`、`imag` 两个 `float` 成员，大小 8 字节，成员偏移分别为 0 和 4（公共头内有布局断言）。

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|----------|---------|------|---------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄，携带 stream | Host 内存 |
| algo | 输入 | int | 算法选择：0 = Thomas，1 = 部分选主元 LU，2 = QR | Host 内存 |
| m | 输入 | int | 线性系统大小（行数 = 列数），需 ≥ 1 | Host 内存 |
| dl | 输入/输出 | aclsparseComplex64* | 下对角线数组，大小为 m × batchCount（row-major interleaved）。`dl[0][k]`（即 `dl[k]`，k = 0..batchCount-1）为带外元素，求解时不读取。接口 ABI 为可写指针，求解后内容保持不变 | Device 内存 |
| d | 输入/输出 | aclsparseComplex64* | 主对角线数组，大小为 m × batchCount（row-major interleaved），不可为 nullptr，求解后内容保持不变 | Device 内存 |
| du | 输入/输出 | aclsparseComplex64* | 上对角线数组，大小为 m × batchCount（row-major interleaved）。`du[m-1][k]`（即 `du[(m-1)*batchCount + k]`）为带外元素，求解时不读取。接口 ABI 为可写指针，求解后内容保持不变 | Device 内存 |
| x | 输入/输出 | aclsparseComplex64* | 右端项 b（输入）/ 解 x（输出），大小为 m × batchCount（row-major interleaved）。输入时为右端向量 b，计算完成后在原地址原地覆盖为解向量 x | Device 内存 |
| batchCount | 输入 | int | 批次数（独立方程组个数），需 ≥ 1 | Host 内存 |
| workspace | 输入 | void* | 工作区 buffer，地址必须 128 字节对齐，不可为 nullptr，大小不少于 bufferSizeExt 返回的字节数 | Device 内存 |

#### 约束说明

- m ≥ 1
- batchCount ≥ 1
- algo 取 0、1、2；algo < 0 或 algo > 2 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，不会以其它算法代替求解
- `m × batchCount × 8` 字节必须可寻址，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`
- dl、d、du、x 均不可为 nullptr
- workspace 不可为 nullptr，且地址必须是 128 字节的整数倍；大小必须 ≥ `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 返回值
- `dl[0][k]`、`du[m-1][k]`（k = 0..batchCount-1）位于三对角带之外，求解时不会被读取，取值不影响结果
- 空 `handle` 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；非法参数返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；平台能力查询失败返回 `ACL_SPARSE_STATUS_INTERNAL_ERROR`；kernel 下发失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- 接口为异步：返回 `ACL_SPARSE_STATUS_SUCCESS` 表示 host 侧校验与下发成功，设备侧结果在流同步后可见
- 各 batch 之间相互独立：某个 batch 含 NaN/Inf 右端项或为奇异矩阵时，仅该 batch 的解出现 IEEE-754 的 Inf/NaN（任意 algo），其它 batch 的解不受影响

数值行为约定：

- **algo=0（Thomas）** 不做主元保护。消元或回代过程中任一主元为 0 时，按 IEEE-754 除零产生 Inf/NaN；主元接近 0 时解的精度不可预期。`dl[0][k]`、`du[m-1][k]` 之外不假设输入具有任何结构。
- **algo=1（LU）** 每一步比较 `|dl[i+1]|` 与当前主元的模长，前者更大时交换相邻两行（复数按模长比较，模长相等时不交换）；奇异矩阵同样产生 Inf/NaN。
- **algo=2（QR）** 的列主元与下对角同时为 0 时该列为恒等旋转，对应解的分量为 Inf/NaN。
- 含 NaN/Inf 的系数或右端项按 IEEE-754 浮点算术传播，不做特殊处理。

### aclsparseCgtsvInterleavedBatch_bufferSizeExt

#### 产品支持情况

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：不支持
- Atlas A2系列产品：不支持

#### 函数原型

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
    const aclsparseComplex64 *du, const aclsparseComplex64 *x,
    int batchCount, size_t *bufferSizeInBytes);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 | 内存位置 |
|--------|----------|---------|------|---------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄 | Host 内存 |
| algo | 输入 | int | 算法选择：0 = Thomas，1 = 部分选主元 LU，2 = QR | Host 内存 |
| m | 输入 | int | 线性系统大小（行数 = 列数），需 ≥ 1 | Host 内存 |
| dl | 输入 | const aclsparseComplex64* | 下对角线数组指针（查询时不读取，可为 nullptr） | Device 内存 |
| d | 输入 | const aclsparseComplex64* | 主对角线数组指针（查询时不读取，可为 nullptr） | Device 内存 |
| du | 输入 | const aclsparseComplex64* | 上对角线数组指针（查询时不读取，可为 nullptr） | Device 内存 |
| x | 输入 | const aclsparseComplex64* | 右端项/解向量数组指针（查询时不读取，可为 nullptr） | Device 内存 |
| batchCount | 输入 | int | 批次数（独立方程组个数），需 ≥ 1 | Host 内存 |
| bufferSizeInBytes | 输出 | size_t* | 输出 aclsparseCgtsvInterleavedBatch 所需工作区大小（字节），不可为 nullptr | Host 内存 |

#### 约束说明

- m ≥ 1
- batchCount ≥ 1
- algo 取 0、1、2；algo < 0 或 algo > 2 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`
- bufferSizeInBytes 不可为 nullptr
- 返回值 ≥ 128 字节，且为 128 字节的整数倍
- 相同的 algo、m、batchCount 在同一设备上总是返回相同的字节数；查询与求解须使用相同的 algo、m、batchCount

#### 工作区布局

工作区只存放"在飞"系统的中间量（每个系统回代时需要的倒易与上带），系统数多于在飞槽数时由线程分轮复用槽位，因此大小与 batchCount 不成正比：

```text
每系统字节数  = m × 8 × (algo=0 为 1，algo=1/2 为 3)
在飞槽数      = min(batchCount, 核数 × 每核槽数, 8 MiB 以内的槽数, 核数 × 256)
每核槽数      = max(1, 128 KB / 每系统字节数)          （单系统工作集保持在该核数据缓存内）
工作区字节数  = 向上取整到 128 的倍数（在飞槽数 × 每系统字节数）
```

工作区因此不超过 8 MiB，调用方的额外内存占用只由这一上界决定，并且可以整体留在片上 L2 中。唯一例外是单个系统的中间量超过约 150 KB（8 MiB / 56 核）时（algo=0 需 m > 18,724，algo=1/2 需 m > 6,241）：此时每核只保留一个槽，工作区为 `min(batchCount, 核数) × 每系统字节数`，可能超过 8 MiB。参考设备（56 个向量核）上 m=4096、batchCount=4096 的工作区：algo=0 为 8,355,840 字节，algo=1/2 为 8,355,840 字节。

求解时每个线程处理一个系统、逐行递推。当一组系统的全部输入与中间量能放进片上缓冲（7 个 `m × 每组系统数` 的 complex64 平面，共不超过 120 KB），且所有分组能一轮铺满向量核时，走片上驻留路径：整组系统先搬入片上缓冲，分解与回代全程不访问全局内存，此时工作区不被读写（查询大小仍按上式返回，保证查询与执行一致）。其余规模走全局内存路径，中间量按上式写入线程私有的工作区槽位。

## 支持的稀疏格式

| 格式 | 支持 | 说明 |
|------|------|------|
| CSR | 否 | 不适用（该算子为三对角求解器，不使用 CSR 格式） |
| COO | 否 | 不适用（该算子为三对角求解器，不使用 COO 格式） |
| CSC | 否 | 不适用（该算子为三对角求解器，不使用 CSC 格式） |
| 三对角（Tridiagonal） | 是 | 使用三条对角线（dl, d, du）的密集数组表示，row-major interleaved 布局，complex64 |

## 多精度版本列表

| 精度前缀 | 数据类型 | 支持情况 |
|---------|---------|---------|
| S | float（FP32） | 支持，见 [aclsparseSgtsvInterleavedBatch](../gtsv_interleaved_batch/README.md#aclsparsesgtsvinterleavedbatch)（仅 Thomas） |
| D | double（FP64） | 不支持 |
| C | complex64（FP32 复数） | 支持，见本页 |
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

int aclsparseCgtsvInterleavedBatchTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-sparse 句柄并绑定 stream
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. 准备 Host 数据（实数矩阵，虚部为 0）
    //    示例：m=3, batchCount=2，求解 2 个 3x3 三对角方程组
    //
    //    方程组 0:              方程组 1:
    //    [ 2  1  0] [x0]   [4]    [ 4  1  0] [x0]   [-3.5]
    //    [ 1  3  1] [x1] = [10]   [ 1  4  2] [x1] = [ 5.0]
    //    [ 0  1  2] [x2]   [8]    [ 0  2  4] [x2]   [ 9.0]
    //
    //    解：x(0) = (1, 2, 3)，x(1) = (-1, 0.5, 2)
    //
    //    row-major interleaved: data[row * batchCount + batch]

    const int m = 3;
    const int batchCount = 2;
    const int totalElems = m * batchCount;  // 6

    auto C = [](float real) { return aclsparseComplex64{real, 0.0f}; };

    // dl: 下对角线 [m][batchCount], dl[0][*] 为带外元素（示例中置 0）
    std::vector<aclsparseComplex64> hDl(totalElems, C(0.0f));
    hDl[1 * batchCount + 0] = C(1.0f);  // dl[1][0]
    hDl[1 * batchCount + 1] = C(1.0f);  // dl[1][1]
    hDl[2 * batchCount + 0] = C(1.0f);  // dl[2][0]
    hDl[2 * batchCount + 1] = C(2.0f);  // dl[2][1]

    // d: 主对角线 [m][batchCount]
    std::vector<aclsparseComplex64> hD(totalElems, C(0.0f));
    hD[0 * batchCount + 0] = C(2.0f);  // d[0][0]
    hD[0 * batchCount + 1] = C(4.0f);  // d[0][1]
    hD[1 * batchCount + 0] = C(3.0f);  // d[1][0]
    hD[1 * batchCount + 1] = C(4.0f);  // d[1][1]
    hD[2 * batchCount + 0] = C(2.0f);  // d[2][0]
    hD[2 * batchCount + 1] = C(4.0f);  // d[2][1]

    // du: 上对角线 [m][batchCount], du[m-1][*] 为带外元素（示例中置 0）
    std::vector<aclsparseComplex64> hDu(totalElems, C(0.0f));
    hDu[0 * batchCount + 0] = C(1.0f);  // du[0][0]
    hDu[0 * batchCount + 1] = C(1.0f);  // du[0][1]
    hDu[1 * batchCount + 0] = C(1.0f);  // du[1][0]
    hDu[1 * batchCount + 1] = C(2.0f);  // du[1][1]

    // x: 右端项 b [m][batchCount] (输入), 将被覆盖为解
    std::vector<aclsparseComplex64> hX(totalElems, C(0.0f));
    hX[0 * batchCount + 0] = C(4.0f);     // b[0][0]
    hX[0 * batchCount + 1] = C(-3.5f);    // b[0][1]
    hX[1 * batchCount + 0] = C(10.0f);    // b[1][0]
    hX[1 * batchCount + 1] = C(5.0f);     // b[1][1]
    hX[2 * batchCount + 0] = C(8.0f);     // b[2][0]
    hX[2 * batchCount + 1] = C(9.0f);     // b[2][1]

    // 3. 申请 Device 内存并拷贝数据
    const size_t dataSize = static_cast<size_t>(totalElems) * sizeof(aclsparseComplex64);

    void *dDl = nullptr, *dD = nullptr, *dDu = nullptr, *dX = nullptr;
    auto aclRet = aclrtMalloc(&dDl, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dl failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dD, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for d failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dDu, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for du failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dX, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed\n"); return aclRet);

    aclrtMemcpy(dDl, dataSize, hDl.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dD, dataSize, hD.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDu, dataSize, hDu.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dX, dataSize, hX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. 查询所需工作区大小（与求解使用相同的 algo、m、batchCount）
    const int algo = 1;  // 部分选主元 LU；0 为 Thomas，2 为 QR
    size_t bufferSize = 0;
    sparseRet = aclsparseCgtsvInterleavedBatch_bufferSizeExt(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        algo,
        m,
        static_cast<const aclsparseComplex64*>(dDl),
        static_cast<const aclsparseComplex64*>(dD),
        static_cast<const aclsparseComplex64*>(dDu),
        static_cast<const aclsparseComplex64*>(dX),
        batchCount,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 5. 分配工作区 buffer（aclrtMalloc 返回的地址满足 128 字节对齐）
    void *workspace = nullptr;
    aclRet = aclrtMalloc(&workspace, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed\n"); return aclRet);

    // 6. 调用算子求解（异步，绑定在 handle 的 stream 上）
    sparseRet = aclsparseCgtsvInterleavedBatch(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        algo,
        m,
        static_cast<aclsparseComplex64*>(dDl),
        static_cast<aclsparseComplex64*>(dD),
        static_cast<aclsparseComplex64*>(dDu),
        static_cast<aclsparseComplex64*>(dX),
        batchCount,
        workspace);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgtsvInterleavedBatch failed. ERROR: %d\n", sparseRet);
              aclrtFree(workspace); return sparseRet);

    // 7. 同步并读取结果（解在 x 的原地址）
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclsparseComplex64> hResult(totalElems);
    aclRet = aclrtMemcpy(hResult.data(), dataSize, dX, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy result failed. ERROR: %d\n", aclRet); return aclRet);

    // 打印解向量
    for (int k = 0; k < batchCount; k++) {
        LOG_PRINT("Batch %d solution:\n", k);
        for (int i = 0; i < m; i++) {
            const aclsparseComplex64 &v = hResult[i * batchCount + k];
            LOG_PRINT("  x[%d][%d] = (%f, %f)\n", i, k, v.real, v.imag);
        }
    }

    // 8. 清理
    aclrtFree(workspace);
    aclrtFree(dDl);
    aclrtFree(dD);
    aclrtFree(dDu);
    aclrtFree(dX);

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCgtsvInterleavedBatchTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgtsvInterleavedBatchTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

预期输出如下（三种 algo 结果相同，虚部为 0）：

```text
Batch 0 solution:
  x[0][0] = (1.000000, 0.000000)
  x[1][0] = (2.000000, 0.000000)
  x[2][0] = (3.000000, 0.000000)
Batch 1 solution:
  x[0][1] = (-1.000000, 0.000000)
  x[1][1] = (0.500000, 0.000000)
  x[2][1] = (2.000000, 0.000000)
```
