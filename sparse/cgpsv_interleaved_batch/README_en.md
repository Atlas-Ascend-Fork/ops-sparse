# Complex Pentadiagonal Linear System Batch Solver Operator (Interleaved Batch)

## Operator Overview

cgpsv_interleaved_batch batch-solves independent complex64 pentadiagonal linear systems **A^(k) · x^(k) = b^(k)** for k = 0, ..., batchCount - 1. Each m × m matrix is given by five diagonals:

- `ds`: distance-2 sub-diagonal
- `dl`: sub-diagonal
- `d`: main diagonal
- `du`: super-diagonal
- `dw`: distance-2 super-diagonal

The layout is **row-major interleaved** with logical shape `[m][batchCount]`: `data[row][batch] = data[row * batchCount + batch]`. The solution overwrites the right-hand side in place.

The operator mirrors cuSPARSE `cusparseCgpsvInterleavedBatch` and always uses the QR factorization (algo=0, Givens rotations): forward rotations produce R = Q^H · A and b' = Q^H · b, then backward substitution solves R · x = b' with Smith complex division.

| API | Brief Description |
|--------|---------|
| aclsparseCgpsvInterleavedBatch | Batch-solves complex64 pentadiagonal linear systems, QR (Givens rotations) |
| aclsparseCgpsvInterleavedBatch_bufferSizeExt | Queries the workspace size required by aclsparseCgpsvInterleavedBatch |

## Data Type

`aclsparseComplex64` is the complex64 type of the public header, laid out as `{ float real; float imag; }` (real = real part, imag = imaginary part): 8 bytes, field offsets 0 and 4, binary-compatible with `cuComplex` and `std::complex<float>`. The public header carries a layout assertion.

## Operator Execution APIs

### aclsparseCgpsvInterleavedBatch

#### Product Support

- Ascend 950PR&950DT series: supported
- Atlas A3 series: not supported
- Atlas A2 series: not supported

#### Prototype

```cpp
aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    aclsparseComplex64 *ds, aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *dw, aclsparseComplex64 *x,
    int batchCount, void *pBuffer);
```

#### Parameters

| Parameter | Input/Output | Type | Description | Memory |
|--------|----------|---------|------|---------|
| handle | input | aclsparseHandle_t | Library context created by `aclsparseCreate`; carries the stream | Host |
| algo | input | int | Algorithm: only 0 (QR, Givens rotations) | Host |
| m | input | int | Order of each system, 1 ≤ m ≤ INT_MAX | Host |
| ds | input | aclsparseComplex64* | Distance-2 sub-diagonal, `m * batchCount` elements (row-major interleaved). Rows 0 and 1 are outside the matrix and must be 0 | Device |
| dl | input | aclsparseComplex64* | Sub-diagonal, `m * batchCount` elements. Row 0 is outside the matrix and must be 0 | Device |
| d | input | aclsparseComplex64* | Main diagonal, `m * batchCount` elements | Device |
| du | input | aclsparseComplex64* | Super-diagonal, `m * batchCount` elements. Row m-1 is outside the matrix and must be 0 | Device |
| dw | input | aclsparseComplex64* | Distance-2 super-diagonal, `m * batchCount` elements. Rows m-2 and m-1 are outside the matrix and must be 0 | Device |
| x | input/output | aclsparseComplex64* | Right-hand side b on input, solution x on output, `m * batchCount` elements, overwritten in place | Device |
| batchCount | input | int | Number of independent systems, 1 ≤ batchCount ≤ INT_MAX | Host |
| pBuffer | input | void* | Workspace. May be nullptr when m=1; otherwise it must be non-null, 128-byte aligned and at least as large as the value returned by bufferSizeExt | Device |

#### Constraints

- Only `algo = 0` (QR) is supported. `algo = 1` or `2` returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`; any other value returns `ACL_SPARSE_STATUS_INVALID_VALUE`.
- m ≥ 1 and batchCount ≥ 1.
- ds, dl, d, du, dw and x must not be nullptr.
- Endpoint zeros (caller responsibility), for every batch k: `ds[k] = ds[batchCount + k] = 0`, `dl[k] = 0`, `du[(m-1)*batchCount + k] = 0`, `dw[(m-2)*batchCount + k] = dw[(m-1)*batchCount + k] = 0` (where the row exists).
- The five coefficient arrays stay bit-identical; only x is updated.
- Overlapping aliases between the arrays are not supported. The interleaved layout is the only supported layout: no transpose, no per-group sizes, no broadcasting and no multiple right-hand sides per system.
- The call is asynchronous on the stream bound to the handle and performs no device-wide synchronization. The caller synchronizes the stream to read the result and to observe asynchronous execution errors.
- Ordinary finite input must be non-singular and suitable for QR. For singular or numerically difficult input, IEEE-754 division produces Inf/NaN in the solution of that batch. NaN/Inf propagate according to IEEE-754 complex arithmetic and stay inside their batch.

### aclsparseCgpsvInterleavedBatch_bufferSizeExt

#### Product Support

- Ascend 950PR&950DT series: supported
- Atlas A3 series: not supported
- Atlas A2 series: not supported

#### Prototype

```cpp
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *ds, const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    const aclsparseComplex64 *dw, const aclsparseComplex64 *x,
    int batchCount, size_t *pBufferSizeInBytes);
```

#### Parameters

| Parameter | Input/Output | Type | Description | Memory |
|--------|----------|---------|------|---------|
| handle | input | aclsparseHandle_t | Library context created by `aclsparseCreate` | Host |
| algo | input | int | Algorithm: only 0 (QR, Givens rotations) | Host |
| m | input | int | Order of each system, 1 ≤ m ≤ INT_MAX | Host |
| ds | input | const aclsparseComplex64* | Distance-2 sub-diagonal pointer (not read by the query; may be nullptr) | Device |
| dl | input | const aclsparseComplex64* | Sub-diagonal pointer (not read by the query; may be nullptr) | Device |
| d | input | const aclsparseComplex64* | Main diagonal pointer (not read by the query; may be nullptr) | Device |
| du | input | const aclsparseComplex64* | Super-diagonal pointer (not read by the query; may be nullptr) | Device |
| dw | input | const aclsparseComplex64* | Distance-2 super-diagonal pointer (not read by the query; may be nullptr) | Device |
| x | input | const aclsparseComplex64* | Right-hand side pointer (not read by the query; may be nullptr) | Device |
| batchCount | input | int | Number of independent systems, 1 ≤ batchCount ≤ INT_MAX | Host |
| pBufferSizeInBytes | output | size_t* | Required workspace size in bytes (a multiple of 128); must be writable and non-null | Host |

#### Constraints

- m ≥ 1 and batchCount ≥ 1; algo follows the same rule as the solve.
- pBufferSizeInBytes must not be nullptr.

#### Workspace Formula

The workspace holds the five upper diagonals of the R factor, 5 complex64 (40 bytes) per (row, batch). One launch solves `B_tile` batches; each of its five diagonals holds `m * B_tile` elements rounded up to 16 elements (128 bytes):

```
batches per launch B_tile = min(max(floor(2726297 / m), 1), batchCount)    # 2726297 = floor(104 MiB / 40); decreased by one when the rounding exceeds the ceiling
S                       = ceil(m * B_tile / 16) * 16                      # elements per diagonal
workspace bytes         = 0                                     (m == 1)
                        = 5 * sizeof(aclsparseComplex64) * S = 40 * S    (m > 1)
```

- As long as the workspace of a single batch does not exceed 104 MiB, one launch never uses more than 104 MiB; when `batchCount > B_tile`, the solve issues several launches in order on the same stream and reuses the workspace, and the result is the same as a single launch.
- When the R factor of a single batch alone exceeds 104 MiB (`40 * ceil(m / 16) * 16 > 104 MiB`, i.e. m above about 2.72 million), `B_tile` is 1 and the workspace is `40 * ceil(m / 16) * 16` bytes, which is not subject to that ceiling.
- Each thread solves one batch and the R factor of a batch must stay in the workspace as a whole, so a longer m means fewer batches can run in parallel per launch.
- Maximum legal sizes: m and batchCount may both reach INT_MAX. Size products and workspace byte counts use checked 64-bit arithmetic and never wrap; for m = batchCount = INT_MAX the workspace is 85,899,345,920 bytes.

Examples: m=4, batchCount=2 needs 5 × 8 × 16 = 640 bytes; m=1024, batchCount=64 needs 2,621,440 bytes; m=1024, batchCount=4096 needs 109,035,520 bytes (2 launches).

#### Concurrency and Resources

- The API keeps no internal global state. Calls on different streams with their own data and workspace may run concurrently; calls on one stream execute in queue order and may share one workspace.
- The caller guarantees the workspace capacity. The solve receives a bare pointer and cannot detect an undersized workspace; passing one leads to out-of-bounds writes and undefined results.
- A failed kernel enqueue returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`. Errors raised by the device after a successful enqueue are observed by the caller when the stream is synchronized.

## Return Codes

| Return value | API and situation |
|--------|----------------|
| `ACL_SPARSE_STATUS_SUCCESS` | Query or solve succeeded (the solve is asynchronous: enqueued) |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | handle was not created by this library; algo is not 0, 1 or 2; m < 1 or batchCount < 1; ds, dl, d, du, dw or x is nullptr in the solve; pBuffer is nullptr or not 128-byte aligned when m > 1; workspace size overflow; pBufferSizeInBytes is nullptr |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | algo is 1 or 2 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | The solve failed to obtain the AIV core count |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | The solve detected a kernel enqueue failure |

The workspace query writes its result synchronously. The solve returns asynchronously; the caller checks the device execution result by synchronizing the stream.

## Accuracy

Against an independent CPU complex128 QR solve, the real and imaginary components of the solution are compared separately with the FLOAT32 mixed tolerance: `atol = rtol = 2^-13`, at least 0.99 of the components satisfy `|actual - golden| <= atol + rtol * |golden|`, and the maximum finite absolute error does not exceed `max(1e-2, 32 * ULP(g))`, where g is the reference value at the position of the maximum error narrowed to float by round-to-nearest-even.

The QR norms are scaled by powers of two so that the squared terms neither overflow nor underflow, and backward substitution uses Smith complex division, so the solution is unchanged under a uniform scaling from 1e-20 to 1e30 (unit test `ScaledSystemsCoverHypotAndSmithRanges`).

## Supported Sparse Formats

| Format | Supported | Description |
|------|------|------|
| CSR | No | Not applicable (pentadiagonal solver) |
| COO | No | Not applicable (pentadiagonal solver) |
| CSC | No | Not applicable (pentadiagonal solver) |
| Pentadiagonal | Yes | Five dense diagonals (ds, dl, d, du, dw) in row-major interleaved layout |

## Precision Versions

| Prefix | Data type | Supported |
|---------|---------|---------|
| S | float (FP32) | No (see [gpsv_interleaved_batch](../gpsv_interleaved_batch/README_en.md)) |
| D | double (FP64) | No |
| C | complex64 (FP32 complex) | Yes |
| Z | complex128 (FP64 complex) | No |

## Example

The example below is for reference only; see [quick installation](../../docs/en/install/quick_install.md) for how to build and run it.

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

Expected output:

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

## Appendix: Algorithm

### QR decomposition (Givens rotation) for complex pentadiagonal banded matrices

For a complex pivot p and the element t to be eliminated, the Givens rotation uses a real cosine c and a complex sine s with |c|^2 + |s|^2 = 1:

```
n = sqrt(|p|^2 + |t|^2)
c = |p| / n
s = (p / |p|) * conj(t) / n          (p = 0: c = 0, s = conj(t) / |t|)

[ c        s ] [ p ]   [ (p / |p|) * n ]
[ -conj(s) c ] [ t ] = [       0       ]
```

With q = 1 / (|p| * n): c = |p|^2 * q, s = p * conj(t) * q and the new pivot is p * (n^2 * q), so one rotation needs a single square-root class operation. Values far from the unit range are scaled by a power of two first.

For row i (from row 2) the forward pass rotates rows (i-2, i) to eliminate `ds[i]` and rows (i-1, i) to eliminate `dl[i]`. The resulting upper triangular band matrix R has five upper diagonals `d'`, `du'`, `dw'`, `d4'` (used for i ≤ m-4) and `d5'` (used for i ≤ m-5); they are stored in the workspace while b' is stored in place in x.

Backward substitution (Smith complex division; x beyond m-1 is 0):

```
x[i] = (b'[i] - du'[i]*x[i+1] - dw'[i]*x[i+2] - d4'[i]*x[i+3] - d5'[i]*x[i+4]) / d'[i]
```

The kernel uses the SIMT model: each thread processes one batch independently and batches share no data. The five coefficient arrays are read-only.
