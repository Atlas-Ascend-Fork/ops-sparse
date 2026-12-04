# Tridiagonal Linear System Batch Solver Operator (Interleaved Batch)

## Operator Overview

The gtsv_interleaved_batch operator batch-solves multiple independent tridiagonal linear systems. Given `batchCount` tridiagonal matrices **A^(k)** and the corresponding right-hand side vectors **b^(k)**, the operator solves:

**A^(k) · x^(k) = b^(k)**, k = 0, 1, ..., batchCount - 1

Each tridiagonal matrix **A^(k)** is an m × m square matrix represented by three diagonals:

- `dl`: sub-diagonal
- `d`: main diagonal
- `du`: super-diagonal

The operator uses the **row-major interleaved** data layout, that is, each diagonal is viewed as a two-dimensional array `[m][batchCount]`, and all batch data with the same row index are stored consecutively in memory:

```
data[row][batch] = data[row * batchCount + batch]
```

The current version is implemented with the Thomas algorithm (algo=0), and the algorithm flow consists of two steps:

1. **Forward Elimination (Forward Sweep)**: modify the main diagonal and the right-hand side row by row to obtain an equivalent upper triangular system
2. **Backward Substitution**: solve x step by step upward from the last row

This operator includes the following APIs:

| API | Brief Description |
|--------|---------|
| aclsparseSgtsvInterleavedBatch | Batch-solves tridiagonal linear systems (FP32), Thomas algorithm |
| aclsparseSgtsvInterleavedBatch_bufferSizeExt | Queries the workspace size required by aclsparseSgtsvInterleavedBatch |

## Operator Execution APIs

### aclsparseSgtsvInterleavedBatch

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    float *dl, float *d, float *du, float *x,
    int batchCount, void *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library, carrying the stream | Host memory |
| algo | Input | int | Algorithm selection: 0 = Thomas algorithm (currently the only supported option) | Host memory |
| m | Input | int | Size of the linear system (number of rows = number of columns); must be ≥ 1 | Host memory |
| dl | Input | float* | Sub-diagonal array of size m × batchCount (row-major interleaved). `dl[0][k]` (that is, `dl[k]`, k = 0..batchCount-1) is an out-of-range element and must be set to 0 before the call | Device memory |
| d | Input | float* | Main diagonal array of size m × batchCount (row-major interleaved); cannot be nullptr | Device memory |
| du | Input | float* | Super-diagonal array of size m × batchCount (row-major interleaved). `du[m-1][k]` (that is, `du[(m-1)*batchCount + k]`) is an out-of-range element and must be set to 0 before the call | Device memory |
| x | Input/Output | float* | Right-hand side b (input) / solution x (output), of size m × batchCount (row-major interleaved). On input, it is the right-hand side vector b, and after the computation, it is overwritten in place with the solution vector x | Device memory |
| batchCount | Input | int | Number of batches (number of independent systems); must be ≥ 1 | Host memory |
| pBuffer | Input | void* | Workspace buffer whose address must be 128-byte aligned. It can be nullptr when m = 1; when m > 1, it must be a valid pointer whose size is no less than the bytes returned by bufferSizeExt | Device memory |

#### Constraints

- m ≥ 1
- batchCount ≥ 1
- Currently, algo supports only 0 (Thomas algorithm). algo = 1 or 2 returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`, and algo < 0 or algo > 2 returns `ACL_SPARSE_STATUS_INVALID_VALUE`
- None of dl, d, du, or x can be nullptr
- When m > 1, pBuffer cannot be nullptr, and the address must be a multiple of 128 bytes
- The size of pBuffer must be ≥ the value returned by `aclsparseSgtsvInterleavedBatch_bufferSizeExt`
- `dl[0][k]` (k = 0..batchCount-1) must be set to 0 before the call
- `du[m-1][k]` (k = 0..batchCount-1) must be set to 0 before the call
- An empty `handle` returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`. Invalid parameters or an unaligned `pBuffer` return `ACL_SPARSE_STATUS_INVALID_VALUE`. Failure to query platform capabilities returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`. Failure to launch the kernel returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- The Thomas algorithm (algo=0) is **an elimination method without pivoting** and is numerically stable only for **diagonally dominant** or **well-conditioned** tridiagonal matrices. The operator does not provide any protection for singular matrices. If any pivot d'[i] is zero or nearly zero during forward elimination or backward substitution, IEEE-754 division by zero produces Inf/NaN in the output. **The caller must ensure that the input tridiagonal matrix is well-conditioned; otherwise, the precision of this batch is unpredictable**.

### aclsparseSgtsvInterleavedBatch_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const float *dl, const float *d, const float *du, const float *x,
    int batchCount, size_t *pBufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library | Host memory |
| algo | Input | int | Algorithm selection: 0 = Thomas algorithm (currently the only supported option) | Host memory |
| m | Input | int | Size of the linear system (number of rows = number of columns); must be ≥ 1 | Host memory |
| dl | Input | const float* | Sub-diagonal array pointer (nullptr can be passed for the query; bufferSizeExt does not read it) | Device memory |
| d | Input | const float* | Main diagonal array pointer (nullptr can be passed for the query; bufferSizeExt does not read it) | Device memory |
| du | Input | const float* | Super-diagonal array pointer (nullptr can be passed for the query; bufferSizeExt does not read it) | Device memory |
| x | Input | const float* | Right-hand side/solution vector array pointer (nullptr can be passed for the query; bufferSizeExt does not read it) | Device memory |
| batchCount | Input | int | Number of batches (number of independent systems); must be ≥ 1 | Host memory |
| pBufferSizeInBytes | Output | size_t* | Outputs the workspace size (bytes) required by aclsparseSgtsvInterleavedBatch; cannot be nullptr | Host memory |

#### Constraints

- m ≥ 1
- batchCount ≥ 1
- Currently, algo supports only 0 (Thomas algorithm). algo = 1 or 2 returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`, and algo < 0 or algo > 2 returns `ACL_SPARSE_STATUS_INVALID_VALUE`
- pBufferSizeInBytes cannot be nullptr
- Returns 0 when m = 1 (no workspace is needed)
- The returned workspace size already includes 128-byte alignment

## Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | No | Not applicable (this operator is a tridiagonal solver and does not use the CSR format) |
| COO | No | Not applicable (this operator is a tridiagonal solver and does not use the COO format) |
| CSC | No | Not applicable (this operator is a tridiagonal solver and does not use the CSC format) |
| Tridiagonal | Yes | Dense array representation using three diagonals (dl, d, du), row-major interleaved layout |

## Multi-Precision Version List

| Precision Prefix | Data Type | Support |
|---------|---------|---------|
| S | float (FP32) | Supported |
| D | double (FP64) | Not supported |
| C | cuComplex (FP32 complex) | Not supported |
| Z | cuDoubleComplex (FP64 complex) | Not supported |

Currently, only the S prefix (FP32) version is implemented.

## Invocation example

The example code is for reference only. For details about compilation and running, see [Compiling and Running a Sample](../../docs/en/install/quick_install.md).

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

int aclsparseSgtsvInterleavedBatchTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. Prepare host data
    //    Example: m=3, batchCount=2, solving 2 tridiagonal systems of 3x3
    //
    //    System 0:              System 1:
    //    [ 2  1  0] [x0]   [1]   [ 3  1  0] [x0]   [4]
    //    [ 1  2  1] [x1] = [0]   [ 1  3  1] [x1] = [3]
    //    [ 0  1  2] [x2]   [1]   [ 0  1  3] [x2]   [4]
    //
    //    row-major interleaved: data[row * batchCount + batch]

    const int m = 3;
    const int batchCount = 2;
    const int totalElems = m * batchCount;  // 6

    // dl: sub-diagonal [m][batchCount], dl[0][*] must be 0
    std::vector<float> hDl(totalElems, 0.0f);
    // dl[0][0]=0, dl[0][1]=0 (out-of-range elements, already initialized to 0)
    hDl[1 * batchCount + 0] = 1.0f;  // dl[1][0]
    hDl[1 * batchCount + 1] = 1.0f;  // dl[1][1]
    hDl[2 * batchCount + 0] = 1.0f;  // dl[2][0]
    hDl[2 * batchCount + 1] = 1.0f;  // dl[2][1]

    // d: main diagonal [m][batchCount]
    std::vector<float> hD(totalElems, 0.0f);
    hD[0 * batchCount + 0] = 2.0f;  // d[0][0]
    hD[0 * batchCount + 1] = 3.0f;  // d[0][1]
    hD[1 * batchCount + 0] = 2.0f;  // d[1][0]
    hD[1 * batchCount + 1] = 3.0f;  // d[1][1]
    hD[2 * batchCount + 0] = 2.0f;  // d[2][0]
    hD[2 * batchCount + 1] = 3.0f;  // d[2][1]

    // du: super-diagonal [m][batchCount], du[m-1][*] must be 0
    std::vector<float> hDu(totalElems, 0.0f);
    hDu[0 * batchCount + 0] = 1.0f;  // du[0][0]
    hDu[0 * batchCount + 1] = 1.0f;  // du[0][1]
    hDu[1 * batchCount + 0] = 1.0f;  // du[1][0]
    hDu[1 * batchCount + 1] = 1.0f;  // du[1][1]
    // du[2][0]=0, du[2][1]=0 (out-of-range elements, already initialized to 0)

    // x: right-hand side b [m][batchCount] (input), to be overwritten with the solution
    std::vector<float> hX(totalElems, 0.0f);
    hX[0 * batchCount + 0] = 1.0f;  // b[0][0]
    hX[0 * batchCount + 1] = 4.0f;  // b[0][1]
    hX[1 * batchCount + 0] = 0.0f;  // b[1][0]
    hX[1 * batchCount + 1] = 3.0f;  // b[1][1]
    hX[2 * batchCount + 0] = 1.0f;  // b[2][0]
    hX[2 * batchCount + 1] = 4.0f;  // b[2][1]

    // 3. Allocate device memory and copy data
    const size_t dataSize = static_cast<size_t>(totalElems) * sizeof(float);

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

    // 4. Query the required buffer size
    size_t bufferSize = 0;
    sparseRet = aclsparseSgtsvInterleavedBatch_bufferSizeExt(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        0,  // algo = Thomas
        m,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<const float*>(dX),
        batchCount,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 5. Allocate and initialize the workspace buffer (128-byte alignment is guaranteed by aclrtMalloc)
    void *pBuffer = nullptr;
    if (bufferSize > 0) {
        aclRet = aclrtMalloc(&pBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc for pBuffer failed\n"); return aclRet);
    }

    // 6. Call the operator to solve
    sparseRet = aclsparseSgtsvInterleavedBatch(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        0,  // algo = Thomas
        m,
        static_cast<float*>(dDl),
        static_cast<float*>(dD),
        static_cast<float*>(dDu),
        static_cast<float*>(dX),
        batchCount,
        pBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSgtsvInterleavedBatch failed. ERROR: %d\n", sparseRet);
              if (pBuffer) aclrtFree(pBuffer); return sparseRet);

    // 7. Synchronize and read the result
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<float> hResult(totalElems, 0.0f);
    aclRet = aclrtMemcpy(hResult.data(), dataSize, dX, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy result failed. ERROR: %d\n", aclRet); return aclRet);

    // Print the solution vector
    for (int k = 0; k < batchCount; k++) {
        LOG_PRINT("Batch %d solution:\n", k);
        for (int i = 0; i < m; i++) {
            LOG_PRINT("  x[%d][%d] = %f\n", i, k, hResult[i * batchCount + k]);
        }
    }

    // 8. Clean up
    if (pBuffer) aclrtFree(pBuffer);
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

    ret = aclsparseSgtsvInterleavedBatchTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSgtsvInterleavedBatchTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
Batch 0 solution:
  x[0][0] = 1.000000
  x[1][0] = -1.000000
  x[2][0] = 1.000000
Batch 1 solution:
  x[0][1] = 1.285714
  x[1][1] = 0.142857
  x[2][1] = 1.285714
```
