# COO2CSR Operator

## Operator Overview

The coo2csr operator converts the row index array of a sparse matrix in COO (Coordinate) format into the row pointer array of the CSR (Compressed Sparse Row) format. The operator belongs to the Format Conversion class under the Legacy API system. The core computation counts the number of non-zero elements in each row (rowCount), computes the prefix sum of these counts, and generates the CSR row pointer array `csrRowPtr[m+1]`.

Mathematical expression:

```text
rowCount[i] = |{ j : cooRowInd[j] - idxBase == i, 0 <= j < nnz }|,  i ∈ [0, m-1]
csrRowPtr[0]     = idxBase
csrRowPtr[i + 1] = csrRowPtr[i] + rowCount[i],  i ∈ [0, m-1]
```

Here idxBase is the index base (0-based or 1-based), m is the number of matrix rows, and nnz is the number of non-zero elements.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseXcoo2csr | Converts a COO-format row index array into a CSR-format row pointer array |

## Operator Execution Interfaces

### aclsparseXcoo2csr

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcoo2csr(aclsparseHandle_t handle, const int *cooRowInd, int nnz, int m, int *csrRowPtr, aclsparseIndexBase_t idxBase)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle that carries the stream, Host memory |
| cooRowInd | Input | const int* (INT32) | COO-format row index array with length nnz; it must be sorted non-decreasingly by row; it can be nullptr when nnz = 0, Device memory |
| nnz | Input | int | Number of non-zero elements, that is, the length of the cooRowInd array; it must be >= 0, Host memory |
| m | Input | int | Number of matrix rows; it must be >= 0; when m = 0, csrRowPtr contains only one element (with value idxBase), Host memory |
| csrRowPtr | Output | int* (INT32) | CSR-format row pointer array with length m + 1; the caller must allocate the Device memory before the call, Device memory |
| idxBase | Input | aclsparseIndexBase_t | Index base, with value ACL_SPARSE_INDEX_BASE_ZERO (0-based) or ACL_SPARSE_INDEX_BASE_ONE (1-based), Host memory |

#### Constraints

- handle cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- csrRowPtr cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- nnz must be >= 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When `nnz == INT32_MAX` and `idxBase == ACL_SPARSE_INDEX_BASE_ONE`, `csrRowPtr[m] = nnz + idxBase` exceeds the int32 representation range and `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. When `idxBase == ACL_SPARSE_INDEX_BASE_ZERO`, nnz can reach INT32_MAX
- m must be >= 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When nnz > 0 and m == 0, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. When m = 0, nnz must be 0
- When nnz > 0, cooRowInd cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. When nnz = 0, cooRowInd can be nullptr
- idxBase must be `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE`; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- The caller must ensure that cooRowInd is sorted non-decreasingly by row. The operator performs no sorting validation internally. Unsorted input still produces correct results, but RLE compression fails, atomic contention increases, and performance degrades. Sorting is recommended to obtain the best performance
- The caller must ensure that each element of cooRowInd takes a value within the range `[idxBase, m + idxBase - 1]`. Out-of-range values are skipped (not counted in rowCount), causing the counts of the corresponding rows to be too small and the values of csrRowPtr to be too small
- When nnz > 0, the operator needs to allocate temporary space from the handle workspace: `m × 4` bytes (row count array) + `aivCoreNum × 4` bytes (inter-block reduction array for the multi-core prefix sum, where aivCoreNum is the number of AI Cores). When nnz == 0, no workspace is required and the fast path is used. The default workspace of the handle is 4 MiB; the default workspace is sufficient for the preceding temporary space only when `m + aivCoreNum ≤ 1048576`. When the workspace is insufficient to hold the row count array and the inter-block reduction array at the same time, `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` is returned. When `m + aivCoreNum > 1048576`, the caller must first call `aclsparseSetWorkspace` to provide Device memory of no less than `(m + aivCoreNum) × 4` bytes; otherwise `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` is returned
- When nnz > 0 and the handle has no workspace (workspace is nullptr), `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` is returned. When nnz == 0, the workspace is not checked
- A platform capability query failure returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`; a Device initialization/clearing or kernel dispatch failure returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- Boundary behavior:
  - m = 0: `csrRowPtr[0] = idxBase`, and `ACL_SPARSE_STATUS_SUCCESS` is returned
  - nnz = 0, idxBase = 0: all elements of `csrRowPtr[0..m]` are cleared to zero (value 0), and `ACL_SPARSE_STATUS_SUCCESS` is returned
  - nnz = 0, idxBase = 1: all elements of `csrRowPtr[0..m]` are filled with 1, and `ACL_SPARSE_STATUS_SUCCESS` is returned
- The operator automatically selects the execution path according to the matrix scale:

  | Path | Trigger condition | Description |
  |------|---------|------|
  | memset clearing | nnz == 0 and idxBase == 0 | Directly clears csrRowPtr by memset, launches no kernel, and requires no workspace |
  | Fused kernel fill | nnz == 0 and idxBase == 1 | A single block fills csrRowPtr with idxBase, launches no counting/prefix sum, and requires no workspace |
  | Fused kernel | nnz > 0 and m ≤ 1024 and nnz ≤ 1024 | CountRows + PrefixSum complete within a single block |
  | Multi-core parallel prefix sum | nnz > 0 and m > 1024 | K1 (CountRows) + 3-phase parallel prefix sum (Phase A/B/C) |
  | Single-core prefix sum | nnz > 0 and m ≤ 1024 and nnz > 1024 | K1 (CountRows) + single-core serial prefix sum |

- When `nnz > 0` and `m + aivCoreNum > 1048576`, the default workspace of the handle (4 MiB) is insufficient to hold the row count array and the inter-block reduction array (a total of `(m + aivCoreNum) × 4` bytes). In this case, before calling `aclsparseXcoo2csr`, you must first inject into the handle a piece of Device memory of no less than `(m + aivCoreNum) × 4` bytes through `aclsparseSetWorkspace`, for example:
  ```cpp
  uint32_t aivCoreNum = 48;  // Adjust according to the actual number of AI Cores on the device
  void *userWorkspace = nullptr;
  size_t wsSize = static_cast<size_t>(m + aivCoreNum) * sizeof(int);
  aclrtMalloc(&userWorkspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
  aclsparseSetWorkspace(handle, userWorkspace, wsSize);
  ```

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | As the output format, generates the CSR row pointer array `csrRowPtr[m+1]` |
| COO | ✅ | As the input format, reads the COO row index array `cooRowInd[nnz]` |
| CSC | ✅ | Indirectly supported. This interface can also convert a COO column index array into a CSC column pointer array, with the interface signature unchanged and the semantics determined by the caller |

#### Invocation example

The example code is as follows, for reference only. For the detailed build and execution process, see [Build and Run Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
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

using DevicePtr = std::unique_ptr<void, aclError (*)(void *)>;

static int AllocAndCopyDevice(DevicePtr &devicePtr, const void *hostPtr, size_t sizeBytes)
{
    void *rawPtr = nullptr;
    auto ret = aclrtMalloc(&rawPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    devicePtr.reset(rawPtr);

    if (hostPtr != nullptr && sizeBytes > 0) {
        ret = aclrtMemcpy(devicePtr.get(), sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy data to Device failed. ERROR: %d\n", ret); return ret);
    }
    return ACL_SUCCESS;
}

int aclsparseXcoo2csrTest(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet);
              return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetStream failed: %d\n", sparseRet);
              return sparseRet);

    // 2. Prepare Host-side COO row index data
    //    Example: a 4×4 matrix with 5 non-zero elements, row indices already sorted non-decreasingly by row (0-based)
    //    cooRowInd = {0, 0, 1, 2, 3}
    //    Expected output: csrRowPtr = {0, 2, 3, 4, 5}
    int m = 4;
    int nnz = 5;
    std::vector<int> hCooRowInd = {0, 0, 1, 2, 3};

    // 3. Copy the COO row index data to Device
    DevicePtr dCooRowInd(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dCooRowInd, hCooRowInd.data(), nnz * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 4. Allocate the csrRowPtr output space (Device memory, length m+1)
    DevicePtr dCsrRowPtr(nullptr, aclrtFree);
    {
        void *rawPtr = nullptr;
        aclRet = aclrtMalloc(&rawPtr, (m + 1) * sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for csrRowPtr failed. ERROR: %d\n", aclRet);
                  return aclRet);
        dCsrRowPtr.reset(rawPtr);
    }

    // 5. Call aclsparseXcoo2csr to complete the COO -> CSR row pointer conversion
    sparseRet = aclsparseXcoo2csr(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        static_cast<const int *>(dCooRowInd.get()),
        nnz,
        m,
        static_cast<int *>(dCsrRowPtr.get()),
        ACL_SPARSE_INDEX_BASE_ZERO);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseXcoo2csr failed: %d\n", sparseRet);
              return sparseRet);

    // 6. Synchronize and wait for the task execution to finish
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 7. Copy the result from Device back to Host and print it
    std::vector<int> hCsrRowPtr(m + 1, 0);
    aclRet = aclrtMemcpy(hCsrRowPtr.data(), (m + 1) * sizeof(int), dCsrRowPtr.get(), (m + 1) * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy csrRowPtr to Host failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("csrRowPtr:");
    for (int i = 0; i <= m; i++) {
        LOG_PRINT(" %d", hCsrRowPtr[i]);
    }
    LOG_PRINT("\n");

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseXcoo2csrTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseXcoo2csrTest failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```text
csrRowPtr: 0 2 3 4 5
```
