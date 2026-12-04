# COOSORT Operator

## Operator Overview

The coosort operator performs a **stable sort** on the coordinate arrays of a sparse matrix in COO (Coordinate) format. The operator belongs to the Reorderings / Sort class under the Legacy API system.

The operator performs a **two-key lexicographic stable sort** on the `(cooRowsA, cooColsA)` coordinate pairs and applies the permutation to `cooRowsA`, `cooColsA` (in-place reordering), and the permutation array `P` preset by the caller:

```
After sorting:  sortedRow[i] = cooRowsA_in[P[i]]
                sortedCol[i] = cooColsA_in[P[i]]
that is:        sortedVal[i] = origVal[P[i]]
```

Here `P` is preset by the caller to `P = 0:1:(nnz-1)` before the call, and after sorting it becomes the mapping of "sorted position i → original index".

**Two-key semantics**:

| Interface | Primary key | Secondary key | Behavior |
|------|------|------|------|
| aclsparseXcoosortByRow | row ascending | col ascending | Within the same row, sorted by col ascending |
| aclsparseXcoosortByColumn | col ascending | row ascending | Within the same col, sorted by row ascending |

- **Stable**: elements with completely equal `(primary key, secondary key)` keep the original input relative order.
- **Negative index support**: int32 signed comparison, negative values are natively supported.
- `m` and `n` are only validated as positive and **do not participate in sorting**.

The underlying implementation adopts a **two-pass LSB radix stable sort** (AscendC `Sort` API, `SortConfig{SortType::RADIX_SORT, isDescend=false}`). Small-scale data is sorted directly by a single core; large-scale data is split into multiple ordered runs according to the runtime UB capacity, each core can process multiple runs in a loop, and then multiple rounds of parallel merge-path stable merges are executed in the GM workspace. The int32 signed ascending sort natively supports negative numbers and requires no sign-bit normalization.

The **`X` prefix** denotes type independence: the operator sorts only int indices and does not involve the data type of the value array.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseXcoosort_bufferSizeExt | Queries the workspace size (bytes), without the `P` parameter |
| aclsparseXcoosortByRow | Performs a two-key stable sort with row as the primary key and col as the secondary key, reorders row/col in place, and outputs the permutation P |
| aclsparseXcoosortByColumn | Performs a two-key stable sort with col as the primary key and row as the secondary key, reorders row/col in place, and outputs the permutation P |

## Operator Execution Interfaces

### aclsparseXcoosort_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcoosort_bufferSizeExt(
    aclsparseHandle_t handle,
    int               m,
    int               n,
    int               nnz,
    const int        *cooRowsA,
    const int        *cooColsA,
    size_t           *pBufferSizeInBytes)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle that carries the stream and other information | Host |
| m | Input | int | Number of matrix rows, m > 0 (only validated, does not participate in sorting) | Host |
| n | Input | int | Number of matrix columns, n > 0 (only validated, does not participate in sorting) | Host |
| nnz | Input | int | Number of non-zero elements, nnz >= 0 | Host |
| cooRowsA | Input | const int* | COO row index array with length nnz (can be nullptr when nnz=0) | Device |
| cooColsA | Input | const int* | COO column index array with length nnz (can be nullptr when nnz=0) | Device |
| pBufferSizeInBytes | Output | size_t* | Outputs the required workspace size (bytes) | Host |

#### Constraints

- m > 0 and n > 0
- nnz >= 0
- handle cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- pBufferSizeInBytes cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When nnz > 0, cooRowsA / cooColsA cannot be nullptr
- When nnz > `kCoosortSingleCoreMaxNnz` (2048), the multi-core multi-run path is entered automatically; this is not an error condition
- When nnz == 0, `ACL_SPARSE_STATUS_SUCCESS` is returned and `*pBufferSizeInBytes` is set to 0
- The single-core direct sort path reserves `nnz * 12` bytes; the multi-core path uses two `[row,col,P]` ping-pong buffers of about `nnz * 24` bytes with internal alignment margins; both are finally aligned up to 128 bytes
- **No `P` parameter** (the query interface does not depend on the permutation P)
- The value range of row/col is not validated (negative numbers are supported)
- pBuffer alignment is not validated (the hardware of Ascend 950PR&950DT products has no such requirement)

---

### aclsparseXcoosortByRow

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcoosortByRow(
    aclsparseHandle_t handle,
    int               m,
    int               n,
    int               nnz,
    int              *cooRowsA,
    int              *cooColsA,
    int              *P,
    void             *pBuffer)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle | Host |
| m | Input | int | Number of matrix rows, m > 0 (only validated, does not participate in sorting) | Host |
| n | Input | int | Number of matrix columns, n > 0 (only validated, does not participate in sorting) | Host |
| nnz | Input | int | Number of non-zero elements, nnz >= 0 | Host |
| cooRowsA | Input/Output | int* | COO row index array with length nnz; after sorting, it is reordered in place by row ascending (col ascending within the same row) | Device |
| cooColsA | Input/Output | int* | COO column index array with length nnz; after sorting, it follows the reordering of cooRowsA and keeps the (row, col) pairing | Device |
| P | Input/Output | int* | Permutation array with length nnz; before the call it must be preset to `P[i] = i` (that is, `0:1:(nnz-1)`), and after sorting `sortedVal[i] = origVal[P[i]]` holds | Device |
| pBuffer | Input | void* | Workspace buffer, allocated with the size returned by bufferSizeExt (no alignment requirement) | Device |

#### Constraints

- m > 0 and n > 0
- nnz >= 0
- handle cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- When nnz > 0, cooRowsA / cooColsA / P / pBuffer cannot be nullptr
- When nnz > `kCoosortSingleCoreMaxNnz` (2048), the multi-core multi-run path is entered automatically
- When nnz == 0, `ACL_SPARSE_STATUS_SUCCESS` is returned (no operation)
- Before the call, you must first call `aclsparseXcoosort_bufferSizeExt` to obtain the pBuffer size and allocate pBuffer
- Before the call, you must preset `P` to `P[i] = i` (`0:1:(nnz-1)`)
- The sort is **stable**: completely equal `(row, col)` pairs keep the original input relative order
- int32 signed negative indices are supported
- The value range of row/col and the alignment of pBuffer are not validated
- Asynchronous launch; after the call you need to wait for completion with `aclrtSynchronizeStream`. Insufficient UB capacity returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`, an AIV core count or UB query failure returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`, and a kernel dispatch failure returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`

---

### aclsparseXcoosortByColumn

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcoosortByColumn(
    aclsparseHandle_t handle,
    int               m,
    int               n,
    int               nnz,
    int              *cooRowsA,
    int              *cooColsA,
    int              *P,
    void             *pBuffer)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle | Host |
| m | Input | int | Number of matrix rows, m > 0 (only validated, does not participate in sorting) | Host |
| n | Input | int | Number of matrix columns, n > 0 (only validated, does not participate in sorting) | Host |
| nnz | Input | int | Number of non-zero elements, nnz >= 0 | Host |
| cooRowsA | Input/Output | int* | COO row index array with length nnz; after sorting, it follows the reordering of cooColsA and keeps the (row, col) pairing | Device |
| cooColsA | Input/Output | int* | COO column index array with length nnz; after sorting, it is reordered in place by col ascending (row ascending within the same col) | Device |
| P | Input/Output | int* | Permutation array with length nnz; before the call it must be preset to `P[i] = i` (that is, `0:1:(nnz-1)`), and after sorting `sortedVal[i] = origVal[P[i]]` holds | Device |
| pBuffer | Input | void* | Workspace buffer, allocated with the size returned by bufferSizeExt (no alignment requirement) | Device |

#### Constraints

- m > 0 and n > 0
- nnz >= 0
- handle cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- When nnz > 0, cooRowsA / cooColsA / P / pBuffer cannot be nullptr
- When nnz > `kCoosortSingleCoreMaxNnz` (2048), the multi-core multi-run path is entered automatically
- When nnz == 0, `ACL_SPARSE_STATUS_SUCCESS` is returned (no operation)
- Before the call, you must first call `aclsparseXcoosort_bufferSizeExt` to obtain the pBuffer size and allocate pBuffer
- Before the call, you must preset `P` to `P[i] = i` (`0:1:(nnz-1)`)
- The sort is **stable**: completely equal `(col, row)` pairs keep the original input relative order
- int32 signed negative indices are supported
- The value range of row/col and the alignment of pBuffer are not validated
- Asynchronous launch; after the call you need to wait for completion with `aclrtSynchronizeStream`. Insufficient UB capacity returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`, an AIV core count or UB query failure returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`, and a kernel dispatch failure returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`

## Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| COO | ✅ | The input is the (cooRowsA, cooColsA) coordinate arrays in COO format |
| CSR | ❌ | coosort supports only COO |
| CSC | ❌ | coosort supports only COO |

### COO format index structure

| Array | Length | Description |
|------|------|------|
| cooRowsA | nnz | Row index array, the row number of each non-zero element |
| cooColsA | nnz | Column index array, the column number of each non-zero element |
| P | nnz | Permutation array, preset by the caller to `0:1:(nnz-1)`, and the permutation mapping after sorting |

### Index base

coosort does not use MatDescr and **does not involve index base (0-based / 1-based) conversion**. The `cooRowsA` / `cooColsA` passed in by the caller are sorted by their original values, and the output `P` reflects the original indices. If you need 1-based indices, adjust them before and after sorting by yourself.

### Data types

| Precision prefix | Computation type | Value type | Description |
|---------|---------|--------|------|
| X | int32 | Value not involved | The `X` prefix denotes type independence; the operator sorts only int indices and does not read/write the value array |

**Index type**: int32 (32-bit signed integer), negative numbers are supported.

### nnz and blocking strategy

`kCoosortSingleCoreMaxNnz` (2048) is only the dispatch threshold between the single-core direct sort and the multi-core path, not the nnz upper bound of the operator. In the multi-core path, the Host derives the single `runSize` from the real UB capacity, computes `runCount = ceil(nnz / runSize)`, and launches `min(AIV core count, runCount)` cores; when `runCount` is greater than the number of launched cores, each core sorts multiple runs in a strided loop. After all initial runs complete, all runs are pairwise merged in the GM workspace by ping-pong; the output of each round is cut into UB-safe fragments along the merge-path diagonal, each launched core claims fragments in a strided manner, and the number of actually participating cores depends on the number of fragments. Even when only the last pair of runs remains, the output can still be processed in parallel by multiple cores as long as it is cut into multiple fragments, and the implementation does not fix core 0 to merge all nnz. Therefore, "after the multi-core even split, the single core still cannot hold all data" no longer directly returns insufficient resources.

The `nnz` type in the interfaces is `int`, and its value range forms the API-level upper bound; the actually processable scale is also constrained by the allocatable workspace capacity of the device.

## Invocation example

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

// Helper: allocates Device memory and copies Host data; the memory is released automatically by DevicePtr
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

int aclsparseCoosortTest(AclContext &ctx)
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

    // 2. Prepare Host-side COO data
    //    Example: COO coordinates of 5 non-zero elements (anchored to the measured two-key semantics of CUDA)
    //    rows = {1, 0, 0, 1, 0}
    //    cols = {9, 7, 3, 2, 5}
    //    ByRow expected output (row primary / col secondary ascending):
    //      rows = {0, 0, 0, 1, 1}
    //      cols = {3, 5, 7, 2, 9}
    //      P    = {2, 4, 1, 3, 0}
    int m = 2;
    int n = 10;
    int nnz = 5;

    std::vector<int> hCooRowsA = {1, 0, 0, 1, 0};
    std::vector<int> hCooColsA = {9, 7, 3, 2, 5};

    // 3. Copy the COO row/col data to Device
    DevicePtr dCooRowsA(nullptr, aclrtFree);
    DevicePtr dCooColsA(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dCooRowsA, hCooRowsA.data(), nnz * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dCooColsA, hCooColsA.data(), nnz * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 4. Step 1 — bufferSizeExt: query the workspace size (without P)
    size_t bufferSize = 0;
    sparseRet = aclsparseXcoosort_bufferSizeExt(
        handlePtr.get(), m, n, nnz,
        static_cast<const int*>(dCooRowsA.get()),
        static_cast<const int*>(dCooColsA.get()),
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("bufferSizeExt failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    // 5. Allocate the workspace
    DevicePtr pBuffer(nullptr, aclrtFree);
    if (bufferSize > 0) {
        void *rawBuffer = nullptr;
        aclRet = aclrtMalloc(&rawBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed. ERROR: %d\n", aclRet);
                  return aclRet);
        pBuffer.reset(rawBuffer);
    }

    // 6. Preset P = 0:1:(nnz-1) (the caller's responsibility)
    std::vector<int> hP(nnz);
    for (int i = 0; i < nnz; i++) {
        hP[i] = i;
    }
    DevicePtr dP(nullptr, aclrtFree);
    aclRet = AllocAndCopyDevice(dP, hP.data(), nnz * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 7. Step 2 — ByRow: two-key stable sort (row primary / col secondary), in-place reorder of row/col + output P
    sparseRet = aclsparseXcoosortByRow(
        handlePtr.get(), m, n, nnz,
        static_cast<int*>(dCooRowsA.get()),
        static_cast<int*>(dCooColsA.get()),
        static_cast<int*>(dP.get()),
        pBuffer.get());
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("ByRow failed: %d\n", sparseRet);
              return sparseRet);

    // 8. Synchronize and wait for the computation to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet);
              return aclRet);

    // 9. Copy the result back to Host and print it
    std::vector<int> hSortedRows(nnz, 0);
    std::vector<int> hSortedCols(nnz, 0);
    std::vector<int> hSortedP(nnz, 0);

    aclRet = aclrtMemcpy(hSortedRows.data(), nnz * sizeof(int), dCooRowsA.get(), nnz * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy rows to Host failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(hSortedCols.data(), nnz * sizeof(int), dCooColsA.get(), nnz * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy cols to Host failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(hSortedP.data(), nnz * sizeof(int), dP.get(), nnz * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy P to Host failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("\nResult (ByRow):\n");
    LOG_PRINT("  rows: ");
    for (int i = 0; i < nnz; i++) {
        LOG_PRINT("%d ", hSortedRows[i]);
    }
    LOG_PRINT("\n  cols: ");
    for (int i = 0; i < nnz; i++) {
        LOG_PRINT("%d ", hSortedCols[i]);
    }
    LOG_PRINT("\n  P:    ");
    for (int i = 0; i < nnz; i++) {
        LOG_PRINT("%d ", hSortedP[i]);
    }
    LOG_PRINT("\n");

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCoosortTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCoosortTest failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
bufferSize = 128 bytes

Result (ByRow):
  rows: 0 0 0 1 1
  cols: 3 5 7 2 9
  P:    2 4 1 3 0
```
