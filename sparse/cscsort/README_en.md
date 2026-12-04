# CSCSORT Operator

## Operator Overview

The cscsort operator performs a stable sort on each column of a sparse matrix in CSC (Compressed Sparse Column) format. The operator reorders the row index array `cscRowInd` in place and reorders the array `P` with the same permutation; the column offset array `cscColPtr` remains unchanged.

For column `col`, the sorting range and output relationship are as follows:

```text
begin = cscColPtr[col] - indexBase
end   = cscColPtr[col + 1] - indexBase
cscRowInd_out[begin:end] = stable_sort(cscRowInd_in[begin:end])
P_out[begin:end] = P_in[stable_permutation(begin:end)]
```

When the caller initializes `P` to `0, 1, ..., nnz - 1`, the sorted `P[i]` denotes the original non-zero element index corresponding to output position `i`, and you can reorder the value array of the sparse matrix synchronously based on it.

cscsort is the column-wise dual of csrsort: csrsort sorts `csrColInd` by CSR rows (partitioned by `csrRowPtr`), and cscsort sorts `cscRowInd` by CSC columns (partitioned by `cscColPtr`); the algorithm structures of the two are fully symmetric. This operator aligns with the cuSPARSE Legacy API `cusparseXcscsort` / `cusparseXcscsort_bufferSizeExt`.

The operator uses a two-step invocation process: first call `aclsparseXcscsort_bufferSizeExt` to query the workspace size and allocate Device memory, then call `aclsparseXcscsort` to perform the sort. The sort interface is asynchronously dispatched to the stream bound to the handle, and you need to synchronize that stream before reading the result.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseXcscsort_bufferSizeExt | Queries the Device workspace size required for the sort |
| aclsparseXcscsort | Performs an in-place stable ascending sort on the row indices of each column of a CSC matrix and reorders `P` synchronously |

## Operator Execution Interfaces

### aclsparseXcscsort_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Supported
- Atlas A2 products: Supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcscsort_bufferSizeExt(
    aclsparseHandle_t handle,
    int m,
    int n,
    int nnz,
    const int *cscColPtr,
    const int *cscRowInd,
    size_t *pBufferSizeInBytes)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle | Host |
| m | Input | int | Number of rows of the sparse matrix | Host |
| n | Input | int | Number of columns of the sparse matrix | Host |
| nnz | Input | int | Number of non-zero elements of the sparse matrix | Host |
| cscColPtr | Input | const int* (INT32) | CSC column offset array with length `n + 1` | Device |
| cscRowInd | Input | const int* (INT32) | CSC row index array with length `nnz` | Device |
| pBufferSizeInBytes | Output | size_t* | Returns the workspace size in bytes | Host |

#### Constraints

- `handle` cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- `m >= 0`, `n >= 0`, and `nnz >= 0`.
- When `m == 0` or `n == 0`, `nnz` must be 0.
- When `n > 0`, `cscColPtr` cannot be nullptr.
- When `nnz > 0`, `cscRowInd` cannot be nullptr.
- `pBufferSizeInBytes` cannot be nullptr.
- When `nnz == 0`, the interface returns success and sets `*pBufferSizeInBytes` to 0; otherwise it returns `2 * nnz * sizeof(int32_t)`.
- This interface introduces no Device synchronization.

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSC | ✅ | The input uses the CSC column offset and row index arrays |
| CSR | ❌ | The CSR format is not supported |
| COO | ❌ | The COO format is not supported |

### aclsparseXcscsort

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Supported
- Atlas A2 products: Supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcscsort(
    aclsparseHandle_t handle,
    int m,
    int n,
    int nnz,
    const aclsparseMatDescr_t descrA,
    const int *cscColPtr,
    int *cscRowInd,
    int *P,
    void *pBuffer)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle that provides the execution stream | Host |
| m | Input | int | Number of rows of the sparse matrix | Host |
| n | Input | int | Number of columns of the sparse matrix | Host |
| nnz | Input | int | Number of non-zero elements of the sparse matrix | Host |
| descrA | Input | const aclsparseMatDescr_t | Legacy matrix descriptor; its index base is used, and other attributes do not participate in the sort | Host |
| cscColPtr | Input | const int* (INT32) | CSC column offset array with length `n + 1`, unchanged during the sort | Device |
| cscRowInd | Input/Output | int* (INT32) | CSC row index array with length `nnz`; on output, stably ascending within each column | Device |
| P | Input/Output | int* (INT32) | Permutation array with length `nnz`; the caller must first initialize it to `0, 1, ..., nnz - 1`, and after sorting it is reordered with the same stable permutation as `cscRowInd` | Device |
| pBuffer | Input | void* | Workspace whose size is queried by `aclsparseXcscsort_bufferSizeExt` and allocated by the caller; the address must be 128-byte aligned | Device |

#### Constraints

- `handle` cannot be nullptr; otherwise `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- `m >= 0`, `n >= 0`, and `nnz >= 0`.
- When `m == 0` or `n == 0`, `nnz` must be 0.
- `descrA` cannot be nullptr, and the index base supports only `ACL_SPARSE_INDEX_BASE_ZERO` and `ACL_SPARSE_INDEX_BASE_ONE`.
- When `n > 0`, `cscColPtr` cannot be nullptr.
- When `nnz > 0`, `cscRowInd`, `P`, and `pBuffer` cannot be nullptr.
- The `pBuffer` address must be 128-byte aligned; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. `pBuffer` must not overlap the storage areas of `cscColPtr`, `cscRowInd`, or `P`.
- The caller must ensure that the CSC structure is legal, including `cscColPtr` being monotonically non-decreasing, `cscColPtr[n] - indexBase == nnz`, and row indices being within the row range of the matrix (`[indexBase, indexBase + m)`).
- The caller must first initialize `P` to `0, 1, ..., nnz - 1` (identity permutation); this operator is not responsible for creating `P` and only reorders it synchronously during the sort.
- The matrix type is implicitly regarded as `ACL_SPARSE_MATRIX_TYPE_GENERAL`, and attributes such as symmetry in `descrA` are ignored.
- `indexBase` only affects the offset conversion of `cscColPtr` and does not affect the sorting logic (the sort is based on actual row index values).
- When `nnz == 0`, the interface returns success directly and dispatches no kernel.
- This interface executes asynchronously; before reading `cscRowInd` and `P`, the caller must synchronize the stream bound to the handle.
- Insufficient UB capacity returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`; an AIV core count or UB query failure returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`; a kernel dispatch failure on arch35 returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`.

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSC | ✅ | Sorts the row indices of each CSC column independently |
| CSR | ❌ | The CSR format is not supported |
| COO | ❌ | The COO format is not supported |

#### Invocation example

The example code is as follows, for reference only. For the detailed build and execution process, see [Build and Run Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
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

static void PrintVector(const char *name, const std::vector<int> &values)
{
    LOG_PRINT("%s:", name);
    for (int value : values) {
        LOG_PRINT(" %d", value);
    }
    LOG_PRINT("\n");
}

int aclsparseCscsortTest(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle and bind the stream
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(
        rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(handlePtr.get(), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. Prepare Host-side CSC data
    const int m = 5;
    const int n = 4;
    const int nnz = 7;
    std::vector<int> hCscColPtr = {0, 3, 4, 6, 7};
    std::vector<int> hCscRowInd = {4, 1, 3, 2, 4, 1, 0};
    std::vector<int> hP(nnz);
    std::iota(hP.begin(), hP.end(), 0);

    // 3. Allocate Device memory and copy the CSC data and P
    DevicePtr dCscColPtr(nullptr, aclrtFree);
    DevicePtr dCscRowInd(nullptr, aclrtFree);
    DevicePtr dP(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(
        dCscColPtr, hCscColPtr.data(), hCscColPtr.size() * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(
        dCscRowInd, hCscRowInd.data(), hCscRowInd.size() * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dP, hP.data(), hP.size() * sizeof(int));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 4. Query the workspace size
    size_t bufferSize = 0;
    sparseRet = aclsparseXcscsort_bufferSizeExt(
        handlePtr.get(), m, n, nnz,
        static_cast<const int *>(dCscColPtr.get()),
        static_cast<const int *>(dCscRowInd.get()), &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    // The address returned by aclrtMalloc satisfies the 128-byte alignment requirement by default and can be directly used as pBuffer.
    DevicePtr dBuffer(nullptr, aclrtFree);
    aclRet = AllocAndCopyDevice(dBuffer, nullptr, bufferSize);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 5. Create and configure the Legacy MatDescr; it is destroyed automatically by unique_ptr
    aclsparseMatDescr_t rawDescr = nullptr;
    sparseRet = aclsparseCreateMatDescr(&rawDescr);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreateMatDescr failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseMatDescr, aclsparseStatus_t (*)(aclsparseMatDescr_t)> descrPtr(
        rawDescr, aclsparseDestroyMatDescr);
    aclsparseSetMatType(descrPtr.get(), ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatIndexBase(descrPtr.get(), ACL_SPARSE_INDEX_BASE_ZERO);

    // 6. Perform the stable sort within each CSC column
    sparseRet = aclsparseXcscsort(
        handlePtr.get(), m, n, nnz, descrPtr.get(),
        static_cast<const int *>(dCscColPtr.get()),
        static_cast<int *>(dCscRowInd.get()),
        static_cast<int *>(dP.get()), dBuffer.get());
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseXcscsort failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 7. Synchronize and wait for the task execution to finish
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 8. Copy the result back to Host and print it
    std::vector<int> hSortedRowInd(nnz, 0);
    std::vector<int> hSortedP(nnz, 0);
    aclRet = aclrtMemcpy(hSortedRowInd.data(), hSortedRowInd.size() * sizeof(int),
                         dCscRowInd.get(), hSortedRowInd.size() * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy cscRowInd to Host failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(hSortedP.data(), hSortedP.size() * sizeof(int),
                         dP.get(), hSortedP.size() * sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy P to Host failed. ERROR: %d\n", aclRet); return aclRet);

    PrintVector("cscColPtr", hCscColPtr);
    PrintVector("cscRowInd", hSortedRowInd);
    PrintVector("P", hSortedP);
    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCscsortTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCscsortTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```text
bufferSize = 56 bytes
cscColPtr: 0 3 4 6 7
cscRowInd: 1 3 4 2 1 4 0
P: 1 2 0 3 5 4 6
```

After sorting, you can use `P` to reorder the value array of the sparse matrix synchronously. For example, executing `sortedValues[i] = origValues[P[i]]` on the CSC value array `cscValues` yields a value array consistent with the sorted `cscRowInd`/`cscColPtr`.

## Algorithm description

- The Host side generates tiling data based on the runtime AIV core count, UB capacity, number of matrix columns, and `nnz`.
- The multi-core split assigns complete column ranges to cores with the cumulative `nnz` as the weight (`taskUpperBound = min(n, nnz)`), column boundaries are located by binary search on `cscColPtr`, and a single column is not split. Each core accesses only the `cscRowInd`, `P`, and workspace areas corresponding to its own column range, with no overlap and no inter-core synchronization required.
- Short columns complete the stable sort within UB using `Sort<int32_t>` (RADIX_SORT, stable ascending); long columns do not pre-generate UB runs, but instead start from single-element ordered segments and directly perform bottom-up SIMT merge-path stable merges with `width=1,2,4,...` between the original GM array and the workspace, copying the final result back to the original array when necessary.
- Stability guarantee: in the merge phase, the left side is selected when `left.key <= right.key`, and elements with the same row index within the same column keep the original relative order.
- Columns are mutually independent, and no cross-column sorting is performed; `cscColPtr` is never modified.

Implementation differences of Atlas A2 products and Atlas A3 products (arch22): the AscendC `Sort` of arch22 supports only half/float keys and has no SIMT sort, so the kernel drives the hardware sort with a unique float composite key to complete the stable ascending order — each segment constructs the key `key = (segMaxRow - row) * 2^posBits + (len - 1 - pos)` (the measured maximum row number within a segment, `segMaxRow`, is adapted by the kernel `ReduceMax` and does not depend on the m passed in by the host), the key is a non-negative exact integer less than 2^24 and unique within the segment, the sorting result is fully deterministic, and stability does not depend on hardware tie behavior; pad slot keys `-1.0f` sink to the bottom. The index channel of Sort is pre-filled with iota and outputs the source index of each rank; after Extract de-interleaves, Gather reorders `cscRowInd` and `P` synchronously by byte offset. Short columns (`len <= runSize`) aggregate multiple columns into a batch: each column exclusively owns a 32-byte aligned UB slot, after DataCopyPad moves in column by column, the whole batch performs the hardware `Sort<float, false>` once (isFullSort=false sorts 32 groups independently, repeat=segment count), and the fixed overhead of a single segment is amortized over the batch (the upper bound of the row domain within the batch is measured once by `ReduceMax` over the whole batch and does not depend on the m passed in by the host); when the key width exceeds the budget (`segRowBits + posBits > 24`) or the batch mixes in segments larger than 32 slots, the algorithm falls back to the per-segment path (scalar merge for short segments, vector full sort for long segments). Long columns (`len > runSize`) are blocked by `runSize`, sorted in UB, and written to the GM workspace to form ordered runs, followed by multi-pass two-way stable merges; all GM writes of the merge go through UB staging + DataCopyPad (MTE3 with byte enable), avoiding mutual overwrite between scalar GM writes of one core and MTE3 writes of adjacent cores on shared 32B sectors. The workspace is consistent with the arch35 convention (`2 * nnz * sizeof(int32_t)`).

## Aligned interfaces

This operator aligns with the cuSPARSE Legacy API:

| Interface | Corresponding cuSPARSE interface |
|------|------------------|
| `aclsparseXcscsort_bufferSizeExt` | `cusparseXcscsort_bufferSizeExt` |
| `aclsparseXcscsort` | `cusparseXcscsort` |

The interface signatures, parameter order, identity permutation semantics of `P`, and the usage of `indexBase` of `descrA` are all consistent with cuSPARSE; the difference is that `pBuffer` requires 128-byte alignment (cuSPARSE has no such requirement), and memory allocated by the caller with `aclrtMalloc` satisfies this constraint by default.

## References

- [cuSPARSE cusparseXcscsort official documentation](https://docs.nvidia.com/cuda/cusparse/index.html#cusparsexcscsort)
- [Build and Run Example](../../docs/en/develop/compile_and_run_example.md)
