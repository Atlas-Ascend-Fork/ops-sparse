# Csr2coo Operator

## Operator Overview

The csr2coo operator expands the compressed row offset array (`csrRowPtr`, length m+1) of the CSR (Compressed Sparse Row) format into the element-wise row index array (`cooRowInd`, length nnz) of the COO (Coordinate) format. The operator belongs to the Format Conversion class under the Legacy API system, operates only on index arrays, and involves no floating-point/fixed-point numerical computation.

The same function can also be used for CSC→COO conversion: pass the CSC column offset array (`colPtr`) as the `csrRowPtr` parameter and the number of columns as the `m` parameter, and the expansion from CSC column pointers to COO column indices is completed.

**Computation formula**:

$$
cooRowInd[j] = i + base, \quad \forall j \in [csrRowPtr[i] - base,\ csrRowPtr[i+1] - base),\ \forall i \in [0, m)
$$

Here `base` is the index base (0 or 1), specified by the `idxBase` parameter.

**Computation example**:

0-based (`idxBase = ACL_SPARSE_INDEX_BASE_ZERO`, m = 4, nnz = 6):
```
csrRowPtr = [0, 2, 2, 5, 6]   →   cooRowInd = [0, 0, 2, 2, 2, 3]
```

1-based (`idxBase = ACL_SPARSE_INDEX_BASE_ONE`, m = 4, nnz = 6):
```
csrRowPtr = [1, 3, 3, 6, 7]   →   cooRowInd = [1, 1, 3, 3, 3, 4]
```

**CSC conversion**: this operator is a pure index operation and does not depend on CSR format semantics. Pass the CSC column offset array (`colPtr`) as the `csrRowPtr` parameter and the number of columns as the `m` parameter, and the expansion from CSC column pointers to COO column indices is completed.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseXcsr2coo | Expands a CSR row offset array into a COO row index array (CSC→COO is also supported) |

## Operator Execution Interfaces

### aclsparseXcsr2coo

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcsr2coo(
    aclsparseHandle_t   handle,
    const int32_t      *csrRowPtr,
    int64_t             nnz,
    int64_t             m,
    int32_t            *cooRowInd,
    aclsparseIndexBase_t idxBase)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle; it must first be created through `aclsparseCreate`. You can set the stream through `aclsparseSetStream`; when it is not set, the default stream is used. It cannot be nullptr, Host memory |
| csrRowPtr | Input | const int32_t* | CSR row offset array (or CSC column offset array) with length m+1, in ascending order. It cannot be nullptr when m > 0, Device memory |
| nnz | Input | int64_t | Number of non-zero elements in the sparse matrix; it must be ≥ 0, Host memory |
| m | Input | int64_t | Number of matrix rows (or number of columns of CSC); it must be ≥ 0. When m == 0, nnz must be 0, Host memory |
| cooRowInd | Output | int32_t* | COO row index array (or COO column index array of CSC) with length nnz. It cannot be nullptr when nnz > 0, Device memory |
| idxBase | Input | aclsparseIndexBase_t | Index base: `ACL_SPARSE_INDEX_BASE_ZERO` (0-based) or `ACL_SPARSE_INDEX_BASE_ONE` (1-based). Other values are invalid, Host memory |

#### Constraints

- handle cannot be nullptr; otherwise `ACL_SPARSE_STATUS_NOT_INITIALIZED` is returned.
- csrRowPtr and cooRowInd support only `int32_t` and do not support `int64_t`.
- `csrRowPtr[m] - idxBase` should equal nnz. If they differ, the kernel writes according to the actual rowNnz of each row, uncovered output elements keep their original values, and the interface still returns `ACL_SPARSE_STATUS_SUCCESS`.
- csrRowPtr must be monotonically increasing (non-decreasing). The Host does not validate monotonicity; when a row has `csrRowPtr[i+1] < csrRowPtr[i]` (rowNnz < 0) or `csrRowPtr[i] < idxBase` (rowStart < 0), the Kernel skips the abnormal row after detecting it, continues to process subsequent rows, reports no error, and the interface still returns `ACL_SPARSE_STATUS_SUCCESS`, but the output of the abnormal row is incorrect.
- Neither nnz nor m can exceed INT32_MAX (2^31-1); otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- When nnz < 0 or m < 0, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- When m > 0, csrRowPtr cannot be nullptr; when nnz > 0, cooRowInd cannot be nullptr; idxBase must be `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE`; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- When m == 0, nnz must be 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- When nnz == 0, the Kernel is not launched and `ACL_SPARSE_STATUS_SUCCESS` is returned directly. In this case, cooRowInd can be nullptr.
- Insufficient UB resources return `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`.
- An internal error (for example, `GetUbSize` returns 0 or `GetAivCoreCount` fails) returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`; a kernel dispatch failure returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`.
- Kernel launch is an asynchronous operation, and you need to call `aclrtSynchronizeStream` to synchronize before reading the cooRowInd output.
- This operator completes the computation entirely in the on-chip memory (UB) of the chip, requires no GM workspace, and has no GetBufferSize interface.
- The Legacy API uses flat parameters; the index base is passed in directly through the `idxBase` parameter, and `aclsparseMatDescr_t` is not used.

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | The input is the CSR row offset array `csrRowPtr` (length m+1) |
| CSC | ✅ | Pass the CSC column offset array as `csrRowPtr` and the number of columns as `m` |
| COO | ❌ | csr2coo is only used to expand CSR/CSC offset arrays and does not support COO input |

**CSR format index structure**:

| Array | Length | Description |
|------|------|------|
| csrRowPtr | m + 1 | Row offset pointer; `csrRowPtr[i]` is the start index of non-zero elements in row i |
| cooRowInd | nnz | Output COO row index array, the row number of each non-zero element |

**Index base**: specified directly through the `idxBase` parameter:

- `ACL_SPARSE_INDEX_BASE_ZERO`: 0-based (C style)
- `ACL_SPARSE_INDEX_BASE_ONE`: 1-based (Fortran style)

**Data types**:

| Precision prefix | Computation type | Value type | Description |
|---------|---------|--------|------|
| (no prefix) | int32 | Value not involved | csr2coo operates only on int32 index arrays and does not read/write the value array |

Index type: int32 (32-bit signed integer).

#### Invocation example

The example code is as follows, for reference only. For the detailed build and execution process, see [Build and Run Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdint>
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

int TestCsr2coo(aclrtStream stream)
{
    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed: %d\n", sparseRet); return sparseRet);

    // 2. Prepare the CSR input: m=3, nnz=5, 0-based
    //    csrRowPtr = [0, 2, 3, 5]   ← row0 has 2 non-zero elements, row1 has 1, row2 has 2
    int64_t m = 3, nnz = 5;
    std::vector<int32_t> hRowPtr = {0, 2, 3, 5};

    // 3. Allocate Device memory and copy csrRowPtr
    DevicePtr dRowPtr(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dRowPtr, hRowPtr.data(), hRowPtr.size() * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 4. Allocate the output memory: cooRowInd (nnz * sizeof(int32_t))
    DevicePtr dCooRow(nullptr, aclrtFree);
    void *rawCooRow = nullptr;
    aclRet = aclrtMalloc(&rawCooRow, static_cast<size_t>(nnz) * sizeof(int32_t),
                          ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dCooRow failed: %d\n", aclRet); return aclRet);
    dCooRow.reset(rawCooRow);

    // 5. Call aclsparseXcsr2coo (Legacy API, flat parameters, 0-based)
    sparseRet = aclsparseXcsr2coo(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        static_cast<const int32_t *>(dRowPtr.get()),
        nnz, m,
        static_cast<int32_t *>(dCooRow.get()),
        ACL_SPARSE_INDEX_BASE_ZERO);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseXcsr2coo failed: %d\n", sparseRet); return sparseRet);

    // 6. Synchronize, wait, and copy the result back to Host
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed: %d\n", aclRet); return aclRet);

    std::vector<int32_t> hCooRow(static_cast<size_t>(nnz), 0);
    aclRet = aclrtMemcpy(hCooRow.data(), static_cast<size_t>(nnz) * sizeof(int32_t),
                          dCooRow.get(), static_cast<size_t>(nnz) * sizeof(int32_t),
                          ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed: %d\n", aclRet); return aclRet);

    // 7. Print the result: expected [0, 0, 1, 2, 2]
    LOG_PRINT("CSR->COO (0-based, m=3, nnz=5):\n");
    for (int64_t i = 0; i < nnz; i++) {
        LOG_PRINT("  cooRowInd[%ld] = %d\n", static_cast<int64_t>(i), hCooRow[i]);
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

int TestCsc2coo(aclrtStream stream)
{
    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed: %d\n", sparseRet); return sparseRet);

    // 2. Prepare the CSC input: cols=3, nnz=5, 0-based
    //    colPtr = [0, 2, 3, 5]   ← col0 has 2 non-zero elements, col1 has 1, col2 has 2
    int64_t cols = 3, nnz = 5;
    std::vector<int32_t> hColPtr = {0, 2, 3, 5};

    // 3. Allocate Device memory and copy colPtr
    DevicePtr dColPtr(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dColPtr, hColPtr.data(), hColPtr.size() * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 4. Allocate the output memory: cooColInd (nnz * sizeof(int32_t))
    DevicePtr dCooCol(nullptr, aclrtFree);
    void *rawCooCol = nullptr;
    aclRet = aclrtMalloc(&rawCooCol, static_cast<size_t>(nnz) * sizeof(int32_t),
                          ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dCooCol failed: %d\n", aclRet); return aclRet);
    dCooCol.reset(rawCooCol);

    // 5. Pass colPtr as csrRowPtr and cols as m
    sparseRet = aclsparseXcsr2coo(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        static_cast<const int32_t *>(dColPtr.get()),
        nnz, cols,
        static_cast<int32_t *>(dCooCol.get()),
        ACL_SPARSE_INDEX_BASE_ZERO);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("CSC->COO failed: %d\n", sparseRet); return sparseRet);

    // 6. Synchronize, wait, and copy the result back to Host
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed: %d\n", aclRet); return aclRet);

    std::vector<int32_t> hCooCol(static_cast<size_t>(nnz), 0);
    aclRet = aclrtMemcpy(hCooCol.data(), static_cast<size_t>(nnz) * sizeof(int32_t),
                          dCooCol.get(), static_cast<size_t>(nnz) * sizeof(int32_t),
                          ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed: %d\n", aclRet); return aclRet);

    // 7. Print the result: expected [0, 0, 1, 2, 2]
    LOG_PRINT("CSC->COO (0-based, cols=3, nnz=5):\n");
    for (int64_t i = 0; i < nnz; i++) {
        LOG_PRINT("  cooColInd[%ld] = %d\n", static_cast<int64_t>(i), hCooCol[i]);
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext init failed: %d\n", ret); return ret);

    ret = TestCsr2coo(ctx.Stream());
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("TestCsr2coo failed: %d\n", ret); return ret);

    ret = TestCsc2coo(ctx.Stream());
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("TestCsc2coo failed: %d\n", ret); return ret);

    LOG_PRINT("All tests passed.\n");
    return 0;
}
```

The expected output is as follows:

```
CSR->COO (0-based, m=3, nnz=5):
  cooRowInd[0] = 0
  cooRowInd[1] = 0
  cooRowInd[2] = 1
  cooRowInd[3] = 2
  cooRowInd[4] = 2
CSC->COO (0-based, cols=3, nnz=5):
  cooColInd[0] = 0
  cooColInd[1] = 0
  cooColInd[2] = 1
  cooColInd[3] = 2
  cooColInd[4] = 2
All tests passed.
```
