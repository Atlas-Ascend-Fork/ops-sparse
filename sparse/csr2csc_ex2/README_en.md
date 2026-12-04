# Csr2cscEx2 Operator

> Output of the 6.1 documentation completion phase. The developer-doc is written based on the operator code and design documents and is intended for users.

## Description

The `aclsparseCsr2cscEx2` operator converts the same logical `m x n` sparse matrix from the CSR (Compressed Sparse Row) format to the CSC (Compressed Sparse Column) format; this is not a mathematical transpose. The logical coordinate `(i, j, v)` of each non-zero element remains unchanged: it is still stored with row index `i` in column `j` of the output CSC. The output `cscColPtr` is the column offset array of length `n + 1`, `cscRowInd` is the row index array, and `cscVal` is the non-zero value array; row indices within an output column are in ascending order.

This interface is a type-generic interface in the Legacy API. It dispatches data types through the `valType` parameter (without MatDescr) and supports the four data types INT8 / FP16 / BF16 / FP32; it supports both 0-based and 1-based index bases; it supports both the SYMBOLIC (structure computation only) and NUMERIC (structure computation and value copy) operation modes. The conversion only involves index reordering and data movement, involves no floating-point computation, and the output is bit-for-bit identical to the reference implementation (bitwise exact).

## Interface prototype

```cpp
aclsparseStatus_t aclsparseCsr2cscEx2_bufferSize(
    aclsparseHandle_t        handle,
    int                      m,
    int                      n,
    int                      nnz,
    const void              *csrVal,
    const int               *csrRowPtr,
    const int               *csrColInd,
    void                    *cscVal,
    int                     *cscColPtr,
    int                     *cscRowInd,
    aclDataType              valType,
    aclsparseAction_t        copyValues,
    aclsparseIndexBase_t     idxBase,
    aclsparseCsr2CscAlg_t    alg,
    size_t                  *bufferSize);

aclsparseStatus_t aclsparseCsr2cscEx2(
    aclsparseHandle_t        handle,
    int                      m,
    int                      n,
    int                      nnz,
    const void              *csrVal,
    const int               *csrRowPtr,
    const int               *csrColInd,
    void                    *cscVal,
    int                     *cscColPtr,
    int                     *cscRowInd,
    aclDataType              valType,
    aclsparseAction_t        copyValues,
    aclsparseIndexBase_t     idxBase,
    aclsparseCsr2CscAlg_t    alg,
    void                    *buffer);
```

## Parameter description

### aclsparseCsr2cscEx2_bufferSize

| Parameter | Memory location | Direction | Type | Description |
|------|----------|------|------|------|
| handle | Host | Input | aclsparseHandle_t | ops-sparse library context handle that carries the stream and other information; it cannot be nullptr |
| m | Host | Input | int | Number of rows of the logical matrix, m >= 0 |
| n | Host | Input | int | Number of columns of the logical matrix; `cscColPtr` has length n+1, n >= 0 |
| nnz | Host | Input | int | Number of non-zero elements, nnz >= 0 |
| csrVal | Device | Input | const void* | CSR non-zero element value array with length nnz (not read by this function, can be nullptr) |
| csrRowPtr | Device | Input | const int* | CSR row offset array with length m+1 (not read by this function, can be nullptr) |
| csrColInd | Device | Input | const int* | CSR column index array with length nnz (not read by this function, can be nullptr) |
| cscVal | Device | Input | void* | CSC non-zero element value array with length nnz (not read by this function, can be nullptr) |
| cscColPtr | Device | Input | int* | CSC column offset array with length n+1 (not read by this function, can be nullptr) |
| cscRowInd | Device | Input | int* | CSC row index array with length nnz (not read by this function, can be nullptr) |
| valType | Host | Input | aclDataType | Data type of non-zero elements; supports ACL_INT8 / ACL_FLOAT16 / ACL_BF16 / ACL_FLOAT |
| copyValues | Host | Input | aclsparseAction_t | Operation type: ACL_SPARSE_ACTION_SYMBOLIC or ACL_SPARSE_ACTION_NUMERIC |
| idxBase | Host | Input | aclsparseIndexBase_t | Index base: ACL_SPARSE_INDEX_BASE_ZERO (0-based) or ACL_SPARSE_INDEX_BASE_ONE (1-based) |
| alg | Host | Input | aclsparseCsr2CscAlg_t | Algorithm selection: ACL_SPARSE_CSR2CSC_ALG_DEFAULT or ACL_SPARSE_CSR2CSC_ALG1 (currently the behavior is identical) |
| bufferSize | Host | Output | size_t* | Outputs the required workspace size (bytes); it cannot be nullptr |

### aclsparseCsr2cscEx2

| Parameter | Memory location | Direction | Type | Description |
|------|----------|------|------|------|
| handle | Host | Input | aclsparseHandle_t | ops-sparse library context handle that carries the stream and other information; it cannot be nullptr |
| m | Host | Input | int | Number of rows of the logical matrix, m >= 0 |
| n | Host | Input | int | Number of columns of the logical matrix; `cscColPtr` has length n+1, n >= 0 |
| nnz | Host | Input | int | Number of non-zero elements, nnz >= 0 |
| csrVal | Device | Input | const void* | CSR non-zero element value array with length nnz; it cannot be nullptr when nnz > 0 and copyValues == NUMERIC |
| csrRowPtr | Device | Input | const int* | CSR row offset array with length m+1; it cannot be nullptr when m > 0. Input data validity is a caller precondition: it must be non-decreasing and csrRowPtr[m] - idxBase == nnz; the operator performs no boundary validation on the input data content |
| csrColInd | Device | Input | const int* | CSR column index array with length nnz; it cannot be nullptr when nnz > 0. Input data validity is a caller precondition: element values ∈ [idxBase, idxBase+n); the operator performs no boundary validation on the input data content |
| cscVal | Device | Output | void* | CSC non-zero element value array with length nnz; it is written only in NUMERIC mode and not modified in SYMBOLIC mode; it cannot be nullptr when nnz > 0 and copyValues == NUMERIC |
| cscColPtr | Device | Output | int* | CSC column offset array with length n+1; it cannot be nullptr (the nnz == 0 fast path also writes it) |
| cscRowInd | Device | Output | int* | CSC row index array with length nnz; it cannot be nullptr when nnz > 0 |
| valType | Host | Input | aclDataType | Data type of non-zero elements; supports ACL_INT8 / ACL_FLOAT16 / ACL_BF16 / ACL_FLOAT |
| copyValues | Host | Input | aclsparseAction_t | Operation type: ACL_SPARSE_ACTION_SYMBOLIC (computes only cscColPtr and cscRowInd) or ACL_SPARSE_ACTION_NUMERIC (also copies cscVal) |
| idxBase | Host | Input | aclsparseIndexBase_t | Index base: ACL_SPARSE_INDEX_BASE_ZERO (0-based) or ACL_SPARSE_INDEX_BASE_ONE (1-based) |
| alg | Host | Input | aclsparseCsr2CscAlg_t | Algorithm selection: ACL_SPARSE_CSR2CSC_ALG_DEFAULT or ACL_SPARSE_CSR2CSC_ALG1 (currently the behavior is identical, and ALG1 is retained only for interface compatibility) |
| buffer | Device | Input | void* | Workspace buffer (size queried by the bufferSize interface); if it is nullptr, the fallback is the workspace preset on the handle |

## Supported data types

| Data type | Description |
|----------|------|
| INT8 (ACL_INT8) | Signed 8-bit integer, valSize = 1 byte |
| FP16 (ACL_FLOAT16) | Half-precision floating point, valSize = 2 bytes |
| BF16 (ACL_BF16) | bfloat16, valSize = 2 bytes |
| FP32 (ACL_FLOAT) | Single-precision floating point, valSize = 4 bytes |

The index type is uniformly int32 (32-bit signed integer), and all index arrays use the same type.

## Constraints

**Shape constraints**: `m >= 0`, `n >= 0`, and `nnz >= 0`. `n + 1` must not exceed the int32 upper bound (n <= 2147483646); `nnz` must not exceed the int32 upper bound (nnz <= 2147483647); for 1-based, `nnz + idxBase` must not overflow int32 (nnz <= 2147483646).

**dtype constraints**: `valType` must be one of ACL_INT8 / ACL_FLOAT16 / ACL_BF16 / ACL_FLOAT; otherwise ACL_SPARSE_STATUS_NOT_SUPPORTED is returned.

**Enum value constraints**: `copyValues` must be ACL_SPARSE_ACTION_SYMBOLIC or ACL_SPARSE_ACTION_NUMERIC; `idxBase` must be ACL_SPARSE_INDEX_BASE_ZERO or ACL_SPARSE_INDEX_BASE_ONE; `alg` must be ACL_SPARSE_CSR2CSC_ALG_DEFAULT or ACL_SPARSE_CSR2CSC_ALG1 (currently the behavior of the two is identical, and ALG1 is retained only for interface compatibility). Violating any of the preceding constraints returns ACL_SPARSE_STATUS_INVALID_VALUE.

**Pointer constraints**: `handle` cannot be nullptr; `bufferSize` (the bufferSize interface) cannot be nullptr; `cscColPtr` (the compute interface) cannot be nullptr; `csrRowPtr` cannot be nullptr when m > 0; `csrColInd` / `cscRowInd` cannot be nullptr when nnz > 0; `csrVal` / `cscVal` cannot be nullptr when nnz > 0 and copyValues == NUMERIC. Violating any of the preceding constraints returns ACL_SPARSE_STATUS_INVALID_VALUE.

**Input data contract (caller precondition)**: `csrRowPtr` must be non-decreasing and `csrRowPtr[m] - idxBase == nnz`; element values of `csrColInd` must be ∈ [idxBase, idxBase+n). The operator performs no boundary validation on the input data content, and the caller bears the consequences of violating the contract.

**Boundary behavior**:
- When `m == 0` or `n == 0` or `nnz == 0`, the execution path uses no workspace, `bufferSize = 0`, `cscColPtr` is entirely filled with idxBase (the length is always n+1 >= 1 and it is still written), and `cscRowInd` / `cscVal` are not written.
- `m == 0` with `nnz > 0`, or `n == 0` with `nnz > 0`, violates the CSR data contract and returns ACL_SPARSE_STATUS_INVALID_VALUE.
- When `nnz == 0` and `idxBase == 1`, filling `cscColPtr` uses a synchronous H2D copy (to avoid use-after-free of the stack buffer); this path briefly blocks the host thread; the other paths execute asynchronously.

**Asynchronous execution**: the function executes asynchronously, the result may not be ready when it returns, and you need to synchronize through `aclrtSynchronizeStream` after the call.

**Platform constraints**: the Kernel uses the `asc_atomic_add` atomic operation, the target architecture is arch35 (Ascend 950PR&950DT products), and other chips are not supported.

**Workspace size**: when `nnz > 0`, `bufferSize = (1 + stripeCount) × (n + 1) × sizeof(int32_t)`, where `stripeCount = min(⌈nnz / 256⌉, AIV core count, kCsr2CscMaxStripeWorkspaceBytes / ((n+1) × sizeof(int32_t)))` (at least 1). Segment 0 is colCount (n+1 int32 values), and segments starting from 1 are the stripeHist / cursor areas (stripeCount segments, each with n+1 int32 values).

## Returns / error codes

| Return value | Meaning |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | Execution succeeds |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | handle is nullptr |
| ACL_SPARSE_STATUS_INVALID_VALUE | Invalid parameter: m/n/nnz < 0; m==0 or n==0 with nnz>0 (violating the data contract); illegal copyValues / idxBase / alg enum values; bufferSize / cscColPtr is nullptr; a pointer that is required based on the nnz and copyValues modes is nullptr |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | valType is outside the supported range (not ACL_INT8 / ACL_FLOAT16 / ACL_BF16 / ACL_FLOAT) |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | Kernel execution or stream synchronization fails (Runtime errors are mapped uniformly) |
| ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES | buffer is nullptr and the handle has no preset workspace, so the workspace cannot be allocated |

## Invocation example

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

// Device memory smart pointer: with an aclrtFree deleter, released automatically when leaving the scope
using DevicePtr = std::unique_ptr<void, aclError (*)(void *)>;

// Helper: allocates Device memory and returns a null pointer on failure
// ACL_MEM_MALLOC_HUGE_FIRST prefers huge page memory (HugePage), which improves HBM read/write bandwidth
static DevicePtr MallocDevice(size_t sizeBytes)
{
    void *rawPtr = nullptr;
    auto ret = aclrtMalloc(&rawPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
              return DevicePtr(nullptr, aclrtFree));
    return DevicePtr(rawPtr, aclrtFree);
}

// Helper: allocates Device memory and copies Host data, returning a null pointer on failure
static DevicePtr AllocAndCopyDevice(const void *hostPtr, size_t sizeBytes)
{
    DevicePtr devPtr = MallocDevice(sizeBytes);
    CHECK_RET(devPtr != nullptr, return DevicePtr(nullptr, aclrtFree));
    if (hostPtr != nullptr && sizeBytes > 0) {
        auto ret = aclrtMemcpy(devPtr.get(), sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMemcpy H2D failed. ERROR: %d\n", ret);
                  return DevicePtr(nullptr, aclrtFree));
    }
    return devPtr;
}

int aclsparseCsr2cscEx2Test(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet);
              return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    sparseRet = aclsparseSetStream(handlePtr.get(), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSetStream failed: %d\n", sparseRet);
              return sparseRet);

    // 2. Prepare Host-side CSR data
    //    Example: a 3x3 sparse matrix with nnz=4, 0-based indices
    //
    //    A (3x3, nnz=4):
    //    [1.0  2.0  0.0]
    //    [0.0  0.0  3.0]
    //    [4.0  0.0  0.0]
    //
    //    CSR representation:
    //    csrRowPtr = [0, 2, 3, 4]
    //    csrColInd = [0, 1, 2, 0]
    //    csrVal    = [1.0, 2.0, 3.0, 4.0]
    //
    //    CSC expected output:
    //    cscColPtr = [0, 2, 3, 4]
    //    cscRowInd = [0, 2, 0, 1]
    //    cscVal    = [1.0, 4.0, 2.0, 3.0]

    int m = 3;
    int n = 3;
    int nnz = 4;

    std::vector<int> hCsrRowPtr = {0, 2, 3, 4};
    std::vector<int> hCsrColInd = {0, 1, 2, 0};
    std::vector<float> hCsrVal  = {1.0f, 2.0f, 3.0f, 4.0f};

    // 3. Copy the CSR data to Device (DevicePtr manages the release automatically; the error path does not leak)
    DevicePtr dCsrRowPtr = AllocAndCopyDevice(hCsrRowPtr.data(), (m + 1) * sizeof(int));
    CHECK_RET(dCsrRowPtr != nullptr, LOG_PRINT("AllocAndCopyDevice dCsrRowPtr failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    DevicePtr dCsrColInd = AllocAndCopyDevice(hCsrColInd.data(), nnz * sizeof(int));
    CHECK_RET(dCsrColInd != nullptr, LOG_PRINT("AllocAndCopyDevice dCsrColInd failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    DevicePtr dCsrVal    = AllocAndCopyDevice(hCsrVal.data(),    nnz * sizeof(float));
    CHECK_RET(dCsrVal != nullptr, LOG_PRINT("AllocAndCopyDevice dCsrVal failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);

    // 4. Allocate the CSC output arrays
    DevicePtr dCscColPtr = MallocDevice((n + 1) * sizeof(int));
    CHECK_RET(dCscColPtr != nullptr, LOG_PRINT("MallocDevice dCscColPtr failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    DevicePtr dCscRowInd = MallocDevice(nnz * sizeof(int));
    CHECK_RET(dCscRowInd != nullptr, LOG_PRINT("MallocDevice dCscRowInd failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    DevicePtr dCscVal    = MallocDevice(nnz * sizeof(float));
    CHECK_RET(dCscVal != nullptr, LOG_PRINT("MallocDevice dCscVal failed\n");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);

    // 5. Query the workspace size
    size_t bufferSize = 0;
    sparseRet = aclsparseCsr2cscEx2_bufferSize(
        handlePtr.get(), m, n, nnz,
        dCsrVal.get(), static_cast<const int*>(dCsrRowPtr.get()), static_cast<const int*>(dCsrColInd.get()),
        dCscVal.get(), static_cast<int*>(dCscColPtr.get()), static_cast<int*>(dCscRowInd.get()),
        ACL_FLOAT, ACL_SPARSE_ACTION_NUMERIC, ACL_SPARSE_INDEX_BASE_ZERO,
        ACL_SPARSE_CSR2CSC_ALG_DEFAULT, &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("bufferSize failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    // 6. Allocate the workspace (when bufferSize == 0, no workspace is needed; skip the allocation to avoid an aclrtMalloc(0) error)
    DevicePtr dWorkspace(nullptr, aclrtFree);
    if (bufferSize > 0) {
        dWorkspace = MallocDevice(bufferSize);
        CHECK_RET(dWorkspace != nullptr,
                  LOG_PRINT("MallocDevice workspace failed\n");
                  return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    }

    // 7. Perform the CSR → CSC format conversion
    sparseRet = aclsparseCsr2cscEx2(
        handlePtr.get(), m, n, nnz,
        dCsrVal.get(), static_cast<const int*>(dCsrRowPtr.get()), static_cast<const int*>(dCsrColInd.get()),
        dCscVal.get(), static_cast<int*>(dCscColPtr.get()), static_cast<int*>(dCscRowInd.get()),
        ACL_FLOAT, ACL_SPARSE_ACTION_NUMERIC, ACL_SPARSE_INDEX_BASE_ZERO,
        ACL_SPARSE_CSR2CSC_ALG_DEFAULT, dWorkspace.get());
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("csr2cscEx2 failed: %d\n", sparseRet);
              return sparseRet);

    // 8. Synchronize and wait for the computation to complete (Runtime errors are mapped uniformly to ACL_SPARSE_STATUS_EXECUTION_FAILED, not mixed with aclError)
    auto aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet);
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    // 9. Copy the result back to Host and print it
    std::vector<int>   hCscColPtr(n + 1, 0);
    std::vector<int>   hCscRowInd(nnz, 0);
    std::vector<float> hCscVal(nnz, 0.0f);

    aclRet = aclrtMemcpy(hCscColPtr.data(), (n + 1) * sizeof(int), dCscColPtr.get(), (n + 1) * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed. ERROR: %d\n", aclRet);
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    aclRet = aclrtMemcpy(hCscRowInd.data(), nnz * sizeof(int), dCscRowInd.get(), nnz * sizeof(int),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed. ERROR: %d\n", aclRet);
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    aclRet = aclrtMemcpy(hCscVal.data(), nnz * sizeof(float), dCscVal.get(), nnz * sizeof(float),
                         ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed. ERROR: %d\n", aclRet);
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    LOG_PRINT("\nResult CSC:\n");
    LOG_PRINT("  colPtr: ");
    for (int i = 0; i <= n; i++) {
        LOG_PRINT("%d ", hCscColPtr[i]);
    }
    LOG_PRINT("\n  rowInd: ");
    for (int i = 0; i < nnz; i++) {
        LOG_PRINT("%d ", hCscRowInd[i]);
    }
    LOG_PRINT("\n  val:    ");
    for (int i = 0; i < nnz; i++) {
        LOG_PRINT("%.1f ", hCscVal[i]);
    }
    LOG_PRINT("\n");

    // 10. Device memory is released automatically by DevicePtr when the function returns, and the handle is destroyed automatically by handlePtr
    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCsr2cscEx2Test(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCsr2cscEx2Test failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows (example values on an arch35 device):

```
bufferSize = 32 bytes

Result CSC:
  colPtr: 0 2 3 4 
  rowInd: 0 2 0 1 
  val:    1.0 4.0 2.0 3.0 
```

## Supported chips

Ascend 950PR&950DT products (arch35). Other chips (Ascend910B / Ascend910_93 / Ascend310P and so on) are not supported.
