# SpMM Operator (arch22 / DAV-2201)

## Operator Overview

The SpMM (Sparse Matrix - Dense Matrix Multiplication) operator implements the multiplication of a sparse matrix and a dense matrix. The core operation is C = alpha * op(A) * op(B) + beta * C, where A is a sparse matrix in CSR format, and B and C are dense matrices.

This directory is the **arch22 (DAV-2201) architecture implementation**, covering the Ascend910_93 series and the Ascend910B series products (both map to arch22; see the SOC_VERSION -> NPU_ARCH mapping in the root CMakeLists).

Mathematical expression:

```
C = alpha * op(A) * op(B) + beta * C
```

Here op(A) is the operation of sparse matrix A, and op(B) is the operation of dense matrix B. In the arch22 implementation, both op(A) and op(B) support only `ACL_SPARSE_OP_NON_TRANSPOSE` (non-transpose).

The invocation flow consists of three steps:
1. **GetBufferSize**: queries the required workspace size
2. **Preprocess**: preprocesses the sparse matrix (greedy row bin packing + tiling construction) to accelerate subsequent computation
3. **SpMM**: executes C = alpha * op(A) * op(B) + beta * C (asynchronous; the caller performs synchronization itself)

It includes the following interfaces:

| Interface | Brief Function |
|--------|---------|
| aclsparseSpMMGetBufferSize | Queries the workspace size (in bytes) required by SpMM |
| aclsparseSpMMPreprocess | Preprocesses the sparse matrix (row reordering + binning + tiling) |
| aclsparseSpMM | Executes the sparse matrix-dense matrix multiplication C = alpha * op(A) * op(B) + beta * C |

## Operator Execution Interface

### aclsparseSpMMGetBufferSize

#### Product support

- Ascend910_93 series: Supported
- Ascend910B series: Supported
- Ascend 950PR&950DT products: Not supported (use the `sparse/spmm/arch35/` implementation)

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSpMMGetBufferSize(aclsparseHandle_t handle, aclsparseOperation_t opA, aclsparseOperation_t opB, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnMatDescr_t matB, const void *beta, aclsparseDnMatDescr_t matC, aclDataType computeType, aclsparseSpMMAlg_t alg, size_t *size)
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, carrying a stream, Host memory |
| opA | Input | aclsparseOperation_t | Operation type of sparse matrix A; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| opB | Input | aclsparseOperation_t | Operation type of dense matrix B; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| alpha | Input | const void* | Scalar alpha pointer; the type must be float (ACL_FLOAT). The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matA | Input | aclsparseConstSpMatDescr_t | Descriptor of sparse matrix A; only CSR format is supported; Host memory |
| matB | Input | aclsparseConstDnMatDescr_t | Descriptor of dense matrix B; Host memory |
| beta | Input | const void* | Scalar beta pointer; the type must be float (ACL_FLOAT). The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matC | Input/Output | aclsparseDnMatDescr_t | Descriptor of dense matrix C; Host memory |
| computeType | Input | aclDataType | Computation precision type; only `ACL_FLOAT` is supported; Host memory |
| alg | Input | aclsparseSpMMAlg_t | Algorithm type; supports DEFAULT, CSR_ALG1, FP32_HIGH_PRECISION, CSR_ALG2, and CSR_ALG3; Host memory |
| size | Output | size_t* | Outputs the required workspace size (in bytes); Host memory |

#### Constraints

- handle cannot be nullptr
- matA, matB, and matC cannot be nullptr
- matA supports only CSR format (`ACL_SPARSE_FORMAT_CSR`)
- The row offset and column index types of matA must both be `ACL_SPARSE_INDEX_32I`, and the two types must be identical
- The index base of matA supports only `ACL_SPARSE_INDEX_BASE_ZERO`
- opA supports only `ACL_SPARSE_OP_NON_TRANSPOSE`
- opB supports only `ACL_SPARSE_OP_NON_TRANSPOSE` (transpose is not supported)
- Only one data type combination is supported:
  - matA=ACL_FLOAT, matB=ACL_FLOAT, matC=ACL_FLOAT, computeType=ACL_FLOAT
- Dimension matching: A.cols == B.rows, A.rows == C.rows, B.cols == C.cols
- matB and matC support only `ACL_SPARSE_ORDER_ROW` (compact row-major) with `ld == cols`; COL-major or padded ld is not supported (the kernel hard-codes compact row-major addressing, and non-compact layouts are rejected by validation; see `IsSupportedDnMatLayout` for details; use the arch35 implementation for multi-layout requirements)
- size cannot be nullptr

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | Sparse matrix A supports the CSR format |
| COO | ❌ | Not supported |
| CSC | ❌ | Not supported |

---

### aclsparseSpMMPreprocess

#### Product support

- Ascend910_93 series: Supported
- Ascend910B series: Supported
- Ascend 950PR&950DT products: Not supported (use the `sparse/spmm/arch35/` implementation)

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSpMMPreprocess(aclsparseHandle_t handle, aclsparseOperation_t opA, aclsparseOperation_t opB, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnMatDescr_t matB, const void *beta, aclsparseDnMatDescr_t matC, aclDataType computeType, aclsparseSpMMAlg_t alg, void *buffer)
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, carrying a stream, Host memory |
| opA | Input | aclsparseOperation_t | Operation type of sparse matrix A; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| opB | Input | aclsparseOperation_t | Operation type of dense matrix B; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| alpha | Input | const void* | Scalar alpha pointer; the type must be float. The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matA | Input | aclsparseConstSpMatDescr_t | Descriptor of sparse matrix A; only CSR format is supported; Host memory |
| matB | Input | aclsparseConstDnMatDescr_t | Descriptor of dense matrix B; Host memory |
| beta | Input | const void* | Scalar beta pointer; the type must be float. The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matC | Input/Output | aclsparseDnMatDescr_t | Descriptor of dense matrix C; Host memory |
| computeType | Input | aclDataType | Computation precision type; only `ACL_FLOAT` is supported; Host memory |
| alg | Input | aclsparseSpMMAlg_t | Algorithm type; Host memory |
| buffer | Input | void* | workspace buffer (allocated with the size returned by GetBufferSize), Device memory |

#### Constraints

- Same constraints as aclsparseSpMMGetBufferSize
- buffer cannot be nullptr and must be allocated with the size returned by GetBufferSize

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | Sparse matrix A supports the CSR format |
| COO | ❌ | Not supported |
| CSC | ❌ | Not supported |

---

### aclsparseSpMM

#### Product support

- Ascend910_93 series: Supported
- Ascend910B series: Supported
- Ascend 950PR&950DT products: Not supported (use the `sparse/spmm/arch35/` implementation)

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSpMM(aclsparseHandle_t handle, aclsparseOperation_t opA, aclsparseOperation_t opB, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnMatDescr_t matB, const void *beta, aclsparseDnMatDescr_t matC, aclDataType computeType, aclsparseSpMMAlg_t alg, void *buffer)
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, carrying a stream, Host memory |
| opA | Input | aclsparseOperation_t | Operation type of sparse matrix A; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| opB | Input | aclsparseOperation_t | Operation type of dense matrix B; only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported; Host memory |
| alpha | Input | const void* | Scalar alpha pointer; the type must be float. The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matA | Input | aclsparseConstSpMatDescr_t | Descriptor of sparse matrix A; only CSR format is supported; Host memory |
| matB | Input | aclsparseConstDnMatDescr_t | Descriptor of dense matrix B; Host memory |
| beta | Input | const void* | Scalar beta pointer; the type must be float. The memory location is controlled by `aclsparseSetPointerMode`; Host/Device memory |
| matC | Input/Output | aclsparseDnMatDescr_t | Descriptor of dense matrix C; Host memory |
| computeType | Input | aclDataType | Computation precision type; only `ACL_FLOAT` is supported; Host memory |
| alg | Input | aclsparseSpMMAlg_t | Algorithm type; Host memory |
| buffer | Input | void* | workspace buffer (allocated with the size returned by GetBufferSize), Device memory |

#### Constraints

- Same constraints as aclsparseSpMMGetBufferSize
- buffer cannot be nullptr and must be allocated with the size returned by GetBufferSize
- Before the call, `aclsparseSpMMPreprocess` must have been called with the same CSR pattern, dense matrix shape/layout, opA/opB, and alg. If the buffer has been overwritten by re-preprocessing for another matrix or parameter combination, Preprocess must be called again; the execution interface does not synchronize to read back CSR data and automatically rebuild the preprocessing results
- **Asynchronous execution**: this interface returns immediately after dispatching the kernel and does not wait for the computation to complete. The caller must call `aclrtSynchronizeStream` itself to wait for the results, and must keep the buffer and matrix data valid until synchronization completes

#### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | Sparse matrix A supports the CSR format |
| COO | ❌ | Not supported |
| CSC | ❌ | Not supported |

### Invocation example

The sample code is as follows and is for reference only. For the specific compilation and execution process, refer to [Compilation and Running Sample](../../../docs/en/develop/compile_and_run_example.md).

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

// Helper: allocates Device memory and copies Host data
static void* AllocAndCopyDevice(const void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (hostPtr != nullptr && sizeBytes > 0) {
        aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    return dPtr;
}

int aclsparseSpMMArch22Test(int32_t deviceId)
{
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 1. Create the ops-sparse handle
    aclsparseHandle_t handle = nullptr;
    auto sparseRet = aclsparseCreate(&handle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    sparseRet = aclsparseSetStream(handle, stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    sparseRet = aclsparseSetPointerMode(handle, ACL_SPARSE_POINTER_MODE_HOST);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    // 2. Prepare the Host-side CSR data
    //    A (4x3, nnz=5):      B (3x2):
    //    [1.0  0.0  2.0]      [1.0  0.0]
    //    [0.0  3.0  0.0]      [0.0  1.0]
    //    [4.0  0.0  0.0]      [1.0  1.0]
    //    [0.0  0.0  5.0]
    //
    //    C = 1.0 * A * B (4x2):
    //    C[0] = [3.0, 2.0]
    //    C[1] = [0.0, 3.0]
    //    C[2] = [4.0, 0.0]
    //    C[3] = [5.0, 5.0]
    int64_t m = 4, k = 3, n = 2;
    int64_t nnzA = 5;
    float hAlpha = 1.0f;
    float hBeta = 0.0f;

    std::vector<int> hRowPtrA = {0, 2, 3, 4, 5};
    std::vector<int> hColIndA = {0, 2, 1, 0, 2};
    std::vector<float> hValA  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};

    // B: row-major 3x2
    int64_t ldb = n, ldc = n;
    std::vector<float> hB(static_cast<size_t>(k) * n, 0.0f);
    hB[0 * n + 0] = 1.0f; hB[0 * n + 1] = 0.0f;
    hB[1 * n + 0] = 0.0f; hB[1 * n + 1] = 1.0f;
    hB[2 * n + 0] = 1.0f; hB[2 * n + 1] = 1.0f;

    std::vector<float> hC(static_cast<size_t>(m) * n, 0.0f);

    // 3. Copy the data to the Device
    void *dRowPtrA = AllocAndCopyDevice(hRowPtrA.data(), (m + 1) * sizeof(int));
    void *dColIndA = AllocAndCopyDevice(hColIndA.data(), nnzA * sizeof(int));
    void *dValA    = AllocAndCopyDevice(hValA.data(),    nnzA * sizeof(float));
    void *dB       = AllocAndCopyDevice(hB.data(),       static_cast<size_t>(k) * n * sizeof(float));
    void *dC       = AllocAndCopyDevice(hC.data(),       static_cast<size_t>(m) * n * sizeof(float));

    // 4. Create the descriptors
    aclsparseSpMatDescr_t matA = nullptr;
    sparseRet = aclsparseCreateCsr(&matA, m, k, nnzA, dRowPtrA, dColIndA, dValA,
                                   ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I,
                                   ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    aclsparseDnMatDescr_t matB = nullptr, matC = nullptr;
    sparseRet = aclsparseCreateDnMat(&matB, k, n, ldb, dB, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);
    sparseRet = aclsparseCreateDnMat(&matC, m, n, ldc, dC, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    // 5. Step 1 — GetBufferSize
    size_t bufferSize = 0;
    sparseRet = aclsparseSpMMGetBufferSize(handle,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &hAlpha, matA, matB, &hBeta, matC, ACL_FLOAT,
        ACL_SPARSE_SPMM_ALG_DEFAULT, &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    void *dBuffer = nullptr;
    auto aclRet = aclrtMalloc(&dBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 6. Step 2 — Preprocess
    sparseRet = aclsparseSpMMPreprocess(handle,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &hAlpha, matA, matB, &hBeta, matC, ACL_FLOAT,
        ACL_SPARSE_SPMM_ALG_DEFAULT, dBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    // 7. Step 3 — SpMM (asynchronous; synchronize yourself after it returns)
    sparseRet = aclsparseSpMM(handle,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &hAlpha, matA, matB, &hBeta, matC, ACL_FLOAT,
        ACL_SPARSE_SPMM_ALG_DEFAULT, dBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, return sparseRet);

    // 8. Synchronize and wait for the computation to complete (the arch22 SpMM is an asynchronous interface)
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 9. Copy the result back to the Host and print it
    aclRet = aclrtMemcpy(hC.data(), static_cast<size_t>(m) * n * sizeof(float),
                          dC, static_cast<size_t>(m) * n * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    for (int64_t i = 0; i < m; i++) {
        LOG_PRINT("C[%lld] = %.1f, %.1f\n", static_cast<long long>(i), hC[i * n + 0], hC[i * n + 1]);
    }

    // 10. Clean up resources
    aclsparseDestroySpMat(matA);
    aclsparseDestroyDnMat(matB);
    aclsparseDestroyDnMat(matC);
    aclsparseDestroy(handle);
    if (dRowPtrA) aclrtFree(dRowPtrA);
    if (dColIndA) aclrtFree(dColIndA);
    if (dValA)    aclrtFree(dValA);
    if (dB)       aclrtFree(dB);
    if (dC)       aclrtFree(dC);
    if (dBuffer)  aclrtFree(dBuffer);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    return aclsparseSpMMArch22Test(0);
}
```

The expected output is as follows:

```
bufferSize = 512 bytes
C[0] = 3.0, 2.0
C[1] = 0.0, 3.0
C[2] = 4.0, 0.0
C[3] = 5.0, 5.0
```
