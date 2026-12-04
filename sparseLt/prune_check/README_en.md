# aclsparseLtSpMMAPruneCheck Operator

## Product support

| Product | Supported |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- **Operator function**: aclsparseLtSpMMAPruneCheck validates whether a dense matrix satisfies the 2:4 structured sparse condition: it counts the number of non-zero elements group by group along the pruning dimension. When the non-zero count of all groups does not exceed the keep upper limit, `d_valid=0` (the condition is satisfied); when any group exceeds the limit, `d_valid=1` (the condition is not satisfied). This operator corresponds to `cusparseLtSpMMAPruneCheck` in cuSPARSELt. The validation object is determined by the structured sparse flags of matA/matB in the Matmul descriptor (exactly one side must be `ACL_SPARSE_LT_SPARSITY_50_PERCENT`), the validation condition is the group-level (basic 2:4) condition, and it is independent of the pruning algorithm (TILE/STRIP); data produced by `aclsparseLtSpMMAPrune` is guaranteed to pass this check. Multiple batches are supported: `d_valid` is the bitwise OR of the validation results of all batches (any batch with a violating group → 1, all batches valid → 0), and the single-batch validation logic is unchanged.
- **Target platform**: <term>Ascend 950PR&950DT products</term> (arch35 / DAV_3510).
- **Programming model**: Ascend C Vector (RegBase / AIV), with multi-core parallel splitting by a 2D tile grid of row strips × column blocks (grid-stride claiming), performing bit-level zero checks throughout on an equal-width unsigned integer bit view (no data type conversion). The operator starts asynchronously, does not perform stream synchronization internally, and the caller must synchronize itself if it needs to read d_valid.

### Mathematical principle

#### Problem definition

```
d_valid = PruneCheck_2:4(d_in)                    # single batch (numBatches=1, default)
d_valid = OR_b( PruneCheck_2:4(d_in + b×batchStride) )   # multiple batches (numBatches>1)
```

| Symbol | Meaning | Dimension/Type |
|------|------|-----------|
| d_in | Matrix to validate (dense storage, in the (order, ld) physical layout of the descriptor) | m×k (A sparse) or k×n (B sparse), FP32/FP16/BF16/INT8 |
| d_valid | Validation result (Device-side int scalar) | 0 = condition satisfied (correct), 1 = not satisfied (wrong) |
| numBatches | Number of batches (sparse-side descriptor, default 1) | ≥ 1 |
| batchStride | Stride between batches (sparse-side descriptor, in elements) | When numBatches>1, it must be ≥ 0 (0=cross-batch broadcast, all batches re-check batch 0); a positive value must be an integer multiple of 16B/element byte size (the same rule as aclsparseLtSpMMAPrune: a multiple of 4 for FP32, 8 for FP16/BF16, and 16 for INT8) |

#### Validation rules

Groups of a fixed size are formed along the pruning dimension, and each group checks whether the number of non-zero elements exceeds the keep upper limit:

| Data type | Group size | Per-group keep upper limit | Sparsity pattern |
|----------|---------|------------------|----------|
| FP16 (ACL_FLOAT16) | 4 | 2 | 2:4 |
| BF16 (ACL_BF16) | 4 | 2 | 2:4 |
| INT8 (ACL_INT8) | 4 | 2 | 2:4 |
| FP32 (ACL_FLOAT) | 2 | 1 | 1:2 (equivalent to 2:4 density) |

Let the matrix be divided along the pruning dimension into the group set {g_1, ..., g_G}:

```
nnz(g_i) = #{ x ∈ g_i : x != 0 }
d_valid  = 0, *if* ∀ i: nnz(g_i) ≤ keep
d_valid  = 1, *if* ∃ i: nnz(g_i) > keep
```

**Batch validation rule**: When `numBatches > 1`, `d_valid = OR(validation of all batches)`—any batch with a violating group → 1, all batches valid → 0; each batch is validated independently (the base of batch b = `d_in + b×batchStride` elements), and the single-batch validation logic (grouping, zero check, direction derivation) is fully consistent with `numBatches=1`.

**Zero-check semantics**: ±0 (such as `+0.0`/`-0.0`) is treated as zero; NaN and subnormal numbers are treated as non-zero. Floating-point data is implemented as a bit view (zero check after a magnitude mask blocks the sign bit), which is bitwise equivalent to the IEEE semantics of `x != 0`.

#### Validation direction and physical layout (aligned with cuSPARSELt)

2:4 grouping validation is **always along the K (contraction) dimension of op(the sparse side)** = the row direction of the op view, fully
consistent with the pruning direction of
`aclsparseLtSpMMAPrune`. order is the **physical memory layout**,
and the scan geometry is derived from the physical form of (order, ld):

| op (sparse side) | order | View | Scan geometry (rows×columns, row stride ld) | Grouping direction |
|-----|-------|------|--------------------------|---------|
| NON_TRANSPOSE | ROW | RowView | (m, k), contiguous groups within a row | g consecutive elements within a row |
| TRANSPOSE | COL | RowView | (m, k) (≡ (k,m) COL), contiguous groups within a row | g consecutive elements within a row |
| NON_TRANSPOSE | COL | ColView | (k, m) (≡ (m,k) COL), cross-row grouping within the same column | g adjacent elements in the same column |
| TRANSPOSE | ROW | ColView | (k, m), cross-row grouping within the same column | g adjacent elements in the same column |

> **order semantics note** ((b) basis): consistent with prune, order is the physical memory layout—
> d_in is interpreted in the (order, ld) physical layout of the sparse-side descriptor (COL is column-major storage); the
> kernel scan view = the row-major interpretation of the (rows, cols, ld) of the descriptor physical buffer, and the four combinations match the
> physical forms bitwise.

## Function prototype

aclsparseLtSpMMAPruneCheck directly receives the Matmul descriptor and derives the validation parameters from the dimensions, data type, order, and op of the sparse side read from it. Before the call, library handle initialization, matrix descriptor initialization, and Matmul descriptor initialization must be completed.

```cpp
aclsparseStatus_t aclsparseLtSpMMAPruneCheck(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulDescriptor_t* matmulDescr,
    const void* d_in,
    int* d_valid,
    aclrtStream stream);
```

## Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle; host memory |
| matmulDescr | Input | aclsparseLtConstMatmulDescriptor_t* | Matmul operation descriptor; the operator reads the dimensions, data type, order, and op of the sparse side from it; host memory |
| d_in | Input | const void* | Device memory pointer of the matrix to validate, stored in the (order, ld) physical layout of the sparse-side descriptor; must be 16-byte aligned (aligned with cuSPARSELt; d_in is the GM source address of DataCopyPad, and in actual tests 16B-aligned sources work), must not be nullptr; Device memory |
| d_valid | Output | int* | Device memory int scalar pointer of the validation result (0 = satisfied, 1 = not satisfied), must not be nullptr; Device memory |
| stream | Input | aclrtStream | ACL stream on which the operator executes asynchronously; can be nullptr (meaning the default stream is used); host memory |

## Supported data types

The sparse-side matrix (d_in) supports the following data types, and other types return `ACL_SPARSE_STATUS_NOT_SUPPORTED`:

| Data type | Grouping semantics (along the pruning dimension) |
|----------|------------------------|
| `ACL_FLOAT` (FP32) | 1:2 (group of 2, keep 1, equivalent to 2:4 density) |
| `ACL_FLOAT16` (FP16) | 2:4 (group of 4, keep 2) |
| `ACL_BF16` (BF16) | 2:4 (group of 4, keep 2) |
| `ACL_INT8` (INT8) | 2:4 (group of 4, keep 2) |

For the zero-check semantics and the grouping direction derivation rules, see "Function Description > Mathematical principle".

## Constraints

- handle must not be nullptr; otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- matmulDescr must not be nullptr, and the matA/matB bound to it must not be nullptr; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- **Unique sparse-side constraint**: Exactly one of matA and matB must be a structured sparse descriptor (created by `aclsparseLtStructuredDescriptorInit`); when both are non-sparse or both are sparse, `ACL_SPARSE_STATUS_NOT_SUPPORTED` is returned.
- **Batch constraints**: The numBatches of the sparse side must be ≥ 1 (default 1; set through `ACLSPARSELT_MAT_NUM_BATCHES` of `aclsparseLtMatDescSetAttribute`, the four sides A/B/C/D must be consistent, validated by Matmul descriptor initialization). When numBatches > 1, batch validation applies (`d_valid` = the OR of the validations of all batches), and batchStride (`ACLSPARSELT_MAT_BATCH_STRIDE`, in elements) must be ≥ 0: **0 = cross-batch broadcast (aligned with the cuSPARSELt batch_stride=0 semantics: all batches re-check batch 0, equivalent to single-matrix validation)**; a positive value must be an integer multiple of 16 bytes/element byte size (the batch alignment domain is consistent with `aclsparseLtSpMMAPrune`—both prune and check: the prune output keeps the input layout, and the batch layout allowed by prune within the 16B domain must be re-checkable by this operator; a multiple of 4 for FP32, 8 for FP16/BF16, and 16 for INT8; DataCopyPad reads of 16B per-batch source base addresses have been verified in actual tests); a negative value returns `ACL_SPARSE_STATUS_INVALID_VALUE`. When the total span `(numBatches−1)×batchStride + (rows−1)×ld + cols` converted to bytes overflows int64/uintptr, `ACL_SPARSE_STATUS_INVALID_VALUE` is likewise returned. When numBatches = 1, batchStride does not participate in the check.
- The sparse-side data type supports `ACL_FLOAT` (FP32) / `ACL_FLOAT16` (FP16) / `ACL_BF16` (BF16) / `ACL_INT8` (INT8), and other types return `ACL_SPARSE_STATUS_NOT_SUPPORTED`.
- d_in must be 16-byte aligned (aligned with cuSPARSELt "All pointers must be aligned to 16 bytes"; d_in is the GM source address of the kernel DataCopyPad, and in actual tests 16B-aligned sources work—both the valid/violating two-state probes of FP16/INT8 with 16B non-32B base addresses pass) and must not be nullptr, and d_valid must not be nullptr; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- The scan dimensions and ld must be integer multiples of 32 bytes/element byte size (guaranteed by structured descriptor initialization: 8 for FP32, 16 for FP16/BF16, and 32 for INT8); **ld must not be less than the physical row length** (the row length dimension for row-wise validation, and the number of columns for column-wise validation) and **must not exceed INT32_MAX (2147483647)** (to prevent overflow of the internal row offset address arithmetic under an extremely long ld; a defensive interception); otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. When ld is greater than the physical row length, the data in the padding area does not participate in the validation.
- stream can be nullptr (meaning the default stream is used).
- **Asynchronous execution**: The operator first pre-zeroes d_valid on the same stream internally and then starts the validation kernel; it does not call `aclrtSynchronizeStream` internally, and the caller must synchronize the stream itself if it needs to read d_valid.
- **Memory layout**: d_in is accessed according to the (order, ld) physical layout of the sparse-side descriptor (for details, see "Validation
  direction and physical layout"; COL is column-major storage, not always row-major).

## Returns / Error codes

| Return value | Meaning |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | The operation succeeds |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | matmulDescr/matA/matB/d_in/d_valid is nullptr, d_in is not 16-byte aligned, dimensions/ld are invalid, batch parameters are invalid (numBatches<1, or when numBatches>1, batchStride<0 / not 16B aligned), or the scan span overflows |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | matA/matB has no unique sparse side, or the data type is not FP32/FP16/BF16/INT8 |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | Insufficient platform cores/UB resources |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | d_valid pre-zeroing or kernel startup fails |

## Invocation example

The following is the sample code for reference only. For details about the compilation and execution procedure, refer to [Compilation and Running Sample](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates validating whether the FP32 matrix A of m×k satisfies the 1:2 structured sparse condition. Validation requires creating the Matmul descriptor first (binding A/B/C/D). Even if you execute only validation without Matmul, the B/C/D descriptors still need to be created (the dimensions must be consistent with A to keep the derived metadata reasonable).

```cpp
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparseLt.h"

#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
            goto cleanup;       \
        }                       \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// Helper: allocate Device memory and copy Host data (returns nullptr when allocation or copy fails)
static void* AllocAndCopyDevice(const void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    if (aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return nullptr;
    }
    if (hostPtr != nullptr && sizeBytes > 0) {
        if (aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            aclrtFree(dPtr);
            return nullptr;
        }
    }
    return dPtr;
}

int aclsparseLtPruneCheckTest()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclsparseLtHandle_t handle = nullptr;
    aclsparseLtMatDescriptor_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    aclsparseLtMatmulDescriptor_t matmulDesc = nullptr;
    void *dA = nullptr;
    int *dValid = nullptr;
    int ret = 0;
    // Matrix dimensions and Host-side data (declarations must be before the first goto cleanup: C++ forbids goto from crossing variable declarations with initialization)
    int64_t m = 16, k = 32;  // A: m×k FP32; k must be a multiple of 8 (FP32 structured descriptor alignment requirement, validation groups in 2)
    int64_t n = 128;         // Placeholder descriptor dimensions: B(k×n), C/D(m×n)
    std::vector<float> hA(static_cast<size_t>(m) * k, 0.0f);  // Host-side matrix A (m×k, row-major)
    int hValid = -1;         // Host-side validation result

    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, LOG_PRINT("aclInit failed\n"); return -1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed\n"); aclFinalize(); return -1);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed\n"); aclrtResetDevice(deviceId); aclFinalize(); return -1);

    // 1. Initialize the aclsparseLt library handle
    {
        auto s = aclsparseLtInit(&handle);
        CHECK_RET(s == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseLtInit failed: %d\n", s); ret = -1);
    }

    // 2. Prepare the Host-side matrix A (m x k, FP32, row-major, satisfying the 1:2 condition: at most 1 non-zero per 2 elements)
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < k; j += 2) {
            hA[static_cast<size_t>(i) * k + j] = static_cast<float>((i + j) % 7) - 3.0f; // even positions are non-zero, odd positions are zero
        }
    }

    // 3. Copy data to the Device and allocate d_valid
    dA = AllocAndCopyDevice(hA.data(), static_cast<size_t>(m) * k * sizeof(float));
    CHECK_RET(dA != nullptr, LOG_PRINT("alloc/copy dA failed\n"); ret = -1);
    CHECK_RET(aclrtMalloc(reinterpret_cast<void**>(&dValid), sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              LOG_PRINT("malloc dValid failed\n"); ret = -1);

    // 4. Create matrix descriptors
    //    Matrix A: structured sparse descriptor (grouping is 1:2 for FP32); data is passed in explicitly through d_in at PruneCheck
    {
        auto s = aclsparseLtStructuredDescriptorInit(
            &handle, &matA, m, k, k, 16, ACL_FLOAT,
            ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
        CHECK_RET(s == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("StructuredDescriptorInit A failed: %d\n", s); ret = -1);
    }

    //    B/C/D: placeholder dense descriptors (validation does not consume their data, but Matmul descriptor initialization requires binding them)
    //    Dimensions must be consistent with A: B(k x n), C/D(m x n)
    aclsparseLtDenseDescriptorInit(&handle, &matB, k, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matC, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matD, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

    // 5. Create the Matmul descriptor (opA=N, which determines validation along rows)
    {
        auto s = aclsparseLtMatmulDescriptorInit(
            &handle, &matmulDesc,
            ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
            &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_32F);
        CHECK_RET(s == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("MatmulDescriptorInit failed: %d\n", s); ret = -1);
    }

    // 6. Execute validation: dA -> d_valid
    //    The second parameter is a pointer to a const descriptor pointer (aclsparseLtConstMatmulDescriptor_t*):
    //    Declare the const descriptor first and pass its address to match the type naturally.
    {
        aclsparseLtConstMatmulDescriptor_t constMatmulDesc = matmulDesc;
        auto s = aclsparseLtSpMMAPruneCheck(&handle, &constMatmulDesc, dA, dValid, stream);
        CHECK_RET(s == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("SpMMAPruneCheck failed: %d\n", s); ret = -1);
    }

    // 7. Synchronize and wait for validation to complete (the caller is responsible for synchronization; the operator does not synchronize internally)
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed\n"); ret = -1);

    // 8. Copy the result back to the Host
    CHECK_RET(aclrtMemcpy(&hValid, sizeof(int), dValid, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              LOG_PRINT("copy dValid to host failed\n"); ret = -1);
    LOG_PRINT("prune check done: d_valid=%d (0=correct, 1=wrong)\n", hValid);

cleanup:
    // 9. Clean up resources (destroy in reverse dependency order; both the exception path and the normal path release from here)
    if (matmulDesc != nullptr) { aclsparseLtMatmulDescriptorDestroy(&matmulDesc); }
    if (matA != nullptr) { aclsparseLtMatDescriptorDestroy(&matA); }
    if (matB != nullptr) { aclsparseLtMatDescriptorDestroy(&matB); }
    if (matC != nullptr) { aclsparseLtMatDescriptorDestroy(&matC); }
    if (matD != nullptr) { aclsparseLtMatDescriptorDestroy(&matD); }
    if (handle != nullptr) { aclsparseLtDestroy(&handle); }
    if (dA != nullptr) { aclrtFree(dA); }
    if (dValid != nullptr) { aclrtFree(dValid); }
    if (stream != nullptr) { aclrtDestroyStream(stream); }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}

int main()
{
    return aclsparseLtPruneCheckTest();
}
```

The expected output is as follows (the sample data satisfies the 1:2 condition):

```
prune check done: d_valid=0 (0=correct, 1=wrong)
```
