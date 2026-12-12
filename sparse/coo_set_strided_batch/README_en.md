# CooSetStridedBatch Operator

## Operator Overview

The coo_set_strided_batch operator sets the batch metadata of a sparse matrix descriptor in COO (Coordinate) format. The operator corresponds to the cuSPARSE `cusparseCooSetStridedBatch` API and belongs to the SparseAccessor (descriptor accessor) class of interfaces.

This operator is a **pure host descriptor operation**: `aclsparseCooSetStridedBatch` writes batchCount and batchStride into the descriptor so that a single COO descriptor can express a batched sparse matrix. Throughout the process, **no NPU kernel is launched, no stream synchronization is involved, and no NPU computation is performed**. The semantics are fully aligned with cuSPARSE to enable seamless migration for cuSPARSE users.

batchStride is the **element offset** (not a byte offset) between the start addresses of `cooRowInd` / `cooColInd` / `cooValues` of two adjacent batches. The special value `0` denotes broadcasting — all batches share the same group of row/col/values arrays (the same sparse pattern is broadcast to all batches, aligned with the 0=broadcast convention of the cuSPARSE official sample and the BSR of this repository); in this case, the actual length of the arrays is still `nnz`. All other valid values must satisfy `batchStride >= nnz`, so each array must cover at least `(batchCount - 1) * batchStride + nnz` elements, and the start offset of the array of the `i`-th batch is `batchStride * i`.

The read-back of batchCount is provided by the companion operator [aclsparseSpMatGetStridedBatch](../spmat_get_strided_batch/README_en.md) (sparse/spmat_get_strided_batch/), and the two form a Set/Get loop.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseCooSetStridedBatch | Sets the batch count and batch stride of a COO descriptor |

## Operator Execution Interfaces

### aclsparseCooSetStridedBatch

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCooSetStridedBatch(aclsparseSpMatDescr_t spMatDescr,
    int batchCount, int64_t batchStride);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseSpMatDescr_t | COO sparse matrix descriptor (created by aclsparseCreateCoo) | Host |
| batchCount | Input | int | Batch count, in the range [1, 65535] | Host |
| batchStride | Input | int64_t | Element offset between adjacent batches; 0 denotes broadcasting (all batches share the same group of row/col/values arrays); all other values must be >= nnz and (batchCount-1)*batchStride+nnz must not overflow int64, negative values are illegal | Host |

#### Constraints

- spMatDescr cannot be nullptr and its signature must be valid; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- The descriptor format must be COO; otherwise `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` is returned
- batchCount is in the range [1, 65535] (consistent with the SetStridedBatch of Bsr/DnMat across the repository); otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- batchStride must be `0` (broadcast) or `>= nnz`: negative values and `0 < batchStride < nnz` (overlapping batch data ranges) both return `ACL_SPARSE_STATUS_INVALID_VALUE`
- When the address range `(batchCount-1)*batchStride + nnz` overflows int64, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned (checked multiply-add, consistent with the overflow protection of Bsr/DnMat)
- Pure host operation that launches no NPU kernel and involves no stream synchronization; the same descriptor can be called multiple times, and later values overwrite earlier values
- When the batch metadata actually changes, the existing preprocessing caches of the descriptor (sddmm and so on) are invalidated, consistent with the semantics of `aclsparseBsrSetStridedBatch`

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

int main()
{
    auto aclRet = aclInit(nullptr);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtSetDevice(0);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 1. Prepare COO data with batch=3 and nnz=4 per batch: batchStride=8 elements (>= nnz, leaving a gap of 4 elements)
    const int64_t rows = 4;
    const int64_t cols = 4;
    const int64_t nnz = 4;
    const int batchCount = 3;
    const int64_t batchStride = 8;
    const int64_t totalNnz = batchStride * batchCount;

    std::vector<int32_t> hRowInd(totalNnz);
    std::vector<int32_t> hColInd(totalNnz);
    std::vector<float> hValues(totalNnz);
    for (int b = 0; b < batchCount; b++) {
        for (int64_t i = 0; i < nnz; i++) {
            hRowInd[b * batchStride + i] = static_cast<int32_t>(i % rows);
            hColInd[b * batchStride + i] = static_cast<int32_t>((i + b) % cols);
            hValues[b * batchStride + i] = 1.0f * (b + 1);
        }
    }

    // 2. Copy to Device
    DevicePtr dRowInd(nullptr, aclrtFree);
    DevicePtr dColInd(nullptr, aclrtFree);
    DevicePtr dValues(nullptr, aclrtFree);
    aclRet = AllocAndCopyDevice(dRowInd, hRowInd.data(), totalNnz * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dColInd, hColInd.data(), totalNnz * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dValues, hValues.data(), totalNnz * sizeof(float));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 3. Create the COO descriptor and set the strided batch
    aclsparseSpMatDescr_t matDescr = nullptr;
    auto sparseRet = aclsparseCreateCoo(&matDescr, rows, cols, nnz,
        dRowInd.get(), dColInd.get(), dValues.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCreateCoo failed: %d\n", sparseRet); return sparseRet);

    sparseRet = aclsparseCooSetStridedBatch(matDescr, batchCount, batchStride);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCooSetStridedBatch failed: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);

    // 4. Read back the batch count for verification
    int outBatchCount = 0;
    sparseRet = aclsparseSpMatGetStridedBatch(matDescr, &outBatchCount);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseSpMatGetStridedBatch failed: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);
    CHECK_RET(outBatchCount == batchCount,
        LOG_PRINT("batchCount mismatch: %d != %d\n", outBatchCount, batchCount);
        aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    // 5. Broadcast mode: batchStride = 0 means all batches share the same group of arrays (aligned with the cuSPARSE official sample)
    sparseRet = aclsparseCooSetStridedBatch(matDescr, batchCount, 0);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("broadcast aclsparseCooSetStridedBatch failed: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);

    LOG_PRINT("aclsparseCooSetStridedBatch / aclsparseSpMatGetStridedBatch succeeded.\n");
    LOG_PRINT("batchCount read back: %d\n", outBatchCount);

    // 6. Destroy the descriptor
    aclsparseDestroySpMat(matDescr);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return 0;
}
```

The expected output is as follows:

```
aclsparseCooSetStridedBatch / aclsparseSpMatGetStridedBatch succeeded.
batchCount read back: 3
```

## Companion operator description

This operator and the companion operators (Set/Get loop) are both built on the same `libops_sparse`. The test binary has embedded the companion operator implementations and supports independent build-and-test of a single operator:

```bash
bash build.sh --ops=coo_set_strided_batch --run            # Single operator: Set
bash build.sh --ops=spmat_get_strided_batch --run          # Single operator: Get
bash build.sh --ops=coo_set_strided_batch,spmat_get_strided_batch --run  # Paired (recommended by default)
```
