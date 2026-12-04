# CsrSetStridedBatch Operator

## Operator Overview

The csr_set_strided_batch operator sets the strided batch attribute of a sparse matrix descriptor in CSR (Compressed Sparse Row) format. The operator corresponds to the cuSPARSE `cusparseCsrSetStridedBatch` API and belongs to the SparseAccessor (descriptor accessor) class of interfaces. The read-back of the batch count is provided by the generic operator `aclsparseSpMatGetStridedBatch` (sparse/spmat_get_strided_batch/, applicable to all sparse formats).

CsrSetStridedBatch is a **pure host accessor**: writes of the batch attribute are all completed on the host side, **without launching NPU kernels, without involving stream synchronization, and without NPU computation**. `aclsparseCsrSetStridedBatch` writes the number of batched matrices and the address interval of the CSR arrays between adjacent batches into the descriptor so that it can express a batched sparse matrix. The interface signature is parameter-by-parameter identical to cuSPARSE to facilitate migration for cuSPARSE users.

Both strides are counted in **number of elements**, and a value of 0 denotes **broadcasting** (all batches share the corresponding array, aligned with the 0=broadcast convention of the cuSPARSE official sample and the `aclsparseBsrSetStridedBatch` / `aclsparseCooSetStridedBatch` of this repository):

- `offsetsBatchStride`: the address interval of the row offset array (`csrRowOffsets`, length `rows + 1`) between adjacent batches;
- `columnsValuesBatchStride`: the address interval of the column index array (`csrColInd`) and value array (`csrValues`, both with length `nnz`) between adjacent batches, shared by the two arrays (writing the shared descriptor fields `columnsBatchStride` and `valuesBatchStride` with the same value, so subsequent batch-consuming operators can read them from the same source as the split BSR fields).

When a newly created descriptor has not called SetStridedBatch, `batchCount = 1` and both strides are 0 by default, that is, a single matrix with batch semantics not enabled.

> **Important: computation interfaces of the current version do not yet consume the batch attribute**. After `batchCount` and the two strides are written into the descriptor, computation interfaces such as SpMM / SpMV still compute with the single-matrix layout, and GetBufferSize does not inflate by batch; batch computation (such as the `C_i = A_i · B_i` batched SpMM / SDDMM patterns of cuSPARSE) awaits the delivery of consuming operators. Users migrating following the cuSPARSE official sample pattern (calling batch computation directly after Set) should pay attention to this difference.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseCsrSetStridedBatch | Sets the number of batched matrices and the element interval of the CSR arrays between adjacent batches of a CSR descriptor |

> **Implementation location note**: the implementation resides in `sparse/csr_set_strided_batch/arch35/csr_set_strided_batch_host.cpp` (consistent with the delivery mode of descriptor operators such as coo_set_strided_batch); the definition of the shared descriptor batch fields resides in `sparse/common/aclsparse_descr_internal.h`. Tests reside in `test/csr_set_strided_batch/`.

## Operator Execution Interfaces

### aclsparseCsrSetStridedBatch

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCsrSetStridedBatch(aclsparseSpMatDescr_t spMatDescr,
    int batchCount, int64_t offsetsBatchStride, int64_t columnsValuesBatchStride);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseSpMatDescr_t | CSR sparse matrix descriptor (must be created by aclsparseCreateCsr; its batchCount / offsetsBatchStride / columnsBatchStride / valuesBatchStride fields are written) | Host |
| batchCount | Input | int | Batch count, in the range 1..65535 | Host |
| offsetsBatchStride | Input | int64_t | Element offset of the row offset array between adjacent batches; valid values are 0 (broadcast) or >= rows + 1 | Host |
| columnsValuesBatchStride | Input | int64_t | Element offset of the column index/value arrays between adjacent batches; valid values are 0 (broadcast) or >= nnz | Host |

#### Constraints

- spMatDescr cannot be nullptr and its signature must be valid (a wrong-type handle returns `ACL_SPARSE_STATUS_INVALID_VALUE`)
- The descriptor must be in CSR format; otherwise `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` is returned
- batchCount outside [1, 65535] returns `ACL_SPARSE_STATUS_INVALID_VALUE` (batchCount is a field shared by all formats, the upper bound is a repository-wide invariant, consistent with the BSR/COO/DnMat setters)
- Any stride being negative, or non-0 and smaller than the corresponding array length (offsets < rows+1, columnsValues < nnz, that is, overlapping data ranges of adjacent batches) returns `ACL_SPARSE_STATUS_INVALID_VALUE`; a stride of 0 denotes broadcasting (all batches share the corresponding array)
- An address range (batchCount-1)*stride+array length overflowing int64 returns `ACL_SPARSE_STATUS_INVALID_VALUE` (checked multiply-add protection, consistent with the BSR/COO/DnMat setters); when rows = INT64_MAX, the construction of the rows + 1 span overflowing also returns `ACL_SPARSE_STATUS_INVALID_VALUE` (checked addition protection, rows can reach INT64_MAX under deferred binding)
- When validation fails, the existing batch attributes of the descriptor are not overwritten
- When the batch metadata actually changes, the existing preprocessing caches of the descriptor (sddmm and so on) are invalidated, and the corresponding Preprocess must be executed again
- aclsparseCsrSetStridedBatch is a pure host operation that launches no NPU kernel and involves no stream synchronization
- Computation interfaces of the current version do not yet consume the batch attribute (see the important statement in the preceding operator overview)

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
        }                             \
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

int aclsparseCsrSetStridedBatchTest(AclContext &ctx)
{
    (void)ctx.Stream();  // the setter does not use handle / stream; this is only a placeholder

    // 1. Prepare Host-side CSR data: a single batch is a 3x3 matrix with 3 non-zero elements
    //    [1.0  0.0  0.0]
    //    [0.0  0.0  2.0]
    //    [0.0  3.0  0.0]
    int64_t rows = 3;
    int64_t cols = 3;
    int64_t nnz = 3;

    std::vector<int32_t> hCsrRowOffsets = {0, 1, 2, 3};
    std::vector<int32_t> hCsrColInd = {0, 2, 1};
    std::vector<float> hCsrValues = {1.0f, 2.0f, 3.0f};

    // 2. Copy rowOffsets/colInd/values to Device
    DevicePtr dCsrRowOffsets(nullptr, aclrtFree);
    DevicePtr dCsrColInd(nullptr, aclrtFree);
    DevicePtr dCsrValues(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dCsrRowOffsets, hCsrRowOffsets.data(), (rows + 1) * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dCsrColInd, hCsrColInd.data(), nnz * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dCsrValues, hCsrValues.data(), nnz * sizeof(float));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 3. aclsparseCreateCsr: creates a single-matrix CSR descriptor
    aclsparseSpMatDescr_t matDescr = nullptr;
    auto sparseRet = aclsparseCreateCsr(&matDescr, rows, cols, nnz,
        dCsrRowOffsets.get(), dCsrColInd.get(), dCsrValues.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCreateCsr failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 4. When a newly created descriptor has no batch semantics set, batchCount = 1 by default
    int defaultBatchCount = 0;
    sparseRet = aclsparseSpMatGetStridedBatch(matDescr, &defaultBatchCount);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseSpMatGetStridedBatch failed. ERROR: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);
    LOG_PRINT("default batchCount = %d\n", defaultBatchCount);

    // 5. aclsparseCsrSetStridedBatch: sets a batched matrix of 4 batches
    //    Row offset array interval = rows + 1 = 4 (number of elements), column index/value array interval = nnz = 3
    int batchCount = 4;
    int64_t offsetsBatchStride = rows + 1;        // = 4
    int64_t columnsValuesBatchStride = nnz;       // = 3
    sparseRet = aclsparseCsrSetStridedBatch(matDescr, batchCount,
        offsetsBatchStride, columnsValuesBatchStride);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCsrSetStridedBatch failed. ERROR: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);

    // 6. aclsparseSpMatGetStridedBatch: reads back the batch count and asserts
    int outBatchCount = 0;
    sparseRet = aclsparseSpMatGetStridedBatch(matDescr, &outBatchCount);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseSpMatGetStridedBatch failed. ERROR: %d\n", sparseRet);
        aclsparseDestroySpMat(matDescr); return sparseRet);
    CHECK_RET(outBatchCount == batchCount,
        LOG_PRINT("batchCount mismatch: %d / %d\n", outBatchCount, batchCount);
        aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    LOG_PRINT("aclsparseCsrSetStridedBatch succeeded.\n");
    // batchCount is the value read back by the getter; the two strides echo the Set input parameters (the public getter reads back only batchCount)
    LOG_PRINT("batchCount read back = %d (input strides: offsetsBatchStride=%lld, columnsValuesBatchStride=%lld)\n",
        outBatchCount, static_cast<long long>(offsetsBatchStride),
        static_cast<long long>(columnsValuesBatchStride));

    // 7. Destroy the descriptor
    aclsparseDestroySpMat(matDescr);
    LOG_PRINT("aclsparseDestroySpMat done.\n");

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCsrSetStridedBatchTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCsrSetStridedBatchTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
default batchCount = 1
aclsparseCsrSetStridedBatch succeeded.
batchCount read back = 4 (input strides: offsetsBatchStride=4, columnsValuesBatchStride=3)
aclsparseDestroySpMat done.
```

## Companion operator description

This operator and the companion operators (Set/Get loop) are both built on the same `libops_sparse`. The test binary has embedded the companion operator implementations and supports independent build-and-test of a single operator:

```bash
bash build.sh --ops=csr_set_strided_batch --run            # Single operator: Set
bash build.sh --ops=spmat_get_strided_batch --run          # Single operator: Get
bash build.sh --ops=csr_set_strided_batch,spmat_get_strided_batch --run  # Paired (recommended by default)
```
