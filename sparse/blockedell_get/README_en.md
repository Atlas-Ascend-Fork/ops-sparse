# BlockedEllGet Operator

## Operator Overview

The blockedell_get operator reads back all fields from a sparse matrix descriptor in Blocked-ELL (Blocked Ellpack) format. The operator corresponds to the cuSPARSE `cusparseCreateBlockedEll` / `cusparseBlockedEllGet` / `cusparseConstBlockedEllGet` APIs and belongs to the SparseAccessor (descriptor accessor) class of interfaces.

BlockedEllGet is a **pure host accessor**: the descriptor construction and field reading are both completed on the host side, **without launching NPU kernels, without involving stream synchronization, and without GPU computation**. `aclsparseCreateBlockedEll` stores the device pointers to the column block indices and values passed in by the caller in the descriptor, together with the dimensions, block size, index type, index base, and value type. `aclsparseBlockedEllGet` reads these fields back from the descriptor as they are, and the device pointers read back are the pointers **currently bound** to the descriptor (initially the values passed in at Create time; after values are re-bound through `aclsparseSpMatSetValues`, Get reads back the new pointer, consistent with the semantics of cuSPARSE `cusparseSpMatSetValues` + Get; the accessor does not copy or move device data). The interface semantics are aligned with cuSPARSE to facilitate migration for cuSPARSE users (see the format description below for the `ellValue` physical layout difference).

The Blocked-ELL format describes a sparse matrix in units of fixed-size `ellBlockSize × ellBlockSize` blocks. Denote `b = ellBlockSize`; the block grid consists of `ceil(rows/b)` block rows × `ceil(ellCols/b)` column block slots:

- `ellColInd` is the column block index array, arranged in block-grid row-major order (`task = block row number * ceil(ellCols/b) + slot number`, one-to-one corresponding to the task of `ellValue`), with length `ceil(rows/b) * ceil(ellCols/b)`. Values range from `[idxBase, ceil(cols/b)-1+idxBase]`, and an empty slot is denoted by `-1`;
- `ellValue` is the value array, stored consecutively by task, and each task occupies consecutive `b × b` scalars (one complete block) in **column-major order within a block**: `valuePos = task * b^2 + innerCol * b + innerRow` (`innerRow` / `innerCol` are the row / column offsets within a block). The total array capacity is `ceil(rows/b) * ceil(ellCols/b) * b^2`, and positions in the trailing block that are fewer than `b × b` are padded with zeros (the total capacity equals `rows * ellCols` only when both rows and ellCols are integer-divisible by b).

Note: the physical layout of `ellValue` in aclsparse differs from that in cuSPARSE — in cuSPARSE, `ellValue` is stored in strided row-major order over `rows × ellCols` with row-major order within blocks; aclsparse stores **consecutive blocks** in **column-major order within blocks** (consistent with the BELL layout consumed / produced by the DenseToSparse operator in this repository, see the densetosparse operator). The slot order of `ellColInd` is the same in both; when migrating BELL data from cuSPARSE, you need to rearrange `ellValue` according to the preceding formulas.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseCreateBlockedEll | Creates a sparse matrix descriptor in Blocked-ELL format and stores the dimensions and device pointers |
| aclsparseBlockedEllGet | Reads back all fields (dimensions / block size / device pointers / index type / index base / value type) from a Blocked-ELL descriptor |
| aclsparseConstBlockedEllGet | Reads back all fields from a read-only (const) Blocked-ELL descriptor |

## Operator Execution Interfaces

### aclsparseCreateBlockedEll

#### Product support

`aclsparseCreateBlockedEll` is an architecture-independent pure host interface (the implementation resides in the common layer and is built with libops_sparse on all platforms):

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Supported (a BELL descriptor can serve as the BELL input of DenseToSparse, see the densetosparse operator)
- Atlas A2 products: Supported (same as above)

> Note: the two accessors `aclsparseBlockedEllGet` / `aclsparseConstBlockedEllGet` provide only the arch35 (Ascend 950PR&950DT products) implementation, and the builds for Atlas A2 products and Atlas A3 products do not contain their symbols — on these products you can create and use BELL descriptors but cannot read fields back through the Get interfaces (see the support matrices in the following two sections).

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCreateBlockedEll(
    aclsparseSpMatDescr_t *descr, int64_t rows, int64_t cols,
    int64_t ellBlockSize, int64_t ellCols, void *ellColInd, void *ellValue,
    aclsparseIndexType_t indexType, aclsparseIndexBase_t indexBase,
    aclDataType valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| descr | Input/Output | aclsparseSpMatDescr_t* | Blocked-ELL sparse matrix descriptor (output handle); no initialization is required before the call | Host |
| rows | Input | int64_t | Number of matrix rows, rows >= 0 | Host |
| cols | Input | int64_t | Number of matrix columns, cols >= 0 | Host |
| ellBlockSize | Input | int64_t | ELL block size (side length of the square block), ellBlockSize > 0 | Host |
| ellCols | Input | int64_t | Actual number of columns in Blocked-ELL format (number of columns of ellValue), ellCols >= 0 | Host |
| ellColInd | Input | void* | Column block index array with length ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) | Device |
| ellValue | Input | void* | Non-zero value array. The b×b blocks are stored consecutively in block-grid row-major order (column-major within blocks), with total capacity ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) * ellBlockSize^2 | Device |
| indexType | Input | aclsparseIndexType_t | Data type of ellColInd | Host |
| indexBase | Input | aclsparseIndexBase_t | Index base value (ACL_SPARSE_INDEX_BASE_ZERO / ACL_SPARSE_INDEX_BASE_ONE) | Host |
| valueType | Input | aclDataType | Data type of non-zero values | Host |

#### Constraints

- rows >= 0, cols >= 0, ellBlockSize > 0, and ellCols >= 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- descr (output handle) cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- indexType supports only `ACL_SPARSE_INDEX_32I` and `ACL_SPARSE_INDEX_64I` (the accessor layer performs no NPU computation, consistent with cuSPARSE)
- The upper bound of block slots of ellCols is `ceil(cols/ellBlockSize)`, and exceeding it returns `ACL_SPARSE_STATUS_INVALID_VALUE`. When a trailing column block exists, ellCols can exceed cols (the trailing block slots exist and are filled with zeros)
- The capacity is computed as the padded block grid `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) * ellBlockSize^2`; an int64 overflow returns `ACL_SPARSE_STATUS_INVALID_VALUE`
- When the index array / value array is non-empty (capacity > 0), the corresponding pointer cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- aclsparseCreateBlockedEll is a pure host operation that launches no NPU kernel and involves no stream synchronization

---

### aclsparseBlockedEllGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseBlockedEllGet(
    aclsparseSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *ellBlockSize, int64_t *ellCols, void **ellColInd, void **ellValue,
    aclsparseIndexType_t *ellIdxType, aclsparseIndexBase_t *idxBase,
    aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseSpMatDescr_t | Blocked-ELL sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| ellBlockSize | Output | int64_t* | ELL block size | Host |
| ellCols | Output | int64_t* | Actual number of columns in Blocked-ELL format | Host |
| ellColInd | Output | void** | Pointer to the column block index array (the device pointer currently bound to the descriptor, initially the value passed in at Create) | Device |
| ellValue | Output | void** | Pointer to the non-zero value array (the device pointer currently bound to the descriptor, initially the value passed in at Create; after re-binding through aclsparseSpMatSetValues, the new pointer is read back, consistent with the cuSPARSE semantics) | Device |
| ellIdxType | Output | aclsparseIndexType_t* | Data type of ellColInd | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- spMatDescr cannot be nullptr and its signature must be valid (a wrong-type handle returns `ACL_SPARSE_STATUS_INVALID_VALUE`)
- A descriptor that is not in Blocked-ELL format returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`
- Any OUT pointer can be nullptr, in which case only the requested fields are returned (the corresponding fields are not written back), consistent with the wording of `aclsparseSpMatGetSize` / `aclsparseCooGet`
- aclsparseBlockedEllGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

---

### aclsparseConstBlockedEllGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseConstBlockedEllGet(
    aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *ellBlockSize, int64_t *ellCols, const void **ellColInd,
    const void **ellValue, aclsparseIndexType_t *ellIdxType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseConstSpMatDescr_t | Read-only (const) Blocked-ELL sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| ellBlockSize | Output | int64_t* | ELL block size | Host |
| ellCols | Output | int64_t* | Actual number of columns in Blocked-ELL format | Host |
| ellColInd | Output | const void** | Pointer to the column block index array | Device |
| ellValue | Output | const void** | Pointer to the non-zero value array | Device |
| ellIdxType | Output | aclsparseIndexType_t* | Data type of ellColInd | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- Constraints are the same as those of aclsparseBlockedEllGet (spMatDescr cannot be nullptr and its signature must be valid; a non-Blocked-ELL format returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`)
- Any OUT pointer can be nullptr, in which case only the requested fields are returned
- aclsparseConstBlockedEllGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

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

int aclsparseBlockedEllGetTest(AclContext &ctx)
{
    (void)ctx.Stream();  // the accessor does not use handle / stream; this is only a placeholder

    // 1. Prepare Host-side Blocked-ELL data: a 4x4 matrix blocked with bs=2, two non-empty column blocks
    //    [1 2 | 0 0]
    //    [3 4 | 0 0]
    //    [-----|----]
    //    [0 0 | 5 6]
    //    [0 0 | 7 8]
    //    The non-zero block of block row 0 is in column block 0 ([1 2; 3 4]), and the non-zero block of block row 1 is in column block 1 ([5 6; 7 8])
    int64_t rows = 4;
    int64_t cols = 4;
    int64_t ellBlockSize = 2;
    int64_t ellCols = 4;
    // Number of block rows ceil(4/2)=2, number of slots per block row ceil(4/2)=2, number of indices = 2*2 = 4
    // ellColInd is in block-grid row-major order (task = block row number*slot count + slot number):
    //   task0=(block row 0, slot 0)->column block 0; task1=(block row 0, slot 1)->empty(-1);
    //   task2=(block row 1, slot 0)->empty(-1); task3=(block row 1, slot 1)->column block 1
    std::vector<int32_t> hEllColInd = {0, -1, -1, 1};
    // ellValue stores 2x2 blocks consecutively by task in column-major order within blocks (valuePos = task*4 + innerCol*2 + innerRow):
    //   task0 ([1 2; 3 4]) in column-major order within the block = {1,3, 2,4}; task1 / task2 empty blocks are padded with zeros;
    //   task3 ([5 6; 7 8]) in column-major order within the block = {5,7, 6,8}
    std::vector<float> hEllValue = {1.0f, 3.0f, 2.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                    0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 7.0f, 6.0f, 8.0f};

    // 2. Copy ellColInd / ellValue to Device
    DevicePtr dEllColInd(nullptr, aclrtFree);
    DevicePtr dEllValue(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dEllColInd, hEllColInd.data(), hEllColInd.size() * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dEllValue, hEllValue.data(), hEllValue.size() * sizeof(float));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 3. aclsparseCreateBlockedEll: stores the dimensions and device pointers in the descriptor
    aclsparseSpMatDescr_t matDescr = nullptr;
    auto sparseRet = aclsparseCreateBlockedEll(&matDescr, rows, cols, ellBlockSize, ellCols,
        dEllColInd.get(), dEllValue.get(), ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCreateBlockedEll failed: %d\n", sparseRet); return sparseRet);

    // 4. aclsparseBlockedEllGet: reads back all fields of the descriptor
    int64_t outRows = 0, outCols = 0, outBlockSize = 0, outEllCols = 0;
    void *outColInd = nullptr;
    void *outValue = nullptr;
    aclsparseIndexType_t outIdxType{};
    aclsparseIndexBase_t outIdxBase{};
    aclDataType outValueType{};
    sparseRet = aclsparseBlockedEllGet(matDescr, &outRows, &outCols, &outBlockSize, &outEllCols,
        &outColInd, &outValue, &outIdxType, &outIdxBase, &outValueType);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseBlockedEllGet failed: %d\n", sparseRet); aclsparseDestroySpMat(matDescr); return sparseRet);

    // 5. Accessor semantics assertion: the fields read back are consistent with those passed in at Create
    CHECK_RET(outRows == rows && outCols == cols && outBlockSize == ellBlockSize &&
              outEllCols == ellCols,
        LOG_PRINT("size mismatch: rows=%lld/%lld cols=%lld/%lld bs=%lld/%lld ellCols=%lld/%lld\n",
            static_cast<long long>(outRows), static_cast<long long>(rows),
            static_cast<long long>(outCols), static_cast<long long>(cols),
            static_cast<long long>(outBlockSize), static_cast<long long>(ellBlockSize),
            static_cast<long long>(outEllCols), static_cast<long long>(ellCols));
        aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    CHECK_RET(outIdxType == ACL_SPARSE_INDEX_32I && outIdxBase == ACL_SPARSE_INDEX_BASE_ZERO &&
              outValueType == ACL_FLOAT,
        LOG_PRINT("attr mismatch\n"); aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    // The device pointers read back should be the pointers currently bound to the descriptor (this example performs no SetValues re-binding, that is, the values passed in at Create; the accessor does not copy device data)
    CHECK_RET(outColInd == dEllColInd.get() && outValue == dEllValue.get(),
        LOG_PRINT("device pointer mismatch\n"); aclsparseDestroySpMat(matDescr);
        return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    LOG_PRINT("aclsparseCreateBlockedEll / aclsparseBlockedEllGet succeeded.\n");
    LOG_PRINT("read back: rows=%lld, cols=%lld, ellBlockSize=%lld, ellCols=%lld\n",
        static_cast<long long>(outRows), static_cast<long long>(outCols),
        static_cast<long long>(outBlockSize), static_cast<long long>(outEllCols));
    LOG_PRINT("  attrs match: idxType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT\n");
    LOG_PRINT("  devPtr match: colInd=%d, val=%d\n",
        outColInd == dEllColInd.get() ? 1 : 0,
        outValue == dEllValue.get() ? 1 : 0);

    // 6. Destroy the descriptor (uniformly use aclsparseDestroySpMat)
    aclsparseDestroySpMat(matDescr);
    LOG_PRINT("aclsparseDestroySpMat done.\n");

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseBlockedEllGetTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseBlockedEllGetTest failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
aclsparseCreateBlockedEll / aclsparseBlockedEllGet succeeded.
read back: rows=4, cols=4, ellBlockSize=2, ellCols=4
  attrs match: idxType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT
  devPtr match: colInd=1, val=1
aclsparseDestroySpMat done.
```
