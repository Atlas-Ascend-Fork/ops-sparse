# CscGet Operator

## Operator Overview

The csc_get operator reads back all fields from a sparse matrix descriptor in CSC (Compressed Sparse Column) format. The operator corresponds to the cuSPARSE `cusparseCreateCsc` / `cusparseCscGet` / `cusparseCreateConstCsc` / `cusparseConstCscGet` APIs and belongs to the SparseAccessor (descriptor accessor) class of interfaces.

CscGet is a **pure host accessor**: the descriptor construction and field reading are both completed on the host side, **without launching NPU kernels, without involving stream synchronization, and without GPU computation**. `aclsparseCreateCsc` stores the device pointers to the column offsets, row indices, and values passed in by the caller in the descriptor, together with the dimensions, index types, index base, and value type. `aclsparseCscGet` reads these fields back from the descriptor as they are, and the device pointers read back are identical to the pointers passed in at Create time (the accessor does not copy or move device data). The semantics are fully aligned with cuSPARSE to enable seamless migration for cuSPARSE users.

The CSC format describes a sparse matrix with three arrays: the column offsets `cscColOffsets`, the row indices `cscRowInd`, and the non-zero values `cscValues`. Here `cscColOffsets` has length `cols + 1` (different from the `rows + 1` of CSR), and both `cscRowInd` and `cscValues` have length `nnz`. CSC has **two independent index types**: `cscColOffsetsType` constrains the column offset array, and `cscRowIndType` constrains the row index array; the two can each choose `ACL_SPARSE_INDEX_32I` or `ACL_SPARSE_INDEX_64I`.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseCreateCsc | Creates a CSC-format sparse matrix descriptor and stores the dimensions and device pointers |
| aclsparseCreateConstCsc | Creates a read-only (const) CSC-format sparse matrix descriptor |
| aclsparseCscGet | Reads back all fields (dimensions / device pointers / index types / index base / value type) from a CSC descriptor |
| aclsparseConstCscGet | Reads back all fields from a read-only (const) CSC descriptor |

## Operator Execution Interfaces

### aclsparseCreateCsc

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCreateCsc(aclsparseSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    void *cscColOffsets, void *cscRowInd, void *cscValues, aclsparseIndexType_t cscColOffsetsType,
    aclsparseIndexType_t cscRowIndType, aclsparseIndexBase_t idxBase, aclDataType valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseSpMatDescr_t* | CSC sparse matrix descriptor (output handle); no initialization is required before the call | Host |
| rows | Input | int64_t | Number of matrix rows, rows >= 0 | Host |
| cols | Input | int64_t | Number of matrix columns, cols >= 0 | Host |
| nnz | Input | int64_t | Number of non-zero elements, nnz >= 0 | Host |
| cscColOffsets | Input | void* | CSC column offset array with length cols+1 | Device |
| cscRowInd | Input | void* | CSC row index array with length nnz | Device |
| cscValues | Input | void* | CSC non-zero value array with length nnz | Device |
| cscColOffsetsType | Input | aclsparseIndexType_t | Data type of the column offset array | Host |
| cscRowIndType | Input | aclsparseIndexType_t | Data type of the row index array | Host |
| idxBase | Input | aclsparseIndexBase_t | Index base value (ACL_SPARSE_INDEX_BASE_ZERO / ACL_SPARSE_INDEX_BASE_ONE) | Host |
| valueType | Input | aclDataType | Data type of non-zero values | Host |

#### Constraints

- rows >= 0, cols >= 0, and nnz >= 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- spMatDescr (output handle) cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- idxBase supports only `ACL_SPARSE_INDEX_BASE_ZERO` / `ACL_SPARSE_INDEX_BASE_ONE`; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- valueType must be in the supported data type whitelist (FLOAT, FLOAT16, DOUBLE, INT8/16/32/64, UINT8/16/32/64, BF16, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1, COMPLEX64, COMPLEX128); otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When the idxBase or valueType validation fails, `*spMatDescr` keeps its original value and is not overwritten with a half-finished handle
- cscColOffsetsType and cscRowIndType are **two independent index types**, each supporting `ACL_SPARSE_INDEX_32I` and `ACL_SPARSE_INDEX_64I` (all four combinations are accepted); an illegal index type returns `ACL_SPARSE_STATUS_INVALID_VALUE`
- cscColOffsets / cscRowInd / cscValues can be nullptr (deferred binding semantics), and you can re-bind them through `aclsparseCscSetPointers` before use
- When cscColOffsets / cscRowInd / cscValues are passed in as non-null, they must be aligned to the size of the data type specified by cscColOffsetsType / cscRowIndType / valueType respectively (for example, `ACL_SPARSE_INDEX_32I` / `ACL_FLOAT` require 4-byte alignment, `ACL_SPARSE_INDEX_64I` requires 8-byte alignment, and `ACL_FLOAT16` requires 2-byte alignment). This requirement targets the computation interfaces that consume the descriptor later; the accessor interfaces of this operator only store and fetch the pointers themselves and do not dereference device data
- aclsparseCreateCsc is a pure host operation that launches no NPU kernel and involves no stream synchronization
- The descriptor constructed by the const variant (aclsparseCreateConstCsc) can be passed only to interfaces that accept const parameters; for destruction, uniformly use `aclsparseDestroySpMat` (it accepts the const variant, and both const and non-const descriptors can be destroyed)

---

### aclsparseCreateConstCsc

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCreateConstCsc(aclsparseConstSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols,
    int64_t nnz, const void *cscColOffsets, const void *cscRowInd, const void *cscValues,
    aclsparseIndexType_t cscColOffsetsType, aclsparseIndexType_t cscRowIndType,
    aclsparseIndexBase_t idxBase, aclDataType valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseConstSpMatDescr_t* | Read-only (const) CSC sparse matrix descriptor (output handle) | Host |
| rows | Input | int64_t | Number of matrix rows, rows >= 0 | Host |
| cols | Input | int64_t | Number of matrix columns, cols >= 0 | Host |
| nnz | Input | int64_t | Number of non-zero elements, nnz >= 0 | Host |
| cscColOffsets | Input | const void* | CSC column offset array with length cols+1 | Device |
| cscRowInd | Input | const void* | CSC row index array with length nnz | Device |
| cscValues | Input | const void* | CSC non-zero value array with length nnz | Device |
| cscColOffsetsType | Input | aclsparseIndexType_t | Data type of the column offset array | Host |
| cscRowIndType | Input | aclsparseIndexType_t | Data type of the row index array | Host |
| idxBase | Input | aclsparseIndexBase_t | Index base value | Host |
| valueType | Input | aclDataType | Data type of non-zero values | Host |

#### Constraints

- Constraints are the same as those of aclsparseCreateCsc (rows / cols / nnz are non-negative, spMatDescr is not nullptr, index types are legal, idxBase is only 0/1, and valueType is in the whitelist; when validation fails, `*spMatDescr` keeps its original value)
- The constructed descriptor is a const variant and can be passed only to interfaces that accept const parameters (such as `aclsparseConstCscGet`); for destruction, uniformly use `aclsparseDestroySpMat`
- Index type support is the same as that of aclsparseCreateCsc (`ACL_SPARSE_INDEX_32I` and `ACL_SPARSE_INDEX_64I` and their four combinations are all accepted)
- The remaining constraints are the same as those of aclsparseCreateCsc

---

### aclsparseCscGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCscGet(aclsparseSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols, int64_t *nnz,
    void **cscColOffsets, void **cscRowInd, void **cscValues, aclsparseIndexType_t *cscColOffsetsType,
    aclsparseIndexType_t *cscRowIndType, aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseSpMatDescr_t | CSC sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| nnz | Output | int64_t* | Number of non-zero elements | Host |
| cscColOffsets | Output | void** | Pointer to the column offset array (identical to the device pointer passed in at Create) | Device |
| cscRowInd | Output | void** | Pointer to the row index array (identical to the device pointer passed in at Create) | Device |
| cscValues | Output | void** | Pointer to the non-zero value array (identical to the device pointer passed in at Create) | Device |
| cscColOffsetsType | Output | aclsparseIndexType_t* | Data type of the column offset array | Host |
| cscRowIndType | Output | aclsparseIndexType_t* | Data type of the row index array | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- spMatDescr (input descriptor handle) cannot be nullptr: a null handle pointer is regarded as an illegal input and `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When spMatDescr is not a sparse matrix descriptor (a wrong-type descriptor handle is passed in by mistake, such as a dense vector/dense matrix descriptor), `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- spMatDescr must be a CSC-format descriptor created by `aclsparseCreateCsc`; a descriptor of another format (CSR / COO / SLICED_ELL and so on) returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`
- Any OUT pointer can be nullptr, in which case only the requested fields are returned (the corresponding fields are not written back), consistent with the wording of `aclsparseSpMatGetSize` / `aclsparseCooGet`
- aclsparseCscGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

---

### aclsparseConstCscGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseConstCscGet(aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *nnz, const void **cscColOffsets, const void **cscRowInd, const void **cscValues,
    aclsparseIndexType_t *cscColOffsetsType, aclsparseIndexType_t *cscRowIndType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseConstSpMatDescr_t | Read-only (const) CSC sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| nnz | Output | int64_t* | Number of non-zero elements | Host |
| cscColOffsets | Output | const void** | Pointer to the column offset array | Device |
| cscRowInd | Output | const void** | Pointer to the row index array | Device |
| cscValues | Output | const void** | Pointer to the non-zero value array | Device |
| cscColOffsetsType | Output | aclsparseIndexType_t* | Data type of the column offset array | Host |
| cscRowIndType | Output | aclsparseIndexType_t* | Data type of the row index array | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- Constraints are the same as those of aclsparseCscGet (spMatDescr is not nullptr and must be a sparse matrix descriptor handle; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned; a non-CSC format returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`)
- Any OUT pointer can be nullptr, in which case only the requested fields are returned
- aclsparseConstCscGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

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

int aclsparseCscGetTest(AclContext &ctx)
{
    (void)ctx.Stream();  // the accessor does not use handle / stream; this is only a placeholder

    // 1. Prepare Host-side CSC data: a 3x3 matrix with 3 non-zero elements (compressed by column)
    //    [1.0  0.0  0.0]
    //    [0.0  0.0  2.0]
    //    [0.0  3.0  0.0]
    //    Column 0 contains (0,0)=1.0, column 1 contains (2,1)=3.0, and column 2 contains (1,2)=2.0
    int64_t rows = 3;
    int64_t cols = 3;
    int64_t nnz = 3;

    std::vector<int32_t> hCscColOffsets = {0, 1, 2, 3};   // length cols+1 = 4
    std::vector<int32_t> hCscRowInd = {0, 2, 1};          // length nnz = 3
    std::vector<float> hCscValues = {1.0f, 3.0f, 2.0f};   // length nnz = 3

    // 2. Copy colOffsets/rowInd/values to Device
    DevicePtr dCscColOffsets(nullptr, aclrtFree);
    DevicePtr dCscRowInd(nullptr, aclrtFree);
    DevicePtr dCscValues(nullptr, aclrtFree);
    auto aclRet = AllocAndCopyDevice(dCscColOffsets, hCscColOffsets.data(), (cols + 1) * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dCscRowInd, hCscRowInd.data(), nnz * sizeof(int32_t));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = AllocAndCopyDevice(dCscValues, hCscValues.data(), nnz * sizeof(float));
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 3. aclsparseCreateCsc: stores the dimensions and device pointers in the descriptor
    aclsparseSpMatDescr_t matDescr = nullptr;
    auto sparseRet = aclsparseCreateCsc(&matDescr, rows, cols, nnz,
        dCscColOffsets.get(), dCscRowInd.get(), dCscValues.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCreateCsc failed: %d\n", sparseRet); return sparseRet);

    // 4. aclsparseCscGet: reads back all fields of the descriptor
    int64_t outRows = 0, outCols = 0, outNnz = 0;
    void *outColOffsets = nullptr, *outRowInd = nullptr, *outValues = nullptr;
    aclsparseIndexType_t outColOffsetsType{};
    aclsparseIndexType_t outRowIndType{};
    aclsparseIndexBase_t outIdxBase{};
    aclDataType outValueType{};
    sparseRet = aclsparseCscGet(matDescr, &outRows, &outCols, &outNnz,
        &outColOffsets, &outRowInd, &outValues, &outColOffsetsType, &outRowIndType, &outIdxBase, &outValueType);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCscGet failed: %d\n", sparseRet); aclsparseDestroySpMat(matDescr); return sparseRet);

    // 5. Accessor semantics assertion: the fields read back are consistent with those passed in at Create
    CHECK_RET(outRows == rows && outCols == cols && outNnz == nnz,
        LOG_PRINT("size mismatch: rows=%lld/%lld cols=%lld/%lld nnz=%lld/%lld\n",
            static_cast<long long>(outRows), static_cast<long long>(rows),
            static_cast<long long>(outCols), static_cast<long long>(cols),
            static_cast<long long>(outNnz), static_cast<long long>(nnz));
        aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    CHECK_RET(outColOffsetsType == ACL_SPARSE_INDEX_32I && outRowIndType == ACL_SPARSE_INDEX_32I &&
              outIdxBase == ACL_SPARSE_INDEX_BASE_ZERO && outValueType == ACL_FLOAT,
        LOG_PRINT("attr mismatch\n"); aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    // The device pointers read back should be identical to those passed in at Create (the accessor does not copy device data)
    CHECK_RET(outColOffsets == dCscColOffsets.get() && outRowInd == dCscRowInd.get() &&
              outValues == dCscValues.get(),
        LOG_PRINT("device pointer mismatch\n"); aclsparseDestroySpMat(matDescr);
        return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    LOG_PRINT("aclsparseCreateCsc / aclsparseCscGet succeeded.\n");
    LOG_PRINT("read back: rows=%lld, cols=%lld, nnz=%lld\n",
        static_cast<long long>(outRows), static_cast<long long>(outCols), static_cast<long long>(outNnz));
    LOG_PRINT("  attrs match: colOffsetsType=ACL_SPARSE_INDEX_32I, rowIndType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT\n");
    LOG_PRINT("  devPtr match: colOffsets=%d, rowInd=%d, val=%d\n",
        outColOffsets == dCscColOffsets.get() ? 1 : 0,
        outRowInd == dCscRowInd.get() ? 1 : 0,
        outValues == dCscValues.get() ? 1 : 0);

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

    ret = aclsparseCscGetTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCscGetTest failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
aclsparseCreateCsc / aclsparseCscGet succeeded.
read back: rows=3, cols=3, nnz=3
  attrs match: colOffsetsType=ACL_SPARSE_INDEX_32I, rowIndType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT
  devPtr match: colOffsets=1, rowInd=1, val=1
aclsparseDestroySpMat done.
```
