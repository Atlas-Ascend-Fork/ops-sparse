# CsrGet Operator

## Operator Overview

The csr_get operator reads back all fields from a sparse matrix descriptor in CSR (Compressed Sparse Row) format. The operator corresponds to the cuSPARSE `cusparseCreateCsr` / `cusparseCsrGet` / `cusparseCreateConstCsr` / `cusparseConstCsrGet` APIs and belongs to the SparseAccessor (descriptor accessor) class of interfaces.

CsrGet is a **pure host accessor**: the descriptor construction and field reading are both completed on the host side, **without launching NPU kernels, without involving stream synchronization, and without GPU computation**. `aclsparseCreateCsr` stores the device pointers to the row offsets, column indices, and values passed in by the caller in the descriptor, together with the dimensions, the two index types, index base, and value type. `aclsparseCsrGet` reads these fields back from the descriptor as they are, and the device pointers read back are identical to the pointers passed in at Create time (the accessor does not copy or move device data). The semantics are fully aligned with cuSPARSE to enable seamless migration for cuSPARSE users.

The CSR format describes a sparse matrix with three arrays: the row offsets `csrRowOffsets` (length `rows + 1`, compressed by row to store the start position of non-zero elements in each row), the column indices `csrColInd` (length `nnz`), and the non-zero values `csrValues` (length `nnz`). The key difference from COO is that **the row offset index type (`csrRowOffsetsType`) and the column index type (`csrColIndType`) are two mutually independent parameters**, each taking `ACL_SPARSE_INDEX_32I` / `ACL_SPARSE_INDEX_64I` (all four combinations are legal); therefore, `aclsparseCsrGet` has two independent index type output parameters.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseCreateCsr | Creates a CSR-format sparse matrix descriptor and stores the dimensions and device pointers |
| aclsparseCreateConstCsr | Creates a read-only (const) CSR-format sparse matrix descriptor |
| aclsparseCsrGet | Reads back all fields (dimensions / device pointers / two index types / index base / value type) from a CSR descriptor |
| aclsparseConstCsrGet | Reads back all fields from a read-only (const) CSR descriptor |

## Operator Execution Interfaces

### aclsparseCreateCsr

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCreateCsr(aclsparseSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    void *csrRowOffsets, void *csrColInd, void *csrValues, aclsparseIndexType_t csrRowOffsetsType,
    aclsparseIndexType_t csrColIndType, aclsparseIndexBase_t idxBase, aclDataType valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseSpMatDescr_t* | CSR sparse matrix descriptor (output handle); no initialization is required before the call | Host |
| rows | Input | int64_t | Number of matrix rows, rows >= 0 | Host |
| cols | Input | int64_t | Number of matrix columns, cols >= 0 | Host |
| nnz | Input | int64_t | Number of non-zero elements, nnz >= 0 | Host |
| csrRowOffsets | Input | void* | CSR row offset array with length rows + 1 | Device |
| csrColInd | Input | void* | CSR column index array with length nnz | Device |
| csrValues | Input | void* | CSR non-zero value array with length nnz | Device |
| csrRowOffsetsType | Input | aclsparseIndexType_t | Data type of the row offset array; supports ACL_SPARSE_INDEX_32I / ACL_SPARSE_INDEX_64I | Host |
| csrColIndType | Input | aclsparseIndexType_t | Data type of the column index array; supports ACL_SPARSE_INDEX_32I / ACL_SPARSE_INDEX_64I and can be chosen independently of csrRowOffsetsType | Host |
| idxBase | Input | aclsparseIndexBase_t | Index base value (ACL_SPARSE_INDEX_BASE_ZERO / ACL_SPARSE_INDEX_BASE_ONE) | Host |
| valueType | Input | aclDataType | Data type of non-zero values | Host |

#### Constraints

- rows >= 0, cols >= 0, and nnz >= 0; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- spMatDescr (output handle) cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- csrRowOffsetsType and csrColIndType are **mutually independent**, each supporting only `ACL_SPARSE_INDEX_32I` and `ACL_SPARSE_INDEX_64I` (all four combinations are accepted), and other values return `ACL_SPARSE_STATUS_NOT_SUPPORTED`. Note: the accessor layer accepts all four combinations, consistent with cuSPARSE; but the CSR computation interfaces of this repository (the execute paths of SpMV / SpMM) currently support only 32I indices, and when computation interfaces are mixed in, the constraints of the computation interfaces prevail
- idxBase accepts only `ACL_SPARSE_INDEX_BASE_ZERO` / `ACL_SPARSE_INDEX_BASE_ONE`; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- valueType must be a sparse value type supported by the library (for example, ACL_FLOAT / ACL_FLOAT16 / ACL_DOUBLE / ACL_BF16 / the integer types and so on); otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- csrRowOffsets / csrColInd / csrValues can be nullptr (deferred binding: Create only records the pointers, and validity is deferred to validation when they are used by subsequent SetPointers / computation interfaces); in this case, the corresponding pointers read back by `aclsparseCsrGet` are nullptr
- aclsparseCreateCsr is a pure host operation that launches no NPU kernel and involves no stream synchronization
- The descriptor constructed by the const variant (aclsparseCreateConstCsr) can be passed only to interfaces that accept const parameters; for destruction, uniformly use `aclsparseDestroySpMat` (it accepts the const variant, and both const and non-const descriptors can be destroyed)

---

### aclsparseCreateConstCsr

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCreateConstCsr(aclsparseConstSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols,
    int64_t nnz, const void *csrRowOffsets, const void *csrColInd, const void *csrValues,
    aclsparseIndexType_t csrRowOffsetsType, aclsparseIndexType_t csrColIndType,
    aclsparseIndexBase_t idxBase, aclDataType valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input/Output | aclsparseConstSpMatDescr_t* | Read-only (const) CSR sparse matrix descriptor (output handle) | Host |
| rows | Input | int64_t | Number of matrix rows, rows >= 0 | Host |
| cols | Input | int64_t | Number of matrix columns, cols >= 0 | Host |
| nnz | Input | int64_t | Number of non-zero elements, nnz >= 0 | Host |
| csrRowOffsets | Input | const void* | CSR row offset array with length rows + 1 | Device |
| csrColInd | Input | const void* | CSR column index array with length nnz | Device |
| csrValues | Input | const void* | CSR non-zero value array with length nnz | Device |
| csrRowOffsetsType | Input | aclsparseIndexType_t | Data type of the row offset array | Host |
| csrColIndType | Input | aclsparseIndexType_t | Data type of the column index array (independent of csrRowOffsetsType) | Host |
| idxBase | Input | aclsparseIndexBase_t | Index base value | Host |
| valueType | Input | aclDataType | Data type of non-zero values | Host |

#### Constraints

- Constraints are the same as those of aclsparseCreateCsr (rows / cols / nnz are non-negative, spMatDescr is not nullptr, index types are each 32I / 64I, and idxBase and valueType are legal)
- The constructed descriptor is a const variant and can be passed only to interfaces that accept const parameters (such as `aclsparseConstCsrGet`); for destruction, uniformly use `aclsparseDestroySpMat`
- The remaining constraints are the same as those of aclsparseCreateCsr

---

### aclsparseCsrGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCsrGet(aclsparseSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *nnz, void **csrRowOffsets, void **csrColInd, void **csrValues,
    aclsparseIndexType_t *csrRowOffsetsType, aclsparseIndexType_t *csrColIndType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseSpMatDescr_t | CSR sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| nnz | Output | int64_t* | Number of non-zero elements | Host |
| csrRowOffsets | Output | void** | Pointer to the row offset array (identical to the device pointer passed in at Create, length rows + 1) | Device |
| csrColInd | Output | void** | Pointer to the column index array (identical to the device pointer passed in at Create, length nnz) | Device |
| csrValues | Output | void** | Pointer to the non-zero value array (identical to the device pointer passed in at Create, length nnz) | Device |
| csrRowOffsetsType | Output | aclsparseIndexType_t* | Data type of the row offset array | Host |
| csrColIndType | Output | aclsparseIndexType_t* | Data type of the column index array (read back independently of csrRowOffsetsType) | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- spMatDescr (input descriptor) cannot be nullptr; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When spMatDescr is not a sparse matrix descriptor (a wrong-type descriptor handle is passed in by mistake, such as a dense vector/dense matrix descriptor), `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- A descriptor not in CSR format (COO / CSC / BELL / SLICED_ELL and so on) returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`
- Any OUT pointer can be nullptr, in which case only the requested fields are returned (the corresponding fields are not written back), consistent with the wording of `aclsparseSpMatGetSize` / `aclsparseSpVecGet` / `aclsparseCooGet`
- csrRowOffsetsType and csrColIndType are two independent outputs that read back the csrRowOffsetsType and csrColIndType passed in at Create respectively (all four 32I/64I combinations can be read back correctly)
- The failure path does not modify any output parameter: a null handle or signature mismatch returns `ACL_SPARSE_STATUS_INVALID_VALUE`, and a non-CSR format returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`; both return before any field is written back, so the caller can safely reuse the output buffers after a failure. `aclsparseConstCsrGet` and `aclsparseCscGet` share the same read implementation with the same contract.
- aclsparseCsrGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

---

### aclsparseConstCsrGet

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseConstCsrGet(aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows,
    int64_t *cols, int64_t *nnz, const void **csrRowOffsets, const void **csrColInd,
    const void **csrValues, aclsparseIndexType_t *csrRowOffsetsType,
    aclsparseIndexType_t *csrColIndType, aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|---------|---------|------|---------|
| spMatDescr | Input | aclsparseConstSpMatDescr_t | Read-only (const) CSR sparse matrix descriptor | Host |
| rows | Output | int64_t* | Number of matrix rows | Host |
| cols | Output | int64_t* | Number of matrix columns | Host |
| nnz | Output | int64_t* | Number of non-zero elements | Host |
| csrRowOffsets | Output | const void** | Pointer to the row offset array (identical to the pointer passed in at Create) | Device |
| csrColInd | Output | const void** | Pointer to the column index array (identical to the pointer passed in at Create) | Device |
| csrValues | Output | const void** | Pointer to the non-zero value array (identical to the pointer passed in at Create) | Device |
| csrRowOffsetsType | Output | aclsparseIndexType_t* | Data type of the row offset array | Host |
| csrColIndType | Output | aclsparseIndexType_t* | Data type of the column index array | Host |
| idxBase | Output | aclsparseIndexBase_t* | Index base value | Host |
| valueType | Output | aclDataType* | Data type of non-zero values | Host |

#### Constraints

- Constraints are the same as those of aclsparseCsrGet (spMatDescr is not nullptr and must be a sparse matrix descriptor handle; otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned; a non-CSR format returns `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`)
- Any OUT pointer can be nullptr, in which case only the requested fields are returned
- aclsparseConstCsrGet is a pure host operation that launches no NPU kernel and involves no stream synchronization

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

int aclsparseCsrGetTest(AclContext &ctx)
{
    (void)ctx.Stream();  // the accessor does not use handle / stream; this is only a placeholder

    // 1. Prepare Host-side CSR data: a 3x3 matrix with 3 non-zero elements
    //    [1.0  0.0  0.0]
    //    [0.0  0.0  2.0]
    //    [0.0  3.0  0.0]
    int64_t rows = 3;
    int64_t cols = 3;
    int64_t nnz = 3;

    std::vector<int32_t> hCsrRowOffsets = {0, 1, 2, 3};  // length rows + 1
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

    // 3. aclsparseCreateCsr: stores the dimensions and device pointers in the descriptor
    //    (the row offset and column index types are mutually independent; both are 32I here, and you can also choose 32I/64I respectively)
    aclsparseSpMatDescr_t matDescr = nullptr;
    auto sparseRet = aclsparseCreateCsr(&matDescr, rows, cols, nnz,
        dCsrRowOffsets.get(), dCsrColInd.get(), dCsrValues.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCreateCsr failed: %d\n", sparseRet); return sparseRet);

    // 4. aclsparseCsrGet: reads back all fields of the descriptor
    int64_t outRows = 0, outCols = 0, outNnz = 0;
    void *outRowOffsets = nullptr, *outColInd = nullptr, *outValues = nullptr;
    aclsparseIndexType_t outRowOffsetsType{};
    aclsparseIndexType_t outColIndType{};
    aclsparseIndexBase_t outIdxBase{};
    aclDataType outValueType{};
    sparseRet = aclsparseCsrGet(matDescr, &outRows, &outCols, &outNnz,
        &outRowOffsets, &outColInd, &outValues, &outRowOffsetsType, &outColIndType,
        &outIdxBase, &outValueType);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
        LOG_PRINT("aclsparseCsrGet failed: %d\n", sparseRet); aclsparseDestroySpMat(matDescr); return sparseRet);

    // 5. Accessor semantics assertion: the fields read back are consistent with those passed in at Create
    CHECK_RET(outRows == rows && outCols == cols && outNnz == nnz,
        LOG_PRINT("size mismatch: rows=%lld/%lld cols=%lld/%lld nnz=%lld/%lld\n",
            static_cast<long long>(outRows), static_cast<long long>(rows),
            static_cast<long long>(outCols), static_cast<long long>(cols),
            static_cast<long long>(outNnz), static_cast<long long>(nnz));
        aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    CHECK_RET(outRowOffsetsType == ACL_SPARSE_INDEX_32I && outColIndType == ACL_SPARSE_INDEX_32I &&
              outIdxBase == ACL_SPARSE_INDEX_BASE_ZERO && outValueType == ACL_FLOAT,
        LOG_PRINT("attr mismatch\n"); aclsparseDestroySpMat(matDescr); return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    // The device pointers read back should be identical to those passed in at Create (the accessor does not copy device data)
    CHECK_RET(outRowOffsets == dCsrRowOffsets.get() && outColInd == dCsrColInd.get() &&
              outValues == dCsrValues.get(),
        LOG_PRINT("device pointer mismatch\n"); aclsparseDestroySpMat(matDescr);
        return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    LOG_PRINT("aclsparseCreateCsr / aclsparseCsrGet succeeded.\n");
    LOG_PRINT("read back: rows=%lld, cols=%lld, nnz=%lld\n",
        static_cast<long long>(outRows), static_cast<long long>(outCols), static_cast<long long>(outNnz));
    LOG_PRINT("  attrs match: rowOffsetsType=ACL_SPARSE_INDEX_32I, colIndType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT\n");
    LOG_PRINT("  devPtr match: rowOff=%d, colInd=%d, val=%d\n",
        outRowOffsets == dCsrRowOffsets.get() ? 1 : 0,
        outColInd == dCsrColInd.get() ? 1 : 0,
        outValues == dCsrValues.get() ? 1 : 0);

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

    ret = aclsparseCsrGetTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCsrGetTest failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
aclsparseCreateCsr / aclsparseCsrGet succeeded.
read back: rows=3, cols=3, nnz=3
  attrs match: rowOffsetsType=ACL_SPARSE_INDEX_32I, colIndType=ACL_SPARSE_INDEX_32I, idxBase=ACL_SPARSE_INDEX_BASE_ZERO, valueType=ACL_FLOAT
  devPtr match: rowOff=1, colInd=1, val=1
aclsparseDestroySpMat done.
```
