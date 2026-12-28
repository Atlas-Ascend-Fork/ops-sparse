# Gebsr2Gebsc Operator

## Operator Overview

The gebsr2gebsc operator converts a sparse matrix in GEBSR (General Block Sparse Row) format to the GEBSC (General Block Sparse Column) format. When each block is viewed as a scalar, this operation is equivalent to csr2csc: the block sparse pattern is transposed (block (i,j) -> (j,i)), but the intra-block memory layout remains unchanged. Refer to the `cusparse<t>gebsr2gebsc` API of CUDA cusparse.

The block value copy mode is determined by the relationship between `rowBlockDimC`/`colBlockDimC` and `rowBlockDimA`/`colBlockDimA`:

- **Direct copy** (`rC==rA && cC==cA`): block elements are copied as-is
- **Block transpose** (`rC==cA && cC==rA`): block elements are transposed

`dirA` specifies the intra-block memory layout (ROW = row-major, COLUMN = column-major), and the input and output layouts remain unchanged.

### Supported Data Types

| Data Type | Enum | Element Size |
|----------|--------|----------|
| float32 | ACL_FLOAT | 4B |
| float16 | ACL_FLOAT16 | 2B |
| bfloat16 | ACL_BF16 | 2B |
| int32 | ACL_INT32 | 4B |
| int8 | ACL_INT8 | 1B |
| complex64 (`aclsparseComplex64`) | ACL_COMPLEX64 | 8B |

### Supported Product Series

| Product Series | NPU Architecture | Architecture Directory |
|----------|----------|----------|
| Ascend 950PR&950DT products | dav-3510 | arch35 |

## Operator Execution APIs

The operator provides 4 public APIs in total (2 type-generic APIs + 2 Complex64-specific APIs):

| API | Description |
|------|------|
| `aclsparseGebsr2gebsc_bufferSize` | Queries the workspace size |
| `aclsparseGebsr2gebsc` | Executes the GEBSR→GEBSC conversion |
| `aclsparseCgebsr2gebsc_bufferSize` | Queries the workspace size via the Complex64-specific API |
| `aclsparseCgebsr2gebsc` | Executes the GEBSR→GEBSC conversion via the Complex64-specific API (note the output order: `bscVal, bscRowInd, bscColPtr`) |

### aclsparseGebsr2gebsc_bufferSize

#### Product support

| Product Series | Support Status |
|----------|----------|
| Ascend 950PR&950DT products | Supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseGebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const void *bsrValA, const int *bsrRowPtrA, const int *bsrColIndA,
    int rowBlockDimA, int colBlockDimA,
    aclsparseDirection_t dirA,
    aclDataType valType,
    size_t *pBufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Type | Description |
|------|-----------|------|------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library; cannot be nullptr |
| mb | Input | int | Number of block rows, mb >= 0 |
| nb | Input | int | Number of block columns, nb >= 0 |
| nnzb | Input | int | Number of non-zero blocks, nnzb >= 0 |
| bsrValA | Input | const void* | GEBSR non-zero block value array (not read by this function; can be nullptr) |
| bsrRowPtrA | Input | const int* | Block row offset array of length mb+1 (not read by this function; can be nullptr) |
| bsrColIndA | Input | const int* | Block column index array of length nnzb (not read by this function; can be nullptr) |
| rowBlockDimA | Input | int | Input block row dimension, > 0 |
| colBlockDimA | Input | int | Input block column dimension, > 0 |
| dirA | Input | aclsparseDirection_t | Intra-block memory layout (ROW or COLUMN) |
| valType | Input | aclDataType | Data type (FP32/FP16/BF16/INT32/INT8) |
| pBufferSizeInBytes | Output | size_t* | Required workspace size in bytes; cannot be nullptr |

#### Constraints

- `mb >= 0`, `nb >= 0`, `nnzb >= 0`
- `rowBlockDimA > 0`, `colBlockDimA > 0`
- `nb <= INT32_MAX - 1`
- When `mb == 0`, `nnzb` must be 0; when `nb == 0`, `nnzb` must be 0
- `valType` supports only ACL_FLOAT / ACL_FLOAT16 / ACL_BF16 / ACL_INT32 / ACL_INT8
- When `nnzb == 0`, the workspace size is 256 bytes (`nnzb` must be 0 when `mb == 0` or `nb == 0`)

### aclsparseGebsr2gebsc

#### Product support

| Product Series | Support Status |
|----------|----------|
| Ascend 950PR&950DT products | Supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseGebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const void *bsrValA, const int *bsrRowPtrA, const int *bsrColIndA,
    int rowBlockDimA, int colBlockDimA,
    void *bscVal, int *bscColPtr, int *bscRowInd,
    int rowBlockDimC, int colBlockDimC,
    aclsparseAction_t copyValues, aclsparseIndexBase_t idxBase,
    aclsparseDirection_t dirA,
    aclDataType valType,
    void *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Type | Description |
|------|-----------|------|------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library; cannot be nullptr |
| mb | Input | int | Number of block rows, mb >= 0 |
| nb | Input | int | Number of block columns, nb >= 0 |
| nnzb | Input | int | Number of non-zero blocks, nnzb >= 0 |
| bsrValA | Input | const void* | GEBSR non-zero block value array of length nnzb*rowBlockDimA*colBlockDimA |
| bsrRowPtrA | Input | const int* | Block row offset array of length mb+1 |
| bsrColIndA | Input | const int* | Block column index array of length nnzb |
| rowBlockDimA | Input | int | Input block row dimension, > 0 |
| colBlockDimA | Input | int | Input block column dimension, > 0 |
| bscVal | Output | void* | GEBSC non-zero block value array of length nnzb*rowBlockDimC*colBlockDimC |
| bscColPtr | Output | int* | Block column offset array of length nb+1 |
| bscRowInd | Output | int* | Block row index array of length nnzb |
| rowBlockDimC | Input | int | Output block row dimension, > 0 |
| colBlockDimC | Input | int | Output block column dimension, > 0 |
| copyValues | Input | aclsparseAction_t | SYMBOLIC (structure only) or NUMERIC (structure + values) |
| idxBase | Input | aclsparseIndexBase_t | Index base (0-based or 1-based) |
| dirA | Input | aclsparseDirection_t | Intra-block memory layout (ROW or COLUMN) |
| valType | Input | aclDataType | Data type (FP32/FP16/BF16/INT32/INT8) |
| pBuffer | Input | void* | Workspace, whose size is queried by the bufferSize API |

#### Constraints

- `mb >= 0`, `nb >= 0`, `nnzb >= 0`
- `rowBlockDimA > 0`, `colBlockDimA > 0`, `rowBlockDimC > 0`, `colBlockDimC > 0`
- `nb <= INT32_MAX - 1`
- `nnzb + idxBase <= INT32_MAX`
- When `mb == 0`, `nnzb` must be 0; when `nb == 0`, `nnzb` must be 0
- The output block dimensions must satisfy direct copy (`rC==rA && cC==cA`) or transpose (`rC==cA && cC==rA`); otherwise, NOT_SUPPORTED is returned
- When `mb > 0`, `bsrRowPtrA` cannot be nullptr
- When `nnzb > 0`, `bsrColIndA` cannot be nullptr
- When `nnzb > 0 && NUMERIC`, `bsrValA` cannot be nullptr
- `bscColPtr` cannot be nullptr
- When `nnzb > 0`, `bscRowInd` cannot be nullptr
- When `nnzb > 0 && NUMERIC`, `bscVal` cannot be nullptr
- When `nnzb > 0`, `pBuffer` cannot be nullptr (otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned); it may be nullptr when `nnzb == 0`

### Returns

| Return Value | Description |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | The operation succeeds |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | handle is nullptr |
| ACL_SPARSE_STATUS_INVALID_VALUE | Invalid parameters (negative values, invalid enums, nullptr pointers, or data contract violations) |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | Unsupported valType or block dimension combination |
| ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES | Insufficient workspace |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | The aclrt API call fails |
| ACL_SPARSE_STATUS_INTERNAL_ERROR | Internal error (for example, failure to obtain the core count) |

### workspace Calculation Formula

- When `nnzb == 0` (empty matrix), the workspace is fixed at `256 B`; when `nnzb > 0`, the exact formula is:
  `ws = 5 × AlignUp256(4 × nnzb) + 8 × AlignUp256(numBlocks × 256 × 4) + AlignUp256(numBlocks × 8 × 256 × 4)`.
- Definitions: `AlignUp256(x) = ceil(x / 256) × 256`; `numBlocks = max(1, min(min(AIV core count, 60), max(ceil(nnzb / 1024), ceil(max(1, nb) / 1024))))` (matching `ComputeNumBlocks`; when `nnzb == 0`, `numBlocks = 1` and the fixed 256 B branch applies instead of the formula).
- The three terms are the five `AlignUp256(4 × nnzb)` arrays (KeyA/KeyB/ValA/ValB/RowArr), the `blockHist` array for the 8 radix passes (`numBlocks × 256` int32 per pass), and `warpOff` (`numBlocks × 8 × 256` int32); `blockHist` and `warpOff` are distinct arrays, not duplicate terms.
- When `nnzb > 0`, `pBuffer` must be non-null and at least `ws` bytes (it may be nullptr when `nnzb == 0`); the implementation consumes `pBuffer` directly and does not use a built-in handle workspace (`ValidateExecutePointers` returns `ACL_SPARSE_STATUS_INVALID_VALUE` when `nnzb > 0` and `pBuffer == nullptr`).

### Implementation Architecture

The operator uses a single fused 8-bit multi-pass stable radix-sort kernel (workspace layout in `ComputeLayout`, consistent with the formula and notes later in this document): histogram, prefix sum, and scatter are completed per block inside the same kernel rather than a five-phase pipeline.

## Invocation example

The example code is for reference only. For details about compilation and execution, see Compiling and Running a Sample.

```cpp
#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include <iostream>

#define CHECK_ACL(x) do { aclError __e = (x); if (__e != ACL_SUCCESS) { \
    std::cerr << "ACL error " << __e << " at line " << __LINE__ << std::endl; return 1; } } while(0)

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    aclsparseHandle_t handle;
    if (aclsparseCreate(&handle) != ACL_SPARSE_STATUS_SUCCESS) return 1;
    aclsparseSetStream(handle, stream);

    int mb = 2, nb = 2, nnzb = 3;
    int rowBlockDimA = 2, colBlockDimA = 2;
    int bsrRowPtrA[] = {0, 2, 3};
    int bsrColIndA[] = {0, 1, 1};
    float bsrValA[] = {1,2,3,4, 5,6,7,8, 9,10,11,12};

    int *d_rowPtr = nullptr, *d_colInd = nullptr;
    float *d_bsrVal = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_rowPtr, 3*sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_colInd, 3*sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_bsrVal, 12*sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(d_rowPtr, 3*sizeof(int), bsrRowPtrA, 3*sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_colInd, 3*sizeof(int), bsrColIndA, 3*sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_bsrVal, 12*sizeof(float), bsrValA, 12*sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));

    int *d_bscColPtr = nullptr, *d_bscRowInd = nullptr;
    float *d_bscVal = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&d_bscColPtr, 3*sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_bscRowInd, 3*sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&d_bscVal, 12*sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

    size_t bufSize = 0;
    if (aclsparseGebsr2gebsc_bufferSize(handle, mb, nb, nnzb,
        d_bsrVal, d_rowPtr, d_colInd, rowBlockDimA, colBlockDimA,
        ACL_SPARSE_DIRECTION_ROW, ACL_FLOAT, &bufSize) != ACL_SPARSE_STATUS_SUCCESS) return 1;

    void *d_buffer = nullptr;
    if (bufSize > 0) CHECK_ACL(aclrtMalloc(&d_buffer, bufSize, ACL_MEM_MALLOC_HUGE_FIRST));

    if (aclsparseGebsr2gebsc(handle, mb, nb, nnzb,
        d_bsrVal, d_rowPtr, d_colInd, rowBlockDimA, colBlockDimA,
        d_bscVal, d_bscColPtr, d_bscRowInd,
        rowBlockDimA, colBlockDimA,
        ACL_SPARSE_ACTION_NUMERIC, ACL_SPARSE_INDEX_BASE_ZERO,
        ACL_SPARSE_DIRECTION_ROW, ACL_FLOAT, d_buffer) != ACL_SPARSE_STATUS_SUCCESS) return 1;

    CHECK_ACL(aclrtSynchronizeStream(stream));

    if (d_buffer) aclrtFree(d_buffer);
    aclrtFree(d_rowPtr); aclrtFree(d_colInd); aclrtFree(d_bsrVal);
    aclrtFree(d_bscColPtr); aclrtFree(d_bscRowInd); aclrtFree(d_bscVal);
    aclsparseDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```

## Compilation and Running

```bash
# Compile the operator package
bash build.sh --pkg --soc=ascend950 --ops=gebsr2gebsc

# Run tests
bash build.sh --soc=ascend950 --ops=gebsr2gebsc --run
```

## Test Coverage

The test files are located in `test/gebsr2gebsc/`. The tests use the GTest + CSV parameterized testing framework and all pass on physical arch35 devices.

### Test Structure

| File | Description |
|------|------|
| `gebsr2gebsc_param.h` | CSV parameter structure |
| `gebsr2gebsc_golden.h` | CPU golden computation (including Eigen cross verification) |
| `arch35/gebsr2gebsc_test.csv` | L0/L1 correctness cases |
| `arch35/gebsr2gebsc_npu_wrapper.h` | NPU input generation / type mapping / execution wrapper |
| `arch35/gebsr2gebsc_test.cpp` | GTest main tests (including exception tests) |

### L0/L1 Correctness Tests

| Level | Coverage Dimension |
|------|----------|
| L0 | Basic functions: five types FP32/FP16/BF16/INT32/INT8 × direct copy/block transpose × ROW/COLUMN × SYMBOLIC/NUMERIC × base 0/1 |
| L0 | Block dimensions: 1×1 / 2×2 / 2×3 / 3×2 / 2×4 / 4×2 / 3×3 / 4×4 / 3×5 / 5×3 / 4×8 / 8×4 |
| L0 | Boundaries: empty matrix / single block / fully full / all empty blocks / extremely wide or extremely tall matrices |
| L1 | Medium scale: 64×64 ~ 128×128 × direct/transpose × ROW/COLUMN |
| L1 | High sparsity: 0.9 / 0.95 / 0.99 × large matrices |
| L1 | Large scale: 256×256 × direct/transpose |

### L2 Exception Tests

| Test Category | Coverage |
|----------|----------|
| Null pointer | handle / pBufferSizeInBytes / bscColPtr is nullptr |
| Invalid dimension | mb < 0 / nnzb < 0 |
| Invalid block dimension | rowBlockDimA == 0 |
| Invalid enum | dirA is an invalid value |
| Unsupported combination | Block dimensions do not satisfy direct copy or transpose |

### Data Type Coverage

| Data Type | Number of Cases | Description |
|----------|--------|------|
| FP32 | 123 | Main type, covering all dimension combinations |
| FP16 | 12 | Including transpose / 1-based / symbolic |
| BF16 | 12 | Including transpose / 1-based / symbolic |
| INT32 | 12 | Including transpose / 1-based / symbolic |
| INT8 | 12 | Including transpose / 1-based / symbolic |

## Directory structure

```
sparse/gebsr2gebsc/
├── README.md
└── arch35/
    ├── gebsr2gebsc_host.cpp
    ├── gebsr2gebsc_kernel.cpp
    ├── gebsr2gebsc_kernel.h
    └── gebsr2gebsc_tiling_data.h

test/gebsr2gebsc/
├── CMakeLists.txt
├── gebsr2gebsc_golden.h
├── gebsr2gebsc_param.h
└── arch35/
    ├── gebsr2gebsc_npu_wrapper.h
    ├── gebsr2gebsc_test.cpp
    └── gebsr2gebsc_test.csv
```

### aclsparseCgebsr2gebsc_bufferSize / aclsparseCgebsr2gebsc (Complex64)

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64 *bsrVal, const int *bsrRowPtr,
    const int *bsrColInd, int rowBlockDim, int colBlockDim,
    size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64 *bsrVal, const int *bsrRowPtr,
    const int *bsrColInd, int rowBlockDim, int colBlockDim,
    aclsparseComplex64 *bscVal, int *bscRowInd, int *bscColPtr,
    aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx, void *pBuffer);
```

#### Semantics, workspace and boundary notes

- **Parameter order and block movement**: Follows the cuSPARSE `cusparseCgebsr2gebsc` signature order (`bscRowInd` comes before `bscColPtr`). Block coordinates are gathered by column and keep ascending block-row order within each column; `ACL_SPARSE_ACTION_NUMERIC` copies each complex64 element of a `rowBlockDim × colBlockDim` block bit-for-bit (64 bits per element), preserving the layout within each block (no transpose, no conjugation; explicit-zero blocks, `NaN`, and `±Inf` preserved); `ACL_SPARSE_ACTION_SYMBOLIC` writes only `bscColPtr` and `bscRowInd` and never touches `bscVal`.
- **Index base and empty boundary**: Supports `ACL_SPARSE_INDEX_BASE_ZERO` and `ACL_SPARSE_INDEX_BASE_ONE`; when `nnzb == 0`, all `nb + 1` `bscColPtr` entries are filled with `baseIdx` and null array pointers are not dereferenced.
- **Single-kernel fused radix sort and workspace formula**: An 8-bit multi-pass stable radix-sort fused kernel is used; the exact workspace formula is `ws = 5 × AlignUp256(4 × nnzb) + 8 × AlignUp256(numBlocks × 256 × 4) + AlignUp256(numBlocks × 8 × 256 × 4)` (`256 B` when `nnzb == 0`), about `10.9 MiB` at `nnzb = 524,288` (far below the Ascend 950PR `112 MiB` on-chip L2 capacity).
- **Asynchronous semantics and error validation**: Executes asynchronously on `handle->stream`; strictly validates null pointers, negative dimensions, non-positive block dimensions, `(mb == 0 || nb == 0) && nnzb > 0`, illegal `copyValues`/`baseIdx` enum values, and `int32`/byte-product overflow.
