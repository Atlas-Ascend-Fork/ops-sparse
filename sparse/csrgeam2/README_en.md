# Csrgeam2 Operator

## Operator Overview

The csrgeam2 operator computes the linear combination of two sparse matrices in CSR (Compressed Sparse Row) format:

```
C = α * A + β * B
```

Here A, B, and C are all m × n sparse matrices stored in CSR format. The S-prefix interfaces use FP32 scalars and values; the C-prefix interfaces use complex64 (`aclsparseComplex64`, two contiguous floats `real` and `imag`, 8 bytes at offsets 0/4, binary-compatible with `aclsparseComplex`) scalars and values. Both share the structure computation interface `aclsparseXcsrgeam2Nnz`.

csrgeam2 adopts the **two-step method**:
1. **Nnz phase**: computes the row pointer `csrRowPtrC` of the output matrix C and the total number of non-zero elements `nnzC`
2. **Compute phase**: computes the column index `csrColIndC` and non-zero element values `csrValC` according to the row pointer of C

The non-zero pattern of C is the **union** of A and B (A ∪ B), independent of the specific values of α and β (explicit zeros, zero scalars, and exact cancellations retain their output positions). When updating only α, β, or input values on an unchanged structure, the previously computed `csrRowPtrC` can be reused.

Only the **non-transpose (No-Transpose) mode** is supported, and the NT/TN/TT combinations are not supported.

This operator provides the following interfaces:

| Interface name | Function brief |
|--------|---------|
| aclsparseScsrgeam2_bufferSizeExt | Queries the workspace size (bytes) for the FP32 interface |
| aclsparseCcsrgeam2_bufferSizeExt | Queries the workspace size (bytes) for the complex64 interface |
| aclsparseXcsrgeam2Nnz | Computes the row pointer csrRowPtrC of C and the total number of non-zero elements nnzC |
| aclsparseScsrgeam2 | Executes FP32 `C = α * A + β * B` and computes column indices and non-zero values |
| aclsparseCcsrgeam2 | Executes complex64 `C = α * A + β * B` and computes column indices and non-zero values |

## Operator Execution Interfaces

### aclsparseScsrgeam2_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseScsrgeam2_bufferSizeExt(
    aclsparseHandle_t         handle,
    int                       m,
    int                       n,
    const float              *alpha,
    const aclsparseMatDescr_t descrA,
    int                       nnzA,
    const float              *csrSortedValA,
    const int                *csrSortedRowPtrA,
    const int                *csrSortedColIndA,
    const float              *beta,
    const aclsparseMatDescr_t descrB,
    int                       nnzB,
    const float              *csrSortedValB,
    const int                *csrSortedRowPtrB,
    const int                *csrSortedColIndB,
    const aclsparseMatDescr_t descrC,
    const float              *csrSortedValC,
    const int                *csrSortedRowPtrC,
    const int                *csrSortedColIndC,
    size_t                   *pBufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|---------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle that carries the stream, pointerMode, and other information, Host memory |
| m | Input | int | Number of rows of matrices A, B, and C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrices A, B, and C, n >= 0, Host memory |
| alpha | Input | const float* | Pointer to the scalar α, used as the multiplication coefficient of A. The memory location is controlled by `aclsparseSetPointerMode`, Host/Device memory |
| descrA | Input | const aclsparseMatDescr_t | Descriptor of matrix A; only the `ACL_SPARSE_MATRIX_TYPE_GENERAL` type is supported, Host memory |
| nnzA | Input | int | Number of non-zero elements of matrix A, nnzA >= 0, Host memory |
| csrSortedValA | Input | const float* | Non-zero element value array of A with length nnzA (can be nullptr when nnzA=0; not read by this function), Device memory |
| csrSortedRowPtrA | Input | const int* | Row pointer array of A with length m+1 (can be nullptr when m=0), Device memory |
| csrSortedColIndA | Input | const int* | Column index array of A with length nnzA (can be nullptr when nnzA=0), Device memory |
| beta | Input | const float* | Pointer to the scalar β, used as the multiplication coefficient of B. The memory location is controlled by `aclsparseSetPointerMode`, Host/Device memory |
| descrB | Input | const aclsparseMatDescr_t | Descriptor of matrix B; only the `ACL_SPARSE_MATRIX_TYPE_GENERAL` type is supported, Host memory |
| nnzB | Input | int | Number of non-zero elements of matrix B, nnzB >= 0, Host memory |
| csrSortedValB | Input | const float* | Non-zero element value array of B with length nnzB (can be nullptr when nnzB=0; not read by this function), Device memory |
| csrSortedRowPtrB | Input | const int* | Row pointer array of B with length m+1 (can be nullptr when m=0), Device memory |
| csrSortedColIndB | Input | const int* | Column index array of B with length nnzB (can be nullptr when nnzB=0), Device memory |
| descrC | Input | const aclsparseMatDescr_t | Descriptor of matrix C; only the `ACL_SPARSE_MATRIX_TYPE_GENERAL` type is supported, Host memory |
| csrSortedValC | Input | const float* | Non-zero element value array of C (can be nullptr; not read by this function), Device memory |
| csrSortedRowPtrC | Input | const int* | Row pointer array of C (can be nullptr; not read by this function), Device memory |
| csrSortedColIndC | Input | const int* | Column index array of C (can be nullptr; not read by this function), Device memory |
| pBufferSizeInBytes | Output | size_t* | Outputs the required workspace size (bytes), Host memory |

#### Constraints

- m >= 0 and n >= 0
- nnzA >= 0 and nnzB >= 0
- handle cannot be nullptr
- descrA / descrB / descrC cannot be nullptr, and type supports only `ACL_SPARSE_MATRIX_TYPE_GENERAL`
- The indexBase of descrA / descrB / descrC must be `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE`
- alpha / beta cannot be nullptr
- When m > 0, csrSortedRowPtrA / csrSortedRowPtrB cannot be nullptr
- When nnzA > 0, csrSortedColIndA cannot be nullptr
- When nnzB > 0, csrSortedColIndB cannot be nullptr
- pBufferSizeInBytes cannot be nullptr
- Workspace size formula: `(m + 1) * sizeof(int32_t)` (the first m int32_t values are used for nnzPerRow, and the (m+1)-th is used for nnzC)
- csrSortedValA / csrSortedValB / csrSortedValC / csrSortedRowPtrC / csrSortedColIndC can be nullptr (this function does not read these pointers and only queries the workspace size)

---

### aclsparseCcsrgeam2_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCcsrgeam2_bufferSizeExt(
    aclsparseHandle_t         handle,
    int                       m,
    int                       n,
    const aclsparseComplex64 *alpha,
    const aclsparseMatDescr_t descrA,
    int                       nnzA,
    const aclsparseComplex64 *csrSortedValA,
    const int                *csrSortedRowPtrA,
    const int                *csrSortedColIndA,
    const aclsparseComplex64 *beta,
    const aclsparseMatDescr_t descrB,
    int                       nnzB,
    const aclsparseComplex64 *csrSortedValB,
    const int                *csrSortedRowPtrB,
    const int                *csrSortedColIndB,
    const aclsparseMatDescr_t descrC,
    const aclsparseComplex64 *csrSortedValC,
    const int                *csrSortedRowPtrC,
    const int                *csrSortedColIndC,
    size_t                   *pBufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|---------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle carrying stream and pointerMode, Host memory |
| m | Input | int | Number of rows of matrices A, B, and C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrices A, B, and C, n >= 0, Host memory |
| alpha | Input | const aclsparseComplex64* | Pointer to complex64 scalar α; memory location follows `aclsparseSetPointerMode`, Host/Device memory |
| descrA | Input | const aclsparseMatDescr_t | Descriptor of matrix A; only `ACL_SPARSE_MATRIX_TYPE_GENERAL` is supported, Host memory |
| nnzA | Input | int | Number of non-zero elements of matrix A, nnzA >= 0, Host memory |
| csrSortedValA | Input | const aclsparseComplex64* | Complex non-zero value array of A with length nnzA (may be nullptr when nnzA=0), Device memory |
| csrSortedRowPtrA | Input | const int* | Row pointer array of A with length m+1 (may be nullptr when m=0), Device memory |
| csrSortedColIndA | Input | const int* | Column index array of A with length nnzA (may be nullptr when nnzA=0), Device memory |
| beta | Input | const aclsparseComplex64* | Pointer to complex64 scalar β; memory location follows `aclsparseSetPointerMode`, Host/Device memory |
| descrB | Input | const aclsparseMatDescr_t | Descriptor of matrix B; only `ACL_SPARSE_MATRIX_TYPE_GENERAL` is supported, Host memory |
| nnzB | Input | int | Number of non-zero elements of matrix B, nnzB >= 0, Host memory |
| csrSortedValB | Input | const aclsparseComplex64* | Complex non-zero value array of B with length nnzB (may be nullptr when nnzB=0), Device memory |
| csrSortedRowPtrB | Input | const int* | Row pointer array of B with length m+1 (may be nullptr when m=0), Device memory |
| csrSortedColIndB | Input | const int* | Column index array of B with length nnzB (may be nullptr when nnzB=0), Device memory |
| descrC | Input | const aclsparseMatDescr_t | Descriptor of matrix C; only `ACL_SPARSE_MATRIX_TYPE_GENERAL` is supported, Host memory |
| csrSortedValC | Input | const aclsparseComplex64* | Placeholder pointer for C complex values (may be nullptr at query), Device memory |
| csrSortedRowPtrC | Input | const int* | Placeholder pointer for C row pointers (may be nullptr at query), Device memory |
| csrSortedColIndC | Input | const int* | Placeholder pointer for C column indices (may be nullptr at query), Device memory |
| pBufferSizeInBytes | Output | size_t* | Outputs the required workspace size in bytes (must be naturally aligned), Host memory |

#### Constraints

- Basic parameter constraints match `aclsparseScsrgeam2_bufferSizeExt`; row offsets, column indices, and output counts must fit in `int32_t`
- `alpha` / `beta` must match the handle pointerMode (and belong to the calling thread's current device in Device mode)
- Non-empty input arrays and any non-null C placeholder pointers must be 4-byte aligned and reside on the current device
- `pBufferSizeInBytes` cannot be nullptr and must be a naturally aligned Host pointer
- Workspace size formula: `(static_cast<size_t>(m) + 1) * sizeof(int32_t)`
- `csrSortedValC` / `csrSortedRowPtrC` / `csrSortedColIndC` may be nullptr during query

---

### aclsparseXcsrgeam2Nnz

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcsrgeam2Nnz(
    aclsparseHandle_t         handle,
    int                       m,
    int                       n,
    const aclsparseMatDescr_t descrA,
    int                       nnzA,
    const int                *csrSortedRowPtrA,
    const int                *csrSortedColIndA,
    const aclsparseMatDescr_t descrB,
    int                       nnzB,
    const int                *csrSortedRowPtrB,
    const int                *csrSortedColIndB,
    const aclsparseMatDescr_t descrC,
    int                      *csrSortedRowPtrC,
    int                      *nnzTotalDevHostPtr,
    void                     *workspace);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|---------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, Host memory |
| m | Input | int | Number of matrix rows, m >= 0, Host memory |
| n | Input | int | Number of matrix columns, n >= 0, Host memory |
| descrA | Input | const aclsparseMatDescr_t | Descriptor of matrix A, Host memory |
| nnzA | Input | int | Number of non-zero elements of matrix A, Host memory |
| csrSortedRowPtrA | Input | const int* | Row pointer array of A with length m+1, Device memory |
| csrSortedColIndA | Input | const int* | Column index array of A with length nnzA, Device memory |
| descrB | Input | const aclsparseMatDescr_t | Descriptor of matrix B, Host memory |
| nnzB | Input | int | Number of non-zero elements of matrix B, Host memory |
| csrSortedRowPtrB | Input | const int* | Row pointer array of B with length m+1, Device memory |
| csrSortedColIndB | Input | const int* | Column index array of B with length nnzB, Device memory |
| descrC | Input | const aclsparseMatDescr_t | Descriptor of matrix C, Host memory |
| csrSortedRowPtrC | Output | int* | Row pointer array of C (output) with length m+1. It must be allocated before the call, Device memory |
| nnzTotalDevHostPtr | Output | int* | Total number of non-zero elements nnzC of C. The memory location is controlled by `aclsparseSetPointerMode`, Host/Device memory |
| workspace | Input | void* | Workspace buffer (allocated with the size returned by bufferSizeExt), Device memory |

#### Constraints

- m >= 0 and n >= 0
- nnzA >= 0 and nnzB >= 0
- handle cannot be nullptr
- descrA / descrB / descrC cannot be nullptr, and type supports only `ACL_SPARSE_MATRIX_TYPE_GENERAL`
- The indexBase of descrA / descrB / descrC must be `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE`
- When m > 0, csrSortedRowPtrA / csrSortedRowPtrB cannot be nullptr
- When nnzA > 0, csrSortedColIndA cannot be nullptr
- When nnzB > 0, csrSortedColIndB cannot be nullptr
- csrSortedRowPtrC cannot be nullptr (an int array of size m+1 must be allocated before the call)
- nnzTotalDevHostPtr cannot be nullptr
- workspace cannot be nullptr (it must be allocated with the size returned by bufferSizeExt)
- When m = 0 or n = 0, the function returns success directly and nnzC = 0
- **Note**: this function uses the X prefix (uppercase), indicating that it is independent of the data type (it does not involve the value array and operates only on the index structure)

---

### aclsparseScsrgeam2

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseScsrgeam2(
    aclsparseHandle_t         handle,
    int                       m,
    int                       n,
    const float              *alpha,
    const aclsparseMatDescr_t descrA,
    int                       nnzA,
    const float              *csrSortedValA,
    const int                *csrSortedRowPtrA,
    const int                *csrSortedColIndA,
    const float              *beta,
    const aclsparseMatDescr_t descrB,
    int                       nnzB,
    const float              *csrSortedValB,
    const int                *csrSortedRowPtrB,
    const int                *csrSortedColIndB,
    const aclsparseMatDescr_t descrC,
    float                    *csrSortedValC,
    int                      *csrSortedRowPtrC,
    int                      *csrSortedColIndC,
    void                     *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|---------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, Host memory |
| m | Input | int | Number of matrix rows, m >= 0, Host memory |
| n | Input | int | Number of matrix columns, n >= 0, Host memory |
| alpha | Input | const float* | Pointer to the scalar α. The memory location is controlled by `aclsparseSetPointerMode`, Host/Device memory |
| descrA | Input | const aclsparseMatDescr_t | Descriptor of matrix A, Host memory |
| nnzA | Input | int | Number of non-zero elements of matrix A, Host memory |
| csrSortedValA | Input | const float* | Non-zero element value array of A with length nnzA, Device memory |
| csrSortedRowPtrA | Input | const int* | Row pointer array of A with length m+1, Device memory |
| csrSortedColIndA | Input | const int* | Column index array of A with length nnzA, Device memory |
| beta | Input | const float* | Pointer to the scalar β. The memory location is controlled by `aclsparseSetPointerMode`, Host/Device memory |
| descrB | Input | const aclsparseMatDescr_t | Descriptor of matrix B, Host memory |
| nnzB | Input | int | Number of non-zero elements of matrix B, Host memory |
| csrSortedValB | Input | const float* | Non-zero element value array of B with length nnzB, Device memory |
| csrSortedRowPtrB | Input | const int* | Row pointer array of B with length m+1, Device memory |
| csrSortedColIndB | Input | const int* | Column index array of B with length nnzB, Device memory |
| descrC | Input | const aclsparseMatDescr_t | Descriptor of matrix C, Host memory |
| csrSortedValC | Output | float* | Non-zero element value array of C (output) with length nnzC, Device memory |
| csrSortedRowPtrC | Input | int* | Row pointer array of C (filled by the Nnz phase) with length m+1, Device memory |
| csrSortedColIndC | Output | int* | Column index array of C (output) with length nnzC, Device memory |
| pBuffer | Input | void* | Workspace buffer (allocated with the size returned by bufferSizeExt), Device memory |

#### Constraints

- m >= 0 and n >= 0
- nnzA >= 0 and nnzB >= 0
- handle cannot be nullptr
- descrA / descrB / descrC cannot be nullptr, and type supports only `ACL_SPARSE_MATRIX_TYPE_GENERAL`
- The indexBase of descrA / descrB / descrC must be `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE`
- When m > 0, csrSortedRowPtrA / csrSortedRowPtrB / csrSortedRowPtrC cannot be nullptr
- When nnzA > 0, csrSortedValA / csrSortedColIndA cannot be nullptr
- When nnzB > 0, csrSortedValB / csrSortedColIndB cannot be nullptr
- csrSortedValC / csrSortedColIndC cannot be nullptr (they must be allocated with size nnzC)
- pBuffer cannot be nullptr
- Before the call, you must first call `aclsparseXcsrgeam2Nnz` to fill `csrRowPtrC` and obtain `nnzC`
- When m = 0 or n = 0, the function returns success directly

---

### aclsparseCcsrgeam2

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCcsrgeam2(
    aclsparseHandle_t         handle,
    int                       m,
    int                       n,
    const aclsparseComplex64 *alpha,
    const aclsparseMatDescr_t descrA,
    int                       nnzA,
    const aclsparseComplex64 *csrSortedValA,
    const int                *csrSortedRowPtrA,
    const int                *csrSortedColIndA,
    const aclsparseComplex64 *beta,
    const aclsparseMatDescr_t descrB,
    int                       nnzB,
    const aclsparseComplex64 *csrSortedValB,
    const int                *csrSortedRowPtrB,
    const int                *csrSortedColIndB,
    const aclsparseMatDescr_t descrC,
    aclsparseComplex64       *csrSortedValC,
    int                      *csrSortedRowPtrC,
    int                      *csrSortedColIndC,
    void                     *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|---------|---------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle, Host memory |
| m | Input | int | Number of matrix rows, m >= 0, Host memory |
| n | Input | int | Number of matrix columns, n >= 0, Host memory |
| alpha | Input | const aclsparseComplex64* | Pointer to complex64 scalar α; memory location follows `aclsparseSetPointerMode`, Host/Device memory |
| descrA | Input | const aclsparseMatDescr_t | Descriptor of matrix A, Host memory |
| nnzA | Input | int | Number of non-zero elements of matrix A, Host memory |
| csrSortedValA | Input | const aclsparseComplex64* | Complex non-zero value array of A with length nnzA, Device memory |
| csrSortedRowPtrA | Input | const int* | Row pointer array of A with length m+1, Device memory |
| csrSortedColIndA | Input | const int* | Column index array of A with length nnzA, Device memory |
| beta | Input | const aclsparseComplex64* | Pointer to complex64 scalar β; memory location follows `aclsparseSetPointerMode`, Host/Device memory |
| descrB | Input | const aclsparseMatDescr_t | Descriptor of matrix B, Host memory |
| nnzB | Input | int | Number of non-zero elements of matrix B, Host memory |
| csrSortedValB | Input | const aclsparseComplex64* | Complex non-zero value array of B with length nnzB, Device memory |
| csrSortedRowPtrB | Input | const int* | Row pointer array of B with length m+1, Device memory |
| csrSortedColIndB | Input | const int* | Column index array of B with length nnzB, Device memory |
| descrC | Input | const aclsparseMatDescr_t | Descriptor of matrix C, Host memory |
| csrSortedValC | Output | aclsparseComplex64* | Complex non-zero value array of C (output) with length nnzC, Device memory |
| csrSortedRowPtrC | Input | int* | Row pointer array of C (filled by `aclsparseXcsrgeam2Nnz`) with length m+1, Device memory |
| csrSortedColIndC | Output | int* | Column index array of C (output) with length nnzC, Device memory |
| pBuffer | Input | void* | Workspace buffer (4-byte aligned, allocated with the size from `aclsparseCcsrgeam2_bufferSizeExt`), Device memory |

#### Constraints

- `m >= 0`, `n >= 0`, `nnzA >= 0`, `nnzB >= 0`, and all row offsets, column indices, and output counts fit in `int32_t`
- `handle`, `descrA`, `descrB`, `descrC`, `alpha`, `beta`, and `pBuffer` cannot be nullptr; descriptor type supports only `ACL_SPARSE_MATRIX_TYPE_GENERAL` with `indexBase` set to `ZERO` or `ONE`
- Inputs A and B must be valid sorted CSR matrices: row pointers start at their base, end at `nnz + base`, are monotonically non-decreasing, and column indices in each row are strictly increasing without duplicates within `[base, n - 1 + base]`
- `csrSortedRowPtrC` must match the per-row union length of A ∪ B; output buffers and `pBuffer` must not alias input buffers (illegal aliasing returns `ACL_SPARSE_STATUS_INVALID_VALUE`)
- All non-empty device buffers and `pBuffer` must be 4-byte aligned and belong to the current device; `alpha` / `beta` must match `aclsparseSetPointerMode`
- When `m == 0`, `n == 0`, or `nnzA == 0 && nnzB == 0`, `csrSortedValC` and `csrSortedColIndC` may be nullptr (row pointers are still validated)
- Complex multiplication expands as `(x*u - y*w) + i*(x*w + y*u)` preserving IEEE NaN/Inf propagation; a physically absent side does not participate in arithmetic

### Returns / error codes

| Return value | Applicable interfaces and scenarios |
|--------|----------------|
| `ACL_SPARSE_STATUS_SUCCESS` | The query, non-zero structure computation, or numerical computation succeeds |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | The `handle` argument is nullptr |
| `ACL_SPARSE_STATUS_NOT_INITIALIZED` | The calling thread has no initialized current device context |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | Invalid arguments, I32 overflow, null required pointers, invalid handle, scalar pointerMode/device mismatch, misalignment, output aliasing, or malformed device CSR / `csrSortedRowPtrC` |
| `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` | The matrix type of `descrA`, `descrB`, or `descrC` is not GENERAL |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | `pBuffer` / `workspace` lies inside the handle workspace sub-range with insufficient remaining size |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | `aclsparseXcsrgeam2Nnz`, `aclsparseScsrgeam2`, or `aclsparseCcsrgeam2` fails to obtain the AIV core count or obtains 0 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel enqueue, memory copy, or stream synchronization fails |

`aclsparseScsrgeam2_bufferSizeExt` and `aclsparseCcsrgeam2_bufferSizeExt` perform host-side validation and workspace query only. On paths requiring device-side CSR/structure validation, `aclsparseXcsrgeam2Nnz` and `aclsparseCcsrgeam2` synchronize on the handle stream to report `ACL_SPARSE_STATUS_INVALID_VALUE` immediately; if validation fails, `csrSortedRowPtrC` contents are undefined. Other paths enqueue asynchronously and require stream synchronization before reading outputs.

### Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | All three matrices A, B, and C are in CSR format |
| COO | ❌ | csrgeam2 supports only CSR |
| CSC | ❌ | csrgeam2 supports only CSR |

### CSR format index structure

| Array | Length | Description |
|------|------|------|
| csrRowPtr | m + 1 | Row offset pointer; csrRowPtr[i] is the start index of non-zero elements in row i |
| csrColInd | nnz | Column index array |
| csrVal | nnz | Non-zero element value array |

### Index base

Specified through the `indexBase` field of MatDescr:

- `ACL_SPARSE_INDEX_BASE_ZERO`: 0-based (C style)
- `ACL_SPARSE_INDEX_BASE_ONE`: 1-based (Fortran style)

The index bases of A, B, and C can be **different**, each specified through an independent MatDescr.

### Data types

| Precision prefix | Computation type | Value type | Description |
|---------|---------|--------|------|
| S | FP32 | FP32 | Single-precision real interface (`aclsparseScsrgeam2*`) |
| C | complex64 | `aclsparseComplex64` | Single-precision complex interface (`aclsparseCcsrgeam2*`, two contiguous floats: `real`, `imag`) |

**Index type**: int32 (32-bit signed integer).

### Invocation example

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

// Helper: allocates Device memory and copies Host data
static void* AllocAndCopyDevice(void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (hostPtr != nullptr && sizeBytes > 0) {
        aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    return dPtr;
}

int aclsparseCsrgeam2Test(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet);
              return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    aclsparseSetStream(handlePtr.get(), stream);
    aclsparseSetPointerMode(handlePtr.get(), ACL_SPARSE_POINTER_MODE_HOST);

    // 2. Prepare Host-side CSR data
    //    Example: two 3x3 sparse matrices A and B
    //
    //    A (3x3, nnzA=4):      B (3x3, nnzB=2):
    //    [1.0  0.0  2.0]      [0.0  0.0  5.0]
    //    [0.0  4.0  0.0]      [6.0  0.0  0.0]
    //    [3.0  0.0  0.0]      [0.0  0.0  0.0]
    //
    //    C = 1.0 * A + 1.0 * B:
    //    C[0] = [1.0,  0.0,  7.0 ]  (nnz: 2)
    //    C[1] = [6.0,  4.0,  0.0 ]  (nnz: 2)
    //    C[2] = [3.0,  0.0,  0.0 ]  (nnz: 1)
    //    => nnzC = 5

    int m = 3;
    int n = 3;
    int nnzA = 4;
    int nnzB = 2;
    float hAlpha = 1.0f;
    float hBeta = 1.0f;

    // A: CSR data (3x3, nnzA=4)
    std::vector<int> hRowPtrA = {0, 2, 3, 4};
    std::vector<int> hColIndA = {0, 2, 1, 0};
    std::vector<float> hValA  = {1.0f, 2.0f, 4.0f, 3.0f};

    // B: CSR data (3x3, nnzB=2)
    std::vector<int> hRowPtrB = {0, 1, 2, 2};
    std::vector<int> hColIndB = {2, 0};
    std::vector<float> hValB  = {5.0f, 6.0f};

    // 3. Create the MatDescr objects (A/B/C each independent)
    aclsparseMatDescr_t descrA = nullptr, descrB = nullptr, descrC = nullptr;
    aclsparseCreateMatDescr(&descrA);
    aclsparseCreateMatDescr(&descrB);
    aclsparseCreateMatDescr(&descrC);
    aclsparseSetMatType(descrA, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatType(descrB, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatType(descrC, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatIndexBase(descrA, ACL_SPARSE_INDEX_BASE_ZERO);
    aclsparseSetMatIndexBase(descrB, ACL_SPARSE_INDEX_BASE_ZERO);
    aclsparseSetMatIndexBase(descrC, ACL_SPARSE_INDEX_BASE_ZERO);

    // 4. Copy the CSR data of A/B to Device
    void *dRowPtrA = AllocAndCopyDevice(hRowPtrA.data(), (m + 1) * sizeof(int));
    void *dColIndA = AllocAndCopyDevice(hColIndA.data(), nnzA * sizeof(int));
    void *dValA    = AllocAndCopyDevice(hValA.data(),    nnzA * sizeof(float));

    void *dRowPtrB = AllocAndCopyDevice(hRowPtrB.data(), (m + 1) * sizeof(int));
    void *dColIndB = AllocAndCopyDevice(hColIndB.data(), nnzB * sizeof(int));
    void *dValB    = AllocAndCopyDevice(hValB.data(),    nnzB * sizeof(float));

    // 5. Step 1 — bufferSizeExt: query the workspace size
    size_t bufferSize = 0;
    sparseRet = aclsparseScsrgeam2_bufferSizeExt(
        handlePtr.get(), m, n,
        &hAlpha,
        descrA, nnzA,
        static_cast<const float*>(dValA),
        static_cast<const int*>(dRowPtrA),
        static_cast<const int*>(dColIndA),
        &hBeta,
        descrB, nnzB,
        static_cast<const float*>(dValB),
        static_cast<const int*>(dRowPtrB),
        static_cast<const int*>(dColIndB),
        descrC, nullptr, nullptr, nullptr,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("bufferSizeExt failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    // Allocate the workspace
    void *dWorkspace = nullptr;
    aclrtMalloc(&dWorkspace, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);

    // 6. Step 2 — Xcsrgeam2Nnz: compute the csrRowPtrC of C and nnzC
    // Pre-allocate csrRowPtrC (m+1)
    void *dRowPtrC = nullptr;
    aclrtMalloc(&dRowPtrC, (m + 1) * sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);

    int nnzC = 0;  // in HOST mode, nnzC is written directly to the host variable
    sparseRet = aclsparseXcsrgeam2Nnz(
        handlePtr.get(), m, n,
        descrA, nnzA,
        static_cast<const int*>(dRowPtrA),
        static_cast<const int*>(dColIndA),
        descrB, nnzB,
        static_cast<const int*>(dRowPtrB),
        static_cast<const int*>(dColIndB),
        descrC,
        static_cast<int*>(dRowPtrC),
        &nnzC,       // HOST pointer
        dWorkspace);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("Xcsrgeam2Nnz failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("nnzC = %d\n", nnzC);

    // 7. Step 3 — Scsrgeam2: compute the column indices and values of C
    void *dColIndC = nullptr;
    void *dValC    = nullptr;
    aclrtMalloc(&dColIndC, nnzC * sizeof(int),   ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dValC,    nnzC * sizeof(float),  ACL_MEM_MALLOC_HUGE_FIRST);

    // Allocate the main computation pBuffer (it can share the workspace of the Nnz phase or be allocated independently)
    void *dPBuffer = nullptr;
    aclrtMalloc(&dPBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);

    sparseRet = aclsparseScsrgeam2(
        handlePtr.get(), m, n,
        &hAlpha,
        descrA, nnzA,
        static_cast<const float*>(dValA),
        static_cast<const int*>(dRowPtrA),
        static_cast<const int*>(dColIndA),
        &hBeta,
        descrB, nnzB,
        static_cast<const float*>(dValB),
        static_cast<const int*>(dRowPtrB),
        static_cast<const int*>(dColIndB),
        descrC,
        static_cast<float*>(dValC),
        static_cast<int*>(dRowPtrC),
        static_cast<int*>(dColIndC),
        dPBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("Scsrgeam2 failed: %d\n", sparseRet);
              return sparseRet);

    // 8. Synchronize and wait for the computation to complete
    aclrtSynchronizeStream(stream);

    // 9. Copy the result back to Host and print it
    std::vector<int>   hRowPtrC(m + 1, 0);
    std::vector<int>   hColIndC(nnzC, 0);
    std::vector<float> hValC(nnzC, 0.0f);

    aclrtMemcpy(hRowPtrC.data(), (m + 1) * sizeof(int),  dRowPtrC, (m + 1) * sizeof(int),  ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hColIndC.data(), nnzC * sizeof(int),      dColIndC, nnzC * sizeof(int),    ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(hValC.data(),    nnzC * sizeof(float),    dValC,    nnzC * sizeof(float),  ACL_MEMCPY_DEVICE_TO_HOST);

    LOG_PRINT("\nResult C (CSR):\n");
    LOG_PRINT("  rowPtr: ");
    for (int i = 0; i <= m; i++) {
        LOG_PRINT("%d ", hRowPtrC[i]);
    }
    LOG_PRINT("\n  colInd: ");
    for (int i = 0; i < nnzC; i++) {
        LOG_PRINT("%d ", hColIndC[i]);
    }
    LOG_PRINT("\n  val:    ");
    for (int i = 0; i < nnzC; i++) {
        LOG_PRINT("%.1f ", hValC[i]);
    }
    LOG_PRINT("\n");

    // 10. Clean up resources
    aclsparseDestroyMatDescr(descrA);
    aclsparseDestroyMatDescr(descrB);
    aclsparseDestroyMatDescr(descrC);

    if (dRowPtrA)  aclrtFree(dRowPtrA);
    if (dColIndA)  aclrtFree(dColIndA);
    if (dValA)     aclrtFree(dValA);
    if (dRowPtrB)  aclrtFree(dRowPtrB);
    if (dColIndB)  aclrtFree(dColIndB);
    if (dValB)     aclrtFree(dValB);
    if (dRowPtrC)  aclrtFree(dRowPtrC);
    if (dColIndC)  aclrtFree(dColIndC);
    if (dValC)     aclrtFree(dValC);
    if (dWorkspace) aclrtFree(dWorkspace);
    if (dPBuffer)   aclrtFree(dPBuffer);

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCsrgeam2Test(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCsrgeam2Test failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
bufferSize = 16 bytes
nnzC = 5

Result C (CSR):
  rowPtr: 0 2 4 5
  colInd: 0 2 0 1 0
  val:    1.0 7.0 6.0 4.0 3.0
```
