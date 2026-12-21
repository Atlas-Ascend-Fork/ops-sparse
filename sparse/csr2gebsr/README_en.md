# Csr2gebsr Operator

## Operator Overview

The csr2gebsr operator converts a sparse matrix in CSR (Compressed Sparse Row) format to the GEBSR (General Block Sparse Row) format, that is, the blocked CSR format. CSR stores data in units of single non-zero elements, and GEBSR stores data in units of `rowBlockDim × colBlockDim` blocks, skipping all-zero blocks to achieve compression. The operator references the `cusparse<t>csr2gebsr` interface of CUDA cusparse.

The operator adopts the Legacy three-step API (aligned with cuSPARSE):
1. **bufferSize**: queries the workspace size (pure Host computation)
2. **Nnz**: computes `bsrRowPtrC` and the number of non-zero blocks `nnzb`
3. **Convert**: fills `bsrColIndC` + `bsrValC`

The `dir` parameter specifies the memory layout within a block: ROW = row-major order, and COLUMN = column-major order.

### Supported data types

| Data type | Precision version prefix | Element size |
|----------|-------------|----------|
| float32 | S | 4B |
| float16 | H | 2B |
| bfloat16 | Bh | 2B |
| int32 | I | 4B |
| complex64 (`aclsparseComplex64`) | C | 8B |

### Supported product series

| Product series | NPU architecture | Architecture directory |
|----------|----------|----------|
| Ascend 950PR&950DT products | dav-3510 | arch35 |

## Operator Execution Interfaces

The operator provides 9 public interfaces in total (Legacy three-step method, 4 precision versions × bufferSize + Convert, and 1 type-independent Nnz):

| Interface | Description |
|------|------|
| `aclsparse{S\|H\|Bh\|I}csr2gebsr_bufferSize` | Queries the workspace size (4 precision versions) |
| `aclsparseXcsr2gebsrNnz` | Computes bsrRowPtrC and nnzb (type-independent) |
| `aclsparse{S\|H\|Bh\|I}csr2gebsr` | Performs the CSR→GEBSR conversion (4 precision versions) |

### aclsparseScsr2gebsr_bufferSize

#### Product support

| Product series | Support status |
|----------|----------|
| Ascend 950PR&950DT products | Supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseScsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n, const aclsparseMatDescr_t descrA,
    const float *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    int rowBlockDim, int colBlockDim, size_t *pBufferSizeInBytes);
```

> `aclsparseHcsr2gebsr_bufferSize` / `aclsparseBhcsr2gebsr_bufferSize` / `aclsparseIcsr2gebsr_bufferSize` have the same parameters, with only the type of `csrValA` different (`const void*` or `const int*`).

#### Parameter description

| Parameter | Input/Output | Type | Description |
|------|-----------|------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle; it cannot be nullptr |
| dir | Input | aclsparseDirection_t | Memory layout within a block (ROW or COLUMN) |
| m | Input | int | Number of matrix rows, m >= 0 |
| n | Input | int | Number of matrix columns, n >= 0 |
| descrA | Input | aclsparseMatDescr_t | Input matrix descriptor; type must be GENERAL |
| csrValA | Input | const float* | CSR non-zero value array (not read by this function, can be nullptr) |
| csrRowPtrA | Input | const int* | CSR row offset array with length m+1; it cannot be nullptr when m > 0 |
| csrColIndA | Input | const int* | CSR column index array (not read by this function, can be nullptr) |
| rowBlockDim | Input | int | Block row dimension, > 0 |
| colBlockDim | Input | int | Block column dimension, > 0 |
| pBufferSizeInBytes | Output | size_t* | Required workspace size in bytes; it cannot be nullptr |

#### Constraints

- `m >= 0` and `n >= 0`
- `rowBlockDim > 0` and `colBlockDim > 0`
- `m`, `n`, `rowBlockDim`, and `colBlockDim` are each ≤ INT32_MAX/2
- The matrixType of `descrA` must be GENERAL, and indexBase must be ZERO or ONE
- `csrRowPtrA` cannot be nullptr when `m > 0`

### aclsparseXcsr2gebsrNnz

#### Product support

| Product series | Support status |
|----------|----------|
| Ascend 950PR&950DT products | Supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseXcsr2gebsrNnz(
    aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n,
    const aclsparseMatDescr_t descrA,
    const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseMatDescr_t descrC,
    int *bsrRowPtrC,
    int rowBlockDim, int colBlockDim,
    int *nnzTotalDevHostPtr,
    void *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Type | Description |
|------|-----------|------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle; it cannot be nullptr |
| dir | Input | aclsparseDirection_t | Memory layout within a block (ROW or COLUMN) |
| m | Input | int | Number of matrix rows, m >= 0 |
| n | Input | int | Number of matrix columns, n >= 0 |
| descrA | Input | aclsparseMatDescr_t | Input matrix descriptor |
| csrRowPtrA | Input | const int* | CSR row offset array with length m+1; it cannot be nullptr when m > 0 |
| csrColIndA | Input | const int* | CSR column index array; a valid pointer must be provided when nnz > 0 |
| descrC | Input | aclsparseMatDescr_t | Output matrix descriptor; it cannot be nullptr |
| bsrRowPtrC | Output | int* | Block row offset array with length mb+1; it cannot be nullptr |
| rowBlockDim | Input | int | Block row dimension, > 0 |
| colBlockDim | Input | int | Block column dimension, > 0 |
| nnzTotalDevHostPtr | Output | int* | Output pointer for the number of non-zero blocks; nullptr omits the total writeback |
| pBuffer | Input | void* | Workspace; it cannot be nullptr |

#### Constraints

- Same constraints as bufferSize
- `descrC` cannot be nullptr, and matrixType must be GENERAL
- `bsrRowPtrC` cannot be nullptr
- `nnzTotalDevHostPtr` may be nullptr; otherwise it must be a host pointer in HOST mode or a device pointer in DEVICE mode
- `pBuffer` cannot be nullptr
- The pointer type of `nnzTotalDevHostPtr` must be consistent with the `aclsparseSetPointerMode` setting: pass a host pointer in HOST mode (the operator returns nnzb by D2H), and pass a device pointer in DEVICE mode (the operator returns it by D2D)
- HOST mode with a non-null total pointer synchronizes to return nnzb; DEVICE mode or a null total pointer submits Nnz asynchronously, including zero-NNZ inputs with a nonzero shape and `csrColIndA == nullptr`. Synchronize the stream or read back nnzb before using the outputs.

### aclsparseScsr2gebsr

#### Product support

| Product series | Support status |
|----------|----------|
| Ascend 950PR&950DT products | Supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseScsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n,
    const aclsparseMatDescr_t descrA,
    const float *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseMatDescr_t descrC,
    float *bsrValC, int *bsrRowPtrC, int *bsrColIndC,
    int rowBlockDim, int colBlockDim,
    void *pBuffer);
```

> `aclsparseHcsr2gebsr` / `aclsparseBhcsr2gebsr` / `aclsparseIcsr2gebsr` have the same parameters, with only the types of `csrValA`/`bsrValC` different.

#### Parameter description

| Parameter | Input/Output | Type | Description |
|------|-----------|------|------|
| handle | Input | aclsparseHandle_t | ops-sparse library context handle; it cannot be nullptr |
| dir | Input | aclsparseDirection_t | Memory layout within a block (ROW or COLUMN) |
| m | Input | int | Number of matrix rows, m >= 0 |
| n | Input | int | Number of matrix columns, n >= 0 |
| descrA | Input | aclsparseMatDescr_t | Input matrix descriptor |
| csrValA | Input | const float* | CSR non-zero value array; it cannot be nullptr when nnz > 0 |
| csrRowPtrA | Input | const int* | CSR row offset array with length m+1; it cannot be nullptr when m > 0 |
| csrColIndA | Input | const int* | CSR column index array; it cannot be nullptr when nnz > 0 |
| descrC | Input | aclsparseMatDescr_t | Output matrix descriptor |
| bsrValC | Output | float* | GEBSR non-zero block value array with length nnzb×rowBlockDim×colBlockDim; it cannot be nullptr when nnzb > 0 |
| bsrRowPtrC | Input/Output | int* | Block row offset array with length mb+1; it cannot be nullptr |
| bsrColIndC | Output | int* | Block column index array with length nnzb; it cannot be nullptr when nnzb > 0 |
| rowBlockDim | Input | int | Block row dimension, > 0 |
| colBlockDim | Input | int | Block column dimension, > 0 |
| pBuffer | Input | void* | Workspace; it cannot be nullptr |

#### Constraints

- Same constraints as Nnz
- `csrRowPtrA` cannot be nullptr when `m > 0`; `csrValA` and `csrColIndA` cannot be nullptr when `nnz > 0`
- `bsrValC` and `bsrColIndC` cannot be nullptr when `nnzb > 0`. For a nonzero shape with null data pointers, CSR row endpoints are read on the handle stream and synchronized to confirm nnz is zero. Calls with all data pointers present remain asynchronous.
- The kernel is skipped when `m == 0 || n == 0`, and SUCCESS is returned directly
- This API depends on the preceding Nnz having completed on the stream, and the caller must synchronize the stream before the call

### Returns

| Return value | Description |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | The operation succeeds |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | handle is nullptr |
| ACL_SPARSE_STATUS_INVALID_VALUE | Invalid parameter (negative value, illegal enum, nullptr pointer, or dimension overflow) |
| ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED | The matrix type is not GENERAL |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | An aclrt API call fails |
| ACL_SPARSE_STATUS_INTERNAL_ERROR | Internal error (for example, obtaining the core count fails) |

### Workspace computation formula

- Workspace is `512 B` when `m == 0 || n == 0 || rowBlockDim <= 32`.
- Otherwise it is `512 + cores × nb × sizeof(int32_t)` bytes, where `nb = ceil(n / colBlockDim)`.
- `cores = min(clamp(aivCoreNum, 1, 64), max(1, floor(64 MiB / (nb × sizeof(int32_t)))))`.
- The fixed region holds nnzb and partial sums; each fallback core reuses one marker array of length `nb`.

### Input data contract

The caller must ensure the following (the Host side cannot validate device data content):
- Column indices within a CSR row must be in ascending order (the Convert phase relies on binary search to locate the target block)
- Each element of `csrColIndA` (after subtracting baseA) must fall within the range `[0, n)`

## Implementation architecture

The implementation adopts a SIMT three-layer structure (class-based Dispatcher + asc_vf_call hybrid programming mode) with 3 kernels in total:

1. **Kernel 1 (Nnz CountBlocksPerRow)**: scans CSR rows block row by block row, marks non-zero blocks with the marker array, and counts the number of non-zero blocks `nnzBlocksPerRow` per row. Multiple cores split work in parallel by block row `mb`.

2. **Kernel 2 (PrefixSum)**: computes the exclusive prefix sum of `nnzBlocksPerRow` to generate `bsrRowPtrC` and returns `nnzb`.
   - `mb ≤ 128` (useBlocks == 1): degenerate serial path, a single kernel O(mb)
   - `mb > 128` (useBlocks > 1): fused parallel path, Phase1→SyncAll→Phase2→SyncAll→Phase3 within a single kernel

3. **Kernel 3 (Convert)**: iterates over CSR non-zero elements, uses the marker to perform BinarySearch to locate the target block position, and fills `bsrColIndC` and `bsrValC` (arranging data within a block in the ROW/COLUMN direction specified by dir).

## Invocation example

The example code is as follows, for reference only. For the detailed build and execution process, see [Build and Run Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include <iostream>
#include <memory>

#define CHECK_ACL(ret, msg) do { if ((ret) != ACL_SUCCESS) { \
    std::cerr << msg << ": " << ret << std::endl; return ret; } } while(0)
#define CHECK_SPARSE(ret, msg) do { if ((ret) != ACL_SPARSE_STATUS_SUCCESS) { \
    std::cerr << msg << ": " << ret << std::endl; return ret; } } while(0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}
    ~AclContext() {
        if (stream_) aclrtDestroyStream(stream_);
        if (deviceSet_) aclrtResetDevice(deviceId_);
        if (aclInited_) aclFinalize();
    }
    aclError Init() {
        auto ret = aclInit(nullptr);
        CHECK_ACL(ret, "aclInit failed");
        aclInited_ = true;
        ret = aclrtSetDevice(deviceId_);
        CHECK_ACL(ret, "aclrtSetDevice failed");
        deviceSet_ = true;
        ret = aclrtCreateStream(&stream_);
        CHECK_ACL(ret, "aclrtCreateStream failed");
        return ACL_SUCCESS;
    }
    aclrtStream Stream() const { return stream_; }
private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct DeviceBufferDeleter {
    void operator()(void* p) const { if (p) aclrtFree(p); }
};
using DeviceUPtr = std::unique_ptr<void, DeviceBufferDeleter>;

static DeviceUPtr AllocDevice(size_t bytes) {
    void* p = nullptr;
    aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    return DeviceUPtr(p);
}

static DeviceUPtr CopyToDevice(const void* host, size_t bytes) {
    auto d = AllocDevice(bytes);
    if (d) aclrtMemcpy(d.get(), bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    return d;
}

int Csr2GebsrTest(AclContext& ctx) {
    aclrtStream stream = ctx.Stream();

    aclsparseHandle_t rawHandle = nullptr;
    CHECK_SPARSE(aclsparseCreate(&rawHandle), "aclsparseCreate failed");
    std::unique_ptr<aclsparseContext, aclsparseStatus_t(*)(aclsparseHandle_t)> handle(
        rawHandle, aclsparseDestroy);
    aclsparseSetStream(handle.get(), stream);
    aclsparseSetPointerMode(handle.get(), ACL_SPARSE_POINTER_MODE_HOST);

    // 4x4 CSR matrix:
    //   1 0 0 0
    //   0 0 0 0
    //   0 0 0 2
    //   0 0 0 0
    int m = 4, n = 4, nnz = 2;
    int rowBlockDim = 2, colBlockDim = 2;
    int h_csrRowPtr[] = {0, 1, 1, 1, 2};
    int h_csrColInd[] = {0, 3};
    float h_csrVal[] = {1.0f, 2.0f};

    aclsparseMatDescr_t descrA = nullptr, descrC = nullptr;
    aclsparseCreateMatDescr(&descrA);
    aclsparseSetMatType(descrA, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatIndexBase(descrA, ACL_SPARSE_INDEX_BASE_ZERO);
    aclsparseCreateMatDescr(&descrC);
    aclsparseSetMatType(descrC, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatIndexBase(descrC, ACL_SPARSE_INDEX_BASE_ZERO);

    auto d_rowPtr = CopyToDevice(h_csrRowPtr, 5 * sizeof(int));
    auto d_colInd = CopyToDevice(h_csrColInd, 2 * sizeof(int));
    auto d_csrVal = CopyToDevice(h_csrVal, 2 * sizeof(float));

    // Step 1: bufferSize
    size_t bufSize = 0;
    CHECK_SPARSE(aclsparseScsr2gebsr_bufferSize(handle.get(), ACL_SPARSE_DIRECTION_ROW,
        m, n, descrA, reinterpret_cast<float*>(d_csrVal.get()),
        reinterpret_cast<int*>(d_rowPtr.get()), reinterpret_cast<int*>(d_colInd.get()),
        rowBlockDim, colBlockDim, &bufSize), "bufferSize failed");
    auto d_buffer = AllocDevice(bufSize);

    // Step 2: Nnz
    int mb = (m + rowBlockDim - 1) / rowBlockDim;
    auto d_bsrRowPtr = AllocDevice((mb + 1) * sizeof(int));
    int nnzb = 0;
    CHECK_SPARSE(aclsparseXcsr2gebsrNnz(handle.get(), ACL_SPARSE_DIRECTION_ROW,
        m, n, descrA, reinterpret_cast<int*>(d_rowPtr.get()),
        reinterpret_cast<int*>(d_colInd.get()), descrC,
        reinterpret_cast<int*>(d_bsrRowPtr.get()),
        rowBlockDim, colBlockDim, &nnzb, d_buffer.get()), "Nnz failed");
    aclrtSynchronizeStream(stream);

    // Step 3: Convert
    int blockSize = rowBlockDim * colBlockDim;
    auto d_bsrColInd = AllocDevice(nnzb * sizeof(int));
    auto d_bsrVal = AllocDevice(nnzb * blockSize * sizeof(float));
    CHECK_SPARSE(aclsparseScsr2gebsr(handle.get(), ACL_SPARSE_DIRECTION_ROW,
        m, n, descrA, reinterpret_cast<float*>(d_csrVal.get()),
        reinterpret_cast<int*>(d_rowPtr.get()), reinterpret_cast<int*>(d_colInd.get()),
        descrC, reinterpret_cast<float*>(d_bsrVal.get()),
        reinterpret_cast<int*>(d_bsrRowPtr.get()), reinterpret_cast<int*>(d_bsrColInd.get()),
        rowBlockDim, colBlockDim, d_buffer.get()), "Convert failed");
    aclrtSynchronizeStream(stream);

    // Read back
    int h_bsrRowPtr[3], h_bsrColInd[2];
    float h_bsrVal[8];
    aclrtMemcpy(h_bsrRowPtr, 3*sizeof(int), d_bsrRowPtr.get(), 3*sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(h_bsrColInd, 2*sizeof(int), d_bsrColInd.get(), 2*sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(h_bsrVal, 8*sizeof(float), d_bsrVal.get(), 8*sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    std::cout << "nnzb=" << nnzb
              << " bsrRowPtr=[" << h_bsrRowPtr[0] << "," << h_bsrRowPtr[1] << "," << h_bsrRowPtr[2] << "]"
              << " bsrColInd=[" << h_bsrColInd[0] << "," << h_bsrColInd[1] << "]" << std::endl;

    aclsparseDestroyMatDescr(descrA);
    aclsparseDestroyMatDescr(descrC);
    return 0;
}

int main() {
    AclContext ctx(0);
    CHECK_ACL(ctx.Init(), "AclContext Init failed");
    return Csr2GebsrTest(ctx);
}
```

## Compilation and running

```bash
# Compile the operator package
bash build.sh --pkg --soc=ascend950 --ops=csr2gebsr

# Run the tests
bash build.sh --soc=ascend950 --ops=csr2gebsr --run
```

## Test coverage

The test files reside in `test/csr2gebsr/`, adopt the GTest + CSV parameterized test framework, and all pass on real arch35 devices.

### Test structure

| File | Description |
|------|------|
| `csr2gebsr_param.h` | CSV parameter struct |
| `csr2gebsr_golden.h` | CPU golden computation |
| `dtype_utils.h` | dtype conversion utilities (float ↔ FP16/BF16/INT32) |
| `arch35/csr2gebsr_test.csv` | L0/L1 correctness cases |
| `arch35/csr2gebsr_npu_wrapper.h` | NPU three-step execution wrapper |
| `arch35/csr2gebsr_test.cpp` | GTest main tests (including exception tests + performance collection) |

### L0/L1 correctness tests

| Level | Coverage dimension |
|------|----------|
| L0 | Basic functionality: four types FP32/FP16/BF16/INT32 × ROW/COLUMN × 0-based/1-based |
| L0 | Block dimensions: 1×1 / 2×2 / 2×3 / 3×2 / 3×3 / 4×4 / 1×2 / 2×1 |
| L0 | Boundaries: empty matrix / m=0 / n=0 / m=n=0 / single element / with empty rows / diagonal matrix / fully dense matrix |
| L0 | Index base combinations: (0,0) / (1,1) / (0,1) / (1,0) |
| L1 | Medium scale: 300×300 / 516×516 / 1000×10 |
| L1 | Large scale: 302×302 / 1000×10 b1×1 (PrefixSum parallel path) |

### L2 exception tests

| Test category | Coverage content |
|----------|----------|
| Null pointer | handle / descrA / descrC / csrRowPtrA / bsrRowPtrC / pBuffer / pBufferSizeInBytes being nullptr |
| Invalid dimension | m < 0 / n < 0 |
| Invalid block dimension | rowBlockDim == 0 / colBlockDim == 0 |
| Invalid enum | dir being an illegal value / indexBase being an illegal value |
| Matrix type | type not GENERAL (SYMMETRIC) |
| Dimension overflow | m/n/blockDim > INT32_MAX/2 |
| Convert null pointer | csrValA / csrColIndA / bsrValC / bsrColIndC being nullptr (when nnz > 0) |

### Data type coverage

| Data type | Case count | Description |
|----------|--------|------|
| FP32 | 14 | Primary type, covering all dimension combinations |
| FP16 | 4 | Including COLUMN / 1-based |
| BF16 | 4 | Including COLUMN / 1-based |
| INT32 | 4 | Including COLUMN / 1-based |

### Special path tests

| Test | Coverage content |
|------|----------|
| PointerModeDeviceNnzb | DEVICE pointer mode D2D return of nnzb (non-empty + m=0 empty matrix) |
| NnzNullCsrColIndAEmpty | nnz=0 + null csrColIndA legal path |
| PerfSweep | Performance collection framework (warmup + measure, JSON output) |

## Directory structure

```
sparse/csr2gebsr/
├── README.md
└── arch35/
    ├── csr2gebsr.h
    ├── csr2gebsr_host.cpp
    ├── csr2gebsr_kernel.cpp
    ├── csr2gebsr_kernel.h
    └── csr2gebsr_tiling_data.h

test/csr2gebsr/
├── CMakeLists.txt
├── csr2gebsr_golden.h
├── csr2gebsr_param.h
├── dtype_utils.h
└── arch35/
    ├── csr2gebsr_npu_wrapper.h
    ├── csr2gebsr_test.cpp
    └── csr2gebsr_test.csv
```

### aclsparseCcsr2gebsr_bufferSize / aclsparseXcsr2gebsrNnz / aclsparseCcsr2gebsr (Complex64)

#### Function prototype

```cpp
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64 *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64 *csrValA,
    const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseMatDescr_t descrC, aclsparseComplex64 *bsrValC,
    int *bsrRowPtrC, int *bsrColIndC, int rowBlockDim, int colBlockDim,
    void *pBuffer);
```

#### Semantics, workspace and boundary notes

- **Block mapping and layout**: `mb = ceil(m / rowBlockDim)`, `nb = ceil(n / colBlockDim)`. Entries are grouped by stored coordinates `(r // rowBlockDim, c // colBlockDim)`; explicit zeros (`±0.0`), `NaN`, and `±Inf` all participate in the block-structure accounting and are carried as raw 64-bit bit-level copies; coordinates inside a block that are not hit, and tail blocks of a non-exact division, are padded with complex zero `+0.0+0.0i`. `dir = ROW` lays out by `lr * colBlockDim + lc`, `dir = COLUMN` by `lc * rowBlockDim + lr`.
- **Index base and empty boundary**: `descrA` and `descrC` each independently support 0-based / 1-based indexing; when `m == 0` or `n == 0`, all `mb + 1` entries of `bsrRowPtrC` are filled with `baseC` and `nnzb = 0` is written.
- **Pointer mode and asynchronous semantics**: `aclsparseXcsr2gebsrNnz` supports `HOST`, `DEVICE`, and `nnzTotalDevHostPtr == nullptr` (the caller can obtain `nnzb` from `bsrRowPtrC[mb] - bsrRowPtrC[0]`); in `HOST` mode with a non-null total pointer, the D2H copy and stream synchronization complete internally, while `DEVICE`/`nullptr` and `aclsparseCcsr2gebsr` are submitted asynchronously to `handle->stream`.
- **Null-data-pointer exception**: Zero-NNZ inputs with a nonzero shape allow `csrColIndA == nullptr`; Nnz retains the asynchronous semantics above. Convert synchronously verifies zero NNZ and then returns when its data pointers are null; no synchronization is added when all data pointers are present.
- **O(1) zero-marking workspace upper bound**: For `rowBlockDim <= 32`, a warp-parallel K-way merge is used and the workspace is a constant `512 B` at every size; for `rowBlockDim > 32` it falls back to a per-core sharded marker array whose core count is limited by a `64 MiB` marker budget; if a single core's marker array already exceeds that budget, one complete array must still be allocated.
- **Error validation**: Strictly validates null pointers, invalid descriptors/directions/index bases, negative extents, non-positive block dimensions, and `int32`/byte-product overflow.
