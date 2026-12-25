# Tridiagonal Linear System Solver Operator without Pivoting (Multiple RHS)

## Operator Overview

The gtsv2_nopivot operator solves a single tridiagonal linear system and supports multiple right-hand sides (Multiple Right-Hand Sides). Given an m × m tridiagonal matrix **A** and an m × n dense right-hand side matrix **B**, the operator solves:

**A · X = B**

The tridiagonal matrix **A** is represented by three diagonals:

- `dl`: sub-diagonal, dl[0] must be 0
- `d`: main diagonal
- `du`: super-diagonal, du[m-1] must be 0

B is a dense matrix (ldb × n) in **column-major** layout, and the solution X overwrites B in place.

The operator uses the **Thomas algorithm** (a simplified LU decomposition without pivoting), solves each RHS column independently, and the flow consists of two steps:

1. **Forward Elimination (Forward Sweep)**: modify the main diagonal and the right-hand side row by row
2. **Backward Substitution**: solve x step by step upward from the last row

Multi-core parallelism is distributed along the RHS column count n, and each AI Core processes a group of consecutive RHS columns.

This operator includes the following APIs:

| API | Brief Description |
|--------|---------|
| aclsparseSgtsv2Nopivot | Solves tridiagonal linear systems (FP32), Thomas algorithm |
| aclsparseSgtsv2Nopivot_bufferSizeExt | Queries the workspace size required by aclsparseSgtsv2Nopivot |
| aclsparseCgtsv2_nopivot | Solves tridiagonal linear systems (complex64, no-pivot, single-kernel hybrid parallel solver); exported C symbol name is `aclsparseCgtsv2_nopivot` |
| aclsparseCgtsv2_nopivot_bufferSizeExt | Queries the workspace size required by aclsparseCgtsv2_nopivot (`AlignUp128(16 * m)` bytes, independent of `nrhs`); exported C symbol name is `aclsparseCgtsv2_nopivot_bufferSizeExt` |

> **C Exported Symbol Note**: `aclsparseCgtsv2_nopivot` and `aclsparseCgtsv2_nopivot_bufferSizeExt` are the exact complex64 C exported symbol names specified by the community task and acceptance tools (preserving the current ABI so callers and dynamic loaders can confirm the full symbol names directly from the table above).

## Operator Execution APIs

### aclsparseSgtsv2Nopivot

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsv2Nopivot(
    aclsparseHandle_t handle,
    int m, int n,
    const float *dl, const float *d, const float *du,
    float *B, int ldb, void *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library, carrying the stream | Host memory |
| m | Input | int | Size of the linear system (number of rows = number of columns); must be ≥ 3 | Host memory |
| n | Input | int | Number of RHS columns; must be ≥ 1 | Host memory |
| dl | Input | const float* | Sub-diagonal array [m]; dl[0] must be set to 0 before the call | Device memory |
| d | Input | const float* | Main diagonal array [m] | Device memory |
| du | Input | const float* | Super-diagonal array [m]; du[m-1] must be set to 0 before the call | Device memory |
| B | Input/Output | float* | Right-hand side b (input) / solution X (output), of size ldb × n (column-major). On input, it is the right-hand side matrix B, and after the computation, it is overwritten in place with the solution matrix X | Device memory |
| ldb | Input | int | Leading dimension of B; must be ≥ max(1, m) | Host memory |
| pBuffer | Input | void* | Workspace buffer whose address must be 128-byte aligned. For valid inputs (m >= 3), it must be a valid pointer whose size is no less than the bytes returned by bufferSizeExt | Device memory |

#### Constraints

- m ≥ 3
- n ≥ 1
- ldb ≥ max(1, m)
- None of dl, d, du, or B can be nullptr
- When m > 1, pBuffer cannot be nullptr, and the address must be a multiple of 128 bytes
- The size of pBuffer must be ≥ the value returned by `aclsparseSgtsv2Nopivot_bufferSizeExt`
- dl[0] must be set to 0 before the call
- du[m-1] must be set to 0 before the call
- An empty `handle` returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`. Invalid dimensions, pointers, or alignment return `ACL_SPARSE_STATUS_INVALID_VALUE`. Failure to obtain the AIV core count returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`. Failure to launch the kernel returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- The Thomas algorithm is **an elimination method without pivoting** and is numerically stable only for **diagonally dominant** or **well-conditioned** tridiagonal matrices. The operator does not provide any protection for singular matrices. If any pivot is zero or nearly zero during forward elimination or backward substitution, IEEE-754 division by zero produces Inf/NaN in the output. **The caller must ensure that the input tridiagonal matrix is well-conditioned; otherwise, the precision of this RHS column is unpredictable**.

### aclsparseSgtsv2Nopivot_bufferSizeExt

#### Product support

- Ascend 950PR&950DT products: Supported
- Atlas A3 products: Not supported
- Atlas A2 products: Not supported

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsv2Nopivot_bufferSizeExt(
    aclsparseHandle_t handle,
    int m, int n,
    const float *dl, const float *d, const float *du,
    const float *B, int ldb,
    size_t *pBufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|----------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library | Host memory |
| m | Input | int | Size of the linear system (number of rows = number of columns); must be ≥ 3 | Host memory |
| n | Input | int | Number of RHS columns; must be ≥ 1 | Host memory |
| dl | Input | const float* | Sub-diagonal array [m]; dl[0] must be 0 | Device memory |
| d | Input | const float* | Main diagonal array [m] | Device memory |
| du | Input | const float* | Super-diagonal array [m]; du[m-1] must be 0 | Device memory |
| B | Input | const float* | Right-hand side matrix [ldb × n] (column-major) | Device memory |
| ldb | Input | int | Leading dimension of B; must be ≥ max(1, m) | Host memory |
| pBufferSizeInBytes | Output | size_t* | Outputs the workspace size (bytes) required by aclsparseSgtsv2Nopivot; cannot be nullptr | Host memory |

#### Constraints

- m ≥ 3
- n ≥ 1
- ldb ≥ max(1, m)
- None of dl, d, du, B, or pBufferSizeInBytes can be nullptr
- When m < 3, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- The returned workspace size already includes 128-byte alignment

## Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | No | Not applicable (this operator is a tridiagonal solver and does not use the CSR format) |
| COO | No | Not applicable (this operator is a tridiagonal solver and does not use the COO format) |
| CSC | No | Not applicable (this operator is a tridiagonal solver and does not use the CSC format) |
| Tridiagonal | Yes | Dense array representation using three diagonals (dl, d, du) |

## Multi-Precision Version List

| Precision Prefix | Data Type | Support |
|---------|---------|---------|
| S | float (FP32) | Supported (`aclsparseSgtsv2Nopivot`) |
| D | double (FP64) | Not supported |
| C | `aclsparseComplex64` (complex64, `{float real; float imag;}`, 8 bytes at offsets 0/4) | Supported (`aclsparseCgtsv2_nopivot`) |
| Z | `aclsparseDoubleComplex` (complex128) | Not supported |

Currently, both the S prefix (FP32) and C prefix (complex64) versions are implemented.

## Complex API Description (`aclsparseCgtsv2_nopivot`)

### Function Prototypes

```cpp
// include/cann_ops_sparse.h: typedef struct aclsparseComplex64 { float real; float imag; } aclsparseComplex64;
// Layout: sizeof == 8, offsetof(real) == 0, offsetof(imag) == 4,
// byte-compatible with aclsparseComplex, cuComplex, and torch.complex64.

aclsparseStatus_t aclsparseCgtsv2_nopivot_bufferSizeExt(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* B,
    int ldb, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2_nopivot(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* B,
    int ldb, void* pBuffer);
```

### Workspace Formula and Constraints

- Workspace formula: `bufferSizeInBytes = AlignUp128(16 * (size_t)m)`, depending solely on `m` and independent of `nrhs`, `ldb`, and matrix family.
  - For `m <= 4096`, all intermediate states stay in on-chip registers / UB (up to 176.1 KB <= 248 KB available UB), and GM workspace is retained as the contract-aligned buffer;
  - For `m > 4096`, `pBuffer` stores shared `w[m]` and `d'[m]` (`16 * m` bytes total), while multiple RHS columns are solved in place with zero per-RHS workspace;
  - Across the full acceptance domain (`m <= 2^20`), the intrinsic workspace upper bound is `16,777,216` bytes (16 MiB), well within the 128 MiB L2 cache of Ascend 950PR_9579.
- Constraints: `m >= 3`, `nrhs >= 1`, `ldb >= m`, non-null `dl/d/du/B/pBuffer`, no byte/address-span overflow, `dl`, `d`, `du`, `B`, and `pBuffer` must be pairwise non-overlapping (i.e., no overlap among `dl`/`d`/`du`, no overlap between `B` and `dl`/`d`/`du`/`pBuffer`, and no overlap between `pBuffer` and `dl`/`d`/`du`/`B`), 128-byte aligned `pBuffer`, asynchronous execution on the handle-bound stream, and bit-exact preservation of coefficients and padding rows `[m, ldb)`.
- Without pivoting, this solver targets strictly diagonally dominant or well-conditioned tridiagonal systems; zero pivots or ill-conditioned matrices propagate IEEE-754 `Inf`/`NaN` without pivoting replacement.

## Invocation example

The example code is for reference only. For details about compilation and running, see [Compiling and Running a Sample](../../docs/en/install/quick_install.md).

```cpp
#include <cstdio>
#include <cstdlib>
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

int aclsparseSgtsv2NopivotTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. Prepare host data
    //    Example: m=4, n=2, solving a 4x4 tridiagonal system (2 RHS columns)
    //
    //    Tridiagonal matrix A:
    //    [ 2  1  0  0]
    //    [ 1  2  1  0]
    //    [ 0  1  2  1]
    //    [ 0  0  1  2]
    //
    //    RHS matrix B (column-major, ldb=4):
    //    Column 1: [1, 0, 0, 1]^T
    //    Column 2: [2, 1, 0, 0]^T

    const int m = 4;
    const int n = 2;
    const int ldb = 4;

    // dl: sub-diagonal [m], dl[0] must be 0
    std::vector<float> hDl = {0.0f, 1.0f, 1.0f, 1.0f};

    // d: main diagonal [m]
    std::vector<float> hD = {2.0f, 2.0f, 2.0f, 2.0f};

    // du: super-diagonal [m], du[m-1] must be 0
    std::vector<float> hDu = {1.0f, 1.0f, 1.0f, 0.0f};

    // B: right-hand side [ldb * n] column-major
    //    Column 0: [1, 0, 0, 1], Column 1: [2, 1, 0, 0]
    std::vector<float> hB(ldb * n, 0.0f);
    hB[0] = 1.0f;  hB[4] = 2.0f;
    hB[1] = 0.0f;  hB[5] = 1.0f;
    hB[2] = 0.0f;  hB[6] = 0.0f;
    hB[3] = 1.0f;  hB[7] = 0.0f;

    // 3. Allocate device memory and copy data
    const size_t diagSize = static_cast<size_t>(m) * sizeof(float);
    const size_t bSize = static_cast<size_t>(ldb) * n * sizeof(float);

    void *dDl = nullptr, *dD = nullptr, *dDu = nullptr, *dB = nullptr;
    aclrtMalloc(&dDl, diagSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dD,  diagSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dDu, diagSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB,  bSize,    ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(dDl, diagSize, hDl.data(), diagSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dD,  diagSize, hD.data(),  diagSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDu, diagSize, hDu.data(), diagSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dB,  bSize,    hB.data(),  bSize,    ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. Query the required buffer size
    size_t bufferSize = 0;
    sparseRet = aclsparseSgtsv2Nopivot_bufferSizeExt(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        m, n,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<const float*>(dB),
        ldb, &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 5. Allocate and initialize the workspace buffer
    void *pBuffer = nullptr;
    if (bufferSize > 0) {
        aclrtMalloc(&pBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 6. Call the operator to solve (B is overwritten in place with the solution X)
    sparseRet = aclsparseSgtsv2Nopivot(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        m, n,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<float*>(dB),
        ldb, pBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSgtsv2Nopivot failed. ERROR: %d\n", sparseRet);
              if (pBuffer) aclrtFree(pBuffer); return sparseRet);

    // 7. Synchronize and read the result
    aclrtSynchronizeStream(stream);

    std::vector<float> hResult(ldb * n, 0.0f);
    aclrtMemcpy(hResult.data(), bSize, dB, bSize, ACL_MEMCPY_DEVICE_TO_HOST);

    // Print the solution vector (column-major: m elements per column)
    for (int j = 0; j < n; j++) {
        LOG_PRINT("RHS column %d solution:\n", j);
        for (int i = 0; i < m; i++) {
            LOG_PRINT("  X[%d][%d] = %f\n", i, j, hResult[i + j * ldb]);
        }
    }

    // 8. Clean up
    if (pBuffer) aclrtFree(pBuffer);
    aclrtFree(dDl);
    aclrtFree(dD);
    aclrtFree(dDu);
    aclrtFree(dB);

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseSgtsv2NopivotTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSgtsv2NopivotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows:

```
RHS column 0 solution:
  X[0][0] = 0.600000
  X[1][0] = -0.200000
  X[2][0] = -0.200000
  X[3][0] = 0.600000
RHS column 1 solution:
  X[0][1] = 1.000000
  X[1][1] = 0.000000
  X[2][1] = 0.000000
  X[3][1] = 0.000000
```
