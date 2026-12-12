# Complex tridiagonal batched solver (Interleaved Batch)

## Overview

cgtsv_interleaved_batch solves a batch of independent complex (complex64) tridiagonal linear systems. Given `batchCount` tridiagonal matrices **A^(k)** and right-hand sides **b^(k)**, it solves

**A^(k) · x^(k) = b^(k)**, k = 0, 1, ..., batchCount - 1

Each **A^(k)** is an m x m matrix described by three diagonals:

- `dl`: sub-diagonal
- `d`: main diagonal
- `du`: super-diagonal

The layout is **row-major interleaved**: every diagonal is a `[m][batchCount]` array and all batch elements of one row index are adjacent in memory.

```text
data[row][batch] = data[row * batchCount + batch]
```

`algo` selects the solver. The three algorithms are each implemented on their own and an `algo` value is never replaced by another one:

| algo | Algorithm | Notes |
|------|-----------|-------|
| 0 | Thomas | LU elimination without pivoting (forward sweep + back substitution); numerically stable only for diagonally dominant or well-conditioned matrices |
| 1 | LU | LU with partial pivoting (rows i and i+1 are swapped when the sub-diagonal entry has the larger modulus); the back substitution carries a second super-diagonal |
| 2 | QR | orthogonal triangularization by complex Givens rotations, followed by the back substitution of the upper band |

Complex division follows Smith's case-based scaling: when the operands stay within `2^-60 ~ 2^60` in modulus, `|z|^2` is formed directly; otherwise both are scaled by the larger component before dividing, which keeps the intermediate products in range. The modulus used for pivoting and for the Givens rotations is computed the same way.

Interfaces:

| Interface | Description |
|-----------|-------------|
| aclsparseCgtsvInterleavedBatch | Batched complex64 tridiagonal solve, Thomas / LU / QR selected by `algo` |
| aclsparseCgtsvInterleavedBatch_bufferSizeExt | Workspace size required by aclsparseCgtsvInterleavedBatch |

## Interfaces

### aclsparseCgtsvInterleavedBatch

#### Product support

- Ascend 950PR&950DT series: supported
- Atlas A3 series: not supported
- Atlas A2 series: not supported

#### Prototype

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace);
```

`aclsparseComplex64` is the public complex type: two `float` members `real` and `imag`, 8 bytes, member offsets 0 and 4 (asserted in the public header).

#### Parameters

| Parameter | Input/Output | Type | Description | Location |
|-----------|--------------|------|-------------|----------|
| handle | input | aclsparseHandle_t | ops-sparse library context carrying the stream | Host |
| algo | input | int | Solver: 0 = Thomas, 1 = LU with partial pivoting, 2 = QR | Host |
| m | input | int | System size (rows = columns), >= 1 | Host |
| dl | input/output | aclsparseComplex64* | Sub-diagonal, m x batchCount values (row-major interleaved). `dl[0][k]` (`dl[k]`, k = 0..batchCount-1) lies outside the band and is not read by the solver. The ABI declares the pointer writable; the content is unchanged by the solve | Device |
| d | input/output | aclsparseComplex64* | Main diagonal, m x batchCount values (row-major interleaved), never nullptr; the content is unchanged by the solve | Device |
| du | input/output | aclsparseComplex64* | Super-diagonal, m x batchCount values (row-major interleaved). `du[m-1][k]` (`du[(m-1)*batchCount + k]`) lies outside the band and is not read by the solver. The ABI declares the pointer writable; the content is unchanged by the solve | Device |
| x | input/output | aclsparseComplex64* | Right-hand side b on input, solution x on output, m x batchCount values (row-major interleaved). The solution overwrites b in place | Device |
| batchCount | input | int | Number of independent systems, >= 1 | Host |
| workspace | input | void* | Workspace buffer, 128-byte aligned, never nullptr, at least the byte count returned by bufferSizeExt | Device |

#### Constraints

- m >= 1
- batchCount >= 1
- algo is 0, 1 or 2; any other value returns `ACL_SPARSE_STATUS_INVALID_VALUE` and is never solved with a different algorithm
- `m x batchCount x 8` bytes must be addressable, otherwise `ACL_SPARSE_STATUS_INVALID_VALUE`
- dl, d, du and x must not be nullptr
- workspace must not be nullptr, must be a multiple of 128 bytes and at least the size returned by `aclsparseCgtsvInterleavedBatch_bufferSizeExt`
- `dl[0][k]` and `du[m-1][k]` (k = 0..batchCount-1) lie outside the tridiagonal band: the solver never reads them, so their values do not affect the result
- A null `handle` returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`; invalid parameters return `ACL_SPARSE_STATUS_INVALID_VALUE`; a failed platform query returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`; a failed kernel enqueue returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- The call is asynchronous: `ACL_SPARSE_STATUS_SUCCESS` reports host-side validation and enqueue; the device result is visible after stream synchronization
- Batches are independent of each other: a batch whose right-hand side contains NaN/Inf or whose matrix is singular gets IEEE-754 Inf/NaN in its own solution (for every algo); the other batches are unaffected

Numerical contract:

- **algo=0 (Thomas)** has no pivot protection. A zero pivot during the sweep or the substitution produces Inf/NaN by IEEE-754 division; a pivot close to zero leaves the accuracy undefined. No structure is assumed beyond the `dl[0][k]` and `du[m-1][k]` zeros.
- **algo=1 (LU)** compares `|dl[i+1]|` with the modulus of the current pivot at every step and swaps the two adjacent rows when the former is larger (complex moduli; equal moduli do not swap); a singular matrix produces Inf/NaN.
- **algo=2 (QR)** treats a column whose diagonal and sub-diagonal entries are both zero as an identity rotation; the corresponding solution component is Inf/NaN.
- NaN/Inf coefficients or right-hand sides propagate by IEEE-754 arithmetic and are not special-cased.

### aclsparseCgtsvInterleavedBatch_bufferSizeExt

#### Product support

- Ascend 950PR&950DT series: supported
- Atlas A3 series: not supported
- Atlas A2 series: not supported

#### Prototype

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
    const aclsparseComplex64 *du, const aclsparseComplex64 *x,
    int batchCount, size_t *bufferSizeInBytes);
```

#### Parameters

| Parameter | Input/Output | Type | Description | Location |
|-----------|--------------|------|-------------|----------|
| handle | input | aclsparseHandle_t | ops-sparse library context | Host |
| algo | input | int | Solver: 0 = Thomas, 1 = LU with partial pivoting, 2 = QR | Host |
| m | input | int | System size (rows = columns), >= 1 | Host |
| dl | input | const aclsparseComplex64* | Sub-diagonal pointer (not read by the query; may be nullptr) | Device |
| d | input | const aclsparseComplex64* | Main diagonal pointer (not read by the query; may be nullptr) | Device |
| du | input | const aclsparseComplex64* | Super-diagonal pointer (not read by the query; may be nullptr) | Device |
| x | input | const aclsparseComplex64* | Right-hand side / solution pointer (not read by the query; may be nullptr) | Device |
| batchCount | input | int | Number of independent systems, >= 1 | Host |
| bufferSizeInBytes | output | size_t* | Workspace size required by aclsparseCgtsvInterleavedBatch in bytes; never nullptr | Host |

#### Constraints

- m >= 1
- batchCount >= 1
- algo is 0, 1 or 2; any other value returns `ACL_SPARSE_STATUS_INVALID_VALUE`
- bufferSizeInBytes must not be nullptr
- The result is at least 128 bytes and a multiple of 128
- The same algo, m and batchCount always give the same byte count on one device; query and solve must use the same algo, m and batchCount

#### Workspace layout

The workspace only holds the intermediate values of the systems in flight (the reciprocals and the upper bands each system needs for its back substitution). When there are more systems than slots, threads reuse their slot in later rounds, so the size does not grow with batchCount:

```text
bytes per system   = m x 8 x (1 for algo=0, 3 for algo=1/2)
slots in flight    = min(batchCount, cores x slots per core, slots that fit in 8 MiB, cores x 256)
slots per core     = max(1, 128 KB / bytes per system)          (keeps one core's working set in its data cache)
workspace bytes    = round up to a multiple of 128 (slots in flight x bytes per system)
```

The workspace therefore never exceeds 8 MiB: the caller's extra memory is bounded by this value alone and the whole workspace fits in the on-chip L2 cache. The only exception is a single system whose intermediate values exceed about 150 KB (8 MiB / 56 cores), i.e. m > 18,724 for algo=0 and m > 6,241 for algo=1/2: each core then keeps one slot and the workspace is `min(batchCount, cores) x bytes per system`, which may exceed 8 MiB. On the reference device (56 vector cores) the workspace of m=4096, batchCount=4096 is 8,355,840 bytes for algo=0 and 8,355,840 bytes for algo=1/2.

Each thread solves one system row by row. When the inputs and the intermediate values of a whole group of systems fit in the on-chip buffer (7 planes of `m x systems per group` complex64 values, at most 120 KB) and every group gets a vector core in a single round, the on-chip resident path is taken: the group is staged in the on-chip buffer and neither the factorization nor the back substitution touches global memory, so the workspace is neither read nor written (the query still returns the size above, keeping query and execution consistent). Every other size takes the global-memory path and keeps the intermediate values in the per-thread workspace slots described above.

## Sparse formats

| Format | Supported | Description |
|--------|-----------|-------------|
| CSR | No | Not applicable (tridiagonal solver, no CSR input) |
| COO | No | Not applicable (tridiagonal solver, no COO input) |
| CSC | No | Not applicable (tridiagonal solver, no CSC input) |
| Tridiagonal | Yes | Three dense diagonals (dl, d, du) in row-major interleaved layout, complex64 |

## Precision variants

| Prefix | Data type | Support |
|--------|-----------|---------|
| S | float (FP32) | Supported, see [aclsparseSgtsvInterleavedBatch](../gtsv_interleaved_batch/README_en.md#aclsparsesgtsvinterleavedbatch) (Thomas only) |
| D | double (FP64) | Not supported |
| C | complex64 (FP32 complex) | Supported, this page |
| Z | complex128 (FP64 complex) | Not supported |

## Example

The example is illustrative; see [compile and run](../../docs/en/install/quick_install.md) for the build steps.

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

int aclsparseCgtsvInterleavedBatchTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle and bind the stream
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCreate failed. ERROR: %d\n", sparseRet); return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)>
        handlePtr(rawHandle, aclsparseDestroy);

    sparseRet = aclsparseSetStream(static_cast<aclsparseHandle_t>(handlePtr.get()), stream);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseSetStream failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 2. Prepare the host data (real matrices, zero imaginary parts)
    //    Example: m=3, batchCount=2, two 3x3 tridiagonal systems
    //
    //    system 0:              system 1:
    //    [ 2  1  0] [x0]   [4]    [ 4  1  0] [x0]   [-3.5]
    //    [ 1  3  1] [x1] = [10]   [ 1  4  2] [x1] = [ 5.0]
    //    [ 0  1  2] [x2]   [8]    [ 0  2  4] [x2]   [ 9.0]
    //
    //    solution: x(0) = (1, 2, 3), x(1) = (-1, 0.5, 2)
    //
    //    row-major interleaved: data[row * batchCount + batch]

    const int m = 3;
    const int batchCount = 2;
    const int totalElems = m * batchCount;  // 6

    auto C = [](float real) { return aclsparseComplex64{real, 0.0f}; };

    // dl: sub-diagonal [m][batchCount], dl[0][*] lies outside the band (set to 0 here)
    std::vector<aclsparseComplex64> hDl(totalElems, C(0.0f));
    hDl[1 * batchCount + 0] = C(1.0f);  // dl[1][0]
    hDl[1 * batchCount + 1] = C(1.0f);  // dl[1][1]
    hDl[2 * batchCount + 0] = C(1.0f);  // dl[2][0]
    hDl[2 * batchCount + 1] = C(2.0f);  // dl[2][1]

    // d: main diagonal [m][batchCount]
    std::vector<aclsparseComplex64> hD(totalElems, C(0.0f));
    hD[0 * batchCount + 0] = C(2.0f);  // d[0][0]
    hD[0 * batchCount + 1] = C(4.0f);  // d[0][1]
    hD[1 * batchCount + 0] = C(3.0f);  // d[1][0]
    hD[1 * batchCount + 1] = C(4.0f);  // d[1][1]
    hD[2 * batchCount + 0] = C(2.0f);  // d[2][0]
    hD[2 * batchCount + 1] = C(4.0f);  // d[2][1]

    // du: super-diagonal [m][batchCount], du[m-1][*] lies outside the band (set to 0 here)
    std::vector<aclsparseComplex64> hDu(totalElems, C(0.0f));
    hDu[0 * batchCount + 0] = C(1.0f);  // du[0][0]
    hDu[0 * batchCount + 1] = C(1.0f);  // du[0][1]
    hDu[1 * batchCount + 0] = C(1.0f);  // du[1][0]
    hDu[1 * batchCount + 1] = C(2.0f);  // du[1][1]

    // x: right-hand side b [m][batchCount] (input), overwritten by the solution
    std::vector<aclsparseComplex64> hX(totalElems, C(0.0f));
    hX[0 * batchCount + 0] = C(4.0f);     // b[0][0]
    hX[0 * batchCount + 1] = C(-3.5f);    // b[0][1]
    hX[1 * batchCount + 0] = C(10.0f);    // b[1][0]
    hX[1 * batchCount + 1] = C(5.0f);     // b[1][1]
    hX[2 * batchCount + 0] = C(8.0f);     // b[2][0]
    hX[2 * batchCount + 1] = C(9.0f);     // b[2][1]

    // 3. Allocate device memory and copy the inputs
    const size_t dataSize = static_cast<size_t>(totalElems) * sizeof(aclsparseComplex64);

    void *dDl = nullptr, *dD = nullptr, *dDu = nullptr, *dX = nullptr;
    auto aclRet = aclrtMalloc(&dDl, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dl failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dD, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for d failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dDu, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for du failed\n"); return aclRet);
    aclRet = aclrtMalloc(&dX, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed\n"); return aclRet);

    aclrtMemcpy(dDl, dataSize, hDl.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dD, dataSize, hD.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDu, dataSize, hDu.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dX, dataSize, hX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. Query the workspace size (same algo, m and batchCount as the solve)
    const int algo = 1;  // LU with partial pivoting; 0 is Thomas, 2 is QR
    size_t bufferSize = 0;
    sparseRet = aclsparseCgtsvInterleavedBatch_bufferSizeExt(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        algo,
        m,
        static_cast<const aclsparseComplex64*>(dDl),
        static_cast<const aclsparseComplex64*>(dD),
        static_cast<const aclsparseComplex64*>(dDu),
        static_cast<const aclsparseComplex64*>(dX),
        batchCount,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("bufferSizeExt failed. ERROR: %d\n", sparseRet); return sparseRet);

    // 5. Allocate the workspace (aclrtMalloc returns 128-byte aligned addresses)
    void *workspace = nullptr;
    aclRet = aclrtMalloc(&workspace, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed\n"); return aclRet);

    // 6. Solve (asynchronous, enqueued on the stream bound to the handle)
    sparseRet = aclsparseCgtsvInterleavedBatch(
        static_cast<aclsparseHandle_t>(handlePtr.get()),
        algo,
        m,
        static_cast<aclsparseComplex64*>(dDl),
        static_cast<aclsparseComplex64*>(dD),
        static_cast<aclsparseComplex64*>(dDu),
        static_cast<aclsparseComplex64*>(dX),
        batchCount,
        workspace);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgtsvInterleavedBatch failed. ERROR: %d\n", sparseRet);
              aclrtFree(workspace); return sparseRet);

    // 7. Synchronize and read the result (the solution is in place in x)
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclsparseComplex64> hResult(totalElems);
    aclRet = aclrtMemcpy(hResult.data(), dataSize, dX, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS,
              LOG_PRINT("copy result failed. ERROR: %d\n", aclRet); return aclRet);

    // Print the solutions
    for (int k = 0; k < batchCount; k++) {
        LOG_PRINT("Batch %d solution:\n", k);
        for (int i = 0; i < m; i++) {
            const aclsparseComplex64 &v = hResult[i * batchCount + k];
            LOG_PRINT("  x[%d][%d] = (%f, %f)\n", i, k, v.real, v.imag);
        }
    }

    // 8. Clean up
    aclrtFree(workspace);
    aclrtFree(dDl);
    aclrtFree(dD);
    aclrtFree(dDu);
    aclrtFree(dX);

    return ACL_SPARSE_STATUS_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclsparseCgtsvInterleavedBatchTest(ctx);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS,
              LOG_PRINT("aclsparseCgtsvInterleavedBatchTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

Expected output (identical for the three algorithms; imaginary parts are 0):

```text
Batch 0 solution:
  x[0][0] = (1.000000, 0.000000)
  x[1][0] = (2.000000, 0.000000)
  x[2][0] = (3.000000, 0.000000)
Batch 1 solution:
  x[0][1] = (-1.000000, 0.000000)
  x[1][1] = (0.500000, 0.000000)
  x[2][1] = (2.000000, 0.000000)
```
