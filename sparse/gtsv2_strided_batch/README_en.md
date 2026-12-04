# aclsparseSgtsv2StridedBatch Operator Documentation

## Operator Overview

The aclsparseSgtsv2StridedBatch operator batch-solves tridiagonal linear systems. For `batchCount` independent m×m tridiagonal systems, the operator solves:

```
A^(i) · y^(i) = x^(i),  i = 0, 1, ..., batchCount-1
```

where A^(i) is an m×m tridiagonal matrix defined by the sub-diagonal `dl`, the main diagonal `d`, and the super-diagonal `du`. x^(i) is the right-hand side, and the solution y^(i) overwrites x^(i) in place.

Tridiagonal matrix structure (m = 6):

```
    [ d0   du0   0     0     0     0   ]
    [ dl1  d1    du1   0     0     0   ]
A = [ 0    dl2   d2    du2   0     0   ]
    [ 0    0     dl3   d3    du3   0   ]
    [ 0    0     0     dl4   d4    du4 ]
    [ 0    0     0     0     dl5   d5  ]
```

The tridiagonal data of each batch is arranged in memory at intervals of `batchStride`, and the i-th batch starts at `ptr + batchStride × i`.

The algorithm uses the compacted variant of Cyclic Reduction (CR) and solves the system through ⌈log₂(m)⌉ levels of forward reduction and backward substitution. The forward reduction eliminates equations at even positions layer by layer, and each level compacts the active elements to a contiguous region in the first half. The backward substitution expands layer by layer to recover the complete solution vector. The reduction operations at each level are executed in batch by SIMD vector instructions (Div/Mul/Sub), fully utilizing the vector pipeline width.

### Support Scope

| Path | m Range | workspace | Description |
|------|--------|-----------|------|
| Pure UB path | 3 ≤ m ≤ 2048 | bufferSize=0 | CR reduction/substitution completes entirely in UB, no GM workspace needed |
| Outer GM tiled CR path | 2048 < m ≤ 2^30 | bufferSize>0 | The outer layer performs forward reduction layer by layer by tile in the GM workspace (m_pad → ... → 2048). After reduction to 2048, the data is moved into UB as a whole and the inner CR completes the solve, followed by layer-by-layer backward substitution. The workspace is queried by bufferSizeExt |

> The upper bound of m, 2^30, is the ceiling of the int32 batchStride ≥ m_pad contract (not an algorithm limit). When m > 2^30, m_pad = 2^31 exceeds the representable range of int32 batchStride, and the main API returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`. When m ≤ 2^30, the actual limit is constrained by GM memory (single-batch workspace ≈ 40×m_pad bytes).

### API List

| API | Brief Description |
|--------|---------|
| aclsparseSgtsv2StridedBatch_bufferSizeExt | Queries the workspace size (bytes) |
| aclsparseSgtsv2StridedBatch | Batch-solves tridiagonal linear systems A·y = x; the solution y overwrites x in place |

## Product support

| Chip Series | Support |
|---------|---------|
| Ascend 950PR&950DT products | ✅ Supported (arch35, SIMD programming model) |
| Ascend910B | ❌ Not supported |
| Ascend910_93 | ❌ Not supported |

## API Details

### aclsparseSgtsv2StridedBatch_bufferSizeExt

#### Product support

| Chip Series | Support |
|---------|---------|
| Ascend 950PR&950DT products | ✅ Supported |
| Ascend910B | ❌ Not supported |
| Ascend910_93 | ❌ Not supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int m,
    const float *dl,
    const float *d,
    const float *du,
    const float *x,
    int batchCount,
    int batchStride,
    size_t *bufferSizeInBytes);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library, initialized through aclsparseCreate | Host |
| m | Input | int | Dimension of each tridiagonal system, 3 ≤ m ≤ 2^30 | Host |
| dl | Input | const float* | Sub-diagonal array; the i-th batch starts at `dl + batchStride × i` | Device |
| d | Input | const float* | Main diagonal array; the i-th batch starts at `d + batchStride × i` | Device |
| du | Input | const float* | Super-diagonal array; the i-th batch starts at `du + batchStride × i` | Device |
| x | Input | const float* | Right-hand side array; the i-th batch starts at `x + batchStride × i` | Device |
| batchCount | Input | int | Number of batches, batchCount ≥ 0 | Host |
| batchStride | Input | int | Element stride between batches, ≥ ceil(m_pad/8)×8 and a multiple of 8 (m_pad = 2^⌈log₂(m)⌉) | Host |
| bufferSizeInBytes | Output | size_t* | Outputs the required workspace size (bytes). Returns 0 when m ≤ 2048 (pure UB path); returns a non-0 value when 2048 < m ≤ 2^30 (outer GM tiled CR path) | Host |

#### Constraints

- handle cannot be nullptr; otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- m ≥ 3 and m ≤ 2^30; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` (m < 3) or `ACL_SPARSE_STATUS_NOT_SUPPORTED` (m > 2^30) is returned
- dl / d / du / x cannot be nullptr; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- batchCount ≥ 0; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- batchStride ≥ ceil(m_pad/8)×8 (m_pad = 2^⌈log₂(m)⌉, DataCopy 32B alignment constraint) and batchStride mod 8 = 0 (kAlignFactor alignment constraint; when it is not a multiple, the start address of the second batch does not satisfy 32B alignment); otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- bufferSizeInBytes cannot be nullptr; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- Returns bufferSize = 0 when m ≤ 2048 (pure UB path, where pBuffer is only an API contract placeholder); returns the estimated workspace size when 2048 < m ≤ 2^30 (outer GM tiled CR path, isolated by batch. The byte count of each batch = 4×(S_A + S_B)×4B + 4×(m_pad − 2048)×4B, where S_A = align8(m_pad)+8 and S_B = align8(m_pad/2)+8, in float units, approximately 40×m_pad bytes; the total is aligned to 128B). Numeric example: when m=3072 (m_pad=4096), each batch is 131328 bytes. Note: in the range 2048 < m ≤ 4096, the workspace increases by about 2× compared with the old implementation (the old implementation only outsourced the save data to GM, and the new implementation is a complete outer tiled CR), which is a behavior change. Callers following the "query before allocation" contract are not affected
- bufferSizeExt does not restrict the timing of the m upper-bound check. When m > 2^30, `ACL_SPARSE_STATUS_NOT_SUPPORTED` is returned and bufferSize is set to 0

---

### aclsparseSgtsv2StridedBatch

#### Product support

| Chip Series | Support |
|---------|---------|
| Ascend 950PR&950DT products | ✅ Supported |
| Ascend910B | ❌ Not supported |
| Ascend910_93 | ❌ Not supported |

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSgtsv2StridedBatch(
    aclsparseHandle_t handle,
    int m,
    const float *dl,
    const float *d,
    const float *du,
    float *x,
    int batchCount,
    int batchStride,
    void *pBuffer);
```

#### Parameter description

| Parameter | Input/Output | Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | Input | aclsparseHandle_t | Context handle of the ops-sparse library, initialized through aclsparseCreate | Host |
| m | Input | int | Dimension of each tridiagonal system, 3 ≤ m ≤ 2^30 | Host |
| dl | Input | const float* | Sub-diagonal array; the i-th batch starts at `dl + batchStride × i`. dl[0] = 0 for each batch (guaranteed by the user) | Device |
| d | Input | const float* | Main diagonal array; the i-th batch starts at `d + batchStride × i` | Device |
| du | Input | const float* | Super-diagonal array; the i-th batch starts at `du + batchStride × i`. du[m-1] = 0 for each batch (guaranteed by the user) | Device |
| x | Input/Output | float* | Stores the right-hand side on input and the solution vector on output (overwritten in place). The i-th batch starts at `x + batchStride × i` | Device |
| batchCount | Input | int | Number of batches, batchCount ≥ 0 | Host |
| batchStride | Input | int | Element stride between batches, ≥ ceil(m_pad/8)×8 and a multiple of 8 (m_pad = 2^⌈log₂(m)⌉) | Host |
| pBuffer | Input | void* | Workspace buffer that requires 128B alignment. When m ≤ 2048 (pure UB path), it is only an API contract placeholder and can be nullptr; when 2048 < m ≤ 2^30 (outer GM tiled CR path), it must be non-nullptr and its size must be ≥ the value returned by bufferSizeExt | Device |

#### Constraints

- handle cannot be nullptr; otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned
- 3 ≤ m ≤ 2^30; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` (m < 3) or `ACL_SPARSE_STATUS_NOT_SUPPORTED` (m > 2^30) is returned
- dl / d / du / x cannot be nullptr; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- batchCount ≥ 0; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- When batchCount = 0, `ACL_SPARSE_STATUS_SUCCESS` is returned directly and no kernel is launched. Failure to query platform resources returns `ACL_SPARSE_STATUS_INTERNAL_ERROR`, and failure to launch the kernel returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`
- batchStride ≥ ceil(m_pad/8)×8 (m_pad = 2^⌈log₂(m)⌉, DataCopy 32B alignment constraint. Reason: the kernel uses DataCopy to move alignedM = ceil(m_pad/8)×8 elements, and if batchStride < alignedM, it reads adjacent batch data across the batch boundary) and batchStride mod 8 = 0 (kAlignFactor alignment constraint, preventing the GM address of the second batch from being not 32B aligned); otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned
- pBuffer constraints:
  - When m ≤ 2048 (pure UB path): pBuffer can be nullptr (the kernel does not use the workspace)
  - When 2048 < m ≤ 2^30 (outer GM tiled CR path): pBuffer cannot be nullptr and requires 128B alignment; otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. Its size must be ≥ the value returned by bufferSizeExt
- dl[0] = 0 and du[m-1] = 0 of each batch are guaranteed by the user (device-side memory cannot be verified on the host), and violation produces Inf/NaN results
- When the matrix is singular (the divisor is 0), Inf/NaN results are produced, and the algorithm does not perform pivoting (no pivoting)

## Supported sparse formats

This operator performs tridiagonal batch solving. The tridiagonal matrix is implicitly defined by the three diagonal vectors dl/d/du and does not involve general sparse storage formats such as CSR/COO/CSC.

| Format | Supported | Description |
|------|------|------|
| Tridiagonal (Implicit) | ✅ | Implicitly defined by the three vectors dl/d/du |
| CSR | ❌ | Not applicable (tridiagonal is an implicit format) |
| COO | ❌ | Not applicable |
| CSC | ❌ | Not applicable |

### Multi-Precision Version List

This operator is a Legacy API and distinguishes data types by the precision prefix in the function name. Currently, only FP32 (S prefix) is supported:

| Precision Prefix | Function Name | Data Type | Supported |
|---------|--------|---------|---------|
| S | aclsparseSgtsv2StridedBatch | FP32 | ✅ |
| D | aclsparseDgtsv2StridedBatch | FP64 | ❌ |
| C | aclsparseCgtsv2StridedBatch | Complex64 (FP32 real part + FP32 imaginary part) | ❌ |
| Z | aclsparseZgtsv2StridedBatch | Complex128 (FP64 real part + FP64 imaginary part) | ❌ |

### Flat Parameter Description

This operator uses the Legacy API style, parameters are passed in directly in a flat manner, and no sparse matrix descriptor (SpMatDescr) or dense vector descriptor (DnVecDescr) is used. The parameters are arranged in the following order:

1. **Context parameter**: handle (library handle)
2. **Dimension parameters**: m (dimension of each tridiagonal system), batchCount (number of batches), batchStride (stride between batches)
3. **Data pointers**: dl (sub-diagonal), d (main diagonal), du (super-diagonal), x (right-hand side/solution, overwritten in place)
4. **workspace pointer**: pBuffer (workspace buffer)

The diagonal data of the tridiagonal matrix is passed directly through the three raw pointers dl/d/du, and the solution vector is input and output in place through the x pointer.

### MatDescr Usage

This operator does not need a MatDescr (matrix descriptor). The gtsv2 API family directly defines matrix properties through precision prefixes and flat parameters, and no matrix format property needs to be set.

### Data Layout

Each array is arranged in memory at intervals of `batchStride`. Each batch occupies the first m valid elements, followed by the padding area:

```
batchCount = 2, m = 4, batchStride = 8:

dl: [dl0[0], dl0[1], dl0[2], dl0[3], pad, pad, pad, pad, dl1[0], dl1[1], dl1[2], dl1[3], pad, pad, pad, pad]
     |<-------- batch 0 (m=4) ------>|                    |<-------- batch 1 (m=4) ------>|
     |<------------- batchStride = 8 -------------->|

d, du, x: the same layout as above
```

## Invocation example

The example code is for reference only. For details about compilation and execution, see [Compiling and Running a Sample](../../docs/en/install/quick_install.md).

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

// Helper: allocate device memory and copy host data
static void* AllocAndCopyDevice(void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (hostPtr != nullptr && sizeBytes > 0) {
        aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    return dPtr;
}

int aclsparseGtsv2StridedBatchTest(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet);
              return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    aclsparseSetStream(handlePtr.get(), stream);

    // 2. Prepare host-side tridiagonal data
    //    Example: 2 batches, each batch is a 4x4 tridiagonal system A·y = x
    //
    //    Batch 0:
    //      A = [2 1 0 0]    x = [3]    solution y = [1]
    //          [1 2 1 0]        [4]          [1]
    //          [0 1 2 1]        [4]          [1]
    //          [0 0 1 2]        [3]          [1]
    //
    //    Batch 1:
    //      A = [2 1 0 0]    x = [4]    solution y = [1]
    //          [1 2 1 0]        [7]          [2]
    //          [0 1 2 1]        [7]          [2]
    //          [0 0 1 2]        [4]          [1]
    //
    //    Boundary conditions: dl[0] = 0, du[m-1] = 0 (guaranteed by the user)
    //    m_pad = 4, alignedM = ceil(4/8)*8 = 8, batchStride >= 8

    int m = 4;
    int batchCount = 2;
    int batchStride = 8;  // >= ceil(m_pad/8)*8 = 8

    // Host-side data (batchStride = 8; each batch occupies 8 elements, the first 4 are valid, and the last 4 are padding)
    std::vector<float> hDl = {
        0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // batch 0: dl[0]=0
        0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f   // batch 1: dl[0]=0
    };
    std::vector<float> hD = {
        2.0f, 2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // batch 0
        2.0f, 2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f   // batch 1
    };
    std::vector<float> hDu = {
        1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // batch 0: du[m-1]=0
        1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f   // batch 1: du[m-1]=0
    };
    std::vector<float> hX = {
        3.0f, 4.0f, 4.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // batch 0: RHS
        4.0f, 7.0f, 7.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f   // batch 1: RHS
    };

    // 3. Copy data to the device
    size_t totalBytes = static_cast<size_t>(batchCount * batchStride) * sizeof(float);
    void *dDl = AllocAndCopyDevice(hDl.data(), totalBytes);
    void *dD  = AllocAndCopyDevice(hD.data(),  totalBytes);
    void *dDu = AllocAndCopyDevice(hDu.data(), totalBytes);
    void *dX  = AllocAndCopyDevice(hX.data(),  totalBytes);

    // 4. Query the workspace size
    size_t bufferSize = 0;
    sparseRet = aclsparseSgtsv2StridedBatch_bufferSizeExt(
        handlePtr.get(), m,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<const float*>(dX),
        batchCount, batchStride,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("bufferSizeExt failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes\n", bufferSize);

    // 5. Allocate the workspace (when bufferSize=0, nullptr can be passed as pBuffer; here 128 bytes are allocated as a placeholder for consistency)
    void *pBuffer = nullptr;
    size_t allocSize = (bufferSize > 0) ? bufferSize : 128;
    aclrtMalloc(&pBuffer, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);

    // 6. Call the operator to solve A·y = x; the solution y overwrites x in place
    sparseRet = aclsparseSgtsv2StridedBatch(
        handlePtr.get(), m,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<float*>(dX),
        batchCount, batchStride,
        pBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSgtsv2StridedBatch failed: %d\n", sparseRet);
              return sparseRet);

    // 7. Synchronize and wait for the computation to complete
    aclrtSynchronizeStream(stream);

    // 8. Copy the result back to the host and print it
    std::vector<float> hResult(batchCount * batchStride, 0.0f);
    aclrtMemcpy(hResult.data(), totalBytes, dX, totalBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    LOG_PRINT("\nSolution:\n");
    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("  Batch %d: ", b);
        for (int i = 0; i < m; i++) {
            LOG_PRINT("%.1f ", hResult[b * batchStride + i]);
        }
        LOG_PRINT("\n");
    }

    // 9. Clean up resources
    if (pBuffer) aclrtFree(pBuffer);
    if (dDl) aclrtFree(dDl);
    if (dD)  aclrtFree(dD);
    if (dDu) aclrtFree(dDu);
    if (dX)  aclrtFree(dX);

    return 0;
}
```

> The preceding `AclContext`, `AllocAndCopyDevice`, and `aclsparseGtsv2StridedBatchTest` are complete invocations of the pure UB path. For the `main` function (which calls both the pure UB path and the outer GM tiled CR path), see the end of the outer GM tiled CR path example below.

The expected output is as follows:

```
bufferSize = 0 bytes

Solution:
  Batch 0: 1.0 1.0 1.0 1.0
  Batch 1: 1.0 2.0 2.0 1.0
```

> In the preceding example, m=4 ≤ 2048, so the operator uses the **pure UB path**. `bufferSizeExt` returns 0, and pBuffer is only a placeholder. The following shows an invocation example of the **outer GM tiled CR path** (m > 2048).

### Invocation Example of the Outer GM Tiled CR Path (m = 3072)

When `m > 2048`, the single-core UB capacity cannot hold the full CR working set, and the kernel uses the outer GM tiled CR: forward reduction is performed layer by layer by tile in the GM workspace (m_pad → ... → 2048). After reduction to 2048, the data is moved into UB as a whole to complete the inner CR solve, and then the solution is expanded layer by layer through backward substitution. The caller must:

1. Call `aclsparseSgtsv2StridedBatch_bufferSizeExt` to query the required workspace size (the return value > 0).
2. Allocate pBuffer by the returned size (`aclrtMalloc` guarantees 128B alignment by default).
3. Pass the non-nullptr pBuffer to the main API.

The following example reuses the `AclContext` and `AllocAndCopyDevice` helper functions above, and solves 2 batches of diagonally dominant tridiagonal systems with m=3072 (d=2, dl=du=-1).

```cpp
// Construct diagonally dominant tridiagonal matrix data (d=2, dl=du=-1, dl[0]=0, du[m-1]=0)
// Right-hand side x[i] = 1 (0 < i < m-1), x[0] = x[m-1] = 0
// Theoretical solution y[i] = (-i^2 + (m-1)*i + (m-2)) / 2, facilitating manual verification of the head, tail, and midpoint
static void BuildDiagDomTridiag(int m, int batchCount, int batchStride,
                                std::vector<float>& hDl,
                                std::vector<float>& hD,
                                std::vector<float>& hDu,
                                std::vector<float>& hX)
{
    size_t total = static_cast<size_t>(batchCount) * batchStride;
    hDl.assign(total, 0.0f);
    hD.assign(total, 0.0f);
    hDu.assign(total, 0.0f);
    hX.assign(total, 0.0f);

    for (int b = 0; b < batchCount; b++) {
        int64_t base = static_cast<int64_t>(b) * batchStride;
        for (int i = 0; i < m; i++) {
            hD[base + i]  = 2.0f;
            hDl[base + i] = (i == 0)     ? 0.0f : -1.0f;  // dl[0] = 0
            hDu[base + i] = (i == m - 1) ? 0.0f : -1.0f;  // du[m-1] = 0
            // Right-hand side: 1 inside, 0 at the head and tail
            hX[base + i] = (i == 0 || i == m - 1) ? 0.0f : 1.0f;
        }
    }
}

int aclsparseGtsv2StridedBatchGMPathTest(AclContext &ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-sparse handle
    aclsparseHandle_t rawHandle = nullptr;
    auto sparseRet = aclsparseCreate(&rawHandle);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseCreate failed: %d\n", sparseRet);
              return sparseRet);
    std::unique_ptr<aclsparseContext, aclsparseStatus_t (*)(aclsparseHandle_t)> handlePtr(rawHandle, aclsparseDestroy);
    aclsparseSetStream(handlePtr.get(), stream);

    // 2. Prepare host-side tridiagonal data
    //    m=3072 > 2048 -> use the outer GM tiled CR path
    //    m_pad = 4096, alignedM = ceil(4096/8)*8 = 4096, batchStride >= 4096
    int m = 3072;
    int batchCount = 2;
    int batchStride = 4096;  // >= alignedM = 4096

    std::vector<float> hDl, hD, hDu, hX;
    BuildDiagDomTridiag(m, batchCount, batchStride, hDl, hD, hDu, hX);

    // 3. Copy data to the device
    size_t totalBytes = static_cast<size_t>(batchCount * batchStride) * sizeof(float);
    void *dDl = AllocAndCopyDevice(hDl.data(), totalBytes);
    void *dD  = AllocAndCopyDevice(hD.data(),  totalBytes);
    void *dDu = AllocAndCopyDevice(hDu.data(), totalBytes);
    void *dX  = AllocAndCopyDevice(hX.data(),  totalBytes);

    // 4. Query the workspace size (the GM path returns > 0)
    size_t bufferSize = 0;
    sparseRet = aclsparseSgtsv2StridedBatch_bufferSizeExt(
        handlePtr.get(), m,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<const float*>(dX),
        batchCount, batchStride,
        &bufferSize);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("bufferSizeExt failed: %d\n", sparseRet);
              return sparseRet);
    LOG_PRINT("bufferSize = %zu bytes (outer GM CR path, m=%d > 2048)\n", bufferSize, m);
    CHECK_RET(bufferSize > 0, LOG_PRINT("ERROR: GM path should return bufferSize > 0\n"); return -1);

    // 5. Allocate the workspace (the GM path requires non-nullptr; aclrtMalloc is 128B aligned by default)
    void *pBuffer = nullptr;
    aclrtMalloc(&pBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(pBuffer != nullptr, LOG_PRINT("aclrtMalloc pBuffer failed\n"); return -1);

    // 6. Call the operator to solve A·y = x; the solution y overwrites x in place
    sparseRet = aclsparseSgtsv2StridedBatch(
        handlePtr.get(), m,
        static_cast<const float*>(dDl),
        static_cast<const float*>(dD),
        static_cast<const float*>(dDu),
        static_cast<float*>(dX),
        batchCount, batchStride,
        pBuffer);
    CHECK_RET(sparseRet == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseSgtsv2StridedBatch failed: %d\n", sparseRet);
              return sparseRet);

    // 7. Synchronize and wait for the computation to complete
    aclrtSynchronizeStream(stream);

    // 8. Copy the result back to the host and spot-check the head and tail elements
    std::vector<float> hResult(batchCount * batchStride, 0.0f);
    aclrtMemcpy(hResult.data(), totalBytes, dX, totalBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // For the diagonally dominant matrix (d=2, dl=du=-1) with x[i]=1 (inside), the solution is
    // y[i] = (-i^2 + (m-1)*i + (m-2)) / 2
    // Spot-check the head/middle/tail of batch 0: y[0]=y[m-1]=(m-2)/2, and y[mid] takes the maximum value
    int mid = (m - 1) / 2;
    float expectEnd  = static_cast<float>(m - 2) / 2.0f;
    float expectMid  = (-static_cast<float>(mid) * mid
                        + static_cast<float>(m - 1) * mid
                        + static_cast<float>(m - 2)) / 2.0f;
    LOG_PRINT("  Batch 0 y[0]=%.1f (expect %.1f), y[mid=%d]=%.1f (expect %.1f), y[m-1]=%.1f (expect %.1f)\n",
              hResult[0], expectEnd, mid, hResult[mid], expectMid,
              hResult[m - 1], expectEnd);

    // 9. Clean up resources
    if (pBuffer) aclrtFree(pBuffer);
    if (dDl) aclrtFree(dDl);
    if (dD)  aclrtFree(dD);
    if (dDu) aclrtFree(dDu);
    if (dX)  aclrtFree(dX);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Pure UB path (m=4 <= 2048, bufferSize=0)
    ret = aclsparseGtsv2StridedBatchTest(ctx);
    CHECK_RET(ret == 0, LOG_PRINT("UB path test failed: %d\n", ret); return ret);

    // Outer GM tiled CR path (m=3072 > 2048, bufferSize>0)
    ret = aclsparseGtsv2StridedBatchGMPathTest(ctx);
    CHECK_RET(ret == 0, LOG_PRINT("GM path test failed: %d\n", ret); return ret);
    return 0;
}
```

The expected output is as follows (the actual bufferSize depends on batchCount, and the y values are theoretical solutions):

```
bufferSize = 0 bytes

Solution:
  Batch 0: 1.0 1.0 1.0 1.0
  Batch 1: 1.0 2.0 2.0 1.0
bufferSize = 262656 bytes (outer GM CR path, m=3072 > 2048)
  Batch 0 y[0]=1535.0 (expect 1535.0), y[mid=1535]=1180415.0 (expect 1180415.0), y[m-1]=1535.0 (expect 1535.0)
```

### Comparison Between the Two Paths

| Item | Pure UB Path (m ≤ 2048) | Outer GM Tiled CR Path (2048 < m ≤ 2^30) |
|----|----------------------|------------------------------------------|
| bufferSizeExt Return | 0 | > 0 (each batch ≈ 40×m_pad bytes, aligned to 128B after × batchCount) |
| pBuffer Requirement | Can be nullptr (placeholder only) | Must be non-nullptr and ≥ bufferSize bytes, 128B aligned |
| Kernel Behavior | CR reduction/substitution completes entirely in UB | The outer layer reduces layer by layer by tile in the GM workspace to 2048, the inner layer moves data into UB as a whole to complete the CR solve, and then performs backward substitution layer by layer |
| CR Levels | L = ⌈log₂(m_pad)⌉ ≤ 11 | Inner layer: constant 11 levels + outer layer K = L − 11 levels (L = ⌈log₂(m_pad)⌉ ≤ 30, K ≤ 19) |
| pBuffer Alignment Check | Not checked (not required by the UB path) | Forced 128B alignment |

> Implementation level constraint: `GTSV2_MAX_CR_LEVELS` (=16) constrains only the **inner-layer** UB CR levels (the inner layer has a constant 11 levels ≤ 16) and no longer limits the overall m. The upper limit of the outer GM tiled CR levels is constrained by `GTSV2_MAX_OUTER_CR_LEVELS` (=20) (K ≤ 19 when m ≤ 2^30).
>
> Behavior change: in the range 2048 < m ≤ 4096, the old implementation used the "save data outsourced to GM" path, and the new implementation uniformly uses the outer GM tiled CR. The element-wise CR mathematical formulas and operation order remain unchanged, and the solution results are consistent with the old path, but the workspace requirement increases by about 2× (for example, for m=3072, each batch increases from about 64KB to 131328 bytes), and the GM traffic slightly increases by the same order of magnitude.

### Precision Standard

| dtype | rtol | atol | Description |
|-------|------|------|------|
| FP32 | ≤ 1e-5 | ≤ 1e-5 | Tests use the MERE_MARE mode, MERE threshold = 2^-13 ≈ 0.000122, and MARE multiplier = 10.0 |
