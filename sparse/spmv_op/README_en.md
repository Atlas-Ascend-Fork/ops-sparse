# aclsparseSpMVOp Operator Documentation

## Operator Overview

**Sparse matrix-vector multiplication (with an independent output vector + customizable epilogue)**.

It computes the following expression:

$$
\mathbf{Z}_i = \text{epilogue}\!\left(\alpha \sum_k \text{op}(A_{ik}) \cdot X_k + \beta \cdot Y_i\right)
$$

where:
- $A$ is an $m \times k$ sparse matrix (CSR format)
- $X$ is a dense vector of length $k$ (input)
- $Y$ is a dense vector of length $m$ (an additional additive input, different from the "output" role in standard SpMV)
- $Z$ is a dense vector of length $m$ (output; it can alias $Y$ to achieve in-place)
- $\alpha$, $\beta$ are scalars and can be HOST or DEVICE pointers
- $\text{epilogue}$ is a custom elementwise function (fixed to identity on the NPU side, meaning no additional operation)

This operator targets the cuSPARSE `cusparseSpMVOp()` [EXPERIMENTAL]. Its main features:
- **Deterministic (bit-wise repeatable)**: guaranteed by both ALG1/ALG2
- **FP32 arithmetic**: arch35 retains Priest doubly compensated dot products. Low-precision storage is promoted to FP32 and converted after the epilogue. arch22 uses its independent compensated accumulation backend.
- **Asynchronous execution support**: all 7 API functions return asynchronously
- **Unsorted index support**
- **Value update support (ALG1)**: updates the CSR value array without rebuilding descr/plan

## Interface List

| Interface | Description |
|--------|------|
| `aclsparseSpMVOp_bufferSize` | Obtains the workspace size |
| `aclsparseSpMVOp_createDescr` | Creates the descriptor and executes preprocessing |
| `aclsparseSpMVOp_destroyDescr` | Destroys the descriptor |
| `aclsparseSpMVOp_createPlan` | Creates the execution plan |
| `aclsparseSpMVOp_destroyPlan` | Destroys the execution plan |
| `aclsparseSpMVOp_setGlobalUserData` | Sets the epilogue user data (a no-op on the NPU side) |
| `aclsparseSpMVOp` | Executes the computation |

## Product support

| Product Series | Support Status |
|---------|---------|
| Ascend 950PR&950DT products (arch35) | FP32 / FP16 / BF16 implementations |
| Atlas A2 / A3 products (arch22) | FP32 / FP16 / BF16 implementations |

## Interface Details

### aclsparseSpMVOp_bufferSize

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    size_t *bufferSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| opA | IN | `aclsparseOperation_t` | op(A); only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR sparse matrix descriptor | Host |
| vecX | IN | `aclsparseConstDnVecDescr_t` | Dense vector X (can be NULL) | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | Dense vector Y (can be NULL) | Host |
| vecZ | IN | `aclsparseDnVecDescr_t` | Dense vector Z (can be NULL) | Host |
| computeType | IN | `aclDataType` | Computation type; only `ACL_FLOAT` | Host |
| alg | IN | `aclsparseSpMVOpAlg_t` | Algorithm selection | Host |
| bufferSize | OUT | `size_t *` | Returns the required workspace size in bytes | Host |

#### Constraints

| Constraint | Description |
|------|------|
| ALG1/DEFAULT | `bufferSize` returns 0 (no workspace required) |
| ALG2 | `bufferSize` returns the total size of the six blocks header + reorder + tmpReorder + scratch + tmpScratch + bin_edge (aligned to 64 bytes) |
| matA format | Must be CSR |
| matA value type | FP32 (`ACL_FLOAT`), FP16 (`ACL_FLOAT16`), or BF16 (`ACL_BF16`); supplied non-null X/Y/Z descriptors must match A and have unit stride; descriptors may be omitted or data bound later |
| colInd type | Must be int32 |
| rowOffsets type | int32 or int64 |

---

### aclsparseSpMVOp_createDescr

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_createDescr(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t *descr,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    void *buffer);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| descr | OUT | `aclsparseSpMVOpDescr_t *` | Output descriptor | Host |
| opA | IN | `aclsparseOperation_t` | op(A) | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR sparse matrix descriptor | Host |
| vecX | IN | `aclsparseConstDnVecDescr_t` | Dense vector X | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | Dense vector Y | Host |
| vecZ | IN | `aclsparseDnVecDescr_t` | Dense vector Z | Host |
| computeType | IN | `aclDataType` | Computation type | Host |
| alg | IN | `aclsparseSpMVOpAlg_t` | Algorithm selection | Host |
| buffer | IN | `void *` | workspace buffer (required for ALG2) | Device |

#### Constraints

| Constraint | Description |
|------|------|
| Buffer required for ALG2 | For the ALG2 algorithm, buffer cannot be NULL and must be ≥ the value returned by bufferSize |
| buffer lifecycle | buffer must remain valid until descr is destroyed |
| Optional vector descriptors | X/Y/Z may be omitted; supplied descriptors must match A and have unit stride, checked before preprocessing; vector data is not read at this stage |
| Asynchronous launch | ALG2 preprocessing executes asynchronously on the handle stream |
| Preprocessing-to-execution order | For both architectures, ALG2 execution uses the preprocessing stream, or the caller establishes an event wait/synchronizes the preprocessing stream before cross-stream execution |

---

### aclsparseSpMVOp_destroyDescr

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_destroyDescr(aclsparseSpMVOpDescr_t descr);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| descr | IN | `aclsparseSpMVOpDescr_t` | Descriptor to destroy | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Idempotent semantics | When descr is nullptr, SUCCESS is returned directly |

---

### aclsparseSpMVOp_createPlan

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t descr,
    aclsparseSpMVOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| descr | IN | `aclsparseSpMVOpDescr_t` | Descriptor from createDescr (non-const, matching cuSPARSE) | Host |
| plan | OUT | `aclsparseSpMVOpPlan_t *` | Output execution plan | Host |
| epilogueLTOBuffer | IN | `const void *` | epilogue LTO-IR (must be NULL on the NPU side) | Host |
| epilogueLTOBufferSize | IN | `size_t` | LTO-IR size (must be 0 on the NPU side) | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Epilogue not supported | The NPU side uses the identity epilogue; passing a non-NULL LTO-IR returns `ACL_SPARSE_STATUS_NOT_SUPPORTED` |

---

### aclsparseSpMVOp_destroyPlan

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_destroyPlan(aclsparseSpMVOpPlan_t plan);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| plan | IN | `aclsparseSpMVOpPlan_t` | Execution plan to destroy | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Idempotent semantics | When plan is nullptr, SUCCESS is returned directly |

---

### aclsparseSpMVOp_setGlobalUserData

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| plan | IN | `aclsparseSpMVOpPlan_t` | Execution plan | Host |
| epilogueDataName | IN | `const char *` | epilogue data variable name | Host |
| epilogueData | IN | `void *` | epilogue data (non-const, matching cuSPARSE) | Host |
| epilogueDataSize | IN | `size_t` | Data size in bytes | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Validated no-op on the NPU side | The identity epilogue requires no auxiliary data; it still validates non-null `handle` (`ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`), non-null `plan`, and `(epilogueData == nullptr) == (epilogueDataSize == 0)` (`ACL_SPARSE_STATUS_INVALID_VALUE`) before returning `ACL_SPARSE_STATUS_SUCCESS` |

---

### aclsparseSpMVOp (Main Execution Entry)

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMVOp(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| plan | IN | `aclsparseSpMVOpPlan_t` | Execution plan | Host |
| alpha | IN | `const void *` | Scalar α (FP32 type, HOST or DEVICE pointer, determined by the handle pointerMode) | Host/Device |
| beta | IN | `const void *` | Scalar β (FP32 type, HOST or DEVICE pointer) | Host/Device |
| vecX | IN | `aclsparseConstDnVecDescr_t` | Dense vector X | Host |
| vecY | IN | `aclsparseConstDnVecDescr_t` | Dense vector Y | Host |
| vecZ | IN/OUT | `aclsparseDnVecDescr_t` | Dense vector Z (output) | Host |

#### Constraints

| Constraint | Description |
|------|------|
| alpha/beta pointer type | Set by `aclsparseSetPointerMode`; dereferenced directly for HOST, and read from Device memory for DEVICE |
| vecZ alias | vecZ can share Device memory with vecY (in-place semantics) |
| Asynchronous return | After the call, the kernel is enqueued to the stream associated with the handle, and the function returns immediately |
| ALG2 workspace dependency | Execution reads the asynchronously generated createDescr partitions; use the same stream or an explicit caller-established cross-stream dependency; the library does not synchronize other streams automatically |
| Determinism | Both ALG1/ALG2 provide bit-wise repeatable results |

## Storage and computation types

A/X/Y/Z use the same FP32, FP16, or BF16 storage type. Mixed storage returns
`ACL_SPARSE_STATUS_NOT_SUPPORTED`. `computeType` and alpha/beta are always FP32
(`ACL_FLOAT`), including DEVICE pointer mode. Accumulation and
`alpha * A * X + beta * Y` use FP32, followed by conversion to Z storage.
FP16/BF16 output uses round-to-nearest-even. Transpose and custom epilogues are unsupported.

Y is a separate read-only input; Z may use the same data address. If beta is zero,
Y data is not read; a Y descriptor is still required, but its data pointer may be NULL.
DEVICE scalars are read on the device. The caller preserves same-stream producer
ordering and scalar storage lifetime. Wait for stream work before destroying plan,
descr, workspace, or data; plan retains a reference to descr. ALG1 value updates
mean changing the contents of the existing CSR values buffer, not replacing data
pointers or the structure.

Precision and bit-wise repeatability are validated separately for each backend and
configuration; cross-architecture bit-wise equality is not promised.

## Building and running tests

### Dependencies and environment

- A CANN environment matching the target SoC is installed and sourced:

  ```bash
  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
  ```

- **Eigen3 (>= 3.3)**: `test/spmv_op/CMakeLists.txt` declares `EIGEN_REQUIRED`, so building `spmv_op_test` requires Eigen3 headers (header-only). Common installation options:
  - Ubuntu / Debian: `sudo apt-get install -y libeigen3-dev` (headers under `/usr/include/eigen3`)
  - CentOS / openEuler / RHEL: `sudo yum install -y eigen3-devel` (or `dnf`)
  - Offline: preload the pinned Eigen 3.4.0 archive as `${CANN_3RD_LIB_PATH}/eigen-3.4.0.tar.gz`, or pass `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` when configuring; if neither local headers nor a local archive is available, CMake attempts to download it from GitCode.
  - Without Eigen3 and without a local archive/network access, configuration fails because Eigen3 cannot be found (the build reports a compile/configuration error).

### Build and run

```bash
# Choose --soc for the actual device: ascend910b for Atlas A2, ascend910_93 for Atlas A3, ascend950 for Ascend 950
bash build.sh --soc=ascend910b --ops=spmv_op --run
```

> `--soc` must match the actual device (build.sh supports `ascend910b` / `ascend910_93` / `ascend950` / `ascend310p`; `ascend910` is not a valid value). If `--soc` is omitted, build.sh defaults to `ascend910b3`.

`--run` builds and runs the tests, then prints a `Test Summary:` block, for example:

```text
Test Summary:
  Passed:  1 - spmv_op
  Skipped: 0 -
  Failed:  0 -
```

You can also run `./spmv_op_test` directly from the test output directory containing `spmv_op_test.csv` (for example `build/test/spmv_op`); the direct run only prints the GoogleTest result and does not print the `build.sh` `Test Summary:` block. Use `--gtest_list_tests` to inspect the collected cases and
`--gtest_output=json:correctness.json` to save results. Enable optional sampling explicitly:

```bash
SPMV_OP_BENCHMARK=1 ./spmv_op_test --gtest_filter='SpMVOpBenchmark.*' \
  --gtest_output=json:benchmark.json > benchmark.log 2>&1
```

Event execution sampling reuses the plan and inputs and excludes H2D/D2H and
preprocessing. Preprocessing, synchronized wall time, and first-use time are
recorded separately. Record the actual chip, SDK, compiler, source and binary
identity; candidate results are in the corresponding PR description.

Product, SDK, build and device validation scope comes from the candidate delivery
record; source support tables do not establish device validation.

## Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | The only supported format; colIndType must be int32, and rowOffsetsType can be int32 or int64 |
| COO | ❌ | |
| CSC | ❌ | |
| BSR | ❌ | |
| Blocked-ELL | ❌ | |
| Sliced-ELL | ❌ | |

## Supported Algorithms

| Algorithm | Description |
|------|------|
| `ACL_SPARSE_SPMVOP_ALG_DEFAULT` | Default algorithm, currently equivalent to ALG1 |
| `ACL_SPARSE_SPMVOP_ALG1` | Deterministic algorithm; supports updating the CSR value array without rebuilding descr/plan |
| `ACL_SPARSE_SPMVOP_ALG2` | Deterministic algorithm; partitions by nnz load balancing, performance may be higher, but value updates are not supported and a larger workspace is required |

arch22 ALG2 uses the CSR offsets to form an `nnz + row count` workload prefix and
partitions contiguous original rows. Execution reads Y/writes Z in contiguous row
groups while retaining the original CSR accumulation order. The workspace layout
is unchanged, row mapping metadata remains identity, and temporary regions stay
reserved. arch35 retains row-length sorting and nnz partitioning.

arch22 wide-matrix Gather directly collects by original CSR positions when active
columns lie in a single X window; multi-window inputs still merge by window and
accumulate in original CSR order. Both paths retain tail masks.

## Return Values / Error Codes

| Return Value | Meaning |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | Operation completed successfully |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle` is nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | Invalid descriptor/plan/pointer argument, dimension mismatch, or mismatched epilogue data pointer and size |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | Unsupported sparse format, data type, index type, compute type, algorithm, transpose mode, non-empty epilogue LTO-IR, or row count `m > INT32_MAX` |
| `ACL_SPARSE_STATUS_ALLOC_FAILED` | Failed to allocate descriptor or plan memory |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | Internal error such as device platform or core-count query failure |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel enqueue failed (`aclrtPeekAtLastError` is not `ACL_SUCCESS`) |

## Invocation example

```cpp
#include <stdio.h>
#include <stdlib.h>
#include "cann_ops_sparse.h"
#include "acl/acl.h"

// Error macros: simplify return value checks
#define CHECK_STATUS(call)                                                      \
    do {                                                                        \
        aclsparseStatus_t _st = (call);                                         \
        if (_st != ACL_SPARSE_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "ERROR: %s failed at line %d, status=%d\n",         \
                    #call, __LINE__, static_cast<int>(_st));                     \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_ALLOC(ptr)                                                        \
    do {                                                                        \
        if ((ptr) == nullptr) {                                                 \
            fprintf(stderr, "ERROR: allocation failed at line %d\n", __LINE__); \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_ACL_RT(call)                                                      \
    do {                                                                        \
        aclError _st = (call);                                                  \
        if (_st != ACL_SUCCESS) {                                               \
            fprintf(stderr, "ERROR: %s failed at line %d, status=%d\n",         \
                    #call, __LINE__, static_cast<int>(_st));                     \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

int main() {
    aclrtStream stream = nullptr;  // stream creation omitted here
    int64_t rows = 4, cols = 4, nnz = 5;

    // ...device memory allocation omitted here...
    int32_t *csrRowOffsets = nullptr;  // Device pointer
    int32_t *csrColInd = nullptr;       // Device pointer
    float *csrValues = nullptr;         // Device pointer
    float *x = nullptr, *y = nullptr, *z = nullptr;  // Device pointers

    // 1. Create the handle
    aclsparseHandle_t handle = nullptr;
    CHECK_STATUS(aclsparseCreate(&handle));
    CHECK_STATUS(aclsparseSetStream(handle, stream));

    // 2. Create the CSR sparse matrix descriptor matA
    aclsparseConstSpMatDescr_t matA;
    CHECK_STATUS(aclsparseCreateConstCsr(&matA, rows, cols, nnz,
        csrRowOffsets, csrColInd, csrValues,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT));

    // 3. Create the dense vector descriptors
    aclsparseConstDnVecDescr_t vecX, vecY;
    aclsparseDnVecDescr_t vecZ;
    CHECK_STATUS(aclsparseCreateConstDnVec(&vecX, cols, x, ACL_FLOAT));
    CHECK_STATUS(aclsparseCreateConstDnVec(&vecY, rows, y, ACL_FLOAT));
    CHECK_STATUS(aclsparseCreateDnVec(&vecZ, rows, z, ACL_FLOAT));

    // 4. Obtain the workspace size
    size_t bufferSize = 0;
    CHECK_STATUS(aclsparseSpMVOp_bufferSize(handle, ACL_SPARSE_OP_NON_TRANSPOSE,
        matA, vecX, vecY, vecZ, ACL_FLOAT, ACL_SPARSE_SPMVOP_ALG_DEFAULT, &bufferSize));

    // 5. Allocate the workspace (bufferSize=0 for ALG1, nullptr can be passed)
    void *buffer = nullptr;
    if (bufferSize > 0) {
        CHECK_ACL_RT(aclrtMalloc(&buffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 6. Create the descriptor (for ALG2, executes the asynchronous preprocessing kernel)
    aclsparseSpMVOpDescr_t descr = nullptr;
    CHECK_STATUS(aclsparseSpMVOp_createDescr(handle, &descr, ACL_SPARSE_OP_NON_TRANSPOSE,
        matA, vecX, vecY, vecZ, ACL_FLOAT, ACL_SPARSE_SPMVOP_ALG_DEFAULT, buffer));

    // 7. Create the execution plan (identity epilogue: NULL, 0)
    aclsparseSpMVOpPlan_t plan = nullptr;
    CHECK_STATUS(aclsparseSpMVOp_createPlan(handle, descr, &plan, nullptr, 0));

    // 8. Execute (Z = alpha * A * X + beta * Y)
    float alpha = 1.0f, beta = 0.0f;
    CHECK_STATUS(aclsparseSpMVOp(handle, plan, &alpha, &beta, vecX, vecY, vecZ));

    // 9. Synchronize
    CHECK_ACL_RT(aclrtSynchronizeStream(stream));

    // 10. Clean up (destroy in reverse creation order)
    aclsparseSpMVOp_destroyPlan(plan);
    aclsparseSpMVOp_destroyDescr(descr);
    if (buffer) aclrtFree(buffer);
    aclsparseDestroyDnVec(vecZ);
    aclsparseDestroyDnVec(vecY);
    aclsparseDestroyDnVec(vecX);
    aclsparseDestroySpMat(matA);
    aclsparseDestroy(handle);

    return 0;
}

```


### Element strides and delayed CSR binding

SpMVOp supports unit CSR row-offset/column/value strides and unit X/Y/Z strides only. Non-unit strides return NOT_SUPPORTED at bufferSize/createDescr and at execute for vector descriptors. Optional vector descriptors may remain null during bufferSize.

ALG2 creation reads CSR row offsets asynchronously, so they must be bound when m > 0, including nnz == 0. Nonempty execution requires row offsets, column indices and values; missing data returns INVALID_VALUE before enqueue. SpMVOp descriptors capture the CSR pointers at creation: after binding or rebinding a source CSR descriptor, create a new SpMVOp descriptor/plan. Metadata-only bufferSize queries continue to allow delayed-bound CSR data.
