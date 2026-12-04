# aclsparseSpMMOp Operator Documentation

## Operator Overview

**Sparse matrix-dense matrix multiplication (in-place output + customizable epilogue)**.

It computes the following expression:

$$
\mathbf{C}_{ij} = \text{epilogue}\!\left(\alpha \sum_k \text{op}(A)_{ik} \cdot \text{op}(B)_{kj} + \beta \cdot C_{ij}\right)
$$

where:
- $A$ is an $m \times k$ sparse matrix (CSR format)
- $B$ is a dense matrix, $\text{op}(B) = B$ ($k \times n$ when `opB=NON_TRANSPOSE`) or $B^T$ ($n \times k$ when `opB=TRANSPOSE`)
- $C$ is an $m \times n$ dense matrix (in-place: reads in $\beta \cdot C$ and writes out the result)
- $\alpha$, $\beta$ are scalars and can be HOST or DEVICE pointers
- $\text{epilogue}$ is a custom elementwise function (fixed to identity on the NPU side, meaning no additional operation)

This operator targets the semantics of the cuSPARSE `cusparseSpMM()` Generic API. Its main features:
- **Deterministic (bit-wise repeatable)**: guaranteed by both ALG1/ALG2
- **Row partitioning + nTile=2048**: each AIV core processes a group of rows, and each tile processes at most 2048 columns; Vector instructions execute in batches of 128 elements (DataCopyPad + Muls + Add); ALG1 performs static uniform row partitioning, and ALG2 performs nnz load-balanced partitioning
- **FP32 accumulation**: regardless of the input/output dtype, accumulation is performed in FP32
- **FP16 saturation clamping**: FP16 output is clamped to ±65504 to avoid Inf/NaN
- **Asynchronous execute**: in the execute stage, the kernel is asynchronously enqueued to the stream associated with the handle, and the function returns immediately; the ALG2 createDescr preprocessing executes synchronously on the host side
- **opB transpose support**: `opB ∈ {NON_TRANSPOSE, TRANSPOSE}`
- **Independent B/C orders**: supports 4 order_pair combinations (RR/RC/CR/CC)
- **Unsorted CSR index support**: colInd does not need to be increasing within a row, and the kernel traverses by row offset intervals
- **Value update support (ALG1)**: updates the CSR value array without rebuilding descr/plan

## Interface List

| Interface | Description |
|--------|------|
| `aclsparseSpMMOp_bufferSize` | Obtains the workspace size |
| `aclsparseSpMMOp_createDescr` | Creates the descriptor and executes preprocessing |
| `aclsparseSpMMOp_destroyDescr` | Destroys the descriptor |
| `aclsparseSpMMOp_createPlan` | Creates the execution plan |
| `aclsparseSpMMOp_destroyPlan` | Destroys the execution plan |
| `aclsparseSpMMOp_setGlobalUserData` | Sets the epilogue user data (a no-op on the NPU side) |
| `aclsparseSpMMOp` | Executes the computation |

## Product support

| Product Series | Support Status |
|---------|---------|
| Ascend 950PR&950DT products (arch35) | ✅ |

## Interface Details

### aclsparseSpMMOp_bufferSize

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMOpAlg_t alg,
    size_t *bufferSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| opA | IN | `aclsparseOperation_t` | op(A); only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported | Host |
| opB | IN | `aclsparseOperation_t` | op(B); supports `NON_TRANSPOSE` / `TRANSPOSE` | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR sparse matrix descriptor | Host |
| matB | IN | `aclsparseConstDnMatDescr_t` | Dense matrix B (can be NULL) | Host |
| matC | IN | `aclsparseDnMatDescr_t` | Dense matrix C (can be NULL) | Host |
| computeType | IN | `aclDataType` | Computation type; only `ACL_FLOAT` | Host |
| alg | IN | `aclsparseSpMMOpAlg_t` | Algorithm selection | Host |
| bufferSize | OUT | `size_t *` | Returns the required workspace size in bytes | Host |

#### Constraints

| Constraint | Description |
|------|------|
| ALG1/DEFAULT | `bufferSize` returns 0 (no workspace required) |
| ALG2 | `bufferSize` returns the total size of the three blocks header + reorder + bin_edge (aligned to 64 bytes). The ALG2 preprocess completes synchronously on the host side (std::stable_sort + aclrtMemcpy); the sorting temporary buffer resides in a host-side std::vector and does not occupy device workspace |
| matA format | Must be CSR |
| matA value type | FP32 or FP16 (A/B/C must be identical) |
| matA index type | ptrType supports I32/I64; IdxType must be I32 |
| matA index base | Supports ZERO / ONE |
| CSR content contract | The colInd value range must be ∈ [indexBase, indexBase+k), rowOffsets must be monotonically non-decreasing, and rowOffsets[0] and rowOffsets[m] must be consistent with nnz. The caller guarantees the preceding items; the library performs no runtime validation |
| computeType | Must be ACL_FLOAT |

---

### aclsparseSpMMOp_createDescr

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_createDescr(
    aclsparseHandle_t handle,
    aclsparseSpMMOpDescr_t *descr,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMOpAlg_t alg,
    void *buffer);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| descr | OUT | `aclsparseSpMMOpDescr_t *` | Output descriptor | Host |
| opA | IN | `aclsparseOperation_t` | op(A) | Host |
| opB | IN | `aclsparseOperation_t` | op(B) | Host |
| matA | IN | `aclsparseConstSpMatDescr_t` | CSR sparse matrix descriptor | Host |
| matB | IN | `aclsparseConstDnMatDescr_t` | Dense matrix B (can be NULL) | Host |
| matC | IN | `aclsparseDnMatDescr_t` | Dense matrix C (can be NULL) | Host |
| computeType | IN | `aclDataType` | Computation type | Host |
| alg | IN | `aclsparseSpMMOpAlg_t` | Algorithm selection | Host |
| buffer | IN | `void *` | workspace buffer (required for ALG2) | Device |

#### Constraints

| Constraint | Description |
|------|------|
| Buffer required for ALG2 | For the ALG2 algorithm, buffer cannot be NULL and must be ≥ the value returned by bufferSize |
| buffer lifecycle | buffer must remain valid until descr is destroyed |
| ALG2 preprocess execution | host-side synchronous execution (D2H read of rowOffsets → `std::stable_sort` sorting → bin_edge computation → H2D write of reorder/bin_edge), with no kernel launch; preprocess executes only once in the createDescr stage and is reused within the plan lifecycle |
| matA binding semantics | The CSR pointers of matA (csrRowOffsets/csrColInd/csrValues) are stored in descr as weak references; matA cannot be replaced within the plan lifecycle |
| opB binding semantics | opB is bound in the createDescr stage and is fixed within the plan lifecycle |
| ALG1 value update | ALG1 allows updating in place the data pointed to by the csrValues pointer without rebuilding descr/plan |
| ALG2 value update warning | Under ALG2, modifying csrValues in place invalidates reorder/bin_edge (user responsibility, no runtime detection) |
| CSR content contract | The colInd value range must be ∈ [indexBase, indexBase+k), rowOffsets must be monotonically non-decreasing, and rowOffsets[0] and rowOffsets[m] must be consistent with nnz. The caller guarantees the preceding items; the library performs no runtime validation |

---

### aclsparseSpMMOp_destroyDescr

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_destroyDescr(aclsparseSpMMOpDescr_t descr);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| descr | IN | `aclsparseSpMMOpDescr_t` | Descriptor to destroy | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Idempotent semantics | When descr is nullptr, SUCCESS is returned directly |
| Lifecycle constraint | destroyPlan must be called before destroyDescr |

---

### aclsparseSpMMOp_createPlan

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMMOpDescr_t descr,
    aclsparseSpMMOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| descr | IN | `aclsparseSpMMOpDescr_t` | Descriptor from createDescr (non-const, matching cuSPARSE) | Host |
| plan | OUT | `aclsparseSpMMOpPlan_t *` | Output execution plan | Host |
| epilogueLTOBuffer | IN | `const void *` | epilogue LTO-IR (must be NULL on the NPU side) | Host |
| epilogueLTOBufferSize | IN | `size_t` | LTO-IR size (must be 0 on the NPU side) | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Epilogue not supported | The NPU side uses the identity epilogue; passing a non-NULL LTO-IR returns `ACL_SPARSE_STATUS_NOT_SUPPORTED` |

---

### aclsparseSpMMOp_destroyPlan

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_destroyPlan(aclsparseSpMMOpPlan_t plan);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| plan | IN | `aclsparseSpMMOpPlan_t` | Execution plan to destroy | Host |

#### Constraints

| Constraint | Description |
|------|------|
| Idempotent semantics | When plan is nullptr, SUCCESS is returned directly |
| Lifecycle constraint | destroyPlan must precede destroyDescr (otherwise plan->descr dangles) |

---

### aclsparseSpMMOp_setGlobalUserData

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMMOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| plan | IN | `aclsparseSpMMOpPlan_t` | Execution plan | Host |
| epilogueDataName | IN | `const char *` | epilogue data variable name | Host |
| epilogueData | IN | `void *` | epilogue data (non-const, matching cuSPARSE) | Host |
| epilogueDataSize | IN | `size_t` | Data size in bytes | Host |

#### Constraints

| Constraint | Description |
|------|------|
| A no-op on the NPU side | The identity epilogue requires no auxiliary data; SUCCESS is returned directly |
| Parameter consistency | epilogueData and epilogueDataSize must be both valid or both invalid |

---

### aclsparseSpMMOp (Main Execution Entry)

#### Function prototype

```c
aclsparseStatus_t aclsparseSpMMOp(
    aclsparseHandle_t handle,
    aclsparseSpMMOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description | Memory Location |
|--------|---------|---------|------|---------|
| handle | IN | `aclsparseHandle_t` | aclsparse handle | Host |
| plan | IN | `aclsparseSpMMOpPlan_t` | Execution plan | Host |
| alpha | IN | `const void *` | Scalar α (FP32 type, HOST or DEVICE pointer, determined by the handle pointerMode) | Host/Device |
| beta | IN | `const void *` | Scalar β (FP32 type, HOST or DEVICE pointer) | Host/Device |
| matB | IN | `aclsparseConstDnMatDescr_t` | Dense matrix B | Host |
| matC | IN/OUT | `aclsparseDnMatDescr_t` | Dense matrix C (in-place) | Host |

#### Constraints

| Constraint | Description |
|------|------|
| alpha/beta pointer type | Set by `aclsparseSetPointerMode`; dereferenced directly for HOST, and read from Device memory for DEVICE |
| matB/matC mutable | matB/matC can be replaced across multiple execute calls, and n/ldb/ldc/order can vary; but m/k/opB must be consistent with descr |
| Asynchronous return | After the call, the kernel is enqueued to the stream associated with the handle, and the function returns immediately |
| Determinism | Both ALG1/ALG2 provide bit-wise repeatable results |
| Dimension validation | matC.rows == m and matC.cols == n; matB is (k×n) when opB=N and (n×k) when opB=T; matA.rows / matC.cols do not exceed INT32_MAX. Zero-dimension support: when m=0 or n=0, the output is an empty matrix, the kernel is skipped, and SUCCESS is returned directly; when k=0 (including nnz=0), the product terms are empty, the BetaC path computes C = beta·C, and SUCCESS is returned |
| dtype consistency | The valueTypes of matA/matB/matC must be identical (FP32 or FP16) |
| beta==0 short-circuit | In HOST mode with beta==0, the matC.values non-empty validation is skipped; in DEVICE mode, the matC.values non-empty validation is skipped |
| nnz==0 fast path | When nnz==0, the CSR traversal is skipped and C = beta * C is performed directly |

## Supported sparse formats

| Format | Supported | Description |
|------|------|------|
| CSR | ✅ | The only supported format; ptrType supports I32/I64, IdxType must be I32; indexBase supports ZERO/ONE |
| COO | ❌ | |
| CSC | ❌ | |
| BSR | ❌ | |
| Blocked-ELL | ❌ | |
| Sliced-ELL | ❌ | |

## Supported Algorithms

| Algorithm | Description |
|------|------|
| `ACL_SPARSE_SPMMOP_ALG_DEFAULT` | Default algorithm, currently equivalent to ALG1 |
| `ACL_SPARSE_SPMMOP_ALG1` | Deterministic algorithm; host-side static row partitioning, no workspace, supports updating the CSR value array without rebuilding descr/plan |
| `ACL_SPARSE_SPMMOP_ALG1_HIGH_PRECISION` | FP32 Kahan compensated summation algorithm; workspace semantics are the same as ALG1 (no workspace); effective only for the FP32 dtype (silently ignored for FP16, degrading to ALG1 behavior); accumulation uses Kahan compensated summation to suppress long-row rounding and cancellation errors |
| `ACL_SPARSE_SPMMOP_ALG2` | Deterministic algorithm; host-side merge sort (`std::stable_sort`) + bin_edge load balancing, balancing the workload of each block by per-row nnz; performance may be higher, but value updates are not supported and workspace is required |

### Algorithm Description

#### ALG1 (host-side static row partitioning)

ALG1 adopts a host-side uniform row partitioning strategy, with no preprocessing and no workspace:

1. The host side computes `useBlocks = min(aivCoreNum, ceil(m, 128))` and `rowsPerBlock = ceil(m, useBlocks)`.
2. Each block processes the contiguous row interval `[blockId × rowsPerBlock, min((blockId+1) × rowsPerBlock, m))`.
3. The kernel uses SIMD mode (class-based); each AIV core sequentially traverses its assigned rows, tiles the n dimension by nTile=2048, and each time uses `DataCopyPad` to load the B row segment from GM into UB.
4. It traverses the CSR non-zero elements of each row and performs FP32 accumulation using `Muls` (scalar×vector) and `Add` (vector accumulation): `accBuf[0:nTile] += values[p] × bBuf[0:nTile]`.
5. After accumulation completes, `alpha`/`beta` are applied: `Muls(outBuf, accBuf, alpha)` + `Add(outBuf, outBuf, beta×cOldBuf)`, and the result is written back to C.

**Load characteristics**: when the nnz distribution varies across CSR rows, the workloads of the blocks differ greatly (ALG1 performs no load balancing).
**Applicable scenarios**: fairly uniform nnz distribution, small m, or in-place csrValues updates are required (ALG2 reorder would become invalid).

#### ALG2 (host-side merge sort + bin_edge load balancing)

ALG2 executes host-side preprocessing in the createDescr stage and performs load balancing by per-row nnz:

1. **D2H read**: `aclrtMemcpy` (synchronous) copies the CSR `rowOffsets[m+1]` from device to host. The number of copied bytes is determined by `rowOffsetType` (I32/I64); the I32 path first copies into a temporary `int32_t` buffer and then promotes it to `int64_t`, and the I64 path copies directly into an `int64_t` buffer.
2. **Compute per-row nnz**: `rowNnz[i] = rowOffsets[i+1] - rowOffsets[i]`, and initialize `reorder[i] = i`.
3. **Sort**: `std::stable_sort` sorts `reorder` by nnz in descending order (O(m log m)), preserving row-number order when the nnz values are equal.
4. **Compute bin_edge**: accumulate the sorted nnz values; each time the accumulation reaches `totalNnz / numBlocks`, cut a bin, obtaining `bin_edge[numBlocks+1]`, so that the total nnz of each bin is roughly equal.
5. **H2D write-back**: `aclrtMemcpy` (synchronous) writes `reorder[m]` and `bin_edge[numBlocks+1]` into the device workspace.

In the execute stage, block `b` inside the kernel processes the row range `[binEdge[b], binEdge[b+1])`; after reorder, these rows form a contiguous interval sorted by nnz in descending order, and the total nnz of each block is roughly equal.

**Load characteristics**: the total nnz of each block is roughly equal, absorbing uneven nnz across rows.
**Applicable scenarios**: extremely uneven nnz distribution (power-law distribution) and large m.
**Limitation**: modifying csrValues in place after createDescr invalidates reorder/bin_edge (user responsibility, no runtime detection).

> **Platform note**: the ALG2 preprocess uses a host-side implementation (instead of a device-side kernel) because on the dav-3510 platform, direct `__gm__` access by an AIV-only `__aicore__` kernel is unstable for non-extremely-small matrices (AIC error 507035). `sparse/spmm/arch35/host/spmm_csr_mat.cpp` in the repository also uses host-side preprocessing as a precedent.

### Precision Description

| Item | Description |
|------|------|
| Accumulation precision | FP32 accumulation (regardless of the input/output dtype). Each AIV core holds 2048 `float` accumulators (nTile=2048, stored in UB LocalTensor). The default naive accumulation uses the `Muls` + `Add` vector instructions; `ALG1_HIGH_PRECISION` uses vectorized Kahan compensated summation (5 vector instructions: `Sub→Add→Sub→Sub→Copy`) to suppress long-row rounding and cancellation errors. The Kahan path is effective only for the FP32 dtype and is silently ignored for FP16 |
| FP32 path | Input FP32 → FP32 accumulation → output FP32 |
| FP16 path | Input FP16 → `Cast` to FP32 accumulation → on output, `Mins`/`Maxs` vector saturation clamps to ±65504 and then `Cast` back to FP16, avoiding Inf/NaN |
| computeType | Fixed `ACL_FLOAT` (FP32) and cannot be changed |
| Determinism | Both ALG1/ALG2 guarantee bit-wise repeatable results |

## Supported Data Types

| Data Type Combination | A | B | C | computeType | Accumulation Precision |
|-------------|---|---|---|-------------|---------|
| FP32 | FP32 | FP32 | FP32 | FP32 | FP32 |
| FP16 | FP16 | FP16 | FP16 | FP32 | FP32 (input converted to FP32, output saturation clamped to FP16) |

> INT8 / BF16 / FP64 are not supported. Mixed dtypes are not supported (A/B/C must be identical). computeType is fixed to ACL_FLOAT.

## Supported Operation Types

| Operation | opA | opB |
|------|-----|-----|
| NON_TRANSPOSE | ✅ (the only supported one) | ✅ |
| TRANSPOSE | ❌ (CSR cannot be transposed) | ✅ |
| CONJUGATE_TRANSPOSE | ❌ | ❌ |

## B/C Order Support

| order_pair | matB.order | matC.order | Encoded Value |
|-----------|-----------|-----------|-------|
| RR | ROW | ROW | 0 |
| RC | ROW | COL | 1 |
| CR | COL | ROW | 2 |
| CC | COL | COL | 3 |

## Return Values / Error Codes

All 7 APIs return an `aclsparseStatus_t` enumeration value:

| Return Value | Meaning | Trigger Scenario |
|--------|------|----------|
| `ACL_SPARSE_STATUS_SUCCESS` (0) | Execution succeeded | Normal completion |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is nullptr | The handle parameter of all APIs is NULL |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | Invalid parameter | descr/plan/bufferSize/alpha/beta/matB/matC is nullptr; a CSR device pointer is nullptr; dimensions do not match; ld is invalid; matC.cols < 0; epilogueData and epilogueDataSize are inconsistent |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | Unsupported configuration | The matA format is not CSR; valueType is not FP32/FP16; ptrType is not I32/I64; IdxType is not I32; indexBase is not ZERO/ONE; opA is not NON_TRANSPOSE; opB is not NON_TRANSPOSE/TRANSPOSE; computeType is not ACL_FLOAT; alg is invalid; epilogueLTOBuffer is not NULL; m/k/ld/nnz exceed INT32_MAX; the dtype combination is not supported |
| `ACL_SPARSE_STATUS_ALLOC_FAILED` | Memory allocation failed | `new aclsparseSpMMOpDescr` or `new SpmmOpPlanData` fails; `std::vector` allocation inside createDescr throws `std::bad_alloc` |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Execution failed | The `aclrtMemcpy` (D2H or H2D) of the ALG2 preprocess fails |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | Internal error | A `std::vector` operation inside createDescr throws a non-`bad_alloc` exception |

> `destroyDescr` / `destroyPlan` return `ACL_SPARSE_STATUS_SUCCESS` directly for nullptr input (idempotent semantics).

## Lifecycle and Invocation sequence

The 7 functions follow the descriptor/plan lifecycle pattern, and the invocation sequence must be:

```
bufferSize → createDescr → createPlan → [setGlobalUserData] → execute(*repeatable*) → destroyPlan → destroyDescr
```

| Stage | Function | Description |
|------|------|------|
| 1. Query workspace | `aclsparseSpMMOp_bufferSize` | Returns the number of bytes required by the workspace (ALG1/DEFAULT return 0, and ALG2 returns > 0) |
| 2. Create descriptor | `aclsparseSpMMOp_createDescr` | Binds matA (CSR pattern fixed) + opB; ALG2 executes the host-side preprocess in this stage |
| 3. Create execution plan | `aclsparseSpMMOp_createPlan` | Creates the plan based on descr; the NPU-side epilogueLTOBuffer must be NULL |
| 4. (Optional) Set epilogue | `aclsparseSpMMOp_setGlobalUserData` | NPU-side identity epilogue, a no-op, returns SUCCESS directly |
| 5. Execute computation | `aclsparseSpMMOp` | Can be called repeatedly; matB/matC can be replaced across multiple execute calls (n/ldb/ldc/order can vary), but m/k/opB must be consistent with descr |
| 6. Destroy execution plan | `aclsparseSpMMOp_destroyPlan` | Idempotent (nullptr → SUCCESS) |
| 7. Destroy descriptor | `aclsparseSpMMOp_destroyDescr` | Idempotent (nullptr → SUCCESS) |

**Key constraints**:
- `destroyPlan` must be called before `destroyDescr`; otherwise, the descr weakly referenced inside the plan becomes a dangling pointer and the behavior is undefined.
- matA is bound in the createDescr stage, and matA cannot be replaced within the plan lifecycle (ALG1 allows updating in place the data pointed to by the csrValues pointer without rebuilding descr/plan).
- opB is bound in the createDescr stage and is fixed within the plan lifecycle.
- matB/matC are passed in at the execute stage and can be replaced across multiple execute calls.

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
    int64_t rows = 4, cols = 4, nnz = 5;  // A: m×k = 4×4
    int64_t n = 6;                       // C: m×n = 4×6

    // ...device memory allocation omitted here...
    int32_t *csrRowOffsets = nullptr;  // Device pointer
    int32_t *csrColInd = nullptr;       // Device pointer
    float *csrValues = nullptr;         // Device pointer
    float *matB = nullptr, *matC = nullptr;  // Device pointers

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

    // 3. Create the dense matrix descriptors (matB: k×n, matC: m×n)
    aclsparseConstDnMatDescr_t matBDescr;
    aclsparseDnMatDescr_t matCDescr;
    CHECK_STATUS(aclsparseCreateConstDnMat(&matBDescr, cols, n, n, matB, ACL_FLOAT, ACL_SPARSE_ORDER_ROW));
    CHECK_STATUS(aclsparseCreateDnMat(&matCDescr, rows, n, n, matC, ACL_FLOAT, ACL_SPARSE_ORDER_ROW));

    // 4. Obtain the workspace size
    size_t bufferSize = 0;
    CHECK_STATUS(aclsparseSpMMOp_bufferSize(handle, ACL_SPARSE_OP_NON_TRANSPOSE,
        ACL_SPARSE_OP_NON_TRANSPOSE, matA, matBDescr, matCDescr, ACL_FLOAT,
        ACL_SPARSE_SPMMOP_ALG_DEFAULT, &bufferSize));

    // 5. Allocate the workspace (bufferSize=0 for ALG1, nullptr can be passed)
    void *buffer = nullptr;
    if (bufferSize > 0) {
        CHECK_ACL_RT(aclrtMalloc(&buffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 6. Create the descriptor (for ALG2, executes the host-side preprocessing: synchronous sorting + bin_edge computation)
    aclsparseSpMMOpDescr_t descr = nullptr;
    CHECK_STATUS(aclsparseSpMMOp_createDescr(handle, &descr,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        matA, matBDescr, matCDescr, ACL_FLOAT, ACL_SPARSE_SPMMOP_ALG_DEFAULT, buffer));

    // 7. Create the execution plan (identity epilogue: NULL, 0)
    aclsparseSpMMOpPlan_t plan = nullptr;
    CHECK_STATUS(aclsparseSpMMOp_createPlan(handle, descr, &plan, nullptr, 0));

    // 8. Execute (C = alpha * A * B + beta * C)
    float alpha = 1.0f, beta = 0.0f;
    CHECK_STATUS(aclsparseSpMMOp(handle, plan, &alpha, &beta, matBDescr, matCDescr));

    // 9. Synchronize
    CHECK_ACL_RT(aclrtSynchronizeStream(stream));

    // 10. Clean up (destroy in reverse creation order)
    aclsparseSpMMOp_destroyPlan(plan);
    aclsparseSpMMOp_destroyDescr(descr);
    if (buffer) {
        aclrtFree(buffer);
    }
    aclsparseDestroyDnMat(matCDescr);
    aclsparseDestroyDnMat(matBDescr);
    aclsparseDestroySpMat(matA);
    aclsparseDestroy(handle);

    return 0;
}
```
