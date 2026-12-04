# sparseLtDescriptor Class Interfaces

## Interface overview

The mat descriptor (MatDescriptor) and matmul descriptor (MatmulDescriptor) class interfaces of aclsparseLt are used to create and destroy the descriptors required for matrix multiplication. The matrix multiplication semantics described by this class of interfaces correspond to the following formula:

```
D = Activation(α · op(A) · op(B) + β · C + bias)
```

In the formula, A and B are input matrices, C is the accumulation matrix, and D is the output matrix; op() denotes the transpose or non-transpose operation applied to the matrix; α and β are coefficients, bias is the offset, and Activation is an optional activation function (ReLU/GeLU). The epilogue chain executes in sequence: alpha scaling → beta·C accumulation → per-row broadcast addition of bias → activation → type conversion and writeout.

> **How bias / activation / batch are passed**: bias, activation, and batch are not passed through the function parameters of the execution interface `aclsparseLtMatmul`. Instead, they are pre-configured into the descriptors through descriptor attribute setting interfaces and read from the descriptors at execution time—this is fully consistent with the design of cuSPARSELt (the `cusparseLtMatmul()` function signature likewise contains no bias parameter). Specifically:
> - **bias and activation**: Set them into the matmul descriptor through `aclsparseLtMatmulDescSetAttribute`. They are read from the descriptor at execution time, and modifications after `aclsparseLtMatmulPlanInit` take effect for subsequent executions. The settable matmul descriptor attributes are shown in the following table.
> - **batch**: Set it into each mat descriptor of A/B/C/D through `aclsparseLtMatDescSetAttribute`, and complete it before `aclsparseLtMatmulDescriptorInit`.
>
> **matmul descriptor attributes (epilogue chain configuration)**:
>
> | Attribute enumeration | Value type | Default value | Description |
> |----------|--------|--------|------|
> | ACLSPARSELT_MATMUL_ALPHA_VECTOR_SCALING | int | 0 | alpha per-row vector scaling switch; 0=disabled (scalar mode), non-0=enabled (alpha is Device float[M]) |
> | ACLSPARSELT_MATMUL_BETA_VECTOR_SCALING | int | 0 | beta per-row vector scaling switch; enabling it implies enabling ALPHA_VECTOR_SCALING |
> | ACLSPARSELT_MATMUL_BIAS_POINTER | void* | NULL | Device pointer of the bias vector, length = m, same dtype as C (FP32 in the INT8 path). NULL=bias not enabled |
> | ACLSPARSELT_MATMUL_BIAS_STRIDE | int64_t | 0 | bias stride between batches (in elements); 0=all batches share the same bias |
> | ACLSPARSELT_MATMUL_ACTIVATION_RELU | int | 0 | ReLU switch; 0=disabled, non-0=enabled. Mutually exclusive with GeLU |
> | ACLSPARSELT_MATMUL_ACTIVATION_RELU_UPPERBOUND | float | FLT_MAX | ReLU upper bound (min(upperBound, D)) |
> | ACLSPARSELT_MATMUL_ACTIVATION_RELU_THRESHOLD | float | 0.0f | ReLU threshold (max(threshold, D)) |
> | ACLSPARSELT_MATMUL_ACTIVATION_GELU | int | 0 | GeLU switch; 0=disabled, non-0=enabled. Mutually exclusive with ReLU |
> | ACLSPARSELT_MATMUL_ACTIVATION_GELU_SCALING | float | 1.0f | GeLU scaling coefficient; setting it implies enabling GeLU |
>
> For the complete interface description of the matmul descriptor attributes (function prototype, parameters, and constraints), see the "Matmul descriptor attribute setting / query" section in [matmul/README_en.md](../matmul/README_en.md), and the `aclsparseLtMatmulDescSetAttribute` section in [api_list_sparseLt.md](../../docs/en/api_list_sparseLt.md).

Before computation execution, descriptors record the characteristics of the matrices involved in the computation: matrix shape, memory layout, data type, sparsity mode, operation type (transpose / non-transpose), computation precision, and so on. This class of interfaces only creates and destroys descriptors (and sets and queries attributes), performs no numerical computation, and the actual computation is completed by the subsequent matmul computation interfaces.

This class includes the following interfaces:

| Interface | Function summary |
|--------|---------|
| aclsparseLtDenseDescriptorInit | Initializes the dense matrix descriptor |
| aclsparseLtStructuredDescriptorInit | Initializes the structured sparse matrix descriptor |
| aclsparseLtMatDescriptorDestroy | Destroys the mat descriptor |
| aclsparseLtMatDescSetAttribute | Sets mat descriptor attributes (batch) |
| aclsparseLtMatDescGetAttribute | Obtains mat descriptor attributes (batch) |
| aclsparseLtMatmulDescriptorInit | Initializes the matmul descriptor |
| aclsparseLtMatmulDescriptorDestroy | Destroys the matmul descriptor |

> **Destruction order note**: `aclsparseLtMatmulDescriptorDestroy` destroys only the matmul descriptor itself and does not destroy the mat descriptors of A/B/C/D referenced in it. After use, destroy the matmul descriptor first, and then destroy the mat descriptors of A/B/C/D. If the order is reversed, the mat descriptor references saved in the matmul descriptor will point to freed memory, creating a risk of illegal access.

## Interface description

### aclsparseLtDenseDescriptorInit

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Initializes the dense matrix descriptor, used to describe the attributes of dense matrices involved in the computation.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtDenseDescriptorInit(
    const aclsparseLtHandle_t* handle, aclsparseLtMatDescriptor_t* matDescr,
    int64_t rows, int64_t cols, int64_t ld, uint32_t alignment,
    aclDataType valueType, aclsparseOrder_t order)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| handle | Input | const aclsparseLtHandle_t* | aclsparseLt library handle | Host |
| matDescr | Input/Output | aclsparseLtMatDescriptor_t* | Initialized mat descriptor | Host |
| rows | Input | int64_t | Number of matrix rows | Host |
| cols | Input | int64_t | Number of matrix columns | Host |
| ld | Input | int64_t | Leading dimension of the matrix, that is, the actual stride in memory of each row (ROW layout) or each column (COL layout) when the matrix is stored | Host |
| alignment | Input | uint32_t | Memory alignment in bytes | Host |
| valueType | Input | aclDataType | Matrix data type; for supported data types, see the [Supported data types](#supported-data-types) section | Host |
| order | Input | aclsparseOrder_t | Layout of the matrix in memory | Host |

#### Constraints

- handle must not be nullptr
- matDescr must not be nullptr, and *matDescr must be nullptr before the call, to prevent overwriting an existing descriptor
- rows and cols must be greater than 0 and must be integer multiples of the alignment factor of the corresponding valueType
- ld must be greater than 0; under the COL layout it must be greater than or equal to rows, and under the ROW layout it must be greater than or equal to cols; it must also be an integer multiple of the alignment factor of the corresponding valueType
- alignment must be a multiple of 16 and greater than 0
- order is ACL_SPARSE_ORDER_ROW (row-major storage) or ACL_SPARSE_ORDER_COL (column-major storage)
- valueType must be a supported data type

---

### aclsparseLtStructuredDescriptorInit

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Initializes the structured sparse (2:4) matrix descriptor, used to describe the structured sparse matrix involved in the computation.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtStructuredDescriptorInit(
    const aclsparseLtHandle_t* handle, aclsparseLtMatDescriptor_t* matDescr,
    int64_t rows, int64_t cols, int64_t ld, uint32_t alignment,
    aclDataType valueType, aclsparseOrder_t order,
    aclsparseLtSparsity_t sparsity)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| handle | Input | const aclsparseLtHandle_t* | aclsparseLt library handle | Host |
| matDescr | Input/Output | aclsparseLtMatDescriptor_t* | Initialized mat descriptor | Host |
| rows | Input | int64_t | Number of matrix rows | Host |
| cols | Input | int64_t | Number of matrix columns | Host |
| ld | Input | int64_t | Leading dimension of the matrix, that is, the actual stride in memory of each row (ROW layout) or each column (COL layout) when the matrix is stored | Host |
| alignment | Input | uint32_t | Memory alignment in bytes | Host |
| valueType | Input | aclDataType | Matrix data type; for supported data types, see the [Supported data types](#supported-data-types) section | Host |
| order | Input | aclsparseOrder_t | Layout of the matrix in memory | Host |
| sparsity | Input | aclsparseLtSparsity_t | Sparsity mode of the matrix | Host |

#### Constraints

- The constraints are the same as those of aclsparseLtDenseDescriptorInit, except that the alignment factors of rows, cols, and ld use the structured tier, which is 2 times the dense tier
- sparsity currently supports only ACL_SPARSE_LT_SPARSITY_50_PERCENT

---

### aclsparseLtMatDescriptorDestroy

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Destroys the mat descriptor, releases its memory, and sets *matDescr to nullptr. After destruction, the descriptor can no longer be used.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatDescriptorDestroy(
    aclsparseLtMatDescriptor_t* matDescr)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| matDescr | Input/Output | aclsparseLtMatDescriptor_t* | Pointer to the mat descriptor to destroy | Host |

#### Constraints

- If the matDescr pointer itself is nullptr, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR is returned
- If *matDescr is nullptr, the call is treated as a no-op and ACL_SPARSE_STATUS_SUCCESS is returned

---

### aclsparseLtMatDescSetAttribute

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Sets the specified attribute of the matrix descriptor (used for batch computation configuration). You must set it before `aclsparseLtMatmulDescriptorInit`—the Init validates the numBatches consistency of the four matrices A/B/C/D.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatDescSetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatDescriptor_t* matDescr,
    aclsparseLtMatDescAttribute_t matAttribute,
    const void* data,
    size_t dataSize)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle | Host |
| matDescr | Input/Output | aclsparseLtMatDescriptor_t* | Matrix descriptor, which must be initialized | Host |
| matAttribute | Input | aclsparseLtMatDescAttribute_t | Attribute enumeration to set | Host |
| data | Input | const void* | Data pointer of the attribute value | Host |
| dataSize | Input | size_t | Size of the data buffer (bytes), which must equal the sizeof of the corresponding enumeration | Host |

The settable attributes are as follows:

| Attribute enumeration | Value | Value type | Default value | Description |
|----------|---|--------|--------|------|
| ACLSPARSELT_MAT_NUM_BATCHES | 0 | int32_t | 1 | Number of batches, which must be >= 1. dataSize must = sizeof(int32_t) |
| ACLSPARSELT_MAT_BATCH_STRIDE | 1 | int64_t | 0 | Stride between batches (in elements), set independently for each matrix. dataSize must = sizeof(int64_t) |

#### Constraints

- handle must not be nullptr
- matDescr must not be nullptr and must be initialized
- data must not be nullptr
- dataSize must equal the sizeof of the corresponding attribute; otherwise, ACL_SPARSE_STATUS_INVALID_VALUE is returned
- numBatches must be >= 1; otherwise, ACL_SPARSE_STATUS_INVALID_VALUE is returned
- This interface checks only that the numBatches of a single descriptor is >= 1, without cross-matrix validation; the numBatches consistency of the four matrices A/B/C/D is validated by `aclsparseLtMatmulDescriptorInit`, and an inconsistency returns ACL_SPARSE_STATUS_INVALID_VALUE
- When matAttribute is out of the supported range, ACL_SPARSE_STATUS_NOT_SUPPORTED is returned

---

### aclsparseLtMatDescGetAttribute

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Queries the current value of the specified attribute of the matrix descriptor (such as numBatches and batchStride).

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatDescGetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatDescriptor_t* matDescr,
    aclsparseLtMatDescAttribute_t matAttribute,
    void* data,
    size_t dataSize)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle | Host |
| matDescr | Input | aclsparseLtConstMatDescriptor_t* | Matrix descriptor (const read-only) | Host |
| matAttribute | Input | aclsparseLtMatDescAttribute_t | Attribute enumeration to query | Host |
| data | Output | void* | Output buffer of the attribute value | Host |
| dataSize | Input | size_t | Size of the data buffer (bytes), which must equal the sizeof of the corresponding enumeration | Host |

The queryable attributes are the same as those of `aclsparseLtMatDescSetAttribute`; you can query the current values of ACLSPARSELT_MAT_NUM_BATCHES and ACLSPARSELT_MAT_BATCH_STRIDE.

#### Constraints

- handle must not be nullptr
- matDescr must not be nullptr
- data must not be nullptr
- dataSize must equal the sizeof of the corresponding attribute; otherwise, ACL_SPARSE_STATUS_INVALID_VALUE is returned
- When matAttribute is out of the supported range, ACL_SPARSE_STATUS_NOT_SUPPORTED is returned

---

### aclsparseLtMatmulDescriptorInit

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Initializes the matmul descriptor, which summarizes the mat descriptors of A/B/C/D involved in the computation, the transpose operations, and the computation precision into a complete description of one matmul operation.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulDescriptorInit(
    const aclsparseLtHandle_t* handle, aclsparseLtMatmulDescriptor_t* matmulDescr,
    aclsparseOperation_t opA, aclsparseOperation_t opB,
    const aclsparseLtMatDescriptor_t* matA,
    const aclsparseLtMatDescriptor_t* matB,
    const aclsparseLtMatDescriptor_t* matC,
    const aclsparseLtMatDescriptor_t* matD,
    aclsparseComputeType_t computeType)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| handle | Input | const aclsparseLtHandle_t* | aclsparseLt library handle | Host |
| matmulDescr | Input/Output | aclsparseLtMatmulDescriptor_t* | Initialized matmul descriptor | Host |
| opA | Input | aclsparseOperation_t | Transpose operation applied to matrix A | Host |
| opB | Input | aclsparseOperation_t | Transpose operation applied to matrix B | Host |
| matA | Input | const aclsparseLtMatDescriptor_t* | mat descriptor of matrix A | Host |
| matB | Input | const aclsparseLtMatDescriptor_t* | mat descriptor of matrix B | Host |
| matC | Input | const aclsparseLtMatDescriptor_t* | mat descriptor of matrix C | Host |
| matD | Input | const aclsparseLtMatDescriptor_t* | mat descriptor of matrix D | Host |
| computeType | Input | aclsparseComputeType_t | Computation precision | Host |

#### Constraints

- handle must not be nullptr
- matmulDescr must not be nullptr, and *matmulDescr must be nullptr before the call (to prevent overwriting an existing descriptor)
- opA and opB are ACL_SPARSE_OP_NON_TRANSPOSE (non-transpose) or ACL_SPARSE_OP_TRANSPOSE (transpose)
- matA, matB, matC, and matD must not be nullptr and must be initialized
- Exactly one of matA and matB must be of the structured type and the other of the dense type
- matC and matD must be of the dense type
- The ld and order of matC and matD must be the same
- The rows and cols of matC and matD must both be less than or equal to 2097120
- When the data type of matA is INT8/FP8/FP4, the combination of opA/opB and orderA/orderB must satisfy the combination constraints (by the **union** rule, see [Operation and layout combination constraints](#operation-and-layout-combination-constraints))
- computeType is ACL_SPARSE_COMPUTE_16F, ACL_SPARSE_COMPUTE_32F, or ACL_SPARSE_COMPUTE_32I
- computeType is bound to the matrix data type (valueType) (aligned with the cuSPARSELt data type table): 32F corresponds to FP32/FP16/BF16; 16F corresponds only to FP16 (this implementation executes with FP32 accumulation, with precision identical to the 32F path and better than the half-precision accumulation of cuSPARSELt 16F, superset behavior); 32I corresponds to INT8. A binding mismatch on either side of A/B returns ACL_SPARSE_STATUS_NOT_SUPPORTED. valueTypes outside the main four types, such as FP8/FP4, do not participate in binding validation (superset at the descriptor layer; still rejected at the execution layer). See the computeType table in [Supported data types](#supported-data-types) for details

---

### aclsparseLtMatmulDescriptorDestroy

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Destroys the matmul descriptor, releases its memory, and sets *matmulDescr to nullptr; it does not destroy the mat descriptors of A/B/C/D referenced in it.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulDescriptorDestroy(
    aclsparseLtMatmulDescriptor_t* matmulDescr)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|----------|
| matmulDescr | Input/Output | aclsparseLtMatmulDescriptor_t* | Pointer to the matmul descriptor to destroy | Host |

#### Constraints

- If the matmulDescr pointer itself is nullptr, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR is returned
- If *matmulDescr is nullptr, the call is treated as a no-op and ACL_SPARSE_STATUS_SUCCESS is returned
- This interface does not destroy matA/matB/matC/matD

## Supported data types

### valueType (aclDataType)

The following table lists the data types supported by the interfaces, and the alignment factors that rows, cols, and ld of the matrix must satisfy for each type under the Dense and Structured tiers. If rows, cols, or ld falls short of the alignment factor, the operator cannot read data according to the hardware alignment rules.

| Data type | aclDataType enumeration | Dense alignment factor | Structured alignment factor |
|----------|------------------|---------------|---------------------|
| FP32 | ACL_FLOAT | 4 | 8 |
| FP16 | ACL_FLOAT16 | 8 | 16 |
| BF16 | ACL_BF16 | 8 | 16 |
| INT8 | ACL_INT8 | 16 | 32 |
| FP8_E4M3 | ACL_FLOAT8_E4M3FN | 16 | 32 |
| FP8_E5M2 | ACL_FLOAT8_E5M2 | 16 | 32 |
| FP4_E2M1 | ACL_FLOAT4_E2M1 | 16 | 32 |
| HIFLOAT8 | ACL_HIFLOAT8 | 16 | 32 |
| FP8_E8M0 | ACL_FLOAT8_E8M0 | 16 | 32 |
| FP4_E1M2 | ACL_FLOAT4_E1M2 | 16 | 32 |

> An aclDataType outside the support list returns ACL_SPARSE_STATUS_NOT_SUPPORTED.

### computeType (aclsparseComputeType_t)

| Computation precision | Enumeration | Matched input dtype (A/B valueType) |
|----------|------|-------------------------------|
| 16F | ACL_SPARSE_COMPUTE_16F | FP16 only (this implementation executes with FP32 accumulation, with precision identical to the 32F path and better than the half-precision accumulation of cuSPARSELt 16F, superset behavior) |
| 32F | ACL_SPARSE_COMPUTE_32F | FP32 / FP16 / BF16 |
| 32I | ACL_SPARSE_COMPUTE_32I | INT8 |

> A binding mismatch between computeType and the A/B valueType returns `ACL_SPARSE_STATUS_NOT_SUPPORTED` (mismatched combinations such as 16F+FP32, 32F+INT8, and 32I+FP16). valueTypes outside the main four types (FP8/FP4/HIFLOAT8 and so on) do not participate in binding validation (superset at the descriptor layer; the execution-layer dtype whitelist still rejects them).

## Constraints

### Alignment constraints

rows, cols, and ld must be integer multiples of the alignment factor of the corresponding valueType. For the alignment factors of Dense and Structured, see the [Supported data types](#supported-data-types) table. alignment must be a multiple of 16 and greater than 0.

### Operation and layout combination constraints

This constraint applies when the valueType of matA is in {ACL_INT8, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2, ACL_FLOAT8_E8M0, ACL_FLOAT4_E2M1, ACL_FLOAT4_E1M2} (union rule).

Abbreviations: N = ACL_SPARSE_OP_NON_TRANSPOSE and T = ACL_SPARSE_OP_TRANSPOSE.

Each order pair allows two valid op pairs (the baseline pair + the inverted pair):

| orderA | orderB | Valid (opA, opB) combination 1 | Valid (opA, opB) combination 2 |
|--------|--------|------------------------|------------------------|
| COL | COL | (T, N) baseline | (N, T) inverted |
| ROW | ROW | (N, T) baseline | (T, N) inverted |
| ROW | COL | (N, N) baseline | (T, T) inverted |
| COL | ROW | (T, T) baseline | (N, N) inverted |

> The inverted pair is the B-sparse valid set of cuSPARSELt "the opposite if B is structured" (S_c: when B is structured, the official text requires the opposite). For the sparse side of A/B, this implementation uniformly permits by the union rule (superset policy: it accepts combinations rejected by cuSPARSELt, provided the results are correct, all endorsed by INT8 precision test cases). The inverted pair on the A-structured side is invalid in cuSPARSELt, and this implementation accepts it as a superset.

## Returns

| Return value | Meaning |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | The operation completes successfully. |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | The library handle passed in is nullptr, or the descriptor pointer passed in to a destroy interface itself is nullptr. |
| ACL_SPARSE_STATUS_INVALID_VALUE | Parameter validation fails. |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | The matrix data type (valueType) is not in the support list, the computation precision (computeType) is invalid, or computeType does not match the bound A/B valueType. |
| ACL_SPARSE_STATUS_ALLOC_FAILED | Memory allocation fails. |

## Invocation example

The following is the sample code for reference only. For details about the compilation and execution procedure, refer to [Compilation and Running Sample](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "cann_ops_sparseLt.h"
#include <cstdio>

int main()
{
    // 1. Create the library handle
    aclsparseLtHandle_t handle = nullptr;
    aclsparseStatus_t st = aclsparseLtInit(&handle);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        printf("aclsparseLtInit failed: %d\n", st);
        return -1;
    }

    // 2. Initialize mat descriptors
    //    A is structured (FP16), B/C/D are dense (FP16), row-major
    aclsparseLtMatDescriptor_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    const int64_t rows = 32, cols = 32, ld = 32;
    const uint32_t alignment = 16;

    st = aclsparseLtStructuredDescriptorInit(
        &handle, &matA, rows, cols, ld, alignment,
        ACL_FLOAT16, ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matA failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matB, cols, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_ROW);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matB failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matC, rows, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_ROW);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matC failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matD, rows, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_ROW);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matD failed: %d\n", st); return -1; }

    // 3. Assemble the matmul descriptor
    aclsparseLtMatmulDescriptor_t matmulDescr = nullptr;
    st = aclsparseLtMatmulDescriptorInit(
        &handle, &matmulDescr,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_16F);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matmulDescr failed: %d\n", st); return -1; }

    // 4. Destroy (order: matmul first, then mat, and finally handle)
    aclsparseLtMatmulDescriptorDestroy(&matmulDescr);
    aclsparseLtMatDescriptorDestroy(&matD);
    aclsparseLtMatDescriptorDestroy(&matC);
    aclsparseLtMatDescriptorDestroy(&matB);
    aclsparseLtMatDescriptorDestroy(&matA);
    aclsparseLtDestroy(&handle);

    return 0;
}
```

A successful interface call returns 0 with no output.
