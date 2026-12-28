# SpVV (Sparse Vector - Dense Vector Dot Product) Operator

## Operator Overview

`aclsparseSpvv` computes the dot product of a sparse vector and a dense vector and writes one scalar to device memory:

```text
result = sum(x_values[i] * y[x_indices[i] - index_base]),  i ∈ [0, nnz)
```

The sparse vector `x` and dense vector `y` must have the same element type. Real inputs produce an FP32 result. On arch35, `ACL_COMPLEX64` inputs produce one `aclsparseComplex` with real and imaginary FP32 components.

## Product support

| Product | Support Status |
| --- | --- |
| Atlas A2 products | Supported, arch22 / DAV_2201 |
| Atlas A3 products | Supported, arch22 / DAV_2201 |
| Ascend 950PR&950DT products | Supported, arch35 / DAV_3510 |

## Interface description

### aclsparseSpvv

#### Function prototype

```cpp
aclsparseStatus_t aclsparseSpvv(aclsparseHandle_t handle, aclsparseOperation_t op,
                                aclsparseConstSpVecDescr_t x, aclsparseConstDnVecDescr_t y,
                                void* result, aclDataType computeType);
```

#### Parameter description

| Parameter | Input/Output | Parameter Type | Description |
| --- | --- | --- | --- |
| handle | Input | aclsparseHandle_t | Sparse computation handle; Host memory |
| op | Input | aclsparseOperation_t | Supports `ACL_SPARSE_OP_NON_TRANSPOSE`. For complex inputs on arch35, `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE` conjugates the sparse values. |
| x | Input | aclsparseConstSpVecDescr_t | Sparse vector descriptor. Indices and values reside in device memory. |
| y | Input | aclsparseConstDnVecDescr_t | Dense vector descriptor; Device memory |
| result | Output | void* | Device pointer to one `float` or `aclsparseComplex` result. |
| computeType | Input | aclDataType | `ACL_FLOAT` for real inputs or `ACL_COMPLEX64` for complex inputs. |

#### Constraints

- arch22 supports FP32 and FP16 with strictly increasing, zero-based 32-bit indices.
- arch22 requires matching logical vector lengths, `nnz ≤ UINT32_MAX`, and `nnz ≤ size`; for a non-empty sparse vector (`nnz > 0`), the dense vector stride must be 1, otherwise `ACL_SPARSE_STATUS_NOT_SUPPORTED` is returned (the empty-vector path `nnz == 0` still zeroes result and returns success).
- arch35 supports FP32, FP16, BF16 and complex64 with zero-based or one-based, 32-bit or 64-bit indices. Indices may be unordered. The vectors must have the same length and the dense vector stride must be 1. Resource limits or stream capture can select a different reduction path, and bitwise equality across paths is unspecified.
- The caller must supply unique indices within the dense vector bounds.
- Non-empty vectors must have values/indices pointers bound; `x`/`y`/`result` cannot be nullptr (an empty `handle` returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`, other null pointers or invalid descriptors return `ACL_SPARSE_STATUS_INVALID_VALUE`, and platform or internal validation exceptions return `ACL_SPARSE_STATUS_INTERNAL_ERROR`)
- The element pointed to by result is written out asynchronously on the stream; synchronize before reading

#### Invocation sequence

```cpp
aclsparseCreate(&handle);
aclsparseSetStream(handle, stream);
// CreateSpVec(x, size, nnz, indices, values, INDEX_32I, BASE_ZERO, FP32/FP16)
// CreateDnVec(y, size, values, same valueType as x)
aclsparseSpvv(handle, ACL_SPARSE_OP_NON_TRANSPOSE, x, y, dResult, ACL_FLOAT);
aclrtSynchronizeStream(stream);   // before reading dResult
aclsparseDestroy(handle);
```

## Directory structure

```text
sparse/spvv/
├── arch22/               # Atlas A2/A3 vector implementation
└── arch35/               # Ascend 950 SIMT implementation
```

The test code is located in `test/spvv/` (see the README in that directory).
