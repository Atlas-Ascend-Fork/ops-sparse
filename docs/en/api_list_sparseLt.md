# Sparse Structured Operator Interfaces (aclsparseLt)

## Usage instructions

To facilitate the invocation of structured sparse related operators, a set of C-based APIs (prefixed with aclsparseLt) is provided, mainly used in scenarios such as structured sparse matrix multiplication and its preceding pruning and compression.

When you call the aclsparseLt operator APIs, you need to include the dependent header file and library file.

- Dependent header file: `cann_ops_sparseLt.h`
- Dependent library file: `libops_sparseLt.so`

## Interface list

| Interface | Description |
|--------|------|
| [aclsparseLtInit](#aclsparseltinit) | Initializes the aclsparseLt library handle |
| [aclsparseLtDestroy](#aclsparseltdestroy) | Destroys the aclsparseLt library handle |
| [aclsparseLtGetErrorName](#aclsparseltgeterrorname) | Obtains the enumeration name string corresponding to a status code |
| [aclsparseLtGetErrorString](#aclsparseltgeterrorstring) | Obtains the descriptive string corresponding to a status code |
| [aclsparseLtGetVersion](#aclsparseltgetversion) | Obtains the version number of the aclsparseLt library |
| [aclsparseLtGetProperty](#aclsparseltgetproperty) | Obtains the attribute information of the aclsparseLt library |
| [aclsparseLtDenseDescriptorInit](#aclsparseltdensedescriptorinit) | Initializes a dense matrix descriptor |
| [aclsparseLtStructuredDescriptorInit](#aclsparseltstructureddescriptorinit) | Initializes a structured sparse matrix descriptor (2:4) |
| [aclsparseLtMatDescriptorDestroy](#aclsparseltmatdescriptordestroy) | Destroys a matrix descriptor |
| [aclsparseLtMatDescSetAttribute](#aclsparseltmatdescsetattribute) | Sets matrix descriptor attributes (batch configuration) |
| [aclsparseLtMatDescGetAttribute](#aclsparseltmatdescgetattribute) | Obtains matrix descriptor attributes (batch configuration) |
| [aclsparseLtMatmulDescriptorInit](#aclsparseltmatmuldescriptorinit) | Initializes a matrix multiplication descriptor |
| [aclsparseLtMatmulDescriptorDestroy](#aclsparseltmatmuldescriptordestroy) | Destroys a matrix multiplication descriptor |
| [aclsparseLtMatmulDescSetAttribute](#aclsparseltmatmuldescsetattribute) | Sets matmul descriptor attributes |
| [aclsparseLtMatmulDescGetAttribute](#aclsparseltmatmuldescgetattribute) | Obtains matmul descriptor attributes |
| [aclsparseLtMatmulAlgSelectionInit](#aclsparseltmatmulalgselectioninit) | Initializes a matmul algorithm selection descriptor |
| [aclsparseLtMatmulAlgSelectionDestroy](#aclsparseltmatmulalgselectiondestroy) | Destroys a matmul algorithm selection descriptor |
| [aclsparseLtMatmulAlgSetAttribute](#aclsparseltmatmulalgsetattribute) | Sets algorithm selection descriptor attributes |
| [aclsparseLtMatmulAlgGetAttribute](#aclsparseltmatmulalggetattribute) | Obtains algorithm selection descriptor attributes |
| [aclsparseLtMatmulPlanInit](#aclsparseltmatmulplaninit) | Initializes a matmul execution plan |
| [aclsparseLtMatmulPlanDestroy](#aclsparseltmatmulplandestroy) | Destroys a matmul execution plan |
| [aclsparseLtMatmulGetWorkspace](#aclsparseltmatmulgetworkspace) | Obtains the workspace size required by matmul |
| [aclsparseLtMatmul](#aclsparseltmatmul) | Performs structured sparse matrix multiplication |
| [aclsparseLtMatmulSearch](#aclsparseltmatmulsearch) | Searches for the optimal matmul algorithm and writes it back to the plan (auto-tuning) |
| [aclsparseLtSpMMAPrune](#aclsparseltspmmaprune) | Performs 2:4 structured sparse pruning on a dense matrix |
| [aclsparseLtSpMMAPruneCheck](#aclsparseltspmmaprunecheck) | Checks whether a dense matrix already satisfies the 2:4 structured sparse constraint |
| [aclsparseLtSpMMACompressedSize](#aclsparseltspmmacompressedsize) | Queries the storage size required by the compressed matrix and temporary space (Ascend 950PR&950DT products) |
| [aclsparseLtSpMMACompress](#aclsparseltspmmacompress) | Compresses a structured sparse matrix into compact storage (Ascend 950PR&950DT products) |

## Interface details

### aclsparseLtInit

```c
aclsparseStatus_t aclsparseLtInit(aclsparseLtHandle_t* handle);
```

**Function**: Initializes the aclsparseLt library handle. Allocates lightweight hardware resources on the host side and creates the aclsparseLt library context. You must call this API before calling any other aclsparseLt function. The library context is bound to the current NPU device. When multiple devices are used, you need to create an independent handle for each device.

**Parameters**:

- `handle` (OUT): HOST, output parameter of the aclsparseLt library handle.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: `*handle` is not null (to prevent a leak caused by overwriting an existing handle)
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: Memory allocation failed
- `ACL_SPARSE_STATUS_NOT_INITIALIZED`: Failed to query the current device

---

### aclsparseLtDestroy

```c
aclsparseStatus_t aclsparseLtDestroy(const aclsparseLtHandle_t* handle);
```

**Function**: Releases all resources occupied by the aclsparseLt library handle. This API is the last call associated with a specific handle. After the call, the handle can no longer be used.

**Parameters**:

- `handle` (IN): HOST, pointer to the aclsparseLt library handle to be destroyed.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle pointer is null

---

### aclsparseLtGetErrorName

```c
const char* aclsparseLtGetErrorName(aclsparseStatus_t status);
```

**Function**: Returns the enumeration name string corresponding to a status code (for example, `"ACL_SPARSE_STATUS_SUCCESS"`). For an unrecognized status code, `"unrecognized error code"` is returned.

**Parameters**:

- `status` (IN): HOST, status code to be converted.

**Returns**:

- `const char*`: Pointer to the enumeration name string.

---

### aclsparseLtGetErrorString

```c
const char* aclsparseLtGetErrorString(aclsparseStatus_t status);
```

**Function**: Returns the descriptive string corresponding to a status code. For an unrecognized status code, `"unrecognized error code"` is returned.

**Parameters**:

- `status` (IN): HOST, status code to be converted.

**Returns**:

- `const char*`: Pointer to the descriptive string.

---

### aclsparseLtGetVersion

```c
aclsparseStatus_t aclsparseLtGetVersion(
    aclsparseLtConstHandle_t handle,
    int* version);
```

**Function**: Obtains the version number of the aclsparseLt library. Version encoding format: MAJOR*10000 + MINOR*100 + PATCH (for example, 0.1.0 -> 100).

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `version` (OUT): HOST, returns the version number of the library.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: The version is a null pointer

---

### aclsparseLtGetProperty

```c
aclsparseStatus_t aclsparseLtGetProperty(
    aclsparseLtLibraryPropertyType_t propertyType,
    int* value);
```

**Function**: Obtains the attribute information of the aclsparseLt library (such as the major version number, minor version number, and patch version number). Returns the MAJOR / MINOR / PATCH component of the version number to int* value according to propertyType.

**Parameters**:

- `propertyType` (IN): HOST, requested attribute type (`ACLSPARSELT_MAJOR_VERSION` / `ACLSPARSELT_MINOR_VERSION` / `ACLSPARSELT_PATCH_LEVEL`).
- `value` (OUT): HOST, returns the value of the requested attribute.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_INVALID_VALUE`: The value is a null pointer, or propertyType is invalid

---

### aclsparseLtDenseDescriptorInit

```c
aclsparseStatus_t aclsparseLtDenseDescriptorInit(
    const aclsparseLtHandle_t*       handle,
    aclsparseLtMatDescriptor_t*      matDescr,
    int64_t                          rows,
    int64_t                          cols,
    int64_t                          ld,
    uint32_t                         alignment,
    aclDataType                      valueType,
    aclsparseOrder_t                 order);
```

**Function**: Initializes a dense matrix descriptor. Allocates and fills the matrix descriptor structure on the host side, and records information such as the shape, layout, and data type of the dense matrix. This API is used to describe the dense matrix in matmul (or the placeholder dense matrix in pruning scenarios).

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `matDescr` (OUT): HOST, matrix descriptor output.
- `rows` (IN): HOST, number of rows.
- `cols` (IN): HOST, number of columns.
- `ld` (IN): HOST, leading dimension.
- `alignment` (IN): HOST, number of bytes for memory alignment.
- `valueType` (IN): HOST, data storage type of the matrix.
- `order` (IN): HOST, memory layout (`ACL_SPARSE_ORDER_ROW` / `ACL_SPARSE_ORDER_COL`).

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matDescr is null, or the dimensions/alignment/layout are invalid
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: valueType is not in the supported list
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: Memory allocation failed

---

### aclsparseLtStructuredDescriptorInit

```c
aclsparseStatus_t aclsparseLtStructuredDescriptorInit(
    const aclsparseLtHandle_t*       handle,
    aclsparseLtMatDescriptor_t*      matDescr,
    int64_t                          rows,
    int64_t                          cols,
    int64_t                          ld,
    uint32_t                         alignment,
    aclDataType                      valueType,
    aclsparseOrder_t                 order,
    aclsparseLtSparsity_t            sparsity);
```

**Function**: Initializes a structured sparse matrix descriptor (2:4 structured sparse). This API is similar to `aclsparseLtDenseDescriptorInit`, but the descriptor is marked as structured, the alignment multiple uses the structured tier, and the sparsity pattern is recorded. This API is used to describe the sparse matrix in matmul.

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `matDescr` (OUT): HOST, matrix descriptor output.
- `rows` (IN): HOST, number of rows.
- `cols` (IN): HOST, number of columns.
- `ld` (IN): HOST, leading dimension.
- `alignment` (IN): HOST, number of bytes for memory alignment.
- `valueType` (IN): HOST, data storage type of the matrix.
- `order` (IN): HOST, memory layout (`ACL_SPARSE_ORDER_ROW` / `ACL_SPARSE_ORDER_COL`).
- `sparsity` (IN): HOST, sparsity pattern (`ACL_SPARSE_LT_SPARSITY_50_PERCENT`).

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matDescr is null, or the dimensions/alignment/layout/sparsity are invalid
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: valueType is not in the supported list
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: Memory allocation failed

---

### aclsparseLtMatDescriptorDestroy

```c
aclsparseStatus_t aclsparseLtMatDescriptorDestroy(aclsparseLtMatDescriptor_t* matDescr);
```

**Function**: Destroys a matrix descriptor and releases the host memory occupied by it. After the destruction succeeds, `*matDescr` is set to nullptr.

**Parameters**:

- `matDescr` (IN/OUT): HOST, pointer to the matrix descriptor to be destroyed.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The matDescr pointer is null

---

### aclsparseLtMatDescSetAttribute

```c
aclsparseStatus_t aclsparseLtMatDescSetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatDescriptor_t* matDescr,
    aclsparseLtMatDescAttribute_t matAttribute,
    const void* data,
    size_t dataSize);
```

**Function**: Sets a specified attribute of a matrix descriptor (used for batch computation configuration). You must call this API before `aclsparseLtMatmulDescriptorInit` — during Init, the system checks the consistency of the `numBatches` values of the four matrices A/B/C/D.

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `matDescr` (IN/OUT): HOST, matrix descriptor.
- `matAttribute` (IN): HOST, matrix descriptor attribute to be set.
- `data` (IN): HOST, pointer to the attribute value.
- `dataSize` (IN): HOST, number of bytes of the attribute value, which must equal the sizeof of the corresponding attribute and is used for verification.

The attributes that can be set are as follows:

| Attribute Enumeration | Value | Value Type | Default Value | Description |
|----------|---|--------|--------|------|
| `ACLSPARSELT_MAT_NUM_BATCHES` | 0 | int32_t | 1 | Number of batches, which must be >= 1. dataSize must equal `sizeof(int32_t)` |
| `ACLSPARSELT_MAT_BATCH_STRIDE` | 1 | int64_t | 0 | Stride between batches (number of elements), which is set independently for each matrix. dataSize must equal `sizeof(int64_t)` |

> **numBatches consistency check**: During `aclsparseLtMatmulDescriptorInit`, the numBatches values of the four matrices A/B/C/D must be consistent. If they are inconsistent, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. This API checks only that the numBatches of a single descriptor is >= 1, and does not perform cross-matrix checks.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matDescr is null, matAttribute is invalid, data is null, dataSize does not match the attribute, or the `NUM_BATCHES` value is < 1
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: The attribute is not within the supported scope

---

### aclsparseLtMatDescGetAttribute

```c
aclsparseStatus_t aclsparseLtMatDescGetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatDescriptor_t* matDescr,
    aclsparseLtMatDescAttribute_t matAttribute,
    void* data,
    size_t dataSize);
```

**Function**: Obtains a specified attribute of a matrix descriptor (such as the number of batches and the batch stride).

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `matDescr` (IN): HOST, matrix descriptor.
- `matAttribute` (IN): HOST, matrix descriptor attribute to be obtained.
- `data` (OUT): HOST, memory address that returns the attribute value.
- `dataSize` (IN): HOST, number of bytes of the attribute value, which must equal the sizeof of the corresponding attribute and is used for verification.

The attributes that can be queried are the same as those of `aclsparseLtMatDescSetAttribute`. You can query the current values of `ACLSPARSELT_MAT_NUM_BATCHES` and `ACLSPARSELT_MAT_BATCH_STRIDE`.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matDescr is null, matAttribute is invalid, data is null, or dataSize does not match the attribute
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: The attribute is not within the supported scope

---

### aclsparseLtMatmulDescriptorInit

```c
aclsparseStatus_t aclsparseLtMatmulDescriptorInit(
    const aclsparseLtHandle_t*             handle,
    aclsparseLtMatmulDescriptor_t*         matmulDescr,
    aclsparseOperation_t                   opA,
    aclsparseOperation_t                   opB,
    const aclsparseLtMatDescriptor_t*      matA,
    const aclsparseLtMatDescriptor_t*      matB,
    const aclsparseLtMatDescriptor_t*      matC,
    const aclsparseLtMatDescriptor_t*      matD,
    aclsparseComputeType_t                 computeType);
```

**Function**: Initializes a matrix multiplication descriptor. Allocates and fills the matmul descriptor structure on the host side, and records the complete information of the matmul operation: operation type, references to the four matrix descriptors, and computation precision. matA/matB/matC/matD are non-owning references.

**Parameters**:

- `handle` (IN): HOST, aclsparseLt library handle.
- `matmulDescr` (OUT): HOST, matmul descriptor output.
- `opA` (IN): HOST, operation applied to matrix A (`ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE`).
- `opB` (IN): HOST, operation applied to matrix B.
- `matA` (IN): HOST, matrix A descriptor (structured or dense).
- `matB` (IN): HOST, matrix B descriptor (structured or dense).
- `matC` (IN): HOST, matrix C descriptor (dense).
- `matD` (IN): HOST, matrix D descriptor (dense).
- `computeType` (IN): HOST, computation precision (`ACL_SPARSE_COMPUTE_16F` / `ACL_SPARSE_COMPUTE_32F` / `ACL_SPARSE_COMPUTE_32I`).

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matmulDescr is null, opA/opB is invalid, or the structured position/C/D consistency/numBatches consistency/operation layout combination/dimension constraints are violated
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: computeType is not in the supported list
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: Memory allocation failed

---

### aclsparseLtMatmulDescriptorDestroy

```c
aclsparseStatus_t aclsparseLtMatmulDescriptorDestroy(aclsparseLtMatmulDescriptor_t* matmulDescr);
```

**Function**: Destroys a matmul descriptor and releases the host memory occupied by it. This API does not destroy the matA/matB/matC/matD descriptors. You must call `aclsparseLtMatDescriptorDestroy` to release them. After the destruction succeeds, `*matmulDescr` is set to nullptr.

**Parameters**:

- `matmulDescr` (IN/OUT): HOST, pointer to the matmul descriptor to be destroyed.

**Returns**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: The matmulDescr pointer is null

---

### aclsparseLtMatmulDescSetAttribute

```c
aclsparseStatus_t aclsparseLtMatmulDescSetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatmulDescriptor_t* matmulDescr,
    aclsparseLtMatmulDescAttribute_t matmulAttribute,
    const void* data,
    size_t dataSize);
```

**Function**: Sets the specified attribute of the matmul descriptor to configure vector scaling (alpha/beta), bias, and activation in the epilogue chain. The preceding attributes are read from the descriptor at execution time (each time `aclsparseLtMatmul` or `aclsparseLtMatmulSearch` runs), and modifications after `aclsparseLtMatmulPlanInit` take effect for subsequent executions (lenient timing, so you do not need to re-initialize the plan). Setting `BETA_VECTOR_SCALING` to non-0 implicitly enables `ALPHA_VECTOR_SCALING` (cuSPARSELt semantics).

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `matmulDescr` (IN/OUT): HOST, the matmul descriptor, which must be initialized.
- `matmulAttribute` (IN): HOST, the matmul descriptor attribute to set.
- `data` (IN): HOST, pointer to the attribute value. The value type and dataSize vary with the attribute (see the following table).
- `dataSize` (IN): HOST, size of the attribute value in bytes, which must equal the sizeof of the corresponding attribute for verification.

The attributes that can be set are as follows:

| Attribute Enumeration | Value | Value Type | Default Value | Description |
|----------|---|--------|--------|------|
| `ACLSPARSELT_MATMUL_ALPHA_VECTOR_SCALING` | 0 | int | 0 | alpha per-row vector scaling switch, 0 = disabled (scalar mode), non-0 = enabled (alpha is Device float[M]). dataSize must = `sizeof(int)` |
| `ACLSPARSELT_MATMUL_BETA_VECTOR_SCALING` | 1 | int | 0 | beta per-row vector scaling switch, 0 = disabled, non-0 = enabled; enabling it implicitly enables ALPHA_VECTOR_SCALING (cuSPARSELt semantics). dataSize must = `sizeof(int)` |
| `ACLSPARSELT_MATMUL_BIAS_POINTER` | 2 | void* | NULL | Device pointer to the bias vector, length = m. The dtype is the same as that of matrix C (bias is FP32 in the FP32 path, FP16 in the FP16 path, and BF16 in the BF16 path); bias is FP32 in the INT8 path (as specified by cuSPARSELt). NULL = bias is not enabled. dataSize must = `sizeof(void*)` |
| `ACLSPARSELT_MATMUL_BIAS_STRIDE` | 3 | int64_t | 0 | bias stride between batches (number of elements), 0 = all batches share the same bias. dataSize must = `sizeof(int64_t)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU` | 4 | int | 0 | ReLU switch, 0 = disabled, non-0 = enabled. Mutually exclusive with GeLU. dataSize must = `sizeof(int)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU_UPPERBOUND` | 5 | float | FLT_MAX | ReLU upper bound (`min(upperBound, D)`). dataSize must = `sizeof(float)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU_THRESHOLD` | 6 | float | 0.0f | ReLU threshold (`max(threshold, D)`). dataSize must = `sizeof(float)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_GELU` | 7 | int | 0 | GeLU switch, 0 = disabled, non-0 = enabled. Mutually exclusive with ReLU. dataSize must = `sizeof(int)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_GELU_SCALING` | 8 | float | 1.0f | GeLU scaling factor. Setting this attribute implicitly enables GeLU (cuSPARSELt semantics: It implies ACTIVATION_GELU). If ReLU is already enabled, GeLU is not automatically enabled (to keep the mutual exclusion semantics). dataSize must = `sizeof(float)` |

> **ReLU/GeLU mutual exclusion check**: When SetAttribute enables one activation while the other is already enabled, the API returns `ACL_SPARSE_STATUS_INVALID_VALUE`. No check is performed when the value is set to 0 (disabled). For example, if GeLU is already enabled (`ACTIVATION_GELU=1`) and `ACTIVATION_RELU=1` is then set, an error is returned; if you set `ACTIVATION_GELU=0` to disable GeLU first and then enable ReLU, the setting succeeds.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matmulDescr is null, matmulAttribute is invalid, data is null, dataSize does not match the attribute, or a ReLU/GeLU mutual exclusion conflict occurs
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: the attribute is not within the supported range

---

### aclsparseLtMatmulDescGetAttribute

```c
aclsparseStatus_t aclsparseLtMatmulDescGetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulDescriptor_t* matmulDescr,
    aclsparseLtMatmulDescAttribute_t matmulAttribute,
    void* data,
    size_t dataSize);
```

**Function**: Obtains the current value of the specified attribute of the matmul descriptor. The API supports querying all 9 attributes listed by `aclsparseLtMatmulDescSetAttribute` (vector scaling switches, bias pointer/stride, ReLU switch/upper bound/threshold, and GeLU switch/scaling factor).

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `matmulDescr` (IN): HOST, the matmul descriptor.
- `matmulAttribute` (IN): HOST, the matmul descriptor attribute to obtain.
- `data` (OUT): HOST, memory address that returns the attribute value. The value type and dataSize vary with the attribute (same as the SetAttribute table).
- `dataSize` (IN): HOST, size of the attribute value in bytes, which must equal the sizeof of the corresponding attribute for verification.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matmulDescr is null, matmulAttribute is invalid, data is null, or dataSize does not match the attribute
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: the attribute is not within the supported range

---

### aclsparseLtMatmulAlgSelectionInit

```c
aclsparseStatus_t aclsparseLtMatmulAlgSelectionInit(
    const aclsparseLtHandle_t*             handle,
    aclsparseLtMatmulAlgSelection_t*       algSelection,
    const aclsparseLtMatmulDescriptor_t*   matmulDescr,
    aclsparseLtMatmulAlg_t                 alg);
```

**Function**: Initializes the matmul algorithm selection descriptor. The API allocates and fills the algorithm selection descriptor structure on the host side, and records the algorithm mode and the reference to the associated matmul descriptor.

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `algSelection` (OUT): HOST, the algorithm selection descriptor output.
- `matmulDescr` (IN): HOST, the matmul descriptor reference.
- `alg` (IN): HOST, the algorithm mode (`ACL_SPARSE_LT_MATMUL_ALG_DEFAULT`).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: the handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: algSelection is null, matmulDescr is null or not initialized, or alg is invalid
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: memory allocation failed

---

### aclsparseLtMatmulAlgSelectionDestroy

```c
aclsparseStatus_t aclsparseLtMatmulAlgSelectionDestroy(aclsparseLtMatmulAlgSelection_t* algSelection);
```

**Function**: Destroys the matmul algorithm selection descriptor and releases the host memory it occupies. This API does not destroy matmulDescr; you must call `aclsparseLtMatmulDescriptorDestroy` to release it. After the destruction succeeds, `*algSelection` is set to nullptr.

**Parameter Description**:

- `algSelection` (IN/OUT): HOST, pointer to the algorithm selection descriptor to destroy.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: the algSelection pointer is null

---

### aclsparseLtMatmulAlgSetAttribute

```c
aclsparseStatus_t aclsparseLtMatmulAlgSetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatmulAlgSelection_t* algSelection,
    aclsparseLtMatmulAlgAttribute_t attr,
    const void* attrValue,
    size_t attrValueSize);
```

**Function**: Sets the specified attribute of the algorithm selection descriptor (such as the algorithm configuration ID, splitK split factor, number of search iterations, and Split-K mode). You must call the API for the triple attributes (algConfigId / splitK / splitKMode) before PlanInit (PlanInit reads them to compute tiling). `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` is a live-read attribute of the search entry; setting it after PlanInit still takes effect for subsequent Search operations. ALG_CONFIG_MAX_ID is a read-only attribute and cannot be set.

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `algSelection` (IN/OUT): HOST, the algorithm selection descriptor.
- `attr` (IN): HOST, the algorithm selection descriptor attribute to set.
- `attrValue` (IN): HOST, pointer to the attribute value (of the int32_t type).
- `attrValueSize` (IN): HOST, size of the attribute value in bytes, which must equal `sizeof(int32_t)` for verification.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: algSelection is null, attr is invalid, attrValue is null, attrValueSize does not match the attribute, or the attribute value is invalid
- `ACL_SPARSE_STATUS_NOT_INITIALIZED`: algSelection is not initialized (destroyed)
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: the attribute is not yet supported (for example, ALG_CONFIG_MAX_ID is read-only)

---

### aclsparseLtMatmulAlgGetAttribute

```c
aclsparseStatus_t aclsparseLtMatmulAlgGetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulAlgSelection_t* algSelection,
    aclsparseLtMatmulAlgAttribute_t attr,
    void* attrValue,
    size_t attrValueSize);
```

**Function**: Obtains the specified attribute of the algorithm selection descriptor (such as the algorithm configuration ID, number of search iterations, splitK split factor, and Split-K mode).

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `algSelection` (IN): HOST, the algorithm selection descriptor.
- `attr` (IN): HOST, the algorithm selection descriptor attribute to obtain.
- `attrValue` (OUT): HOST, memory address that returns the attribute value (of the int32_t type).
- `attrValueSize` (IN): HOST, size of the attribute value in bytes, which must equal `sizeof(int32_t)` for verification.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: algSelection is null, attr is invalid, attrValue is null, or attrValueSize does not match the attribute
- `ACL_SPARSE_STATUS_NOT_INITIALIZED`: algSelection is not initialized (destroyed)
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: the attribute is not yet supported

---

### aclsparseLtMatmulPlanInit

```c
aclsparseStatus_t aclsparseLtMatmulPlanInit(
    const aclsparseLtHandle_t*             handle,
    aclsparseLtMatmulPlan_t*               plan,
    const aclsparseLtMatmulDescriptor_t*   matmulDescr,
    const aclsparseLtMatmulAlgSelection_t* algSelection);
```

**Function**: Initializes the matmul execution plan. The API allocates and fills the plan structure on the host side, and binds the matmul descriptor and the algorithm selection descriptor to serve as the planning object for subsequent matmul execution. Before the plan is generated, the numBatches consistency of A/B/C/D is re-checked (same criterion as MatmulDescriptorInit; a mismatch returns `ACL_SPARSE_STATUS_INVALID_VALUE`).

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `plan` (OUT): HOST, the execution plan output.
- `matmulDescr` (IN): HOST, the matmul descriptor reference.
- `algSelection` (IN): HOST, the algorithm selection descriptor reference.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: the handle pointer is null
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan is null, matmulDescr or algSelection is null or not initialized, or the numBatches of A/B/C/D are inconsistent
- `ACL_SPARSE_STATUS_ALLOC_FAILED`: memory allocation failed

---

### aclsparseLtMatmulPlanDestroy

```c
aclsparseStatus_t aclsparseLtMatmulPlanDestroy(aclsparseLtMatmulPlan_t* plan);
```

**Function**: Destroys the matmul execution plan and releases the host memory it occupies. This API does not destroy matmulDescr or algSelection; you must call the corresponding Destroy API to release them. The plan must be destroyed before algSelection and the matmul descriptor. After the destruction succeeds, `*plan` is set to nullptr.

**Parameter Description**:

- `plan` (IN/OUT): HOST, pointer to the execution plan to destroy.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: the plan pointer is null

---

### aclsparseLtMatmulGetWorkspace

```c
aclsparseStatus_t aclsparseLtMatmulGetWorkspace(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulPlan_t* plan,
    size_t* workspaceSize);
```

**Function**: Queries the workspace size (in bytes) required to execute the matmul. The API returns the workspace size in bytes based on the tiling parameters computed in the PlanInit phase. The caller allocates Device memory accordingly and then passes the pointer to aclsparseLtMatmul. If workspaceSize is 0, no allocation is required.

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `plan` (IN): HOST, the matmul execution plan.
- `workspaceSize` (OUT): HOST, memory address that returns the required workspace size (in bytes).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan is null or workspaceSize is null

---

### aclsparseLtMatmul

```c
aclsparseStatus_t aclsparseLtMatmul(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulPlan_t* plan,
    const void* alpha,
    const void* matA,
    const void* matB,
    const void* beta,
    const void* matC,
    void* matD,
    void* workspace,
    aclrtStream* streams,
    int32_t numStreams);
```

**Function**: Executes structured sparse matrix multiplication fused with epilogue post-processing and computes `D = Activation(alpha * op(A) * op(B) + beta * C + bias)`. The epilogue chain executes in the following sequence: alpha scaling → beta·C accumulation → per-row broadcast addition of bias (per-row broadcast, a per-row broadcast vector with length = m, with the dtype the same as that of C, and FP32 in the INT8 path) → activation (ReLU/GeLU, optional, and mutually exclusive) → type conversion and write-out. bias and activation are pre-configured in the matmul descriptor through `aclsparseLtMatmulDescSetAttribute`, and the execution API accepts no extra parameters. The sparse side (A in the A-sparse case or B in the B-sparse case) must be a pruned matrix (produced by `aclsparseLtSpMMAPrune`; excluding the dense×dense path). When the mode is A-sparse and matA is null, the API falls back to the A_pruned area in the workspace (which must have been filled by SpMMAPrune; the B-sparse and dense×dense paths must explicitly pass in matA). alpha/beta can be a scalar (float pointer) or a device-side vector (a float[M] array pointer when ALPHA_VECTOR_SCALING is enabled). The operator executes asynchronously on the specified stream, and the caller must synchronize through aclrtSynchronizeStream before reading D.

**Parameter Description**:

- `handle` (IN): HOST, the aclsparseLt library handle.
- `plan` (IN): HOST, the matmul execution plan.
- `alpha` (IN): HOST/DEVICE, scalar α (pointer of the `float` type); HOST pointer in the scalar case, and DEVICE pointer in the vector scaling case.
- `matA` (IN): DEVICE, pointer to matrix A (structured sparse or dense). Can be nullptr (falls back to the workspace A_pruned area).
- `matB` (IN): DEVICE, pointer to matrix B (structured sparse or dense).
- `beta` (IN): HOST/DEVICE, scalar β (pointer of the `float` type); HOST pointer in the scalar case, and DEVICE pointer in the vector scaling case.
- `matC` (IN): DEVICE, pointer to the dense matrix C (accumulation term).
- `matD` (OUT): DEVICE, output pointer of the dense matrix D (must be pre-allocated).
- `workspace` (IN): DEVICE, workspace pointer (size queried by GetWorkspaceSize).
- `streams` (IN): HOST, pointer to the ACL stream array.
- `numStreams` (IN): HOST, number of streams in the `streams` array (must be > 0).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan is null or a matrix pointer is null
- `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`: workspace is null but the plan requires it
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: unsupported data type combination or operation
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`: kernel execution or an aclrt call failed

---

### aclsparseLtMatmulSearch

```c
aclsparseStatus_t aclsparseLtMatmulSearch(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatmulPlan_t* plan,
    const void* alpha,
    const void* matA,
    const void* matB,
    const void* beta,
    const void* matC,
    void* matD,
    void* workspace,
    aclrtStream* streams,
    int32_t numStreams);
```

**Function Description**: This API searches for the optimal matmul algorithm configuration and writes it back to the plan (auto-tuning). This API evaluates the available algorithm candidates (algConfigId × splitKMode × splitK) of the matmul described by the plan. Each candidate is executed searchIterations times on streams[0] with timing under the same semantics as aclsparseLtMatmul to obtain the minimum elapsed time (5 by default, set through `aclsparseLtMatmulAlgSetAttribute` + `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS`). The API automatically selects the fastest configuration and writes it back to the algSelection attribute bound to the plan (queryable through `aclsparseLtMatmulAlgGetAttribute`) and to the tilingData / workspaceSize in the plan (recalculated based on the selected configuration). This API targets auto-tuning scenarios where the same matmul is executed repeatedly. Numerical computation is carried by the existing aclsparseLtMatmul kernels, and the supported data types are the same as those of aclsparseLtMatmul (FP32/FP16/BF16/INT8).

Behavior declarations:

- **Blocking semantics**: This API is a blocking call relative to streams[0] (stream synchronization is completed before the API returns), which differs from the asynchronous semantics of aclsparseLtMatmul. After the API returns, you can directly read back matD.
- **Final state of matD**: matD is repeatedly written during the search. After the search ends, the matmul is unconditionally executed once more with the selected configuration (without timing). When the API returns, the content is the complete output of the selected configuration. In the in-place case (matC == matD), the value of matD accumulates with the number of executions and is unpredictable.
- **Candidate failure**: An individual candidate that fails to execute is regarded as an unavailable candidate and is skipped (a log is recorded, which does not affect the return of the search), and the best one is selected from the available candidates. When all candidates fail to execute, EXECUTION_FAILED is returned. In this case, the plan and algSelection are restored to the state before entering the search, and you can continue to execute the Matmul with the original configuration.
- **Workspace after the search**: Scheme A (candidate pruning) ensures that the workspace requirement of the selected configuration does not exceed the workspaceSize when entering the search. The allocated workspace is therefore definitely sufficient, and no case requires a larger allocation. The requirement of the selected configuration may be smaller (plan->workspaceSize decreases accordingly). It is recommended that you call `aclsparseLtMatmulGetWorkspace` again to verify the actual value. To search for candidates with a larger splitK, you must first set a larger splitK through `aclsparseLtMatmulAlgSetAttribute` and set splitKMode to `ACLSPARSELT_SPLIT_K_MODE_TWO_KERNELS`, then call PlanInit again and allocate the workspace based on the new workspaceSize (for details, see the [matmul_search README](../../sparseLt/matmul_search/README_en.md)). The triple attributes (algConfigId / splitK / splitKMode) must be set before PlanInit. `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` is a live-read attribute at the search entry; setting it after PlanInit still takes effect for the subsequent Search.
- **Non-compact layout pass-through**: For a non-compact layout on the dense side (ld greater than the physical dimension), candidates are directly executed with the caller's original pointers and layouts (the cube GM transfer passes through along the ld row stride and skips the end-of-row padding, with no entry copy or preprocessing step). Both candidate timing and final-state execution follow these semantics.

**Parameter Description**:

- `handle` (IN): HOST, handle of the aclsparseLt library.
- `plan` (IN/OUT): HOST, matmul execution plan (non-const, which differs from the read-only plan of aclsparseLtMatmul). The search updates the algSelection attributes bound to the plan (algConfigId / splitKMode / splitK ← optimal values) and the tilingData / workspaceSize in the plan (recalculated based on the optimal configuration).
- `alpha` (IN): HOST/DEVICE, scalar α (a pointer of the `float` type; nullptr is treated as 1.0). When vector scaling is enabled (`ALPHA_VECTOR_SCALING`), it is a DEVICE float[M] pointer and cannot be nullptr. The timed execution passes it through with the same semantics as aclsparseLtMatmul.
- `matA` (IN): DEVICE, pointer to matrix A (the pruned matrix on the structured sparse side), which must be 16-byte aligned. It can be nullptr (falling back to the A_pruned area in the workspace, which must have been filled by SpMMAPrune; this applies only when numBatches=1. When numBatches>1, you must explicitly call SpMMAPrune to produce A_pruned and then pass it in. The dense×dense and B-sparse paths require an explicit input).
- `matB` (IN): DEVICE, pointer to matrix B, which must be 16-byte aligned and cannot be nullptr.
- `beta` (IN): HOST/DEVICE, scalar β (a pointer of the `float` type; nullptr is treated as 0.0). When vector scaling is enabled (`BETA_VECTOR_SCALING`), it is a DEVICE float[M] pointer and cannot be nullptr. When `ALPHA_VECTOR_SCALING` is enabled and `BETA_VECTOR_SCALING` is not enabled, it can be nullptr (treated as 0.0).
- `matC` (IN): DEVICE, pointer to the dense matrix C (the accumulation term), which must be 16-byte aligned and cannot be nullptr. It is accessed according to the (order, ld) layout of the matC descriptor (column-major order and ld padding are supported, with the same semantics as aclsparseLtMatmul). In-place is supported (matC == matD; in this case, the value of matD accumulates during the search).
- `matD` (OUT): DEVICE, output pointer to the dense matrix D, which must be 16-byte aligned and cannot be nullptr. Data is written out according to the (order, ld) layout of the matD descriptor. It is repeatedly written during the search. When the API returns, the content is the complete output of the selected configuration.
- `workspace` (IN): DEVICE, workspace pointer (query `aclsparseLtMatmulGetWorkspace` for the current configuration and allocate the workspace before entering the search), which must be 16-byte aligned and cannot be nullptr. The workspace requirements of all candidates under evaluation do not exceed the workspaceSize when entering the search, so there is no out-of-bounds risk.
- `streams` (IN): HOST, pointer to an array of ACL streams. streams[0] can be nullptr (the default stream). Currently, only streams[0] is used (multiple streams are not supported).
- `numStreams` (IN): HOST, number of streams in the `streams` array (must be > 0; when the value is > 1, no error is reported and only streams[0] is used).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: The search is complete, and the optimal configuration has been written to plan/algSelection
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan/streams is null, numStreams <= 0, matB/matC/matD is null, a data pointer is not 16-byte aligned, matA is null and the A-sparse fallback conditions are not met, searchIterations <= 0, or alpha/beta is nullptr when vector scaling is enabled (all of the preceding conditions are validated once at the search entry; the 16-byte alignment and device memory determination of the scaling vectors follow the execution-time validation of `aclsparseLtMatmul` through the candidate execution chain)
- `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`: workspace is null
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: unsupported data type (only FP32/FP16/BF16/INT8 are supported)
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`: all candidates fail to execute, the final write-back execution of the selected configuration fails, or an aclrt timing/synchronization call fails (upon failure, plan/algSelection are restored to the state before entering the search)

For the complete call chain, constraints, and invocation examples, see the [matmul_search README](../../sparseLt/matmul_search/README_en.md).

---

### aclsparseLtSpMMAPrune

```c
aclsparseStatus_t aclsparseLtSpMMAPrune(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulDescriptor_t* matmulDescr,
    const void* d_in,
    void* d_out,
    aclsparseLtPruneAlg_t pruneAlg,
    aclrtStream stream);
```

**Function Description**: This operator performs 2:4 structured sparse pruning on a dense matrix. Within every 4 elements (FP16/BF16/INT8) or every 2 elements (FP32), the elements with smaller absolute values are set to zero and the elements with the largest absolute values are retained, and the operator outputs the dense storage matrix A_pruned that has the same shape as the input (elements set to zero are represented by 0). This operator directly receives a Matmul descriptor, and the pruning target is determined by the sparsity fields of matA/matB: when matA is `ACL_SPARSE_LT_SPARSITY_50_PERCENT`, matrix A is pruned (A-sparse); when matB is this value, matrix B is pruned (B-sparse). The dimensions, data type, order, and op of the matrix on the sparse side are read from the descriptor to derive the pruning parameters. The operator is launched asynchronously and does not perform stream synchronization internally. If you need to read the result, you must perform synchronization by yourself.

> Note: This operator is a software-implemented 2:4 structured sparse pruning and does not depend on the 2:4 sparse acceleration unit of the hardware of the Ascend 950PR&950DT products. The pruning computation is completed only through the Vector API. FP32 uniformly uses the 1:2 mode (the group size is 2 and 1 element is retained, that is, the 1 element with the largest absolute value among every 2 elements is retained), rather than "choosing 2 out of 4". FP16/BF16/INT8 uses the standard 2:4 mode (the group size is 4 and 2 elements are retained). The sparsity is 50% for all data types.

**Pruning Rules**:

| Data Type | Group Size | Number of Retained Elements per Group | Sparsity |
|----------|---------|---------------|--------|
| FP16 (ACL_FLOAT16) | 4 | 2 (the 2 elements with the largest absolute values are retained) | 50% (2:4) |
| BF16 (ACL_BF16) | 4 | 2 (the 2 elements with the largest absolute values are retained) | 50% (2:4) |
| INT8 (ACL_INT8) | 4 | 2 (the 2 elements with the largest absolute values are retained) | 50% (2:4) |
| FP32 (ACL_FLOAT) | 2 | 1 (the 1 element with the largest absolute value is retained) | 50% (1:2, equivalent to the 2:4 density) |

**Product Support**:

| Product | Supported |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |

> This operator depends on CANN asc-devkit >= 9.1.0 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). If the version is earlier than this version, this operator is skipped during compilation and running.

**Parameter Description**:

- `handle` (IN): HOST, const pointer to the handle of the aclsparseLt library.
- `matmulDescr` (IN): HOST, Matmul operation descriptor, from which the operator reads the dimensions (m, k), data type, order, and opA of matrix A.
- `d_in` (IN): DEVICE, pointer to the dense matrix A to be pruned.
- `d_out` (OUT): DEVICE, pointer to the pruning result A_pruned. In-place is supported (d_in == d_out).
- `pruneAlg` (IN): HOST, pruning algorithm. `ACLSPARSELT_PRUNE_SPMMA_STRIP` and `ACLSPARSELT_PRUNE_SPMMA_TILE` are supported.
- `stream` (IN): HOST, ACL stream on which the operator is executed asynchronously. It can be nullptr (indicating that the default stream is used).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is nullptr
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matmulDescr/matA/d_in/d_out is nullptr, or a data pointer is not 16-byte aligned
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: pruneAlg is not STRIP/TILE, the data type is not FP32/FP16/BF16/INT8, or the K dimension exceeds the UB capacity

---

### aclsparseLtSpMMAPruneCheck

```c
aclsparseStatus_t aclsparseLtSpMMAPruneCheck(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulDescriptor_t* matmulDescr,
    const void* d_in,
    int* d_valid,
    aclrtStream stream);
```

**Function Description**: This API validates whether a dense matrix satisfies the 2:4 structured sparse conditions. The matrix is divided into fixed-size groups along the validation direction, and the number of non-zero elements in each group is counted and compared with the retention upper limit: when all groups do not exceed the upper limit, `d_valid = 0` is written (satisfied, correct); when any group exceeds the limit, `d_valid = 1` is written (not satisfied, wrong). The validation conditions are basic group-level conditions and are independent of the pruning algorithm (TILE/STRIP). Data produced by pruning with `aclsparseLtSpMMAPrune` is guaranteed to pass this check, so this API can be skipped and is used only to validate the validity of custom pruning results. This API directly receives a Matmul descriptor. The validation target (the sparse side of A/B, where exactly one side must be a structured sparse descriptor), dimensions, data type, order, and op are all derived from the descriptor, and the derivation rules are the same as those of `aclsparseLtSpMMAPrune`. Multiple batches are supported (set `ACLSPARSELT_MAT_NUM_BATCHES`/`ACLSPARSELT_MAT_BATCH_STRIDE` of the sparse side through `aclsparseLtMatDescSetAttribute`): `d_valid` is the bitwise OR of the validation results of all batches — 1 if any batch contains a violating group, and 0 if all batches are valid. When `numBatches=1` (default), a single batch is validated, and the single-batch validation logic remains unchanged. The operator is executed asynchronously, requires no extra storage (no extra storage), and produces deterministic results (deterministic). Stream synchronization is not performed internally, and you must perform synchronization by yourself before reading `d_valid`.

**Validation Rules**:

| Data Type | Group Size | Retention Upper Limit per Group | Sparsity Mode |
|----------|---------|--------------|----------|
| FP16 (ACL_FLOAT16) | 4 | 2 | 2:4 |
| BF16 (ACL_BF16) | 4 | 2 | 2:4 |
| INT8 (ACL_INT8) | 4 | 2 | 2:4 |
| FP32 (ACL_FLOAT) | 2 | 1 | 1:2 (equivalent to the 2:4 density) |

Zero-check semantics: `±0` is treated as zero; NaN, `±inf`, and subnormal numbers are treated as non-zero (the zero check is performed at the bit level, which is bit-by-bit equivalent to the IEEE semantics of `x != 0`).

The validation direction is jointly determined by the order of the sparse-side matrix descriptor and the op of the Matmul descriptor, and is consistent with the pruning direction derivation of `aclsparseLtSpMMAPrune`:

| op (Sparse Side) | order | Validation Direction |
|-----|-------|---------|
| NON_TRANSPOSE | ROW | Along rows (each group contains g consecutive elements in a row) |
| NON_TRANSPOSE | COL | Along columns (each group contains g adjacent elements in the same column) |
| TRANSPOSE | ROW | Along columns |
| TRANSPOSE | COL | Along rows |

`d_in` is interpreted according to the (order, ld) physical layout of the sparse-side descriptor (order is the physical memory layout, and COL is column-major storage; the scan geometry is derived from the physical form of (order, ld)). When ld is greater than the physical row length, data in the padding area is not involved in the validation.

**Product Support**:

| Product | Supported |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |

> This operator depends on CANN asc-devkit >= 9.1.0 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). If the version is earlier than this version, this operator is skipped during compilation and running.

**Parameter Description** (aligned parameter by parameter with `cusparseLtSpMMAPruneCheck`: `const cusparseLtHandle_t*` → `aclsparseLtConstHandle_t`, `const cusparseLtMatmulDescriptor_t*` → `aclsparseLtConstMatmulDescriptor_t*`, `cudaStream_t` → `aclrtStream`, return value `cusparseStatus_t` → `aclsparseStatus_t`; `d_in`/`d_valid` have the same semantics):

- `handle` (IN): HOST, const pointer to the handle of the aclsparseLt library.
- `matmulDescr` (IN): HOST, Matmul operation descriptor, from which the validation target (the sparse side), dimensions, data type, order, and op are derived. Exactly one of matA/matB must be a structured sparse descriptor.
- `d_in` (IN): DEVICE, pointer to the matrix to be validated, stored according to the (order, ld) physical layout of the sparse-side descriptor, and must be 16-byte aligned.
- `d_valid` (OUT): DEVICE, int scalar of the validation result (`0` indicates that the constraints are satisfied, and `1` indicates that the constraints are not satisfied).
- `stream` (IN): HOST, ACL stream on which the operator is executed asynchronously. It can be nullptr (indicating that the default stream is used).

**Constraints**:

- `handle` cannot be nullptr. Otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- `matmulDescr` cannot be nullptr, and matA/matB bound to it cannot be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- **Unique sparse side**: Exactly one of matA and matB must be a structured sparse descriptor (created through `aclsparseLtStructuredDescriptorInit`). When both are non-sparse or both are sparse, `ACL_SPARSE_STATUS_NOT_SUPPORTED` is returned.
- **Batch constraints**: numBatches of the sparse side must be ≥ 1 (1 by default; set through `ACLSPARSELT_MAT_NUM_BATCHES` of `aclsparseLtMatDescSetAttribute`, the four sides A/B/C/D must be consistent, validated by Matmul descriptor initialization). When numBatches > 1, batch validation applies (`d_valid` = the OR of the validation results of all batches, and the base address of batch b = `d_in + b×batchStride` in elements). batchStride (`ACLSPARSELT_MAT_BATCH_STRIDE`, in elements) must be ≥ 0: **0 = cross-batch broadcast** (aligned with the cuSPARSELt batch_stride=0 semantics: all batches re-check batch 0, equivalent to single-matrix validation); a positive value must be an integer multiple of 16 bytes/element byte size (the batch alignment domain is consistent with `aclsparseLtSpMMAPrune` — both prune and check: the prune output keeps the input layout, and the batch layout allowed by prune within the 16B domain must be re-checkable by this operator; a multiple of 4 for FP32, 8 for FP16/BF16, and 16 for INT8); a negative value returns `ACL_SPARSE_STATUS_INVALID_VALUE`. When the total span `(numBatches−1)×batchStride + (rows−1)×ld + cols` overflows after being converted to bytes, `ACL_SPARSE_STATUS_INVALID_VALUE` is likewise returned. When numBatches = 1, batchStride does not participate in the validation.
- **Data types**: The sparse side supports `ACL_FLOAT` (FP32) / `ACL_FLOAT16` (FP16) / `ACL_BF16` (BF16) / `ACL_INT8` (INT8). Other types return `ACL_SPARSE_STATUS_NOT_SUPPORTED`.
- `d_in` must be 16-byte aligned (aligned with the cuSPARSELt convention that "All pointers must be aligned to 16 bytes"; d_in is the GM source address of the kernel DataCopyPad, and in actual tests 16B-aligned sources work) and cannot be nullptr. `d_valid` cannot be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- **Dimension constraints**: The scan dimension and ld must be an integer multiple of 32 bytes/element byte size (guaranteed by structured descriptor initialization: 8 for FP32, 16 for FP16/BF16, and 32 for INT8). rows/cols/ld must be non-0 and must not exceed INT32_MAX (2147483647; an excessively long ld is defensively intercepted to prevent overflow in internal row offset address computation). ld must not be smaller than the physical row length (the row length dimension for validation along rows, and the number of columns for validation along columns). If the constraints are violated, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned. When ld is greater than the physical row length, data in the padding area is not involved in the validation.
- **Memory layout**: `d_in` is accessed according to the (order, ld) physical layout of the sparse-side descriptor (order is the physical memory layout, and COL is column-major storage), and the validation direction is derived from the physical form of (order, ld).
- **Asynchronous execution**: The operator first pre-clears `d_valid` to zero on the same stream and then launches the validation kernel. `aclrtSynchronizeStream` is not executed internally, and you must synchronize the stream by yourself before reading `d_valid`.
- `stream` can be nullptr (indicating that the default stream is used).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle is nullptr
- `ACL_SPARSE_STATUS_INVALID_VALUE`: matmulDescr/matA/matB/d_in/d_valid is nullptr, d_in is not 16-byte aligned, dimensions/ld are invalid, batch parameters are invalid (numBatches<1, or when numBatches>1, batchStride<0 / not 16B aligned), or the scan span overflows
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: matA/matB has no unique sparse side, or the data type is not FP32/FP16/BF16/INT8
- `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`: insufficient platform core/UB resources
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`: d_valid pre-clearing or kernel launch failed

**Invocation Example**:

```cpp
#include "acl/acl.h"
#include "cann_ops_sparseLt.h"

#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
            goto cleanup;       \
        }                       \
    } while (0)

// Check whether the m×k FP32 matrix A satisfies the 1:2 structured sparse conditions (at most 1 non-zero element among every 2 elements)
int PruneCheckExample()
{
    // Variable declarations must be located before the first goto cleanup: C++ prohibits goto from crossing variable declarations with initialization
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclsparseLtHandle_t handle = nullptr;
    aclsparseLtMatDescriptor_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    aclsparseLtMatmulDescriptor_t matmulDesc = nullptr;
    void *dA = nullptr;     // Matrix to be validated on the Device side (m×k FP32, ROW order with row-major physical layout, 16-byte aligned)
    int *dValid = nullptr;  // int scalar of the validation result on the Device side
    int hValid = -1;        // Validation result on the Host side
    int ret = 0;
    int64_t m = 16, k = 32, n = 128;  // k must be a multiple of 8 (alignment requirement of the FP32 structured descriptor)

    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return -1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, aclFinalize(); return -1);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, aclrtResetDevice(deviceId); aclFinalize(); return -1);
    CHECK_RET(aclsparseLtInit(&handle) == ACL_SPARSE_STATUS_SUCCESS, ret = -1);

    // Allocate Device memory and copy the data to be validated from the Host into dA (aclrtMemcpy H2D, omitted here)
    CHECK_RET(aclrtMalloc(&dA, static_cast<size_t>(m) * k * sizeof(float),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, ret = -1);
    CHECK_RET(aclrtMalloc(reinterpret_cast<void**>(&dValid), sizeof(int),
                          ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, ret = -1);

    // 1. Build descriptors: A is structured sparse (the grouping is 1:2 for FP32, that is, at most 1 non-zero element among every 2 elements);
    //    B/C/D are placeholder dense descriptors — when only validation is executed, the data of B/C/D is not consumed,
    //    but Matmul descriptor initialization must bind the four matrices, and the dimensions must be consistent with those of A (B: k×n, C/D: m×n)
    aclsparseLtStructuredDescriptorInit(&handle, &matA, m, k, k, 16,
        ACL_FLOAT, ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    aclsparseLtDenseDescriptorInit(&handle, &matB, k, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matC, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matD, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

    // 2. Build the Matmul descriptor (opA=NON_TRANSPOSE + ROW → validation along the row direction)
    aclsparseLtMatmulDescriptorInit(&handle, &matmulDesc,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_32F);

    // 3. Perform validation: dA -> dValid
    //    The second parameter is a pointer to a const descriptor pointer (aclsparseLtConstMatmulDescriptor_t*):
    //    declare the const version of the descriptor first and then pass its address, and the type naturally matches
    {
        aclsparseLtConstMatmulDescriptor_t constMatmulDesc = matmulDesc;
        CHECK_RET(aclsparseLtSpMMAPruneCheck(&handle, &constMatmulDesc, dA, dValid, stream)
                      == ACL_SPARSE_STATUS_SUCCESS, ret = -1);
    }

    // 4. Synchronize the stream before reading d_valid (the operator does not synchronize internally, and the caller is responsible)
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, ret = -1);
    CHECK_RET(aclrtMemcpy(&hValid, sizeof(int), dValid, sizeof(int),
                          ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, ret = -1);
    // hValid == 0: the 1:2 structured sparse constraints are satisfied; hValid == 1: not satisfied

cleanup:
    // 5. Clean up resources (destroy in reverse order of dependency; both the exception path and the normal path are released from here)
    if (matmulDesc != nullptr) { aclsparseLtMatmulDescriptorDestroy(&matmulDesc); }
    if (matA != nullptr) { aclsparseLtMatDescriptorDestroy(&matA); }
    if (matB != nullptr) { aclsparseLtMatDescriptorDestroy(&matB); }
    if (matC != nullptr) { aclsparseLtMatDescriptorDestroy(&matC); }
    if (matD != nullptr) { aclsparseLtMatDescriptorDestroy(&matD); }
    if (handle != nullptr) { aclsparseLtDestroy(&handle); }
    if (dA != nullptr) { aclrtFree(dA); }
    if (dValid != nullptr) { aclrtFree(dValid); }
    if (stream != nullptr) { aclrtDestroyStream(stream); }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```

For the complete constraints, mathematical principles, and complete compilable invocation examples, see [PruneCheck operator description](../../sparseLt/prune_check/README_en.md).

---

### aclsparseLtSpMMACompressedSize

```c
aclsparseStatus_t aclsparseLtSpMMACompressedSize(
    const aclsparseLtHandle_t* handle,
    const aclsparseLtMatmulPlan_t* plan,
    size_t* compressedSize,
    size_t* compressBufferSize);
```

**Function Description**: This API queries the storage sizes (in bytes) required by the compressed structured sparse matrix and the temporary space, so that Device memory can be allocated before `aclsparseLtSpMMACompress` is called.

**Parameter Description**:

- `handle` (IN): HOST, handle of the aclsparseLt library.
- `plan` (IN): HOST, initialized execution plan, from which the descriptor and operation type of the sparse-side matrix are read.
- `compressedSize` (OUT): HOST, returns the storage size (in bytes) required by the compressed matrix.
- `compressBufferSize` (OUT): HOST, returns the size (in bytes) of the compression temporary space, which is currently 0.

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: Success
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle or its internal handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan is invalid, an output pointer is null, or matrix parameters are invalid

For the complete return codes and constraints, see [SpMMACompress operator description](../../sparseLt/spmma_compress/README_en.md).

---

### aclsparseLtSpMMACompress

```c
aclsparseStatus_t aclsparseLtSpMMACompress(
    const aclsparseLtHandle_t* handle,
    const aclsparseLtMatmulPlan_t* plan,
    const void* d_dense,
    void* d_compressed,
    void* d_compressed_buffer,
    aclrtStream stream);
```

**Function Description**: This operator compresses a structured sparse matrix into compact storage. The input must satisfy the 1:2 sparsity constraint for FP32 or the 2:4 sparsity constraint for FP16/BF16/INT8. The operator is executed asynchronously on the specified stream.

**Parameter Description**:

- `handle` (IN): HOST, handle of the aclsparseLt library.
- `plan` (IN): HOST, initialized execution plan, from which the descriptor and operation type of the sparse-side matrix are read.
- `d_dense` (IN): DEVICE, pointer to the sparse matrix to be compressed, whose storage layout must be consistent with the descriptor.
- `d_compressed` (OUT): DEVICE, output pointer to the compression result, with a capacity of at least the queried compressedSize in bytes.
- `d_compressed_buffer` (INOUT, optional): DEVICE, compression temporary space, which is currently ignored and can be nullptr.
- `stream` (IN): HOST, ACL stream, which can be nullptr (indicating that the default stream is used).

**Return Values**:

- `ACL_SPARSE_STATUS_SUCCESS`: The Host validation and launch call succeed
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`: handle or its internal handle is a null pointer
- `ACL_SPARSE_STATUS_INVALID_VALUE`: plan is invalid, an input/output pointer is null, or matrix and memory parameters are invalid
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`: unsupported data type

For the complete return codes, input constraints, and output layout, see [SpMMACompress operator description](../../sparseLt/spmma_compress/README_en.md).

---

## Enumerations

### aclsparseLtSparsity_t

Structured sparsity mode enumeration:

| Enumeration Value | Description |
|--------|------|
| `ACL_SPARSE_LT_SPARSITY_50_PERCENT` | 2:4 structured sparsity (50% sparsity) |
| `ACL_SPARSE_LT_SPARSITY_NONE` | Dense matrix (used for the dense×dense path, indicating a non-structured sparse matrix) |

### aclsparseComputeType_t

Computation precision enumeration:

| Enumeration Value | Description |
|--------|------|
| `ACL_SPARSE_COMPUTE_16F` | FP16 computation precision |
| `ACL_SPARSE_COMPUTE_32F` | FP32 computation precision |
| `ACL_SPARSE_COMPUTE_32I` | INT32 computation precision |

### aclsparseLtMatmulAlg_t

matmul algorithm mode enumeration:

| Enumeration Value | Description |
|--------|------|
| `ACL_SPARSE_LT_MATMUL_ALG_DEFAULT` | Default algorithm |

### aclsparseLtPruneAlg_t

Pruning algorithm enumeration:

| Enumeration Value | Description |
|--------|------|
| `ACLSPARSELT_PRUNE_SPMMA_TILE` | Tile-by-tile pruning. All valid configurations that satisfy the 2:4 constraint are enumerated with a tile as the unit, and the configuration with the largest L1-norm is selected |
| `ACLSPARSELT_PRUNE_SPMMA_STRIP` | Group-by-group pruning. The elements with the largest absolute values are independently selected in each group, with no optimization across groups |

### aclsparseLtLibraryPropertyType_t

Library property type enumeration (used for `aclsparseLtGetProperty`):

| Enumeration Value | Description |
|--------|------|
| `ACLSPARSELT_MAJOR_VERSION` | Major version number |
| `ACLSPARSELT_MINOR_VERSION` | Minor version number |
| `ACLSPARSELT_PATCH_LEVEL` | Patch version number |

### aclsparseLtMatmulAlgAttribute_t

matmul algorithm selection attribute enumeration (used for `aclsparseLtMatmulAlgSetAttribute` / `aclsparseLtMatmulAlgGetAttribute`):

| Enumeration Value | Description |
|--------|------|
| `ACLSPARSELT_MATMUL_ALG_CONFIG_ID` | Algorithm configuration ID (0 or 1), which affects cube tiling |
| `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` | Number of search iterations (5 by default) |
| `ACLSPARSELT_MATMUL_SPLIT_K` | Split-K split factor, with the value range [1, K] |
| `ACLSPARSELT_MATMUL_SPLIT_K_MODE` | Split-K mode (`ACLSPARSELT_SPLIT_K_MODE_ONE_KERNEL` / `ACLSPARSELT_SPLIT_K_MODE_TWO_KERNELS`) |
| `ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID` | Read-only: returns the upper limit of the algorithm configuration ID (returns 2) |
| `ACLSPARSELT_MATMUL_SPLIT_K_BUFFERS` | Number of Split-K buffers, with the value range [0, splitK-1] |

### aclsparseLtMatmulDescAttribute_t

matmul descriptor attribute enumeration (used for `aclsparseLtMatmulDescSetAttribute` / `aclsparseLtMatmulDescGetAttribute`):

| Enumeration Value | Index | Value Type | Default Value | Description |
|--------|------|--------|--------|------|
| `ACLSPARSELT_MATMUL_ALPHA_VECTOR_SCALING` | 0 | int | 0 | Row-wise alpha vector scaling switch. 0 = disabled (scalar mode), non-0 = enabled (alpha is of the Device float[M] type) |
| `ACLSPARSELT_MATMUL_BETA_VECTOR_SCALING` | 1 | int | 0 | Row-wise beta vector scaling switch. Enabling this attribute implicitly enables ALPHA_VECTOR_SCALING (cuSPARSELt semantics) |
| `ACLSPARSELT_MATMUL_BIAS_POINTER` | 2 | void* | NULL | Device pointer to the bias vector, with a length of m. The dtype is the same as that of matrix C (bias is FP32 in the FP32 path, FP16 in the FP16 path, and BF16 in the BF16 path), and bias is FP32 in the INT8 path (specified by cuSPARSELt). NULL = bias is not enabled |
| `ACLSPARSELT_MATMUL_BIAS_STRIDE` | 3 | int64_t | 0 | bias stride between batches (in elements). 0 = all batches share the same bias |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU` | 4 | int | 0 | ReLU switch. 0 = disabled, non-0 = enabled. Mutually exclusive with GeLU |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU_UPPERBOUND` | 5 | float | FLT_MAX | ReLU upper bound, which computes `min(upperBound, D)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_RELU_THRESHOLD` | 6 | float | 0.0f | ReLU threshold, which computes `max(threshold, D)` |
| `ACLSPARSELT_MATMUL_ACTIVATION_GELU` | 7 | int | 0 | GeLU switch. 0 = disabled, non-0 = enabled. Mutually exclusive with ReLU |
| `ACLSPARSELT_MATMUL_ACTIVATION_GELU_SCALING` | 8 | float | 1.0f | GeLU scaling factor. Setting this attribute implicitly enables GeLU (cuSPARSELt semantics: It implies ACTIVATION_GELU). If ReLU is already enabled, GeLU is not automatically enabled (the mutually exclusive semantics are retained) |

### aclsparseLtMatDescAttribute_t

Matrix descriptor attribute enumeration (used for `aclsparseLtMatDescSetAttribute` / `aclsparseLtMatDescGetAttribute`), used for batch computation configuration:

| Enumeration Value | Index | Value Type | Default Value | Description |
|--------|------|--------|--------|------|
| `ACLSPARSELT_MAT_NUM_BATCHES` | 0 | int32_t | 1 | Number of batches, which must be >= 1. The numBatches values of the four matrices A/B/C/D must be consistent (validated by `aclsparseLtMatmulDescriptorInit`) |
| `ACLSPARSELT_MAT_BATCH_STRIDE` | 1 | int64_t | 0 | Stride between batches (in elements), which is set independently for each matrix |

### aclsparseLtSplitKMode_t

Split-K mode enumeration:

| Enumeration Value | Description |
|--------|------|
| `ACLSPARSELT_SPLIT_K_MODE_ONE_KERNEL` | Fused single-kernel path, where effectiveSplitK=1 and GEMM+reduction are completed in a single launch |
| `ACLSPARSELT_SPLIT_K_MODE_TWO_KERNELS` | Two-kernel path, which consists of a matmul kernel + an epilogue kernel. splitK increases the parallelism |

### Common Enumerations

The following enumerations are shared by aclsparse and aclsparseLt and defined in `cann_ops_sparse.h`. For details, see [Enumerations in api_list.md](./api_list.md#enumerations):

- `aclsparseStatus_t`: return status codes
- `aclsparseOperation_t`: sparse operation types (`ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE` / `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE`)
- `aclsparseOrder_t`: dense matrix layouts (`ACL_SPARSE_ORDER_ROW` / `ACL_SPARSE_ORDER_COL`)

---

## Recommended Call Flow

The workflow of aclsparseLt matrix multiplication is divided into five phases: initialization, descriptor building, plan building, execution, and cleanup.

1. Call `aclsparseLtInit` to create the library context.
2. Call `aclsparseLtStructuredDescriptorInit` for the sparse-side matrix (A or B) to create a structured descriptor, and call `aclsparseLtDenseDescriptorInit` for the dense-side matrix to create a dense descriptor. For batch computation, set `NUM_BATCHES` / `BATCH_STRIDE` through `aclsparseLtMatDescSetAttribute` (this must be done before step 3).
3. Call `aclsparseLtMatmulDescriptorInit` to build the Matmul descriptor, passing in opA/opB, the four matrix descriptors (matA/matB/matC/matD), and computeType (the consistency of the numBatches values of the four matrices A/B/C/D is validated at Init).
4. (Optional) Set bias (`BIAS_POINTER` / `BIAS_STRIDE`), activation (`ACTIVATION_RELU` / `RELU_UPPERBOUND` / `RELU_THRESHOLD` / `ACTIVATION_GELU` / `GELU_SCALING`), and vector scaling (`ALPHA_VECTOR_SCALING` / `BETA_VECTOR_SCALING`) through `aclsparseLtMatmulDescSetAttribute`. The preceding descriptor attributes are read at execution time, and modifications after PlanInit take effect for subsequent executions.
5. (Optional) Call `aclsparseLtSpMMAPrune` to perform 2:4 pruning on the dense matrix and generate the sparse-side input. For an input pruned by yourself (not produced by `aclsparseLtSpMMAPrune`), you can call `aclsparseLtSpMMAPruneCheck` to validate whether it satisfies the 2:4 constraints (the output of `aclsparseLtSpMMAPrune` is guaranteed to pass this check, so repeated validation is not required).
6. Call `aclsparseLtMatmulAlgSelectionInit` to build the algorithm selection descriptor.
7. Call `aclsparseLtMatmulPlanInit` to build the execution plan (all the preceding attributes are read to compute the tiling).
8. Call `aclsparseLtMatmulGetWorkspace` to query the required workspace size and allocate device memory.
9. (Optional, auto-tuning) Call `aclsparseLtMatmulSearch` to search for the optimal algorithm configuration (a blocking call; after the search, it is recommended that you call `aclsparseLtMatmulGetWorkspace` again for verification), and then call `aclsparseLtMatmul` multiple times with the selected configuration to execute structured sparse matrix multiplication. bias and activation have been configured through descriptor attributes, and no additional parameters need to be passed to the execution API.
10. Destroy the execution plan, algorithm selection descriptor, Matmul descriptor, and matrix descriptors in reverse order of dependency, and finally call `aclsparseLtDestroy` to release the library handle.

Compression requires creating a Plan first. For the detailed steps, see [Compression invocation description](../../sparseLt/spmma_compress/README_en.md#invocation-description). The compression result is not yet supported as the input of the existing Matmul or MatmulSearch.

---

## Minimal Example (Pseudocode)

```c
#include "acl/acl.h"
#include "cann_ops_sparseLt.h"

int aclsparseLtExample()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclsparseLtHandle_t handle = nullptr;
    aclsparseLtMatDescriptor_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    aclsparseLtMatmulDescriptor_t matmulDesc = nullptr;
    aclsparseLtMatmulAlgSelection_t algSelection = nullptr;
    aclsparseLtMatmulPlan_t plan = nullptr;
    void *dA = nullptr, *dAPruned = nullptr;

    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);

    // 1. Initialize the library handle
    aclsparseLtInit(&handle);

    // 2. Build matrix descriptors: A is structured sparse (2:4), m×k, FP32, row-major
    int64_t m = 16, k = 32, n = 128;
    aclsparseLtStructuredDescriptorInit(&handle, &matA, m, k, k, 16,
        ACL_FLOAT, ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    aclsparseLtDenseDescriptorInit(&handle, &matB, k, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matC, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matD, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

    // 3. Build the Matmul descriptor
    aclsparseLtMatmulDescriptorInit(&handle, &matmulDesc,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_32F);

    // 3.1 (Optional) Configure bias + ReLU activation (read at execution time; settings before or after PlanInit both take effect)
    //     bias: row-wise broadcast vector with a length of m (the dtype is the same as that of C, and FP32 in the INT8 path), in Device memory
    //     activation: ReLU (threshold=0.0f and upperBound=FLT_MAX degrade to the standard ReLU)
    void *dBias = nullptr;
    {
        float hBias[m];  // length = m; 0.5f is filled here only for illustration
        for (int64_t i = 0; i < m; i++) { hBias[i] = 0.5f; }
        aclrtMalloc(&dBias, static_cast<size_t>(m) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(dBias, static_cast<size_t>(m) * sizeof(float),
                    hBias, static_cast<size_t>(m) * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE);
    }
    int64_t biasStride = 0;  // 0 = all batches share the same bias (no effect for a single batch)
    int reluEnable = 1;
    aclsparseLtMatmulDescSetAttribute(&handle, &matmulDesc,
        ACLSPARSELT_MATMUL_BIAS_POINTER, &dBias, sizeof(void*));
    aclsparseLtMatmulDescSetAttribute(&handle, &matmulDesc,
        ACLSPARSELT_MATMUL_BIAS_STRIDE, &biasStride, sizeof(int64_t));
    aclsparseLtMatmulDescSetAttribute(&handle, &matmulDesc,
        ACLSPARSELT_MATMUL_ACTIVATION_RELU, &reluEnable, sizeof(int));
    // Note: GeLU is used in the same way. Set ACLSPARSELT_MATMUL_ACTIVATION_GELU=1,
    //       and optionally set ACLSPARSELT_MATMUL_ACTIVATION_GELU_SCALING (1.0f by default);
    //       ReLU and GeLU cannot be enabled at the same time (mutually exclusive, and INVALID_VALUE is returned).

    // 4. Perform 2:4 pruning: dA -> dAPruned
    aclsparseLtSpMMAPrune(&handle, &matmulDesc,
        dA, dAPruned, ACLSPARSELT_PRUNE_SPMMA_STRIP, stream);
    aclrtSynchronizeStream(stream);  // The operator does not synchronize internally, and the caller is responsible for synchronization

    // 5. Build the algorithm selection descriptor
    aclsparseLtMatmulAlgSelectionInit(&handle, &algSelection, &matmulDesc,
        ACL_SPARSE_LT_MATMUL_ALG_DEFAULT);

    // 6. Build the execution plan
    aclsparseLtMatmulPlanInit(&handle, &plan, &matmulDesc, &algSelection);

    // 7. Obtain the workspace size and allocate memory
    size_t workspaceSize = 0;
    aclsparseLtMatmulGetWorkspace(&handle, &plan, &workspaceSize);
    void *workspace = nullptr;
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    // 8. Execute structured sparse matrix multiplication
    float alpha = 1.0f, beta = 0.0f;
    aclrtStream streams[] = {stream};
    aclsparseLtMatmul(&handle, &plan, &alpha, dAPruned, dB, &beta, dC, dD,
        workspace, streams, 1);
    aclrtSynchronizeStream(stream);  // The operator does not synchronize internally, and the caller is responsible for synchronization

    // 9. Clean up resources (destroy in reverse order of dependency)
    aclsparseLtMatmulPlanDestroy(&plan);
    aclsparseLtMatmulAlgSelectionDestroy(&algSelection);
    aclsparseLtMatmulDescriptorDestroy(&matmulDesc);
    aclsparseLtMatDescriptorDestroy(&matA);
    aclsparseLtMatDescriptorDestroy(&matB);
    aclsparseLtMatDescriptorDestroy(&matC);
    aclsparseLtMatDescriptorDestroy(&matD);
    aclsparseLtDestroy(&handle);

    aclrtFree(dBias);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```

---

## Notes

- The API capabilities and attribute support scope are subject to the current implementation version. For detailed restrictions, refer to the README documents in each operator directory (for example, `sparseLt/prune/README.md`) and the comments in the header files.
- If the document description is inconsistent with the header file declaration, **the header file declaration and the actual implementation behavior prevail**.
