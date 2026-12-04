# SpMMACompress

## Product support

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- This operator compresses a matrix that satisfies the structured sparse condition and uses dense storage into kept values (values) and position indexes (metadata), reducing the storage amount.
- `aclsparseLtSpMMACompressedSize` queries the byte counts of the compression result and the compression temporary space; `aclsparseLtSpMMACompress` executes the compression asynchronously on the specified stream.
- The input matrix and the grouping direction are determined by the descriptor and op of the structured sparse side (A or B) in the Plan. The compression does not use the Matmul tiling or workspace of the Plan, and does not perform pruning, decompression, or matrix multiplication.
- Both the row-wise and column-wise paths use the RegBase vector implementation and support tails of less than one full vector under legal dimensions. Kept values are copied in the original bit pattern, with no floating-point precision conversion.

## Parameter description

The interface declarations are in [cann_ops_sparseLt.h](../../include/cann_ops_sparseLt.h). The data type column below uses C API parameter types; for matrix element types, see the Constraints section.

### aclsparseLtSpMMACompressedSize

```cpp
aclsparseStatus_t aclsparseLtSpMMACompressedSize(
    const aclsparseLtHandle_t* handle, const aclsparseLtMatmulPlan_t* plan,
    size_t* compressedSize, size_t* compressBufferSize);
```

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| handle | Input | The initialized library handle, located on the Host. | const aclsparseLtHandle_t* | - |
| plan | Input | The initialized Plan, located on the Host; exactly one of A and B is a structured sparse matrix. | const aclsparseLtMatmulPlan_t* | - |
| compressedSize | Output | A Host pointer that returns the byte count of the compression result. It cannot be null and keeps its original value on failure. | size_t* | - |
| compressBufferSize | Output | A Host pointer that returns the byte count of the compression temporary space. It cannot be null, is 0 on success, and keeps its original value on failure. | size_t* | - |

### aclsparseLtSpMMACompress

```cpp
aclsparseStatus_t aclsparseLtSpMMACompress(
    const aclsparseLtHandle_t* handle, const aclsparseLtMatmulPlan_t* plan,
    const void* d_dense, void* d_compressed, void* d_compressed_buffer,
    aclrtStream stream);
```

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| handle | Input | The initialized library handle, located on the Host. | const aclsparseLtHandle_t* | - |
| plan | Input | The initialized Plan, located on the Host; exactly one of A and B is a structured sparse matrix. | const aclsparseLtMatmulPlan_t* | - |
| d_dense | Input | A Device pointer to the matrix to compress; the storage layout must be consistent with the descriptor. | const void* | Row-major or column-major |
| d_compressed | Output | A Device pointer to the compression result, with a capacity of at least the compressedSize bytes returned by the size query. | void* | values + metadata, see the output format section |
| d_compressed_buffer | Optional input/output | A Device pointer to the compression temporary space. The current implementation needs no temporary space, does not dereference this parameter, and accepts nullptr. | void* | - |
| stream | Input | The execution stream handle, located on the Host; nullptr means the default stream. | aclrtStream | - |

## Constraints

### Data types and dimensions

| Matrix element type | Elements per group G | Kept per group H | Multiple of rows, cols, and ld |
| --- | ---: | ---: | ---: |
| FP32 (ACL_FLOAT) | 2 | 1 | 8 |
| FP16 (ACL_FLOAT16), BF16 (ACL_BF16) | 4 | 2 | 16 |
| INT8 (ACL_INT8) | 4 | 2 | 32 |

- The sparsity of the sparse matrix descriptor must be `ACL_SPARSE_LT_SPARSITY_50_PERCENT`. The input must also satisfy the creation constraints of the common [matrix descriptor](../matmul_descriptor/README_en.md) and [Plan](../matmul_plan/README_en.md), including the A/B, op, and order combinations supported for INT8.
- rows, cols, and ld are all positive, and rows and cols do not exceed INT32_MAX. ld and batchStride use 64-bit computation; the span, output size, and address computation must not overflow.
- Both interfaces require a valid Ascend 950PR&950DT products runtime environment. The byte count corresponding to the contiguous physical width does not need to be a multiple of 256; wide matrices are split into blocks according to the on-chip unified buffer (UB) capacity.

### Input layout and memory

- When op is `ACL_SPARSE_OP_NON_TRANSPOSE` (N), grouping is along the rows of the original matrix; when it is `ACL_SPARSE_OP_TRANSPOSE` (T), grouping is along the columns. Both the A and B sides follow the same rule.
- order determines the physical storage: `R=rows,C=cols` for ROW and `R=cols,C=rows` for COL. The element offset of the physical coordinates `(b,r,c)` is `b*batchStride+r*ld+c`, the offset unit is the element, and `ld >= C` is required.
- Let `alongRow=(op==N)==(order==ROW)`. When it is true, each group contains G consecutive elements in the same physical row; when it is false, each group contains the elements of G consecutive rows in the same physical column.
- The batch count is positive, and batchStride is non-negative. When batchStride is 0, all batches read the same input matrix; when it is non-zero, it is at least `(R-1)*ld+C`.
- The alignment of the descriptor is at least 16 and a multiple of 16. The first addresses of both the input and the output must satisfy this alignment value, and the two complete memory spans must not overlap.
- The caller must ensure that the Device addresses are valid and the allocated capacity is sufficient, and that the related objects and memory remain valid until the task completes; the interfaces cannot synchronously check the actual allocated capacity and object lifecycle.
- When using the output of [Prune](../prune/README_en.md), you must verify the actual storage layout. Prune has specific conventions for contiguous row-major and transposed outputs, and the output of some layouts is inconsistent with the original descriptor.

### Non-zero values and numerical semantics

- Each group contains at most H non-zero values, and the caller guarantees this condition. The interfaces do not read Device data for synchronous validity checks; when the number of non-zero values in a group exceeds the limit, the compressed numerical results are not guaranteed.
- For a floating-point number, it is judged as zero only when all remaining bits are zero after the sign bit is masked: both +0 and -0 are treated as zero, and NaN, Inf, and subnormal numbers are all treated as non-zero. INT8 is judged by whether the byte is zero.
- Each group keeps all non-zero values; when there are fewer than H, zero values are additionally selected in ascending order of the original positions, and the output is finally in ascending order of the original positions.
- Selected values are copied bitwise, preserving the sign bit of negative zero, the NaN payload bits, and the FP32 low bits, with no TF32 conversion. The sign bit of an unselected zero value is not guaranteed to be recoverable.
- The output uses the following library-own format, and binary compatibility with the complete compression buffer of cuSPARSELt is not guaranteed. The existing Matmul, SpMM, and sparse MMA interfaces do not yet support reading this format.

## Output format

Let the batch count be nb, the matrix element type be T, the total element count be `E=nb*R*C`, and the total group count be `NG=E/G`. For the meanings of R, C, G, and H, see the Constraints section. The output stores the values of all batches and then the metadata of all batches, with no header, format version field, or padding bytes.

| Area | Byte offset | Byte count |
| --- | --- | --- |
| values | 0 | `V=E/2*sizeof(T)` |
| metadata | V | `M=NG/2` |

`compressedSize=V+M`. All groups are arranged by batch first: when alongRow is true, the within-batch group number is `r*(C/G)+j`; otherwise, it is `rg*C+c`. Here j is the within-row group number, and rg is the row group number formed by every G rows. The s-th kept value of the global group g is at element `g*H+s` of the values area.

Each group uses a four-bit position code q. The low four bits of the metadata byte `g/2` store the even group, and the high four bits store the odd group.

- FP16/BF16/INT8: `q=p0+4*p1`, where p0<p1 are the two kept positions. The position pairs (0,1)/(0,2)/(0,3)/(1,2)/(1,3)/(2,3) correspond to 4/8/12/9/13/14 respectively.
- FP32: the kept positions 0/1 are encoded as 4/14 respectively, and the position encoding does not change the precision of the kept values.
- An all-zero group selects position 0 or (0,1), and the position code is 4 in both cases.

## Invocation description

| Invocation method | Invocation sample | Description |
| --- | --- | --- |
| aclsparseLt C API | - | Invoke through the size query and compression interfaces declared in [cann_ops_sparseLt.h](../../include/cann_ops_sparseLt.h). |

### Invocation flow

1. Initialize ACL, the device, the library handle, the matrix descriptors, and a valid Plan.
2. Call `aclsparseLtSpMMACompressedSize` to query the result and temporary space sizes. Currently, `compressBufferSize` is 0, so no compression temporary space needs to be allocated; `compressedSize` is the actual output byte count.
3. Allocate the Device input and output buffers, and prepare the input matrix according to the descriptor and grouping rules.
4. Call `aclsparseLtSpMMACompress`, set `d_compressed_buffer` to nullptr, and check the return value.
5. Synchronize the corresponding stream and check runtime errors before reading the results or releasing objects and memory.

The interfaces do not allocate Device memory internally and do not perform stream synchronization. For the complete invocation process in testing, see `RunCompressCase` in the [test wrapper](../../test/spmma_compress/arch35/spmma_compress_npu_wrapper.h); for the build and run methods, see the [test description](../../test/spmma_compress/README_en.md).

### Returns

Both interfaces return `aclsparseStatus_t`. A successful return of Compress means that the Host validation and the kernel launch call have completed, and the device task may still be executing.

| Return value | Meaning |
| --- | --- |
| ACL_SPARSE_STATUS_SUCCESS | The size query succeeds, or the compression task has been launched. |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | The outer or inner handle is null. |
| ACL_SPARSE_STATUS_INVALID_VALUE | An invalid Plan, parameter, size, alignment, span, or overflow. |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | A thread runtime error already exists before the Compress launch, or an error is observed immediately after the launch. |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | An unsupported data type. |
| ACL_SPARSE_STATUS_ARCH_MISMATCH | The platform is not the Ascend 950PR&950DT products. |
| ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES | Platform resources are unavailable, or the UB cannot hold the minimum block. |

Compress calls `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` before and after the kernel launch. When the thread already has an error, the task is not submitted; when an error is observed immediately after the launch, execution failure is also returned. The interfaces do not clear thread errors, and the caller handles them. This check covers only errors that the last-error channel can observe immediately and cannot cover all underlying enqueue failures; errors during device execution must still be checked through subsequent ACL synchronization operations.
