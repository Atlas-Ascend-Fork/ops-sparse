# aclsparseCgtsv2StridedBatch

Solve a batch of systems `A × X = B` on Ascend 950. The vectors `dl`, `d`, and `du` store the lower, main, and upper diagonals of each `A`. The buffer `x` holds the right-hand side (RHS) and receives `X` in place. The operator solves complex64 systems without pivoting. Numerical acceptance covers finite, nonsingular, and stable inputs.

## Public APIs

The declarations are in [`cann_ops_sparse.h`](../../include/cann_ops_sparse.h). Use `aclsparseCgtsv2StridedBatch_bufferSizeExt` to query the workspace size. `aclsparseCgtsv2StridedBatch` submits the solve to the stream bound to the handle.

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* x, int batchCount, int batchStride,
    size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    aclsparseComplex64* x, int batchCount, int batchStride, void* workspace);
```

| Parameter | Location | Description |
|---|---|---|
| `handle` | Host | Valid ACLSparse handle with a bound execution stream. |
| `m` | Host | Order of each system, at least 3. |
| `batchCount` | Host | Number of independent systems, at least 1. |
| `batchStride` | Host | Distance between consecutive system starts, measured in complex64 elements. It must be at least `m`. |
| `dl`, `d`, `du` | Device | Read-only complex64 coefficients, with batches separated by `batchStride`. |
| `x` | Device | Shared complex64 buffer for the RHS and solution. The operator preserves its padding. |
| `bufferSizeInBytes` | Host | Workspace size in bytes written by the query API. |
| `workspace` | Device | Workspace allocated according to the query result. A nonzero allocation must have 128 B alignment. |

System `b` starts at index `b × batchStride`. Each buffer must hold at least `(batchCount - 1) × batchStride + m` complex64 elements. For each system, set the first active element of `dl` and the last active element of `du` to zero. Keep the range accessed through `x` disjoint from all coefficient ranges. Keep any nonzero workspace disjoint from all I/O buffers.

## Call Sequence and Buffer Lifetime

1. Bind a valid execution stream with `aclsparseSetStream` and prepare the four device buffers.
2. Call `bufferSizeExt` with the same parameters. When the query returns zero bytes, you can pass a null workspace pointer.
3. Allocate sufficient workspace with 128 B alignment, then call the solve API. Keep the I/O buffers and workspace alive until stream execution completes. Before reading the solution, synchronize the stream or use an event to satisfy the dependency.
4. Restore the original RHS to the active region of `x` before solving the same system again.

A successful return indicates that the API has submitted the task. The API returns `ACL_SPARSE_STATUS_INVALID_VALUE` for invalid dimensions, span overflow, misaligned addresses, or overlapping buffers. It returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` for a null handle. Both APIs require an initialized device and an execution stream. When you pass raw pointers, ensure that the buffers have sufficient capacity.

## Build and Test

After configuring CANN on Ascend 950, follow the [test instructions](../../test/cgtsv2_strided_batch/README_en.md). Formal self-validation ran on 950PR. 950DT is a compatibility target.
