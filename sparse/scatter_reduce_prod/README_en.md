# aclSparseScatterReduce_prod Operator

> developer-doc written according to the operator source code, for end users.

## Overview

`aclSparseScatterReduce_prod` is an irregular indexed product-reduction operator targeting **Ascend 950PR / Ascend 950DT (`arch35` / `DAV_3510`)**, strictly matching the PyTorch 2.10 `torch.scatter_reduce(..., reduce="prod", include_self=...)` and `Tensor.scatter_reduce_` forward and first-order backward contract.

Given input tensor `self`, non-negative integer index tensor `index` (`ACL_INT64`), source tensor `src`, and reduction dimension `dim`:

- For each multi-dimensional coordinate `p = (i_0, ..., i_{dim}, ..., i_{r-1})` in `index`, let target bucket `q = (i_0, ..., index[p], ..., i_{r-1})`:
  - If `include_self == true`: `output[q] = self[q] * prod_{p -> q} src[p]`;
  - If `include_self == false`: for buckets `q` hit by at least one index, `output[q] = prod_{p -> q} src[p]`; for unhit buckets or elements outside the `index` slice domain, `output[q] = self[q]`.
- First-order backward (`aclSparseScatterReduce_prod_backward`) strictly uses a **division-free Prefix × Suffix excluded-product** algorithm:
  - Supports floating-point differentiable dtypes (`FP32` / `BF16` / `FP16` / `FP64`) across single-zero, multi-zero, `self == 0`, and unhit-bucket cases without any `out / in` division, guaranteeing finite exact gradients for finite inputs.
  - `BF16` / `FP16` accumulate in `FP32`; `FP64` runs natively on AI Core SIMT via bit-exact `uint64_t` software IEEE-754 binary64 multiplication preserving `-0.0` sign bits and IEEE rounding.

Public C APIs declared in `include/cann_ops_sparse.h`:

| API | Description |
|-----|-------------|
| `aclSparseScatterReduce_prod` | 7-argument public forward API (using handle default or user-bound workspace) |
| `aclSparseScatterReduce_prod_bufferSize` | Queries required forward workspace size in bytes |
| `aclSparseScatterReduce_prod_withWorkspace` | Explicit external-workspace forward API (avoids implicit HBM allocation) |
| `aclSparseScatterReduce_prod_backward_bufferSize` | Queries required first-order backward workspace size in bytes |
| `aclSparseScatterReduce_prod_backward` | Division-free Prefix × Suffix first-order backward API (optional `grad_self` / `grad_src`) |

## Tensor Metadata

Use the same lightweight `aclsparseScatterReduceTensor` structure as sum/mean. No descriptor creation, query, or destruction is required. All tensor arguments use `const aclsparseScatterReduceTensor*`; const applies to metadata, while an output's `data` remains writable.

- `data` points to the first logical element, including the storage offset.
- `shape` and `strides` are Host arrays of `rank` entries. Strides are nonnegative and measured in elements.
- `storage_bytes` is the accessible byte count starting at `data`. For non-contiguous views it must cover the highest accessed element, including its full byte width, rather than just the logical element count times element size.
- The structure and shape/stride arrays must remain valid until the API returns. Device data and workspace must remain valid until the handle stream completes. The API takes no ownership of these allocations.

## Operator Interfaces

### aclSparseScatterReduce_prod

#### Product Support

- Ascend 950PR & 950DT series (`arch35` / `DAV_3510`): Supported
- Atlas A2 / A3 series: Not supported

#### Function Prototypes

```cpp
aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);

aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_withWorkspace(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output,
    void *workspace,
    size_t workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_backward_bufferSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* gradOutput,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    bool needGradSelf,
    bool needGradSrc,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_backward(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* gradOutput,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* gradSelf,
    const aclsparseScatterReduceTensor* gradSrc,
    void *workspace,
    size_t workspaceSize);
```

#### Supported Data Types (Ascend 950PR & 950DT)

| Data Type | aclDataType | Forward | First-Order Backward | Notes |
|-----------|-------------|---------|----------------------|-------|
| FP32 | `ACL_FLOAT` | Supported | Supported | Native FP32 product |
| BF16 | `ACL_BF16` | Supported | Supported | Internal FP32 accumulation |
| FP16 | `ACL_FLOAT16` | Supported | Supported | Internal FP32 accumulation |
| FP64 | `ACL_DOUBLE` | Supported | Supported | Bit-exact IEEE-754 binary64 software multiply |
| UINT8 | `ACL_UINT8` | Supported | Not supported | Wrapping unsigned multiply matching PyTorch 2.10 |
| INT8 | `ACL_INT8` | Supported | Not supported | Two's-complement wrapping multiply |
| INT16 | `ACL_INT16` | Supported | Not supported | Two's-complement wrapping multiply |
| INT32 | `ACL_INT32` | Supported | Not supported | Two's-complement wrapping multiply |
| INT64 | `ACL_INT64` | Supported | Not supported | 64-bit wrapping multiply |

Index dtype: `index` must be `ACL_INT64`.

#### Multi-Path On-Chip Hierarchy (Ascend 950PR)

Based on tensor rank, bucket count `M = self.size(dim)`, reduction length `K = index.size(dim)`, slice count `S`, and axis stride, the host dispatches across 5 paths with dynamic UB sizing (`AscendC::LocalMemAllocator<AscendC::Hardware::UB>`, preserving >= 56 KiB SIMT Data Cache inside 256 KiB UB):

1. **Path 0 (Empty / 0D Scalar)**: Zero-workspace single kernel for 0D scalars and empty-index copies.
2. **Path 1 (UB-Direct Fused)**: Zero extra HBM workspace for FP32/FP64/integers; per-thread private UB bucket buffers eliminate global atomic contention.
3. **Path 2 (Split-K Chunked Reduction)**: Splits large `K >= 256` into parallel chunks when slice count is small, keeping intermediate chunk buffers bounded (<= 36 MiB, resident inside 128 MiB L2 Cache); backward Stage 2 pre-multiplies `gradOut` in two streaming passes with zero stack spill and Stage 3 uses dual UB residency (`ubSuff` + `ubGoPref`).
4. **Path 3 (GM-Streaming Large-Bucket)**: Streams large-bucket workloads (e.g. `MEM-001: M = 262144`) reusing `output` / `grad_self` in place with <= 4 MiB hit masks (`<< min(112 MiB, L2)`).
5. **Path 4 (Multi-Slice Sub-Warp Contiguous-K)**: When reduction axis stride is 1 (`dim == last`, e.g. `P-003`) with `M <= 2048, K >= 128, S >= 16`, uses `G = 8` sub-warp fused kernels (4–16 slices per block, single kernel forward/backward, zero UB bank conflict, zero workspace for FP32/FP64).

#### Constraints

- `handle` must be non-null and bound to a valid `aclrtStream`.
- `self`, `index`, `src`, and `output` must reside on the same `deviceId` with identical rank (0D–8D) and `dim` in `[-max(1, ndim), max(1, ndim) - 1]`.
- Shapes: `output.shape == self.shape`, `index.shape[d] <= src.shape[d]`, and `index.shape[d] <= self.shape[d]` for `d != dim`; backward additionally requires `src.shape == index.shape` and floating-point dtype.
- Overlap: outputs must have no internal stride overlap; except exact inplace (`output` matching `self` address/shape/stride), outputs must not partially alias `self`, `src`, or `index`.
- Index contract: callers must guarantee that every valid index satisfies `0 <= index[...] < self.size(dim)`; negative or out-of-range indices violate this precondition (the same zero-host-synchronization contract as cuSPARSE / PyTorch NPU).
- PyTorch integration: `sparse/scatter_reduce_prod/torch_extension/` provides `PrivateUse1` (`aten::scatter_reduce.two` / `two_out` / `_.two`), `AutogradPrivateUse1`, and `DECEMBER_NPU_ADAPTER`; `Ascend/op-plugin` dispatch is submitted in the companion PR to `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`.

#### Return Values

| Return Value | Meaning |
|--------------|---------|
| `ACL_SPARSE_STATUS_SUCCESS` | Operation completed successfully |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle` is `nullptr` |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | Null descriptor, out-of-range arguments, mismatched shape/dtype/deviceId, illegal aliasing, or internal overlap |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | Unsupported dtype, or first-order backward requested for an integer dtype |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | The workspace available to the operation is smaller than the value returned by the corresponding `bufferSize` query — including a `nullptr` or undersized explicitly passed `workspace`, and an undersized user-managed workspace bound to the handle via `aclsparseSetWorkspace` (the library never grows a user-managed workspace) |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel enqueue failed |

## Build and Test

See [`test/scatter_reduce_prod/README_en.md`](../../test/scatter_reduce_prod/README_en.md).
