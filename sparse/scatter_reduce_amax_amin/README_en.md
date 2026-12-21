# ScatterReduce (`amax` / `amin`)

## Overview

`aclSparseScatterReduce_amax` and `aclSparseScatterReduce_amin` perform maximum and minimum scatter reductions along axis `dim`, matching PyTorch 2.10 `torch.scatter_reduce(..., reduce="amax"|"amin")`. First-order backward device APIs use the shared lightweight tensor structure.

For each valid coordinate $p$ of `index`, let output coordinate $q(p)$ satisfy $q(p)_{\text{dim}} = \text{index}[p]$ and $q(p)_d = p_d$ for $d \ne \text{dim}$. Let $S(q) = \{p \mid q(p) = q\}$ and $R \in \{\max, \min\}$:

- $S(q) = \emptyset$: $\text{output}[q] = \text{self}[q]$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{False}$: $\text{output}[q] = R_{p \in S(q)}(\text{src}[p])$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{True}$: $\text{output}[q] = R(\text{self}[q], R_{p \in S(q)}(\text{src}[p]))$

Exported APIs:

| API | Description |
| --- | --- |
| `aclSparseScatterReduce_amax` | Maximum scatter reduction (functional / `out=` / exact inplace alias) |
| `aclSparseScatterReduce_amin` | Minimum scatter reduction (functional / `out=` / exact inplace alias) |
| `aclSparseScatterReduce_getWorkspaceSize` | Queries forward workspace size in bytes (0 for regular non-overlapping paths) |
| `aclSparseScatterReduceBackward_getWorkspaceSize` | Queries first-order backward workspace size in bytes (0 for UB-privatized paths) |
| `aclSparseScatterReduceBackward_amax` / `aclSparseScatterReduceBackward_amin` | Floating-point first-order backward matching PyTorch 2.10 tie-sharing and `include_self=False` mask semantics |

## Product Support Status

| Product | Supported |
| --- | --- |
| Ascend 950PR&950DT products (`arch35`) | Yes |
| Atlas A3 products | No |
| Atlas A2 products | No |

## Function Prototypes

Use the same lightweight `aclsparseScatterReduceTensor` structure as sum/mean. No descriptor creation, query, or destruction is required. All tensor arguments use `const aclsparseScatterReduceTensor*`; const applies to metadata, while an output's `data` remains writable.

- `data` points to the first logical element, including the storage offset.
- `shape` and `strides` are Host arrays of `rank` entries. Strides are nonnegative and measured in elements.
- `storage_bytes` is the accessible byte count starting at `data`. For non-contiguous views it must cover the highest accessed element, including its full byte width, rather than just the logical element count times element size.
- The structure and shape/stride arrays must remain valid until the API returns. Device data and workspace must remain valid until the handle stream completes. The API takes no ownership of these allocations.

```cpp
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);
```

## Supported Data Types and Constraints

- **Value dtype**: `ACL_FLOAT` (FP32), `ACL_BF16` (BF16), `ACL_FLOAT16` (FP16), `ACL_DOUBLE` (FP64), `ACL_INT8`, `ACL_UINT8`, `ACL_INT16`, `ACL_INT32`, `ACL_INT64`, `ACL_BOOL`. Complex dtypes are rejected with `ACL_SPARSE_STATUS_NOT_SUPPORTED`.
- **Index dtype**: `ACL_INT64`, `ACL_INT32`.
- **Rank and layout**: 0-D scalar through 16-D contiguous and non-contiguous strided views with nonnegative strides, empty tensors, and positive/negative `dim`. All tensors must reside on the same NPU device, and `output` must match `self` in both rank and shape. For rank $\ge 2$, `index` and `src` must match `self`'s rank; following PyTorch's 0-D/1-D promotion semantics, 0-D `self`/`output` may be paired with 0-D or 1-D `index`/`src` (and 1-D `self`/`output` with 0-D `index`/`src`, treating 0-D tensors as effective size 1). On promoted dimensions, $\forall d, \text{index.size}(d) \le \text{src.size}(d)$ and $\forall d \ne \text{dim}, \text{index.size}(d) \le \text{self.size}(d)$; first-order backward additionally requires `src` and `index` to share the same shape.
- **Special values and determinism**: IEEE NaN propagation and total ordering `-0.0 < +0.0`; forward outputs are bitwise deterministic independent of multi-core scheduling. First-order backward matches PyTorch 2.10 IEEE `NaN`/`Inf` propagation and `include_self=False` hit-mask zeroing; for FP16/BF16, backward retains `uint32` tie counts with FP32 division, matching PyTorch 2.10 within the exact integer representation range of each dtype ($\le 2{,}048$ ties for FP16 and $\le 256$ ties for BF16) while retaining higher FP32-divided precision beyond those bounds (such as FP16 2,049, BF16 257, and FP16 $\ge 65{,}520$ where PyTorch 2.10 overflows the FP16 count to `+Inf`/zero gradient). Per-axis tie count is bounded by `uint32` (since `self == output` contributes `1` to the tie count for both `include_self=True` and `include_self=False`, `index.size(dim) <= 2^32 - 2` is uniformly required; larger sizes return `ACL_SPARSE_STATUS_NOT_SUPPORTED`).
- **Workspace and async execution**: Zero HBM workspace for standard non-overlapping forward paths; kernels launch asynchronously on the stream bound to `handle` without implicit synchronization.

## First-Order Backward Compatibility with PyTorch 2.10

`aclSparseScatterReduceBackward_amax` and `aclSparseScatterReduceBackward_amin` use the same tie-sharing convention. For finite values with `include_self=false`, a position reached by `index` reduces only the corresponding `src` values in forward, excluding `self`. Backward sets `grad_self` to zero at that position. Its sharing denominator still counts `self == output` as one tie, together with every source entry mapped to that position and equal to `output`. Each matching source entry receives the upstream gradient divided by this denominator. Other source entries receive zero gradient. Positions reached by no index retain `self`, and their `grad_self` receives the full upstream gradient.

For example, with `self=[0]`, `src=[0]`, `index=[0]`, `include_self=false`, and upstream gradient `[3]`, both `amax` and `amin` return `grad_self=[0]` and `grad_src=[1.5]`. This follows PyTorch 2.10 compatibility behavior. Differentiating the forward mathematical function with `self` excluded would instead give `grad_src=[3]`, since there is only one source entry. Callers should account for this difference between the compatibility convention and that mathematical derivative.
