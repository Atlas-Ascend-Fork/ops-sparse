# ScatterReduce (`amax` / `amin`)

## Overview

`aclSparseScatterReduce_amax` and `aclSparseScatterReduce_amin` perform maximum and minimum scatter reductions along axis `dim`, matching PyTorch 2.10 `torch.scatter_reduce(..., reduce="amax"|"amin")`. Generic N-D strided tensor descriptors and first-order backward device APIs are also exported.

For each valid coordinate $p$ of `index`, let output coordinate $q(p)$ satisfy $q(p)_{\text{dim}} = \text{index}[p]$ and $q(p)_d = p_d$ for $d \ne \text{dim}$. Let $S(q) = \{p \mid q(p) = q\}$ and $R \in \{\max, \min\}$:

- $S(q) = \emptyset$: $\text{output}[q] = \text{self}[q]$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{False}$: $\text{output}[q] = R_{p \in S(q)}(\text{src}[p])$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{True}$: $\text{output}[q] = R(\text{self}[q], R_{p \in S(q)}(\text{src}[p]))$

Exported APIs:

| API | Description |
| --- | --- |
| `aclSparseCreateTensorDescr` / `aclSparseCreateConstTensorDescr` / `aclSparseDestroyTensorDescr` | Lifecycle management for generic N-D strided tensor descriptors |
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

```cpp
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);
```

## Supported Data Types and Constraints

- **Value dtype**: `ACL_FLOAT` (FP32), `ACL_BF16` (BF16), `ACL_FLOAT16` (FP16), `ACL_DOUBLE` (FP64), `ACL_INT8`, `ACL_UINT8`, `ACL_INT16`, `ACL_INT32`, `ACL_INT64`, `ACL_BOOL`. Complex dtypes are rejected with `ACL_SPARSE_STATUS_NOT_SUPPORTED`.
- **Index dtype**: `ACL_INT64`, `ACL_INT32`.
- **Rank and layout**: 0-D scalar through 16-D contiguous and non-contiguous strided views, empty tensors, and positive/negative `dim`. All tensors must reside on the same NPU device, and `output` must match `self` in both rank and shape. For rank $\ge 2$, `index` and `src` must match `self`'s rank; following PyTorch's 0-D/1-D promotion semantics, 0-D `self`/`output` may be paired with 0-D or 1-D `index`/`src` (and 1-D `self`/`output` with 0-D `index`/`src`, treating 0-D tensors as effective size 1). On promoted dimensions, $\forall d, \text{index.size}(d) \le \text{src.size}(d)$ and $\forall d \ne \text{dim}, \text{index.size}(d) \le \text{self.size}(d)$; first-order backward additionally requires `src` and `index` to share the same shape.
- **Special values and determinism**: IEEE NaN propagation and total ordering `-0.0 < +0.0`; forward outputs are bitwise deterministic independent of multi-core scheduling. First-order backward matches PyTorch 2.10 IEEE `NaN`/`Inf` propagation and `include_self=False` hit-mask zeroing; for FP16/BF16, backward retains `uint32` tie counts with FP32 division, matching PyTorch 2.10 within the exact integer representation range of each dtype ($\le 2{,}048$ ties for FP16 and $\le 256$ ties for BF16) while retaining higher FP32-divided precision beyond those bounds (such as FP16 2,049, BF16 257, and FP16 $\ge 65{,}520$ where PyTorch 2.10 overflows the FP16 count to `+Inf`/zero gradient). Per-axis tie count is bounded by `uint32` (since `self == output` contributes `1` to the tie count for both `include_self=True` and `include_self=False`, `index.size(dim) <= 2^32 - 2` is uniformly required; larger sizes return `ACL_SPARSE_STATUS_NOT_SUPPORTED`).
- **Workspace and async execution**: Zero HBM workspace for standard non-overlapping forward paths; kernels launch asynchronously on the stream bound to `handle` without implicit synchronization.
