# Axpyi Operator

## Overview

`aclsparseAxpyi` scales a sparse vector `X` by `alpha` and accumulates it into a dense vector `Y` at the positions given by its indices, updating `Y` in place:

```text
Y[X.indices[i]] = alpha * X.values[i] + Y[X.indices[i]],  i ∈ [0, X.nnz)
```

The interface is a Generic API (descriptor mode), aligned with cuSPARSE `cusparseAxpyi` and Sparse BLAS Level-1 `cblas_?axpyi`. Typical uses are residual / search-direction updates in CG, BiCGStab and GMRES solvers and sparse-embedding in-place updates.

Key semantics:

- **idxBase**: when `X.idxBase = ACL_SPARSE_INDEX_BASE_ONE`, indices are 1-based and internally decremented; the `idxBase` argument of `aclsparseAxpyi` must match `X.idxBase`, otherwise an invalid-value error is returned.
- **Ordering / uniqueness**: indices may be unsorted. They must be distinct; duplicate indices are undefined behaviour (same as cuSPARSE).
- **Out-of-range indices**: not checked at runtime (the host cannot read device memory). Callers guarantee `indices[i] - idxBase ∈ [0, Y.nums)`.
- **Precision**: accumulation is performed in FP32 and rounded once at the end. FP32 destinations (including the mixed 2-byte x → FP32 accumulation path) scale the tile in vector registers, expand each value into a 32B slot and add through MTE3 atomics; same-dtype FP16/BF16 destinations read the old value, add in FP32 and round once.
- **alpha = 0**: return success without launching a kernel; `Y` stays bit-exact (no `-0.0 + 0.0` sign flip). This follows the task-book contract that the output is bit-identical to `y`, which is a documented deviation from strict IEEE elementwise semantics (`y + 0 * x`, where cuSPARSE propagates NaN when `X.values` contains NaN/Inf): non-finite `X.values` are not propagated and `Y` is returned bit-exact; the `degenerate/alpha_zero_nonfinite` case pins this behaviour.
- **nnz = 0**: return success without launching a kernel; `Y` stays bit-exact.
- **alpha pointer mode**: `alpha` is read as a host pointer; only `ACL_SPARSE_POINTER_MODE_HOST` is supported. A handle set to DEVICE pointer mode returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`.
- **stream precondition**: the handle must have a non-null stream bound via `aclsparseSetStream`, otherwise `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.

## Interface

### aclsparseAxpyi

#### Product support

- Ascend 950PR&950DT series (arch35): supported
- Atlas A3 series (arch22): supported
- Atlas A2 series (arch22): supported

#### Prototype

```cpp
aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t handle, const void* alpha,
                                 aclsparseConstSpVecDescr_t vecX, aclsparseDnVecDescr_t vecY,
                                 aclsparseIndexBase_t idxBase)
```

#### Parameters

| Name | In/Out | Type | Description | Memory |
| --- | --- | --- | --- | --- |
| handle | IN | aclsparseHandle_t | Library context with a bound stream (`aclsparseSetStream`) | Host |
| alpha | IN | const void* | Scalar multiplier; element type equals `vecX.valueType` (FP32 in the mixed accumulation path) | Host |
| vecX | IN | aclsparseConstSpVecDescr_t | Sparse vector descriptor (`size`, `nnz`, `indices`, `values`, `idxType`, `idxBase`, `valueType`), read-only | Host(descr) / Device(data) |
| vecY | IN/OUT | aclsparseDnVecDescr_t | Dense vector descriptor; `values` is accumulated in place. `valueType` equals `vecX.valueType`, or `ACL_FLOAT` for the mixed path; `stride` must be 1 | Host(descr) / Device(data) |
| idxBase | IN | aclsparseIndexBase_t | Index base, must match `vecX.idxBase` (ZERO / ONE) | Host |

#### Supported dtypes

| Value type | aclDataType | Notes |
| --- | --- | --- |
| FP32 | ACL_FLOAT | Also accepted as `vecY` type for the mixed accumulation path |
| FP16 | ACL_FLOAT16 | Supported directly by the kernel |
| BF16 | ACL_BF16 | Supported directly by the kernel |

| Index type | aclsparseIndexType_t |
| --- | --- |
| I32 | ACL_SPARSE_INDEX_32I |
| I64 | ACL_SPARSE_INDEX_64I |

#### Constraints

- `handle` must not be null (`HANDLE_IS_NULLPTR`); `alpha`, `vecX`, `vecY` must not be null (`INVALID_VALUE`). `vecX` / `vecY` must carry a valid SpVec / DnVec descriptor signature; a wrong-type or corrupted descriptor returns `INVALID_VALUE`.
- Value type must be FP32 / FP16 / BF16; index type must be I32 / I64.
- `vecX.valueType == vecY.valueType`, or the mixed accumulation path `vecX.valueType ∈ {FP16, BF16}` with `vecY.valueType == ACL_FLOAT`; other mismatches return `NOT_SUPPORTED`.
- The handle pointer mode must be `ACL_SPARSE_POINTER_MODE_HOST`; DEVICE mode returns `NOT_SUPPORTED`.
- `0 <= vecX.nnz <= vecX.size <= vecY.nums`, `vecY.stride == 1`, `idxBase` in {ZERO, ONE} and equal to `vecX.idxBase`.
- `nnz == 0` or `alpha == 0` returns success without launching a kernel; for `alpha == 0` this keeps `Y` bit-exact and does not propagate NaN/Inf from `X.values` (documented deviation from strict IEEE `y + 0 * x`).
- Indices must be valid and distinct; no runtime D2H validation.
- No workspace or preprocessing is required. Execution is asynchronous on the handle stream.

#### Return values

| Value | Meaning |
| --- | --- |
| ACL_SPARSE_STATUS_SUCCESS | Success (including `nnz == 0` / `alpha == 0` fast paths) |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | `handle` is null |
| ACL_SPARSE_STATUS_INVALID_VALUE | Null pointers, wrong-type or corrupted descriptor (signature mismatch), mismatched base, size overflow, unbound stream |
| ACL_SPARSE_STATUS_NOT_SUPPORTED | Unsupported dtype / index type / dtype combination / stride |
| ACL_SPARSE_STATUS_INTERNAL_ERROR | Device query failure |
| ACL_SPARSE_STATUS_EXECUTION_FAILED | Kernel enqueue failure |

#### Sparse formats

- Sparse vector: `aclsparseConstSpVecDescr_t` (1-D COO semantics, `nnz <= size`).
- Dense vector: `aclsparseDnVecDescr_t`, 1-D with `stride == 1`.

#### Implementation notes

- **arch22**: vector tiles of 1024 entries. FP32 destinations (including mixed 2-byte x → FP32 y): MTE2 load, `Cast` in UB for 2-byte values, one `Muls`, `Brcb` expansion into 32B slots, MTE3 `SetAtomicAdd` scatter (one DMA per entry, single FP32 rounding). The same-dtype FP16/BF16 destination path (used by both the C API and the PyTorch façade) uses read-modify-write with an FP32 add and one rounding, with no full-vector casts. Grid quota is 32 entries per core.
- **arch35**: SIMT kernel (`__simt_vf__` via `asc_vf_call`, 256 threads per block, grid-stride loop) with `asc_ldcg` loads for indices, values and destinations, 64-bit offsets and bit-level 2-byte conversions; no atomics are needed because indices are distinct.

## PyTorch layer

`sparse/axpyi/torch_extension` registers `torch_npu.sparse.aclsparse_axpyi`:

```python
def aclsparse_axpyi(alpha: float, x_val: torch.Tensor, x_ind: torch.Tensor, y: torch.Tensor) -> torch.Tensor
```

- Returns a new tensor and never modifies the caller's `y`; non-contiguous inputs are made contiguous.
- `alpha == 0` / `nnz == 0` return a contiguous copy of `y` with no kernel launch (NaN/Inf in `x_val` are not propagated; see the `alpha = 0` deviation note above).
- Every dtype runs in a single launch with O(nnz) work: arch35 through the SIMT kernel; on arch22 FP32 uses the atomic path and FP16/BF16 use the same-dtype in-place read-modify-write path (FP32 add, one final rounding), with no full-vector up/down casts.
- Index range is validated once per tensor version and cached; out-of-range indices raise `RuntimeError`.
- Forward-only; inputs with `requires_grad=True` are rejected (call `.detach()` on them or pass tensors with `requires_grad=False`; `torch.no_grad()` does not clear an existing `requires_grad`).

## Benchmark reference

Task-book §6 requires every test point ≥ 0.15× (A2/A3) and ≥ 0.35× (A5) of the RTX 5880 baseline, compared per dtype. Final acceptance run (CANN 9.1.0): 24/24 points pass on both Ascend 910B4 (geomean 0.245×) and Ascend 950DT_9582 (geomean 0.658×), with 200/200 ATK accuracy cases passing on each platform.
