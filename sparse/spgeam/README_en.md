# Ascend 950 CSR SpGEAM

The Generic API computes `C = alpha * A + beta * B`. Matrices A, B, and C share the same shape, and each input row uses strictly ascending column indices with no duplicates. Supported inputs are non-transposed contiguous CSR matrices with matching FLOAT32 or COMPLEX64 values, uniform INT32 or INT64 indices, and 0-based or 1-based indexing. Both DEFAULT and ALG1 execute deterministic row-wise merging. COMPLEX64 stores float32 real and imaginary parts consecutively in memory. An exact zero coefficient excludes that input from both structure and value computation (NaN/Inf in the inactive input are not propagated). Explicit zeros and canceled coordinates from active inputs are retained in C.

## Product Support

| Product | Architecture Directory | Supported |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT products</term> (Ascend 950PR products) | `arch35` | √ |
| <term>Atlas A3 products</term> | - | × |
| <term>Atlas A2 products</term> | - | × |

## C API Usage

1. Create A, B, and C with `aclsparseCreateCsr`. Input row offsets have length `m + 1`, and non-empty inputs must provide column and value arrays. Matrix C may start with `nnz = 0` and bind its arrays later.
2. Call `aclsparseSpGEAM_createDescr` and `aclsparseSpGEAM_bufferSize`, then allocate a 128-byte-aligned device workspace of the returned byte size. `aclsparseSpGEAM_createDescr` checks only that the output pointer is non-null and does not read an uninitialized `*descr`. Scalars `alpha` and `beta` are always on the host. Matrices and workspace must reside on the same device.
3. Bind an independent `m + 1`-element row-offset array to C, then call `aclsparseSpGEAM_nnz`. It counts per-row union widths, scans group prefixes and totals, and writes base-adjusted global row offsets. It synchronizes the handle stream, copies back one 64-bit total, checks index overflow, and updates C metadata. Query `nnzC` via `aclsparseSpMatGetSize`. Empty results (including `m = 0, n = 0`) still populate all row offsets.
4. Allocate output column and value buffers of length `nnzC`, bind them with `aclsparseCsrSetPointers` while keeping the same row pointer and its contents, and call `aclsparseSpGEAM` to write sorted columns and values. Compute is enqueued asynchronously on the same stream. Release the workspace, matrix buffers, matrix descriptors, and the plan descriptor via `aclsparseSpGEAM_destroyDescr` after stream completion.

The workspace size is `8 * (m + groups + 1)` bytes, where `rows_per_group = 128` (`groups = 1`) when `m <= 128`, and `rows_per_group = 32` with `groups = min(128, ceil(m / 32))` when `m > 128`. The plan holds only host metadata and owns no device memory. Each device thread or warp owns disjoint rows or output slots without atomic value accumulation or dense intermediates.

A null handle returns `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`. Invalid shapes, phase order, output aliasing, misaligned workspace, or invalid algorithms return `ACL_SPARSE_STATUS_INVALID_VALUE`. Transpose operations, non-CSR formats, mixed types, strided arrays, or device scalars return `ACL_SPARSE_STATUS_NOT_SUPPORTED`. Index or byte-size overflow returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`. Buffer capacity, input index validity, and array lifetimes are guaranteed by the caller.

A plan may repeat `nnz` or compute under the same contract. The signature captures the handle, stream epoch, input descriptors and structure generations, dimensions, value/index types, base, algorithm, and scalar zero categories. Modifying row or column contents in place requires re-querying and re-running `nnz`. Do not concurrently mutate a plan or overwrite active output storage from another stream.

## Build and Test

In an Ascend 950 environment with CANN 9.x sourced, run the following commands from the repository root. The build script selects `arch35` and `dav-3510` from the SoC prefix. See [SpGEAM Test Guide](../../test/spgeam/README_en.md) for additional test details.

```bash
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --soc=ascend950 --ops=spgeam --run --device=0
```

GTest uses the public C API and covers both value types, both index types, both index bases, all four scalar-activity combinations, zero-coefficient NaN/Inf isolation, cancellation and explicit zeros, `m = 0, n = 0` empty matrices, multi-group scan boundaries, unbound outputs, invalid phases, workspace guard bytes, and descriptor lifecycle.

## ATen Integration

Build and install the `cann_ops_sparse` wheel from the repository root; `OpBuilder` JIT-compiles the C++ wrapper lazily on the first NPU call. Importing `cann_ops_sparse` completes registration automatically without triggering JIT compilation. For full interface specifications, see [Torch Extension SpGEAM Documentation](../../torch_extension/cann_ops_sparse/docs/en/spgeam.md).

```bash
bash build.sh --torch_extension --ops=spgeam
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_sparse-*.whl
export OPS_SPARSE_LIB_DIR="$PWD/build_out/lib64"
```

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing completes ATen registration without triggering JIT compilation

C = torch.add(A, B, alpha=gamma)
torch.add(A, B, alpha=gamma, out=out)
A.add_(B, alpha=gamma)
```

Registration uses the `SparseCsrPrivateUse1` backend via `torch.library` for `aten::add.Tensor`, `aten::add.out`, and `aten::add_.Tensor`; `register_aten_spgeam()` remains idempotent and does not trigger JIT compilation. In multi-operator wheels containing matmul providers (SpMM/SpGEMM), shared routing dispatches only same-device 2D CSR FP32/COMPLEX64 NPU tensors (and non-aliased `out` for `add.out`) to SpGEAM, preserving `sparse_add_out`/`sparse_add_inplace` for FP16/BF16/FP64/COMPLEX128, CSC/BSR, and aliased `out` while eliminating the CPU fallback for valid CSR FP32/COMPLEX64 `add_.Tensor`.

The ATen path reuses per-`device + stream` cached handles from `AclSparseHandleCache` (released cleanly via `release_cached_handles` at process exit) and tracks device buffer lifetimes with `AclSparseWorkspace` and `RecordTensors`. `aclsparseSpGEAM_nnz` synchronizes to read back `nnzC`, while `aclsparseSpGEAM` enqueues compute asynchronously without a redundant post-compute synchronization. When `alpha` narrows to zero in the operand dtype, the narrowed zero scales B values on-device and merges with an active unit coefficient, preserving PyTorch's B-side coordinates and IEEE semantics.
