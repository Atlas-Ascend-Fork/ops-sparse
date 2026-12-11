# spgeam

## Product Support Status

| Product | Architecture Directory | Supported |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT products</term> (Ascend 950PR products) | `arch35` | √ |
| <term>Atlas A3 products</term> | - | × |
| <term>Atlas A2 products</term> | - | × |
| <term>Atlas 200I/500 A2 inference products</term> | - | × |
| <term>Atlas inference products</term> | - | × |
| <term>Atlas training products</term> | - | × |

## Function Description

Computes the weighted sum of two 2D CSR sparse matrices:

```text
C = self + alpha * other
```

Both `self` and `other` have shape `(M, N)`. Output CSR rows contain strictly ascending column indices without duplicates; overlapping coordinates are summed with weights, and explicit zeros or canceled positions are retained in the output structure. When `alpha` narrows to zero in the operand dtype, the narrowed zero scales `other.values()` on-device and merges with an active unit coefficient, preserving `other` coordinates and IEEE semantics required by PyTorch.

| Layer | Name |
| :--- | :--- |
| public PyTorch API | `torch.add` / `Tensor.add_` |
| ATen schema | `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` |
| ATen schema | `aten::add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)` |
| ATen schema | `aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)` |
| Dispatch key | `SparseCsrPrivateUse1` |
| Underlying ACLSparse interface | `aclsparseSpGEAM_createDescr` / `aclsparseSpGEAM_bufferSize` / `aclsparseSpGEAM_nnz` / `aclsparseSpMatGetSize` / `aclsparseCsrSetPointers` / `aclsparseSpGEAM` / `aclsparseSpGEAM_destroyDescr` |
| `torch_npu.sparse` facade | None (invoke `torch.add` / `Tensor.add_` directly) |

Importing `cann_ops_sparse` completes registration automatically without triggering JIT compilation; `register_aten_spgeam()` remains idempotent. In multi-operator wheels containing matmul providers (SpMM/SpGEMM), shared routing dispatches only same-device 2D CSR FP32/COMPLEX64 NPU tensors (and non-aliased `out` for `add.out`) to SpGEAM, preserving the common fallback for FP16/BF16/FP64/COMPLEX128, CSC/BSR, and aliased `out`.

## Function Prototype

```python
torch.add(input: Tensor, other: Tensor, *, alpha: Number = 1, out: Optional[Tensor] = None) -> Tensor

Tensor.add_(other: Tensor, *, alpha: Number = 1) -> Tensor
```

## Parameter Description

- `input` / `self` (IN): first CSR sparse matrix.
  - shape: `(M, N)`, must be 2-dimensional.
  - dtype: `torch.float32` or `torch.complex64`.
  - layout: `torch.sparse_csr`.
  - device: NPU (`PrivateUse1`).
  - index dtype: `torch.int32` or `torch.int64`, matching between `crow_indices` and `col_indices`.
  - contiguity: `crow_indices`, `col_indices`, and `values` must be contiguous on the same NPU device.
- `other` (IN): second CSR sparse matrix with the same shape, dtype, index dtype, layout, and device as `input`.
- `alpha` (IN): host scalar multiplier for `other`, defaulting to `1`. For `torch.float32`, complex scalars with non-zero imaginary part raise an error.
- `out` (OUT, optional): output CSR sparse matrix, used only by `torch.add(..., out=out)`. Must share the input device, dtype, and index dtype and must not alias any input storage (in multi-operator wheels, aliased `out` falls back to `sparse_add_out`).

## Output

A single `torch.sparse_csr` Tensor:

- shape: `(M, N)`.
- dtype and index dtype: match the inputs.
- device: matches the inputs.
- aliasing/in-place behavior: `add.Tensor` returns newly allocated CSR arrays; `add.out` binds the newly computed arrays into `out` and returns `out`; `add_.Tensor` computes the full union first, binds the new arrays back into `self`, and returns `self`.

## Constraints

**dtype and layout**

- SpGEAM supports only 2D `torch.sparse_csr` tensors with `torch.float32` or `torch.complex64`. In single-operator wheels, unsupported dtypes, layouts, or aliased `out` raise `RuntimeError`; in multi-operator wheels, `add.out` and `add_.Tensor` preserve `sparse_add_out`/`sparse_add_inplace` for FP16/BF16/FP64/COMPLEX128, CSC/BSR, and aliased `out`.

**Autograd**

- FP32 `add.Tensor` reuses ATen's generated first-order `AddBackward` formula, supported on NPU by CSR/COO index conversion and compressed index validation helpers.
- When grad mode is enabled, `torch.add(..., out=...)` and `torch.complex64` autograd are unsupported and raise explicit errors.

**Stream, handle, and synchronization**

- The ATen path reuses per-`device + stream` ACLSparse handles via `AclSparseHandleCache` and releases them cleanly at exit via `release_cached_handles`; workspace and input/output storages are recorded on the active NPU stream with `AclSparseWorkspace` and `RecordTensors`.
- `aclsparseSpGEAM_nnz` performs an inherent stream synchronization to read back the unknown `nnzC`; the subsequent `aclsparseSpGEAM` compute call is enqueued asynchronously without a redundant post-compute synchronization.

**Compilation**

- The C++ wrapper is JIT-compiled by PyTorch on the first NPU call; importing `cann_ops_sparse` does not trigger compilation. Set `OPS_SPARSE_LIB_DIR` to point to the directory containing `libops_sparse.so`.

## Invocation Example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing completes ATen registration

device = "npu:0"

a = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device).to_sparse_csr()
b = torch.tensor([[0.0, 3.0], [4.0, 0.0]], device=device).to_sparse_csr()

# 1) Out-of-place addition
c = torch.add(a, b, alpha=2.0)
print(c.to_dense())

# 2) Out overload
out = torch.sparse_csr_tensor(
    torch.tensor([0, 0, 0], dtype=a.crow_indices().dtype, device=device),
    torch.empty(0, dtype=a.col_indices().dtype, device=device),
    torch.empty(0, dtype=a.dtype, device=device),
    size=a.shape,
)
torch.add(a, b, alpha=2.0, out=out)

# 3) In-place addition
a.add_(b, alpha=2.0)
```
