# spgemm

## Product support status

| Product | Architecture directory | Supported |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT products</term> (Ascend 950PR products) | `arch35` | √ |
| <term>Atlas A3 products</term> | `arch22` | √ |
| <term>Atlas A2 products</term> | `arch22` | √ |
| <term>Atlas 200I/500 A2 inference products</term> | - | × |
| <term>Atlas inference products</term> | - | × |
| <term>Atlas training products</term> | - | × |

The Torch interface itself is architecture-independent: the registration logic only calls the common `aclsparseSpGEMM*` interfaces, and which architecture implementation
handles the computation depends on the `SOC_VERSION` for which the `libops_sparse.so` loaded at runtime was built.

## Function description

The operator computes the product of two CSR sparse matrices and optionally accumulates a sparse matrix:

```text
C = beta * self + alpha * (mat1 @ mat2)
```

In this formula, `mat1` has the shape `M×K`, `mat2` has the shape `K×N`, and the output has the shape `M×N`. Multiple intermediate products that fall on
the same coordinate are merged; the column indexes of each row of the output CSR are strictly ascending and contain no duplicate coordinates; explicit zeros produced by numerical cancellation
are **retained** in the output structure (`nnz` counts this position).

| Layer | Name |
| :--- | :--- |
| public PyTorch API | `torch.sparse.mm` / `torch.sparse.addmm` |
| ATen schema | `aten::_sparse_addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor` |
| ATen schema | `aten::_sparse_sparse_matmul(Tensor self, Tensor other) -> Tensor` |
| Dispatch key | The common routing registers `SparseCsrPrivateUse1` / `SparsePrivateUse1` in a unified manner and selects the implementation according to layout and capability |
| Underlying ACLSparse interface | `aclsparseSpGEMMCreateDescr` / `aclsparseSpGEMMWorkEstimation` / `aclsparseSpGEMMCompute` / `aclsparseSpMatGetSize` / `aclsparseCsrSetPointers` / `aclsparseSpGEMMCopy` / `aclsparseSpGEMMDestroyDescr` |
| `torch_npu.sparse` façade | `torch_npu.sparse.mm` / `torch_npu.sparse.addmm` |

The common framework manages the ATen registration and the matrix multiplication façade in a unified manner, and the SpGEMM package only declares the execution capability.
The façade directly forwards the public PyTorch APIs with the same names and does not bypass the ATen dispatcher, so the two forms have exactly the same semantics.

PyTorch routes `torch.sparse.mm(csr, csr)` to `aten::_sparse_addmm` with `beta=0, alpha=1`;
PyTorch routes `torch.sparse.mm(coo, coo)` to `aten::_sparse_sparse_matmul`.

## Function prototype

```python
torch.sparse.mm(mat1: Tensor, mat2: Tensor) -> Tensor

torch.sparse.addmm(mat: Tensor, mat1: Tensor, mat2: Tensor, *,
                   beta: Number = 1, alpha: Number = 1) -> Tensor

torch_npu.sparse.mm(mat1: Tensor, mat2: Tensor) -> Tensor
torch_npu.sparse.addmm(mat: Tensor, mat1: Tensor, mat2: Tensor, *,
                       beta: Number = 1, alpha: Number = 1) -> Tensor
```

## Parameter description

- `mat1` (IN): the sparse matrix multiplied on the left.
  - shape: `(M, K)`, which must be 2-dimensional; `M`, `K`, and `nnz` must all be `<= INT32_MAX`.
  - dtype: `torch.float16` / `torch.bfloat16` / `torch.float32` / `torch.complex64`.
  - layout: `torch.sparse_csr` (the `_sparse_addmm` path) or `torch.sparse_coo`
    (the `_sparse_sparse_matmul` path, which is converted to CSR for the computation internally).
  - device: NPU (`PrivateUse1`).
  - Index dtype: both `int32` and `int64` are supported; the adapter narrows `int64` to `int32` on the device
    before passing it to ACLSparse (the ACLSparse side supports only `ACL_SPARSE_INDEX_32I`).
  - Contiguity: the adapter uniformly applies `contiguous()` to `crow_indices` / `col_indices` / `values`,
    and callers do not need to guarantee it in advance.
- `mat2` (IN): the sparse matrix multiplied on the right. It has the shape `(K, N)`, and the other constraints are the same as those of `mat1`;
  it must satisfy `mat1.size(1) == mat2.size(0)` and have the same dtype and device as `mat1`.
- `mat` / `self` (IN): the sparse matrix to accumulate, used only by `torch.sparse.addmm`.
  - **Validation is independent of the `beta` value**: as long as it is passed in, it must be CSR, have exactly the shape `(M, N)`,
    and have the same dtype and device as `mat1`; otherwise the operator throws a `RuntimeError`. This is consistent with the reference semantics of `aten::addmm`
    (on CPU, `beta=0` also validates `self`).
  - If `beta == 0`, the operator **does not read its data** and uses it only for validation (`torch.sparse.mm` is exactly this case,
    and PyTorch synthesizes an empty CSR whose shape is `(M, N)` and whose dtype/device match the inputs).
  - If `beta != 0`, the matrix is additionally bound to matC as C_in and takes effect from the WorkEstimation stage.
- `beta` (IN): the scaling factor of `self`, which is `1` by default. It can be a Python `int`/`float`/`bool`/`complex`.
- `alpha` (IN): the scaling factor of the product, which is `1` by default, with the same value range as `beta`.

The framework converts `beta` and `alpha` according to the output dtype, stores them temporarily on the host machine at one time, and passes them to
the WorkEstimation / Compute / Copy stages with the same address — ACLSparse compares the `beta` values read at each stage bitwise,
and returns `ACL_SPARSE_STATUS_INVALID_VALUE` if they are inconsistent.

## Output

A single Tensor:

- shape: `(M, N)`.
- dtype: the same as the input.
- layout: the operator returns `torch.sparse_csr` for a CSR input; for a COO input, it returns
  `torch.sparse_coo`, which is already coalesced (`is_coalesced()` is `True`).
- device: the same as the input.
- Index dtype: `torch.int32` (regardless of whether the input index is `int32` or `int64`).
- Alias/in-place behavior: the `crow_indices` / `col_indices` / `values` of the output are all newly allocated storage,
  which **does not share memory with `self`, `mat1`, or `mat2`**, and the operator does not modify any input. Even if
  `beta != 0` (in this case, `self` participates in the computation as C_in), the data of `self` remains unchanged.

## Constraints

**dtype**

- Only `float16` / `bfloat16` / `float32` / `complex64` are supported. Other dtypes (such as `float64` and
  integer types) throw a `RuntimeError`.
- The dtypes of the three inputs must be exactly the same, and no implicit promotion is performed; inconsistent dtypes throw a `RuntimeError`.
- Passing `beta`/`alpha` with a non-zero imaginary part for real dtypes throws a `RuntimeError`.

**layout**

- `mat1` and `mat2` must both be sparse (CSR or COO). Sparse × dense does not go through this operator,
  and the common framework selects the SpMM capability; if that capability is currently not provided, an explicit error is reported.
- Passing a strided (dense) Tensor throws a `RuntimeError`.

**transpose**

- Only `op(A)=A` and `op(B)=B` are supported. `ACL_SPARSE_OP_TRANSPOSE` / `CONJUGATE_TRANSPOSE`
  is not implemented, the adapter always passes `ACL_SPARSE_OP_NON_TRANSPOSE`, and no transpose entry is exposed.

**Index type and scale**

- If any of `rows`, `cols`, or `nnz` exceeds `INT32_MAX`, the operator throws a `RuntimeError` (corresponding to the ACLSparse
  `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`).
- The index base is fixed to 0 (`ACL_SPARSE_INDEX_BASE_ZERO`).

**Empty Tensors and boundary shapes**

- If `nnz == 0` (including all-empty rows and no matching products): the call returns normally, the output `nnz == 0`,
  and the `crow_indices` length is still `M+1` with all values 0.
- If `M == 0` or `N == 0`: the call returns an empty sparse Tensor of the corresponding shape normally.
- The minimum shape `(1, 1)`: the computation works normally.
- Positions whose values numerically cancel to 0 are **not pruned** and are retained as explicit zeros.

**Exception types**

The input validation of the adapter uniformly throws a `RuntimeError` (`TORCH_CHECK`) and completes before any device memory
is requested; when ACLSparse returns a non-`SUCCESS` status, the adapter also throws a `RuntimeError`, and the message contains
`ACLSparse status` and the status code.

**First-order backpropagation support**

| API | Input layout | Verified value dtype |
| :--- | :--- | :--- |
| `torch.mm` / `torch.sparse.mm` | CSR×CSR and COO×COO | float16, bfloat16, float32, and complex64 |
| `torch.addmm` / `torch.sparse.addmm` | CSR self and CSR×CSR | float16, bfloat16, float32, and complex64 |
| `torch_npu.sparse.mm/addmm` | The same as the corresponding `torch.sparse` APIs | The same as above |

The backpropagation computes the gradients of the inputs on both sides and of the accumulated term, and the indices are not differentiated; the gradient layout and sparse structure are handled according to the corresponding ATen
entries, and cannot be uniformly forced to the original input pattern. Dense or sparse upstream gradients and complex numbers are supported, and the values differentiation chain of the floating-point CSR/COO
constructors has also been verified; for complex64, the verified object is the gradient of the leaf nodes of the sparse Tensor.
A COO gradient can be an uncoalesced representation; for structure and value comparison, you can copy its components to the CPU and then coalesce them.
Shared inputs (such as `mm(A, A)`) and gradient accumulation over multiple backward passes have been verified. CSR gradient accumulation,
COO gradient structure projection, the `sparse_mask` of sparse sources, and the dense upstream
backpropagation of `torch.mm` are currently completed on the CPU and involve inter-device data copies. The latter preserves the native propagation of dense zeros and NaN/Inf;
for float16/bfloat16 sparse computations that the CPU does not support, the framework accumulates in float32 and converts back to the original dtype.
Currently, first-order backpropagation is supported; second-order backpropagation and autograd for `out=` are not supported.

The structure projection of the COO backpropagation depends on the native PyTorch `aten::_sparse_mask_projection`. If the running version lacks
this operator, the related backpropagation reports an explicit compatibility error; the structure semantics of `sparse_mask` are different, so it cannot serve as
an equivalent replacement. After you upgrade PyTorch, rerun the native gradient structure, layout, and value comparison tests.

**PyTorch 2.10 backpropagation rules and extension support**

The common routing saves the original ATen schema and executes the backpropagation separately for each entry, instead of treating all APIs as the same formula:

| Entry | Backpropagation rule |
| :--- | :--- |
| `torch.mm(COO, COO)` and `torch.mm(CSR, CSR)` / `aten::mm` | Returns the complete product gradient without projection to the input pattern; a dense upstream returns a dense gradient; a sparse upstream returns the complete sparse product; CSR inputs with a CSR upstream return CSR, and a COO upstream returns COO |
| `torch.sparse.mm(COO, COO)` / `aten::_sparse_sparse_matmul` | Handles the sparse structure and duplicate coordinates with the branch of the native `sparse_mask_like_grad(..., false)` |
| `torch.addmm` / `aten::addmm` | Scales the upstream with self directly, keeps its layout and coordinates, and uses `conj(beta)`; both sides return the complete product gradient without projection to the input pattern and use `conj(alpha)`; a dense upstream keeps explicit zeros and returns a dense gradient; CSR inputs with a CSR upstream return CSR, and a COO upstream returns COO |
| `torch.sparse.addmm` / `aten::_sparse_addmm` | Follows the native rules of this schema: self scales the upstream directly, keeps its layout and coordinates, and uses beta; mat1 uses alpha, and mat2 uses `conj(alpha)` |

When alpha/beta are zero, the framework still performs the corresponding native computation and then scales, preserves `NaN * 0`, and does not directly return a zero gradient.
The preceding COO rules have been compared in structure, layout, and value with the native CPU APIs of local PyTorch 2.10; for dense upstreams,
the coverage also includes the propagation of zeros and NaN/Inf in sparse operands.

Additional support includes the CSR×CSR first-order backpropagation, dense upstreams that the native sparse multiplication does not accept, and some dtype /
upstream layout combinations. The CSR matrix gradient of `aten::_sparse_addmm` keeps the input
CSR pattern; the matrix gradients of `aten::mm` / `aten::addmm` and the self gradients of all entries are not pruned to the input pattern.
These extensions do not mean that PyTorch 2.10 natively supports the same input domain. The self of SpGEMM addmm still requires a CSR with the same shape, and the broadcast domain of native SpMM is not extended.

The local CPU build lacks MKL and cannot run the native CSR×CSR forward; the regression of the related registration callbacks
uses the native COO inputs of the same `aten::mm` and the COO×dense inputs of the native addmm as references.
The CSR cases of the actual NPU public entries are listed separately in the end-to-end tests.

The comparison basis is the
[derivatives.yaml](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml)
and [FunctionsManual.cpp](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp) of PyTorch v2.10.0.
The matrix gradient layout for a CSR upstream is based on
the `_sparse_csr_mm` in
[SparseCsrTensorMath.cpp](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/sparse/SparseCsrTensorMath.cpp):
the products with CSR/CSC on both sides return CSR, and the layout is restored after the internal COO computation completes.

The local verification environment is CANN 9.1.0, torch 2.10.0, and torch_npu 2.10.0, and uses the arch22 operator library that matches the repository header files.

**Stream and synchronization**

- The adapter binds to the current NPU stream of PyTorch (`c10_npu::getCurrentNPUStream`),
  and supports non-default streams and non-default devices; all output/workspace tensors perform
  `recordStream`, so they can safely participate in the reuse of the caching allocator.
- The adapter only submits the torch_npu queue and does not actively wait for the device. The arch22 CSR validation uses
  `aclrtMemcpyAsync` to queue the index copy to the handle stream and waits for the copy to complete before the CPU validation,
  which ensures that the index conversion and reading are ordered; A/B share one wait, and the accumulated term with non-zero beta is validated separately.
- **The execution path of this operator contains inherent blocking synchronization**: SpGEMM is a two-pass algorithm, and the host machine needs to read back
  the intermediate statistics to continue —
  - `sparse/spgemm/arch22/spgemm_host.cpp:455`: reads back `rowProducts` to perform row bin packing;
  - `sparse/spgemm/arch22/spgemm_host.cpp:581`: reads back `nnz(C)` to determine the output scale;
  - the execution stage of `aclsparseSpGEMMWorkEstimation` waits for the stream-ordered D2H copy of the CSR indexes to complete and then performs the structure validation.

  This comes from the algorithm nature that "the output `nnz` is unknown before the computation", and the adapter cannot eliminate it.
  Therefore, this operator **does not satisfy** the general requirement of "no active synchronization in the execution path". Callers should expect
  synchronization points of `torch.sparse.mm` / `torch.sparse.addmm` at the NPU sparse multiplication.

**Compilation**

- PyTorch compiles the C++ wrapper with JIT at the **first NPU invocation** (ninja), and importing
  `cann_ops_sparse` itself does not trigger compilation. Linking requires `libops_sparse.so`: by default, the framework searches
  `$ASCEND_HOME_PATH/lib64`, and you can use `OPS_SPARSE_LIB_DIR` to point to the build artifact directory.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing the package completes the ATen registration

device = "npu:0"

dense_a = torch.tensor([[1.0, 2.0], [0.0, 3.0]], device=device)
a = dense_a.to_sparse_csr()

# 1) Standard PyTorch API: sparse × sparse
c = torch.sparse.mm(a, a)
print(c.layout, c.crow_indices(), c.col_indices(), c.values())

# 2) With accumulation and scaling: C = 2 * b + 3 * (a @ a)
b = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device).to_sparse_csr()
c = torch.sparse.addmm(b, a, a, beta=2.0, alpha=3.0)
print(c.to_dense())

# 3) COO layout
a_coo = a.to_sparse(layout=torch.sparse_coo)
c_coo = torch.sparse.mm(a_coo, a_coo)
print(c_coo.layout, c_coo.is_coalesced(), c_coo.indices(), c_coo.values())

# 4) torch_npu.sparse façade (equivalent to 1) and 2))
c = torch_npu.sparse.mm(a, a)
c = torch_npu.sparse.addmm(b, a, a, beta=2.0, alpha=3.0)
```
