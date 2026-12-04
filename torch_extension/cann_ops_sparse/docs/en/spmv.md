# spmv

## Product support status

| Product | Architecture directory | Supported |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT products</term> (Ascend 950PR products) | - | × |
| <term>Atlas A3 products</term> | `arch22` | √ |
| <term>Atlas A2 products</term> | `arch22` | √ |
| <term>Atlas 200I/500 A2 inference products</term> | - | × |
| <term>Atlas inference products</term> | - | × |
| <term>Atlas training products</term> | - | × |

The Torch interface itself is architecture-independent: the registration logic only calls the common `aclsparseSpMV*` interfaces, and which architecture implementation
handles the computation depends on the `SOC_VERSION` for which the `libops_sparse.so` loaded at runtime was built.

## Function description

The operator computes the product of a CSR sparse matrix and a dense vector:

```text
y = A @ vec
```

In this formula, `A` has the shape `M×N` (a CSR sparse matrix), `vec` has the shape `(N,)`, and the output has the shape `(M,)`.

| Layer | Name |
| :--- | :--- |
| public PyTorch API | `torch.mv` |
| ATen schema | `aten::mv(Tensor self, Tensor vec) -> Tensor` |
| Dispatch key | `SparseCsrPrivateUse1` |
| Underlying ACLSparse interface | `aclsparseCreateCsr` / `aclsparseCreateDnVec` / `aclsparseSpMVGetBufferSize` / `aclsparseSpMVPreprocess` / `aclsparseSpMV` / `aclsparseDestroySpMat` / `aclsparseDestroyDnVec` |
| `torch_npu.sparse` façade | None (`torch.mv` does not belong to the `torch_npu.sparse.*` namespace) |

The ATen semantics of `aten::mv` do not contain `alpha`/`beta`, and the adapter calls the underlying interface with fixed `alpha=1` and `beta=0`.
For scenarios that require the complete `y = alpha * op(A) * x + beta * y` (including transpose, indexBase 1, and
input/output dtype combinations), directly use the three-stage aclsparse C interfaces
(`aclsparseSpMVGetBufferSize` / `aclsparseSpMVPreprocess` / `aclsparseSpMV`).

## Function prototype

```python
torch.mv(input: Tensor, vec: Tensor) -> Tensor
```

## Parameter description

- `input` (IN): a CSR sparse matrix.
  - shape: `(M, N)`, which must be 2-dimensional; `M`, `N`, and `nnz` must all be `<= INT32_MAX`.
  - dtype: `torch.int8` / `torch.float16` / `torch.bfloat16` / `torch.float32` /
    `torch.int32` / `torch.complex64`.
  - layout: it must be `torch.sparse_csr`; other layouts throw a `RuntimeError`.
  - device: NPU (`PrivateUse1`).
  - Index dtype: both `int32` and `int64` are supported; the adapter narrows `int64` to `int32` on the device
    before passing it to ACLSparse (the ACLSparse side supports only `ACL_SPARSE_INDEX_32I`).
  - Index base: fixed to 0 (`ACL_SPARSE_INDEX_BASE_ZERO`).
  - Contiguity: the adapter uniformly applies `contiguous()` to `crow_indices` / `col_indices` / `values`,
    and callers do not need to guarantee it in advance.
  - Duplicate column coordinates within the same row are allowed, the duplicates are accumulated according to the mathematical semantics, and column indexes do not need to be ordered.
- `vec` (IN): a dense vector.
  - shape: `(N,)`, which must be 1-dimensional, and `vec.size(0) == input.size(1)`.
  - dtype: it must be exactly the same as the values dtype of `input`, and no implicit promotion is performed.
  - layout/device: `torch.strided` and the same NPU device as `input`;
    for non-contiguous inputs, the adapter uniformly applies `contiguous()`.

## Output

A single dense Tensor:

- shape: `(M,)`.
- dtype: when `input` is `torch.int8`, the output is `torch.int32` (exact INT32 accumulation),
  and for the other cases the output is the same as the values dtype of `input`.
- layout: `torch.strided`; the device is the same as that of `input`.
- It aliases newly allocated storage, does not share memory with any input, and does not modify any input.

## Constraints

**dtype**

- Only the 6 value dtypes listed in the preceding table are supported; other dtypes (such as `float64` and `int64`) throw
  a `RuntimeError`.
- The dtypes of `input` and `vec` must be the same.
- The output dtype of this path is fixedly mapped according to the preceding table (int8→int32, and the others unchanged); the other
  input/output dtype combinations (such as int8→float32 and float32→complex64) are not exposed through `torch.mv`
  and need to go through the aclsparse C interfaces.

**Layout and transpose**

- Only CSR × one-dimensional dense vectors are supported; CSC/COO or dense `input` is not handled by this registration.
- Only non-transpose (`op(A)=A`) is supported. Transpose/conjugate transpose is not exposed through `torch.mv`.

**Index type and scale**

- If any of `M`, `N`, or `nnz` exceeds `INT32_MAX`, the operator throws a `RuntimeError`.
- The ACLSparse side supports only `ACL_SPARSE_INDEX_32I`.

**Empty Tensors and boundary shapes**

- If `nnz == 0` or `N == 0`: the operator returns an all-zero vector (with `alpha=1, beta=0`, `A @ vec = 0`).
- If `M == 0`: the operator returns an empty vector with the shape `(0,)`.

**Exception types**

The input validation of the adapter uniformly throws a `RuntimeError` (`TORCH_CHECK`) and completes before any device memory
is requested; when ACLSparse returns a non-`SUCCESS` status, the adapter also throws a `RuntimeError`, and the message contains
`ACLSparse status` and the status code.

**Stream and synchronization**

- The adapter binds to the current NPU stream of PyTorch (`c10_npu::getCurrentNPUStream`),
  and supports non-default streams and non-default devices; all output/workspace tensors perform
  `recordStream`, so they can safely participate in the reuse of the caching allocator.
- At the start of a call, the adapter submits the work that is already queued in the torch_npu asynchronous task queue
  (`NPUStream::stream(true)`). This is **not** a device synchronization; it only ensures that the index narrowing performed internally by the adapter for
  ACLSparse is dispatched before the library reads the indexes; the execution path has no active synchronization.

**Compilation**

- PyTorch compiles the C++ wrapper with JIT at the **first NPU invocation** (ninja), and importing
  `cann_ops_sparse` itself does not trigger compilation. Linking requires `libops_sparse.so`: by default, the framework searches
  `$ASCEND_HOME_PATH/lib64`, and you can use `OPS_SPARSE_LIB_DIR` to point to the build artifact directory.

## Deterministic computation description

- In the non-transpose path (that is, the path taken by `torch.mv`), the non-zero elements of each row are accumulated in a fixed blocked reduction order,
  and repeated calls with the same input produce **bitwise identical** results.
- The INT32 computation path (int8/int32 outputs) performs exact integer accumulation, and the results are element-wise equal to the reference implementation.
- 16bit outputs (float16/bfloat16) are computed in FP32 and converted once at the end by using round-to-nearest
  (ties to even, RNE).
- The transpose path (exposed only through the aclsparse C interfaces) uses double-single deterministic accumulation or integer atomic addition,
  and is likewise bitwise reproducible.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing the package completes the ATen registration

device = "npu:0"

dense = torch.tensor([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]], device=device)
a = dense.to_sparse_csr()
vec = torch.tensor([1.0, 1.0, 1.0], device=device)

y = torch.mv(a, vec)
print(y)  # tensor([3., 7.], device='npu:0')
```
