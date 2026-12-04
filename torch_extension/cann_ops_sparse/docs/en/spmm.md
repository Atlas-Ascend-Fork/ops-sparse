# SpMM

## Product support status

| Product | Architecture directory | Supported |
| :--- | :---: | :---: |
| <term>Atlas A2 products</term> | `arch22` | √ |
| <term>Atlas A3 products</term> | `arch22` | √ |
| <term>Ascend 950PR&950DT products</term> | `arch35` | √ |

The build command for the Ascend 950PR&950DT products is `bash build.sh --ops=spmm --soc=ascend950`.

Build the Torch extension and `libops_sparse.so` from the source code of the same version, and the wheel package provides the header files.
During a source build, use `OPS_SPARSE_LIB_DIR` to point to the main library directory of this build, rebuild, and load the corresponding
JIT extension; restart the Python process after you switch the main library. The three-stage SpMM calls uniformly use
`ACL_SPARSE_SPMM_ALG_DEFAULT`, and the native library selects the execution path. You can find the loading path as the absolute path of
`libops_sparse.so` in `/proc/<pid>/maps` of the current process after the first SpMM
call.

## Function description

The operator multiplies a sparse CSR matrix by a dense matrix and accumulates the product into a dense matrix:

```text
out = beta * self + alpha * (mat1 @ mat2)
```

Exactly one of `mat1` / `mat2` is a sparse matrix, and the other is a dense matrix; the common routing normalizes the request
to a sparse CSR matrix of `m x k` multiplied by a dense matrix of `k x n`. `self` can be broadcast to `m x n`,
and `out` is a dense matrix of `m x n`.

| Layer | Name |
| :--- | :--- |
| public PyTorch API | `torch.mm` / `torch.addmm` / `torch.sparse.mm` / `torch.sparse.addmm` |
| ATen schema | The common matrix routing registers `mm` / `addmm` / `_sparse_addmm` and the out overload in a unified manner |
| Dispatch key | `SparseCsrPrivateUse1` / `SparsePrivateUse1` |
| Underlying ACLSparse interface | `aclsparseSpMMGetBufferSize` / `aclsparseSpMMPreprocess` / `aclsparseSpMM` |

The common matrix routing selects SpMM (sparse×dense) or SpGEMM (sparse×sparse) according to the input layout, and normalizes
SpMM requests to CSR×dense. The adapter converts the CSR triple into the `aclsparseCreateCsr`
descriptor, converts the dense inputs/outputs into dense descriptors, and dispatches them asynchronously in the
`GetBufferSize -> Preprocess -> SpMM` order by using the current NPU stream of the caller.
There is no CPU fallback and no device synchronization.

### About the registered ATen operators

The `ops/matmul/registration.py` exclusively registers the ATen schemas of the matrix multiplication family. The SpMM operator package
only declares the execution capability through `MATMUL_CAPABILITIES` and does not directly occupy any schema. The common routing selects
SpMM or SpGEMM according to the input layout, so the two operators can be packed into the same wheel, and
the sparse×dense calls of `torch.sparse.addmm` are no longer shadowed by the SpGEMM path.

## Function prototype

```python
torch.addmm(input: Tensor, mat1: Tensor, mat2: Tensor, *,
            beta: Number = 1, alpha: Number = 1, out: Tensor | None = None) -> Tensor

torch.sparse.addmm(input: Tensor, mat1: Tensor, mat2: Tensor, *,
                   beta: Number = 1, alpha: Number = 1) -> Tensor

torch.sparse.mm(mat1: Tensor, mat2: Tensor) -> Tensor
```

## Parameter description

- `input` (IN, which is `self` in the schema): a dense strided NPU Tensor whose dtype is the same as that of `mat1`,
  and whose shape can be broadcast to `m x n` (`()`, `(n,)`, `(1, n)`, `(m, 1)`, and `(m, n)` are all acceptable).
  If `beta = 0`, its values do not participate in the computation, and the `NaN`/`Inf` values in it do not seep into the result.
- `mat1` / `mat2` (IN): two-dimensional NPU Tensors, where exactly one uses a sparse COO/CSR/CSC layout,
  the other uses a dense strided layout, and the two have the same dtype. The common routing merges the COO duplicates and
  converts the matrix to CSR; after the framework validates that no overflow occurs, it narrows int64 CSR indexes to int32. The normalized `m`, `k`, and `nnz`
  must all be representable with signed int32.
- If the normalized dense multiplier is in compact row-major order, the adapter describes it in place with zero copy; other valid strides are materialized into
  contiguous copies.
- `beta` and `alpha` (IN): Python `int`/`float`/`bool`/`complex` scalars. For real dtypes, complex numbers with a non-zero imaginary part are not accepted;
  for complex64, the framework passes the scalars to the underlying interface as two fp32 values `{re, im}`.
- `out` (OUT): a dense NPU Tensor of `m x n` whose dtype is the same as that of `mat1`. It can alias `mat2` or
  `input`; for a non-contiguous output, the common provider writes back with a contiguous temporary result.

`mat1` / `mat2` / `input` / `out` must be on the same NPU device. No implicit dtype promotion is performed.

Supported dtype combinations (for the native interface constraints, see `sparse/spmm/README.md`):

| `mat1` / `mat2` / `out` dtype | Underlying computeType |
| :--- | :--- |
| `torch.float32` | `ACL_FLOAT` |
| `torch.float16` | `ACL_FLOAT` (fp32 accumulation) |
| `torch.bfloat16` | `ACL_FLOAT` (fp32 accumulation) |
| `torch.complex64` | `ACL_COMPLEX64` |

## Output

The operator returns a contiguous dense NPU Tensor of `m x n` whose dtype and device are the same as those of `mat1`. When you use `out=`,
the return value is `out` itself (satisfying the alias contract of `Tensor(a!)`). `mat1` and `mat2` remain unchanged,
unless the caller explicitly passes them as `out`.

## First-order backpropagation support

The common matrix routing of SpMM registers a first-order VJP, which supports `float16`, `bfloat16`, `float32`, and
`complex64`, and covers `mm`, `addmm`, `sparse.mm`, and
`sparse.addmm` with the sparse matrix on the left or right side. The backpropagation receives the original sparse layout and keeps the scalar
semantics of PyTorch according to the called ATen schema. Let the upstream gradient be `G`:

- `aten::_sparse_addmm` (that is, `torch.sparse.addmm`): `self` and the sparse matrix use the original
  `beta`/`alpha`, the dense matrix uses `conj(alpha)`, and the gradient of `self` is reduced back to the original broadcast shape.
- `aten::addmm` (that is, the ordinary `torch.addmm`): the matrix gradients use `conj(alpha)`, the gradient of
  `self` uses `conj(beta)`, and the gradient is likewise reduced back to the original broadcast shape.
- `aten::mm` / `torch.sparse.mm`: equivalent to `alpha = beta = 1` without `self`.

For `torch.sparse.addmm` and `torch.sparse.mm`, the gradient of the sparse matrix keeps the sparse layout and
storage pattern of the original input; for the ordinary `torch.addmm`, the gradient of a sparse input returns the complete matrix gradient according to the PyTorch semantics.
Index tensors do not participate in differentiation. The common autograd wrapper currently supports only first-order backpropagation, and does not support second-order backpropagation or autograd for
`out=`.

## Constraints

- `opA`/`opB` are fixed to non-transpose, and the index base is fixed to 0: neither `torch.sparse.addmm` nor the PyTorch
  `sparse_csr_tensor` exposes these two controls. Transpose and 1-based indexes can only be used through the raw C++
  `aclsparseSpMM` interface.
- If `mat1` is not a CSR layout, the dimensions are not 2, `mat1.size(1) != mat2.size(0)`, the dtypes are inconsistent,
  the `out` dtype does not match the input, the devices are inconsistent, or `m`/`k`/`nnz` exceeds int32, the operator throws a `RuntimeError`.
- If narrowing int64 CSR indexes to int32 overflows, the operator throws a `RuntimeError` and does not silently truncate.
- If any of `m`/`k`/`n` is 0, the operator returns a valid zero-length result whose values follow `out = beta * self` and does not start
  the main Kernel (the adapter handles the zero dimensions and empty products of the Ascend 950PR&950DT products).
- Both the functional form and the out overload enter the same SpMM provider through the common routing; the out overload
  returns the original object passed in by the caller.
- The normal path is asynchronous throughout and does not perform device synchronization. The common layer caches the handle by `device + stream`,
  and records the storage of the workspace and temporary Tensors to the same stream.
- Contiguous FP32/Complex64 inputs can use the dedicated output path of the corresponding architecture; other combinations use the in-place interface.
- The C++ wrapper is compiled with JIT at the first NPU invocation; importing `cann_ops_sparse` does not trigger compilation.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing the package assembles the common matrix routing and the SpMM capability

device = "npu:0"
crow = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)
col = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)
values = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32, device=device)
# mat1 = [[1, 0, 2], [0, -1, 0]]
mat1 = torch.sparse_csr_tensor(crow, col, values, size=(2, 3), device=device)
mat2 = torch.tensor([[1.0, -2.0], [0.5, 3.0], [-1.0, 4.0]], dtype=torch.float32, device=device)
bias = torch.full((2, 2), 0.125, dtype=torch.float32, device=device)

out = torch.addmm(bias, mat1, mat2, beta=-0.5, alpha=1.5)
print(out)  # [[-1.5625, 8.9375], [-0.8125, -4.5625]]
```
