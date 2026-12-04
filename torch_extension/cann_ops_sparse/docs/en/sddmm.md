# SDDMM PyTorch interface

## Product support status

| Product | Architecture |
| --- | --- |
| Ascend 950PR&950DT products | arch35 |

Use PyTorch 2.7 or a later version and the matching torch_npu. For building and installation, follow the
[unified extension instructions](../../../README_en.md), and you can package this operator separately with
`bash build.sh --torch_extension --ops=sddmm`.

## Function description

This extension registers the `SparseCsrPrivateUse1` implementations of
`aten::sparse_sampled_addmm` and `aten::sparse_sampled_addmm.out` for
`torch.sparse.sampled_addmm`. The registration completes when you import `cann_ops_sparse`, and the operator wrapper is compiled with JIT at the first NPU
invocation; the underlying calls are `aclsparseSDDMMBufferSize`,
`aclsparseSDDMMPreprocess`, and `aclsparseSDDMM`.

For each stored position `(i, j)` of the CSR input, the output value is
`beta * input[i, j] + alpha * (mat1 @ mat2)[i, j]`, and the output keeps this sparse structure.
`torch_npu.sparse.sampled_addmm` is an entry to the same public PyTorch API.

## Function prototype

```python
torch.sparse.sampled_addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
torch_npu.sparse.sampled_addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
```

## Parameter description

| Parameter | Description |
| --- | --- |
| `input` | A non-hybrid CSR Tensor whose last two dimensions are `(M, N)`; all member Tensors are on the same NPU |
| `mat1` | A dense Tensor on the same device with the same dtype, whose last two dimensions are `(M, K)` |
| `mat2` | A dense Tensor on the same device with the same dtype, whose last two dimensions are `(K, N)` |
| `beta`, `alpha` | Python scalars, both `1` by default; complex64 inputs support complex scalars |
| `out` | An optional non-hybrid CSR Tensor on the same device with the same dtype, used to receive the result |

The value types support `float16`, `float32`, and `complex64`. The CSR row pointers and column indexes must have the same
`int32` or `int64` dtype and use zero-based indexing. After a range check, `int64` indexes are losslessly converted
to `int32`. `M`, `N`, `K`, and `nnz` do not exceed `INT32_MAX`, and the flattened batch count does not exceed 65535.

The batch prefixes of the dense Tensors on both sides must be the same; a two-dimensional CSR structure can be broadcast to this batch prefix,
while CSR inputs with batches must have the same prefix. Non-contiguous dense inputs are arranged into contiguous
Tensors on the current NPU, and conjugate/negative views are resolved before the device pointers are passed.

## Output

The operator returns a Tensor with the same dtype, device, and CSR layout as the input, and its shape is the dense batch prefix plus
`(M, N)`. If `out` is not specified, the row pointers, column indexes, and values each own independent storage.
If `out=input` and the shapes match, the operator updates the input values; a two-dimensional input cannot be expanded in place into
an output with batches through `out=input`. If `out` is specified, the operator returns that output object.

## Constraints

- The public PyTorch APIs accept CSR; BSR uses the underlying ACLSparse C API.
- CSR `bfloat16`, mixed dtypes, cross-device Tensors, and hybrid CSR are not supported.
- Empty batches, zero-dimension matrices, and zero `nnz` return the corresponding CSR results according to the input shape; if `K=0`, the operator still applies
  `beta`.
- Mismatches of layout, shape, device, and index type, as well as indexes that cannot be safely narrowed, report errors.
- The call executes on the current NPU stream. After the dense arrangement and index conversion are queued, the framework first submits the torch_npu queue,
  and then dispatches SDDMM on the same ACL stream; the Tensor storage is recorded to that stream to protect the asynchronous use of temporary memory.
  The first `int64` index range check needs to read the check result.
- The handle is cached by the device and stream of the common layer and used serially; the descriptors are created and released per call,
  and the common layer manages the workspace and records it to the current stream. Each call executes the complete three-stage SDDMM sequence.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse

device = "npu:0"
crow = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
col = torch.tensor([0, 1], dtype=torch.int32, device=device)
values = torch.tensor([1.0, 2.0], device=device)
pattern = torch.sparse_csr_tensor(crow, col, values, size=(2, 2), device=device)
x = torch.randn(2, 4, device=device)
y = torch.randn(4, 2, device=device)
result = torch.sparse.sampled_addmm(pattern, x, y, beta=0.5, alpha=2.0)
same_api_result = torch_npu.sparse.sampled_addmm(pattern, x, y)
torch.sparse.sampled_addmm(pattern, x, y, out=pattern)
```

The test entry is `test/sddmm/python/test_sddmm_torch_extension.py`. For the complete input and C API
constraints, see [SDDMM operator description](../../../../sparse/sddmm/README_en.md).
