<!-- Operator interface documentation: index_copy_ (aclsparseScatter) -->

# index_copy_

## Product support status

| Product | Support |
| --- | --- |
| Atlas A3 products | Supported |
| Atlas A2 products | Supported |

## Function description

- **PyTorch public API**: `Tensor.index_copy_(0, index, source)`
- **ATen schema**: `aten::index_copy_(Tensor(a!) self, int dim, Tensor index, Tensor source) -> Tensor(a!)`
- **Underlying ACLSparse interface**: `aclsparseScatter(handle, vecX, vecY)`
- **Computation semantics**: the operator writes the source values in place into self according to the sparse vector indexes:

$$Y[index_i] = source_i,\quad i \in [0, nnz)$$

In this formula, `self` is the dense input/output vector (DnVec semantics), and `index`/`source` form the sparse input vector (SpVec semantics with separate storage).
Duplicate indexes follow the PyTorch `index_copy_` semantics and are non-deterministic with last-write-wins; if no duplicate index exists, the result is bitwise identical to the CPU reference.

## Function prototype

```python
Tensor.index_copy_(dim, index, source) -> Tensor
```

## Parameter description

| Parameter | Description |
| --- | --- |
| self | Input and output (written in place): a one-dimensional contiguous dense NPU tensor (`dim == 0`, one-dimensional, contiguous layout); the dtype must be the same as that of source |
| dim | Only `0` is supported |
| index | Target position indexes: a one-dimensional contiguous NPU `int32` tensor; the values must be in `[0, self.numel())`; the number of elements must match that of source |
| source | Values to write: a one-dimensional contiguous NPU tensor; the dtype ∈ {int8, float16, bfloat16, float32, complex64} and must be the same as that of self |

The three tensors must be on the same NPU device; the memory of index/source and self must not overlap.

## Output

- The operator modifies `self` in place and returns `self` (an aliased return with no new allocation).
- If no duplicate index exists, the output is bitwise identical to the CPU reference; if `nnz=0`, the call returns success and does not modify `self`.

## Constraints

- Only the one-dimensional dense vector scenario with `dim == 0` is supported; unsupported combinations report an explicit error, and no CPU fallback exists.
- index supports only int32 (the aclsparse I32 contract); int64 indexes definitely report an error, and no implicit conversion is performed.
- An out-of-bounds index returns a definite error (aligned with the PyTorch `index_copy_` semantics, without relying on the device-side asynchronous error protocol).
- The result is non-deterministic for duplicate indexes (last-write-wins); it is recommended that you use indexes without duplicates for performance cases and accuracy comparison.
- Scale upper bound: neither `nnz` nor `self.numel()` exceeds `INT32_MAX`.
- The underlying aclsparse handle is cached by `device + stream` and serializes calls; the first call triggers JIT compilation, which is not counted in steady-state performance.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing the package registers the NPU implementation of aten::index_copy_

device = "npu:0"
y = torch.randn(128256, dtype=torch.float32).to(device)
idx = torch.randperm(128256)[:8192].to(torch.int32).to(device)
src = torch.randn(8192, dtype=torch.float32).to(device)

y.index_copy_(0, idx, src)  # NPU path → aclsparseScatter
torch.npu.synchronize()
```
