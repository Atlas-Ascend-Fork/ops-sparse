<!-- Operator API documentation: scatter_reduce (aclSparseScatterReduce_amax / aclSparseScatterReduce_amin) -->

# scatter_reduce (amax / amin)

## Product Support Status

| Product | Supported |
| --- | --- |
| Ascend 950PR&950DT products | Yes |

## Function Description

- **PyTorch public APIs**: `torch.scatter_reduce`, `Tensor.scatter_reduce`, `Tensor.scatter_reduce_`
- **ATen schemas**:
  - `aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor`
  - `aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)`
  - `aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor(a!)`
- **Underlying ACLSparse APIs**: `aclSparseScatterReduce_amax`, `aclSparseScatterReduce_amin`, `aclSparseScatterReduceBackward_amax`, `aclSparseScatterReduceBackward_amin`

## Parameters and Constraints

- Only `reduce="amax"` and `"amin"` are routed to `aclSparseScatterReduce_{amax,amin}`, while other reduce modes (`sum`, `prod`, `mean`) preserve the existing backend implementation; `include_self` supports `True` and `False`.
- Value dtypes cover `float32`, `bfloat16`, `float16`, `float64`, `int8`, `uint8`, `int16`, `int32`, `int64`, and `bool`; `complex64` and `complex128` are rejected.
- `index` supports `int64` and `int32`; the PyTorch entry validates index bounds `[0, self.size(dim))` (`[0, 1)` for 0-D scalars) before kernel launch and raises `RuntimeError` on out-of-bounds indices without mutating inputs or `out`.
- Supports 0-D scalars up to 16-D tensors, positive/negative `dim`, empty tensors, duplicate indices, and non-contiguous strided views, including valid 0-D/1-D combinations (0-D `self`/`output` with 0-D or 1-D `index`/`src`, and 1-D `self` with 0-D `index`/`src`).
- First-order floating-point backward requires `src.shape == index.shape`, supporting `grad_self`-only, `grad_src`-only, and joint gradients matching PyTorch 2.10 tie-sharing, IEEE `NaN`/`Inf` propagation, and `include_self=False` mask semantics; FP16/BF16 backward retains `uint32` tie counts with FP32 division, matching PyTorch 2.10 within exact count precision (FP16 $\le 2{,}048$, BF16 $\le 256$) while preserving higher FP32-divided accuracy beyond those thresholds (including FP16 2,049, BF16 257, and FP16 $\ge 65{,}520$ where PyTorch 2.10 overflows to zero gradients). Because `self == output` contributes `1` to the tie count under both `include_self=True` and `include_self=False`, backward uniformly requires `index.size(dim) <= 2^32 - 2`.
- NPU private-format tensors (such as `FRACTAL_NZ` and last-two-dimension transposed `FRACTAL_NZ`) are automatically converted to base ND layout for forward, backward, in-place, and `out=` execution and written back in their original private format.
- `out=` is forward-only and raises `RuntimeError` when autograd is enabled on tensors requiring gradients.
- Executes on the current NPU stream without CPU fallback.

## Example

```python
import torch
import torch_npu
import cann_ops_sparse  # Registers aten::scatter_reduce.{two,two_out} and aten::scatter_reduce_.two

x = torch.tensor([2.0], device="npu:0", requires_grad=True)
src = torch.tensor([2.0, 2.0], device="npu:0", requires_grad=True)
idx = torch.tensor([0, 0], device="npu:0", dtype=torch.int64)
y = torch.scatter_reduce(x, 0, idx, src, reduce="amax", include_self=False)
gx, gs = torch.autograd.grad(y, (x, src), torch.ones_like(y))
# y=[2.0], gx=[0.0], gs=[1/3, 1/3]
```
