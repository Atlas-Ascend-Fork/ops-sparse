# Gather

## Product support status

| Product | Architecture directory | Supported |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT products</term> (Ascend 950PR products) | `arch35` | √ |
| <term>Atlas A3 products</term> | - | × |
| <term>Atlas A2 products</term> | - | × |

## Function description

The operator collects elements from the one-dimensional dense NPU Tensor `input` according to the one-dimensional index `index`:

```text
output[i] = input[index[i]]
```

| Layer | Name |
| :--- | :--- |
| public PyTorch API | `torch.index_select` |
| ATen schema | `aten::index_select(Tensor self, int dim, Tensor index) -> Tensor` |
| Dispatch key | `PrivateUse1` |
| Underlying ACLSparse interface | `aclsparseGather` |

The adapter converts `input` and `index` into DnVec/SpVec descriptors and asynchronously dispatches the Ascend C Kernel by using the current NPU stream of the caller. There is no CPU fallback, workspace, or extra linear temporary buffer.
The index length can be greater than the input length; in this case, the adapter calls `aclsparseGather` in segments on contiguous views of the index and the output according to the input length, which preserves the `nnz <= size` contract of the common SpVec descriptor. The segmentation does not copy Tensor data,
does not modify index values, and all segments use the same stream; if the index length does not exceed the input length, the adapter still makes only one call.

## Function prototype

```python
torch.index_select(input: Tensor, dim: int, index: Tensor, *, out: Tensor | None = None) -> Tensor
```

This adaptation implementation returns a new Tensor by default and does not override the `out` overload.

## Parameter description

- `input` (IN): a one-dimensional, contiguous, strided NPU Tensor; it supports `torch.float16`,
  `torch.bfloat16`, `torch.float32`, and `torch.complex64`, and does not support autograd.
- `dim` (IN): a one-dimensional input supports only `0` or the equivalent `-1`.
- `index` (IN): a one-dimensional contiguous `torch.int32` Tensor on the same NPU as `input`; it supports out-of-order values and duplicates,
  its length can exceed `input.numel()`, and each element must be in `[0, input.numel())`.

`torch.index_select` uses zero-based indexes. The migrated custom APIs support two index bases:

```python
torch.ops.ops_sparse.gather(values: Tensor, indices: Tensor, base: int = 0) -> Tensor

from cann_ops_sparse.ops.sparse.gather import gather, index_select_npu
```

`gather(values, indices, base)` forwards to the custom API; `index_select_npu(values, dim, indices)`
forwards to `torch.index_select` and accepts only NPU inputs. If `base=0`, the index range is
`[0, values.numel())`; if `base=1`, the range is `[1, values.numel()+1)`; other base values raise an error.
The two bases share the same JIT builder, descriptors, and current NPU stream, and support duplicate indexes, segmented output, and empty output.
The custom APIs provide Meta/FakeTensor implementations, and the JIT does not start when the shape, dtype, and device of the output are inferred.
The standalone ctypes package in the original `python/ops_sparse` has been deleted; the import entry is unified as `cann_ops_sparse`,
and the original `torch.ops.ops_sparse.gather` schema is retained, so you do not need to configure `PYTHONPATH=.../python`.

## Output

The operator returns a one-dimensional contiguous NPU Tensor whose length is `index.numel()`, and its dtype and device are the same as those of `input`.
The output storage is independent and does not alias `input` or `index`; the input and the index remain unchanged. Repeated calls with the same input produce
bitwise identical results, including the raw payloads of complex64, INF, and NAN.

## Constraints

- If `input` or `index` is not an NPU Tensor, the devices are inconsistent, or the layout/dimensions/contiguity do not match, the operator throws
  a `RuntimeError`.
- If `index` is not int32, the `input` dtype is not supported, an empty input is paired with a non-empty index, or autograd is enabled, the operator throws
  a `RuntimeError`.
- An invalid `dim` throws an `IndexError`.
- If `index.numel() == 0`, the operator returns a valid empty output and does not start the Kernel.
- The public PyTorch entry reduces the index range on the NPU before it dispatches the Gather Kernel; if a negative index exists or an index value is not less than
  `input.numel()`, the entry synchronously throws an `IndexError` and does not start the Gather Kernel. The underlying C API still follows the asynchronous interface convention,
  and valid indexes are a precondition for its callers. When the same unmodified index Tensor and the same input length are reused, the adapter reuses the validated results based on
  the Tensor weak reference, version counter, input length, and base; the adapter validates again after the index is modified in place, the input length changes,
  or the base is switched.
- The C++ wrapper is compiled through JIT at the first NPU invocation; importing `cann_ops_sparse` does not trigger compilation.

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Importing the package completes the NPU registration of aten::index_select

source = torch.tensor([10, 20, 30, 40, 50], dtype=torch.float32, device="npu:0")
index = torch.tensor([4, 0, 2, 2], dtype=torch.int32, device="npu:0")
output = torch.index_select(source, 0, index)
print(output)  # [50, 10, 30, 30]
```


```python
one_based = torch.tensor([5, 1, 3, 3], dtype=torch.int32, device="npu:0")
output = torch.ops.ops_sparse.gather(source, one_based, base=1)
# The output is the same as that of the preceding torch.index_select example
```
