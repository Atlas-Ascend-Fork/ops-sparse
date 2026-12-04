# SparseToDense Torch Extension interface description

## Overview

This extension registers the backend implementation of the standard ATen operator
`aten::_to_dense` for the Ascend NPU through the unified `torch_extension` framework in the repository. You can directly call `Tensor.to_dense()`, and no custom schema is needed.

For the building and installation methods, see [`../../../README_en.md`](../../../README_en.md).

## Supported specifications

| Item | Supported scope |
| --- | --- |
| Sparse layout | CSR, CSC, and COO (COO is coalesced before the call) |
| Dense output layout | Row-major order (consistent with `Tensor.to_dense()`) |
| Value type | int8, int32, float16, bfloat16, float32, and complex64 |
| Index | Narrowed to int32 at runtime; index base = 0 |
| workspace | `aclsparseSparseToDense_bufferSize` is always 0 |

## Invocation example

```python
import torch
import torch_npu
import cann_ops_sparse  # Registers the NPU implementation of aten::_to_dense

crow = torch.tensor([0, 2, 3], dtype=torch.int32, device="npu:0")
col = torch.tensor([0, 1, 1], dtype=torch.int32, device="npu:0")
values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="npu:0")
sparse = torch.sparse_csr_tensor(crow, col, values, size=(2, 3), device="npu:0")
dense = sparse.to_dense()  # The first call triggers JIT
```

## Build and test

For the prerequisite environment and complete commands, see
[`test/sparse2dense/python/README_en.md`](../../../../test/sparse2dense/python/README_en.md).

Load the CANN environment first, and then run the build, installation, and pytest commands according to the preceding test document.

For the semantics of the underlying C API, see [`../../../../sparse/sparse2dense/README_en.md`](../../../../sparse/sparse2dense/README_en.md).
