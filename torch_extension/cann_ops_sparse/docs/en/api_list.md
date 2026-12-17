# Torch Extension interface list

The `cann_ops_sparse` package registers the ops-sparse operators to the torch_npu backend through `torch.library`.
The registration completes after you import `cann_ops_sparse`, and you do not need to explicitly call private APIs; PyTorch compiles the C++ wrapper with JIT at the first NPU
invocation.

## ATen adaptation

| public PyTorch API | ATen schema | Dispatch key | Operator | Documentation |
| :--- | :--- | :--- | :--- | :--- |
| `torch.index_select` | `aten::index_select` | `PrivateUse1` | gather | [gather.md](gather.md) |
| `Tensor.index_copy_` | `aten::index_copy_` | `PrivateUse1` | scatter | [scatter.md](scatter.md) |
| `torch.mm` / `torch.addmm` | `aten::mm` / `aten::addmm` (including the out overload) | `SparseCsrPrivateUse1` / `SparsePrivateUse1` | Common routing → spmm / spgemm | [spmm.md](spmm.md) / [spgemm.md](spgemm.md) |
| `torch.sparse.mm` / `torch.sparse.addmm` | `aten::_sparse_addmm` | `SparseCsrPrivateUse1` / `SparsePrivateUse1` | Common routing → spmm / spgemm | [spmm.md](spmm.md) / [spgemm.md](spgemm.md) |
| `torch.sparse.mm` | `aten::_sparse_sparse_matmul` | `SparseCsrPrivateUse1` / `SparsePrivateUse1` | Common routing → spgemm | [spgemm.md](spgemm.md) |
| `torch.sparse.sampled_addmm` | `aten::sparse_sampled_addmm` | `SparseCsrPrivateUse1` | sddmm | [sddmm.md](sddmm.md) |
| `torch.sparse.sampled_addmm(..., out=...)` | `aten::sparse_sampled_addmm.out` | `SparseCsrPrivateUse1` | sddmm | [sddmm.md](sddmm.md) |
| `Tensor.to_dense` | `aten::_to_dense` | `SparseCsrPrivateUse1` / `SparsePrivateUse1` | sparse2dense | [sparse2dense.md](sparse2dense.md) |
| `Tensor.to_sparse` / `Tensor.to_sparse_csr` / `Tensor.to_sparse_csc` / `Tensor.to_sparse_bsr` | `aten::_to_sparse` / `aten::_to_sparse.sparse_dim` / `aten::_to_sparse_csr` / `aten::_to_sparse_csc` / `aten::_to_sparse_bsr` | `PrivateUse1` | densetosparse | - |
| `torch.mv` | `aten::mv` | `SparseCsrPrivateUse1` | spmv | [spmv.md](spmv.md) |
| `torch.add` / `Tensor.add_` | `aten::add.Tensor` / `aten::add.out` / `aten::add_.Tensor` | `SparseCsrPrivateUse1` | spgeam | [spgeam.md](spgeam.md) |
| `torch.scatter_reduce` / `Tensor.scatter_reduce_` | `aten::scatter_reduce.two` / `aten::scatter_reduce.two_out` / `aten::scatter_reduce_.two` | `PrivateUse1` / `AutogradPrivateUse1` | scatter_reduce | [scatter_reduce.md](scatter_reduce.md) |

The repository currently provides both the SpMM and SpGEMM execution capabilities, and the common routing selects one of them according to the input layout.
The out overload of SpGEMM is not yet implemented, and a call reports an explicit error.

## `torch_npu.sparse` façade

The façade only forwards the public PyTorch APIs with the same names, does not bypass the ATen dispatcher, and has exactly the same semantics as direct calls.

| façade API | Forwarding target | Declared operator |
| :--- | :--- | :--- |
| `torch_npu.sparse.mm` | `torch.sparse.mm` | Common matrix routing framework |
| `torch_npu.sparse.addmm` | `torch.sparse.addmm` | Common matrix routing framework |
| `torch_npu.sparse.sampled_addmm` | `torch.sparse.sampled_addmm` | [sddmm](sddmm.md) |

## custom API

| custom API | schema / forwarding target | Operator |
| :--- | :--- | :--- |
| `torch.ops.ops_sparse.gather(values, indices, base=0)` | `ops_sparse::gather` (PrivateUse1, Meta) | gather |
| `cann_ops_sparse.ops.sparse.gather.gather` | The preceding custom schema | gather |
| `cann_ops_sparse.ops.sparse.gather.index_select_npu` | `torch.index_select`, which accepts only NPU inputs | gather |

The `base` parameter of Gather supports 0/1; the old standalone `ops_sparse` Python package has been migrated into the wheel and deleted.
