<!-- 算子接口文档：scatter_reduce（aclSparseScatterReduce_amax / aclSparseScatterReduce_amin） -->

# scatter_reduce (amax / amin)

## 产品支持情况

| 产品 | 支持 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | 支持 |

## 功能说明

- **PyTorch public API**：`torch.scatter_reduce`、`Tensor.scatter_reduce`、`Tensor.scatter_reduce_`
- **ATen schema**：
  - `aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor`
  - `aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)`
  - `aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor(a!)`
- **底层 ACLSparse 接口**：`aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin` 及对应一阶反向接口 `aclSparseScatterReduceBackward_amax`、`aclSparseScatterReduceBackward_amin`

## 参数与约束说明

- 仅将 `reduce="amax"` 与 `"amin"` 路由到 `aclSparseScatterReduce_{amax,amin}` 实现，`sum`/`prod`/`mean` 等其余归约模式保留原有后端能力；`include_self` 支持 `True` 与 `False`。
- Value dtype 覆盖 `float32`、`bfloat16`、`float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool`；拒绝 `complex64`/`complex128`。
- `index` 支持 `int64` 与 `int32`；PyTorch 入口在下发前校验索引范围 `[0, self.size(dim))`（0-D 标量范围为 `[0, 1)`），越界索引抛出 `RuntimeError` 且不修改输入/输出张量。
- 支持 0-D 标量至 16-D、正负轴、空张量、重复索引及非连续 strided 视图，支持 0-D `self`/`output` 与 0-D/1-D `index`/`src`（及 1-D `self` 与 0-D `index`/`src`）的合法组合。
- 浮点一阶反向支持 `src.shape == index.shape`，完整覆盖仅 `self`、仅 `src` 与同时求导，对齐 PyTorch 2.10 并列极值分摊、IEEE `NaN`/`Inf` 传播与 `include_self=False` 掩码语义；FP16/BF16 反向保留 `uint32` 计数与 FP32 除法，在计数精确可表示范围（FP16 $\le 2{,}048$、BF16 $\le 256$）内与 PyTorch 2.10 一致，超出该范围（如 FP16 2,049 / BF16 257 及 FP16 $\ge 65{,}520$ 溢出归零区间）保留更高的 FP32 分摊精度。因 `include_self=True/False` 下 `self == output` 均计入并列计数，单轴反向统一要求 `index.size(dim) <= 2^32 - 2`。
- NPU 私有格式张量（如 `FRACTAL_NZ` 及末两维转置的 `FRACTAL_NZ`）在前向、反向、原地及 `out=` 入口下会自动转换至基础 ND 布局计算并按原私有格式写回。
- `out=` 仅用于前向，启用梯度记录且输入需要梯度时按 PyTorch 规则抛出 `RuntimeError`。
- 算子计算在 NPU 当前 stream 上执行，无 CPU fallback。

## 调用示例

```python
import torch
import torch_npu
import cann_ops_sparse  # 注册 aten::scatter_reduce.{two,two_out} 与 aten::scatter_reduce_.two

x = torch.tensor([2.0], device="npu:0", requires_grad=True)
src = torch.tensor([2.0, 2.0], device="npu:0", requires_grad=True)
idx = torch.tensor([0, 0], device="npu:0", dtype=torch.int64)
y = torch.scatter_reduce(x, 0, idx, src, reduce="amax", include_self=False)
gx, gs = torch.autograd.grad(y, (x, src), torch.ones_like(y))
# y=[2.0], gx=[0.0], gs=[1/3, 1/3]
```
