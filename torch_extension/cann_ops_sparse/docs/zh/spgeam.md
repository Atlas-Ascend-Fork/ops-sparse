# spgeam

## 产品支持情况

| 产品 | 架构目录 | 是否支持 |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT系列产品</term>（Ascend 950PR系列产品） | `arch35` | √ |
| <term>Atlas A3系列产品</term> | - | × |
| <term>Atlas A2系列产品</term> | - | × |
| <term>Atlas 200I/500 A2推理产品</term> | - | × |
| <term>Atlas推理系列产品</term> | - | × |
| <term>Atlas训练系列产品</term> | - | × |

## 功能说明

计算两个 2D CSR 稀疏矩阵的加权和：

```text
C = self + alpha * other
```

其中 `self` 与 `other` 形状同为 `(M, N)`，输出 CSR 每行列索引严格升序、无重复坐标；两输入交集坐标做加权求和，显式零与数值相消结果均保留在输出结构中。当 `alpha` 窄化到操作数 dtype 后等于零时，使用窄化后的零值在设备上缩放 `other.values()` 并以活跃单位系数归并，保留 PyTorch 要求的 `other` 侧坐标及 IEEE 语义。

| 层次 | 名称 |
| :--- | :--- |
| public PyTorch API | `torch.add` / `Tensor.add_` |
| ATen schema | `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` |
| ATen schema | `aten::add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)` |
| ATen schema | `aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)` |
| 分发键 | `SparseCsrPrivateUse1` |
| 底层 ACLSparse 接口 | `aclsparseSpGEAM_createDescr` / `aclsparseSpGEAM_bufferSize` / `aclsparseSpGEAM_nnz` / `aclsparseSpMatGetSize` / `aclsparseCsrSetPointers` / `aclsparseSpGEAM` / `aclsparseSpGEAM_destroyDescr` |
| `torch_npu.sparse` façade | 无（直接调用 `torch.add` / `Tensor.add_`） |

导入 `cann_ops_sparse` 时自动完成注册，不触发 JIT 编译；`register_aten_spgeam()` 保持幂等。在包含矩阵乘算子（SpMM/SpGEMM）的多算子 wheel 中，共享路由层仅将同设备 2D CSR FP32/COMPLEX64 且（对 `add.out`）非别名的 NPU 张量分发到 SpGEAM，保留公共回退层对 FP16/BF16/FP64/COMPLEX128、CSC/BSR 和别名 `out` 的支持。

## 函数原型

```python
torch.add(input: Tensor, other: Tensor, *, alpha: Number = 1, out: Optional[Tensor] = None) -> Tensor

Tensor.add_(other: Tensor, *, alpha: Number = 1) -> Tensor
```

## 参数说明

- `input` / `self`（IN）：第一个 CSR 稀疏矩阵。
  - shape：`(M, N)`，必须为 2 维。
  - dtype：`torch.float32` 或 `torch.complex64`。
  - layout：`torch.sparse_csr`。
  - device：NPU（`PrivateUse1`）。
  - 索引 dtype：`torch.int32` 或 `torch.int64`，`crow_indices` 与 `col_indices` 须一致。
  - 连续性：`crow_indices`、`col_indices`、`values` 须连续且位于同一 NPU 设备。
- `other`（IN）：第二个 CSR 稀疏矩阵，shape、dtype、索引 dtype、layout 与 device 须与 `input` 一致。
- `alpha`（IN）：`other` 的 Host 标量缩放系数，默认 `1`。对于 `torch.float32`，虚部非零的复数标量会报错。
- `out`（OUT，可选）：输出 CSR 稀疏矩阵，仅 `torch.add(..., out=out)` 使用。须与输入同设备、同 dtype、同索引 dtype 且不得与任一输入共享底层存储（在多算子 wheel 中，别名 `out` 由公共 `sparse_add_out` 处理）。

## 输出

单个 `torch.sparse_csr` Tensor：

- shape：`(M, N)`。
- dtype 与索引 dtype：与输入一致。
- device：与输入一致。
- 别名/原地行为：`add.Tensor` 返回新分配的 CSR 数组；`add.out` 将新结果数组绑定到 `out` 并返回 `out`；`add_.Tensor` 在完成完整并集计算后将新数组绑定回 `self` 并返回 `self`。

## 约束说明

**dtype 与 layout**

- SpGEAM 仅支持 2D `torch.sparse_csr` 的 `torch.float32` 与 `torch.complex64`。在单算子 wheel 中传入不支持的 dtype、layout 或别名 `out` 会抛出 `RuntimeError`；在多算子 wheel 中，`add.out` 与 `add_.Tensor` 会对 FP16/BF16/FP64/COMPLEX128、CSC/BSR 及别名 `out` 回退到公共 `sparse_add_out`/`sparse_add_inplace`。

**自动求导**

- FP32 的 `add.Tensor` 复用 ATen 生成的一阶 `AddBackward` 规则，并通过兼容层在 NPU 上提供 CSR/COO 索引转换与压缩索引校验。
- 开启梯度模式时，`torch.add(..., out=...)` 与 `torch.complex64` 的自动求导不支持并明确报错。

**stream、句柄与同步**

- ATen 路径通过 `AclSparseHandleCache` 按 `device + stream` 复用 ACLSparse handle，并在进程退出时通过 `release_cached_handles` 释放；临时工作区和输入/输出存储通过 `AclSparseWorkspace` 与 `RecordTensors` 记录到当前 NPU stream。
- `aclsparseSpGEAM_nnz` 存在固有的流同步以读回未知的 `nnzC`；随后的 `aclsparseSpGEAM` 数值计算异步下发到当前 stream，不在返回前附加多余同步。

**编译**

- C++ wrapper 在首次 NPU 调用时由 PyTorch JIT 编译；导入 `cann_ops_sparse` 不触发编译。可通过 `OPS_SPARSE_LIB_DIR` 指定 `libops_sparse.so` 所在目录。

## 调用示例

```python
import torch
import torch_npu
import cann_ops_sparse  # 导入即完成 ATen 注册

device = "npu:0"

a = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device).to_sparse_csr()
b = torch.tensor([[0.0, 3.0], [4.0, 0.0]], device=device).to_sparse_csr()

# 1) 非原地加法
c = torch.add(a, b, alpha=2.0)
print(c.to_dense())

# 2) out 形式
out = torch.sparse_csr_tensor(
    torch.tensor([0, 0, 0], dtype=a.crow_indices().dtype, device=device),
    torch.empty(0, dtype=a.col_indices().dtype, device=device),
    torch.empty(0, dtype=a.dtype, device=device),
    size=a.shape,
)
torch.add(a, b, alpha=2.0, out=out)

# 3) 原地加法
a.add_(b, alpha=2.0)
```
