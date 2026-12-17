# ScatterReduce（amax / amin）算子

## 算子概述

`aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 分别实现沿指定归约轴 `dim` 的最大值与最小值散布归约，对标 PyTorch 2.10 原生 `torch.scatter_reduce(..., reduce="amax"|"amin")`。同时提供通用 N 维 Strided Tensor 描述符接口及配套一阶反向设备接口。

对 `index` 的每个有效坐标 $p$，设输出坐标 $q(p)$ 满足 $q(p)_{\text{dim}} = \text{index}[p]$ 且对 $d \ne \text{dim}$ 有 $q(p)_d = p_d$，设 $S(q) = \{p \mid q(p) = q\}$，$R \in \{\max, \min\}$：

- $S(q) = \emptyset$：$\text{output}[q] = \text{self}[q]$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{False}$：$\text{output}[q] = R_{p \in S(q)}(\text{src}[p])$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{True}$：$\text{output}[q] = R(\text{self}[q], R_{p \in S(q)}(\text{src}[p]))$

包含以下导出接口：

| 接口名 | 功能简述 |
| --- | --- |
| `aclSparseCreateTensorDescr` / `aclSparseCreateConstTensorDescr` / `aclSparseDestroyTensorDescr` | 通用 N 维 Strided Tensor 描述符生命周期管理 |
| `aclSparseScatterReduce_amax` | 最大值散布归约（函数式 / `out=` / 原地别名） |
| `aclSparseScatterReduce_amin` | 最小值散布归约（函数式 / `out=` / 原地别名） |
| `aclSparseScatterReduce_getWorkspaceSize` | 查询前向工作区字节数（常规无重叠路径为 0） |
| `aclSparseScatterReduceBackward_getWorkspaceSize` | 查询一阶反向工作区字节数（UB 私有化路径为 0） |
| `aclSparseScatterReduceBackward_amax` / `aclSparseScatterReduceBackward_amin` | 浮点一阶反向（严格对齐 PyTorch 2.10 并列极值分摊与 `include_self=False` 掩码语义） |

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR&950DT系列产品（`arch35`） | 支持 |
| Atlas A3系列产品 | 暂不支持 |
| Atlas A2系列产品 | 暂不支持 |

## 函数原型

```cpp
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);
```

## 支持数据类型与约束

- **Value dtype**：`ACL_FLOAT`（FP32）、`ACL_BF16`（BF16）、`ACL_FLOAT16`（FP16）、`ACL_DOUBLE`（FP64）、`ACL_INT8`、`ACL_UINT8`、`ACL_INT16`、`ACL_INT32`、`ACL_INT64`、`ACL_BOOL`。不支持复数类型（返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）。
- **Index dtype**：`ACL_INT64`、`ACL_INT32`。
- **维度与布局**：支持 0-D 标量至 16-D 任意合法连续与非连续 strided 视图；支持空张量与正负轴；四个张量需位于同一 NPU 设备且 `output` 与 `self` 同形同阶。高阶（$\ge 2$-D）下 `index`/`src` 需与 `self` 同阶；按 PyTorch 0-D/1-D 提升语义，`self`/`output` 为 0-D 时允许 `index`/`src` 为 0-D 或 1-D（`self`/`output` 为 1-D 时亦允许 `index`/`src` 为 0-D，0-D 张量按等效长度 1 参与尺寸校验）。在提升后的维度上满足 $\forall d, \text{index.size}(d) \le \text{src.size}(d)$、$\forall d \ne \text{dim}, \text{index.size}(d) \le \text{self.size}(d)$；一阶反向额外要求 `index` 与 `src` 形状相同。
- **特殊值与确定性**：浮点采用 NaN 传播与 `-0.0 < +0.0` 全序比较，前向结果按位确定，与多核调度顺序无关。一阶反向遵循 PyTorch 2.10 的 IEEE `NaN`/`Inf` 传播与 `include_self=False` 命中掩码置零规则；FP16/BF16 一阶反向保留 `uint32` 并列计数与 FP32 除法，在计数可精确表示范围内（FP16 并列数 $\le 2{,}048$、BF16 并列数 $\le 256$）与 PyTorch 2.10 一致，超过该范围后（如 FP16 2,049 / BF16 257 及 FP16 $\ge 65{,}520$ 溢出归零区间）保留更高的 FP32 分摊精度。单轴并列计数上限受 `uint32` 约束（无论 `include_self` 为 `True` 或 `False`，因 `self == output` 均计入并列数，均统一要求 `index.size(dim) <= 2^32 - 2`，超限返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）。
- **工作区与异步**：常规无重叠前向路径使用 0 B HBM 工作区；函数绑定 `handle` 关联 stream 异步下发，不隐式调用 `aclrtSynchronizeStream`。
