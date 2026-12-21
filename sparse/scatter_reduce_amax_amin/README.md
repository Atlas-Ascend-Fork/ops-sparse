# ScatterReduce（amax / amin）算子

## 算子概述

`aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 分别实现沿指定归约轴 `dim` 的最大值与最小值散布归约，对标 PyTorch 2.10 原生 `torch.scatter_reduce(..., reduce="amax"|"amin")`。配套一阶反向设备接口复用公共轻量张量结构体。

对 `index` 的每个有效坐标 $p$，设输出坐标 $q(p)$ 满足 $q(p)_{\text{dim}} = \text{index}[p]$ 且对 $d \ne \text{dim}$ 有 $q(p)_d = p_d$，设 $S(q) = \{p \mid q(p) = q\}$，$R \in \{\max, \min\}$：

- $S(q) = \emptyset$：$\text{output}[q] = \text{self}[q]$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{False}$：$\text{output}[q] = R_{p \in S(q)}(\text{src}[p])$
- $S(q) \neq \emptyset \land \text{include\_self}=\text{True}$：$\text{output}[q] = R(\text{self}[q], R_{p \in S(q)}(\text{src}[p]))$

包含以下导出接口：

| 接口名 | 功能简述 |
| --- | --- |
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

使用与 sum/mean 相同的轻量结构体 `aclsparseScatterReduceTensor`，无需创建、查询或销毁描述符。各 Tensor 参数均为 `const aclsparseScatterReduceTensor*`，`const` 限定元数据，输出的 `data` 仍可写入。

- `data` 指向视图首个逻辑元素，已计入存储偏移。
- `shape` 和 `strides` 指向长度为 `rank` 的 Host 数组，步长以元素为单位且须非负。
- `storage_bytes` 为从 `data` 起实际可访问的字节数。非连续视图需覆盖最大可访问元素及其完整字节，不能仅填写逻辑元素数乘元素大小。
- 结构体及形状、步长数组须存活至接口返回。设备数据及工作区须存活至 handle stream 完成。接口不取得这些内存的所有权。

```cpp
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);
```

## 支持数据类型与约束

- **Value dtype**：`ACL_FLOAT`（FP32）、`ACL_BF16`（BF16）、`ACL_FLOAT16`（FP16）、`ACL_DOUBLE`（FP64）、`ACL_INT8`、`ACL_UINT8`、`ACL_INT16`、`ACL_INT32`、`ACL_INT64`、`ACL_BOOL`。不支持复数类型（返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）。
- **Index dtype**：`ACL_INT64`、`ACL_INT32`。
- **维度与布局**：支持 0-D 标量至 16-D 步长非负的合法连续与非连续 strided 视图；支持空张量与正负轴；四个张量需位于同一 NPU 设备且 `output` 与 `self` 同形同阶。高阶（$\ge 2$-D）下 `index`/`src` 需与 `self` 同阶；按 PyTorch 0-D/1-D 提升语义，`self`/`output` 为 0-D 时允许 `index`/`src` 为 0-D 或 1-D（`self`/`output` 为 1-D 时亦允许 `index`/`src` 为 0-D，0-D 张量按等效长度 1 参与尺寸校验）。在提升后的维度上满足 $\forall d, \text{index.size}(d) \le \text{src.size}(d)$、$\forall d \ne \text{dim}, \text{index.size}(d) \le \text{self.size}(d)$；一阶反向额外要求 `index` 与 `src` 形状相同。
- **特殊值与确定性**：浮点采用 NaN 传播与 `-0.0 < +0.0` 全序比较，前向结果按位确定，与多核调度顺序无关。一阶反向遵循 PyTorch 2.10 的 IEEE `NaN`/`Inf` 传播与 `include_self=False` 命中掩码置零规则；FP16/BF16 一阶反向保留 `uint32` 并列计数与 FP32 除法，在计数可精确表示范围内（FP16 并列数 $\le 2{,}048$、BF16 并列数 $\le 256$）与 PyTorch 2.10 一致，超过该范围后（如 FP16 2,049 / BF16 257 及 FP16 $\ge 65{,}520$ 溢出归零区间）保留更高的 FP32 分摊精度。单轴并列计数上限受 `uint32` 约束（无论 `include_self` 为 `True` 或 `False`，因 `self == output` 均计入并列数，均统一要求 `index.size(dim) <= 2^32 - 2`，超限返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）。
- **工作区与异步**：常规无重叠前向路径使用 0 B HBM 工作区；函数绑定 `handle` 关联 stream 异步下发，不隐式调用 `aclrtSynchronizeStream`。

## 一阶反向的 PyTorch 2.10 兼容约定

`aclSparseScatterReduceBackward_amax` 和 `aclSparseScatterReduceBackward_amin` 采用相同的并列分摊约定。对于有限值，当 `include_self=false` 时，被 `index` 命中的输出位置在前向仅归约对应的 `src`，排除 `self`。反向在该位置将 `grad_self` 置零，但计算分摊分母时，仍将 `self == output` 计为一个并列项，并加上所有映射到该位置且等于 `output` 的 `src` 项数。等于输出的源项获得上游梯度除以该分母，其余源项的梯度为零。未被任何索引命中的位置保留 `self`，其 `grad_self` 接收完整上游梯度。

例如 `self=[0]`、`src=[0]`、`index=[0]`、`include_self=false`，上游梯度为 `[3]` 时，`amax` 和 `amin` 均返回 `grad_self=[0]`、`grad_src=[1.5]`。这与 PyTorch 2.10 的兼容行为一致。若按排除 `self` 的前向数学函数求导，只有一个源项，此例的 `grad_src` 应为 `[3]`。调用方需注意此兼容约定与该数学导数的差异。
