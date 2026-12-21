# aclSparseScatterReduce_prod 算子

> developer-doc 依据算子代码编写，面向使用者。

## 算子概述

`aclSparseScatterReduce_prod` 是面向 **Ascend 950PR / Ascend 950DT（arch35 / DAV_3510）** 的稀疏/不规则索引归约乘积算子，对标 PyTorch 2.10 `torch.scatter_reduce(..., reduce="prod", include_self=...)` 及 `Tensor.scatter_reduce_` 一阶前反向完整契约。

给定输入张量 `self`、非负整数索引张量 `index`（`ACL_INT64`）、源张量 `src` 与归约轴 `dim`：

- 对 `index` 定义域内的每个多维位置 `p = (i_0, ..., i_{dim}, ..., i_{r-1})`，设目标桶坐标 `q = (i_0, ..., index[p], ..., i_{r-1})`：
  - 若 `include_self == true`：`output[q] = self[q] * prod_{p -> q} src[p]`；
  - 若 `include_self == false`：对于至少命中一次的桶 `q`，`output[q] = prod_{p -> q} src[p]`；对于未命中任何索引的桶 `q` 或 `index` 切片定义域外的位置，`output[q] = self[q]`。
- 一阶反向（`aclSparseScatterReduce_prod_backward`）严格采用**无除法前缀×后缀排除乘积（Prefix × Suffix）**算法：
  - 对浮点可导类型（`FP32` / `BF16` / `FP16` / `FP64`）支持单零、多零、`self == 0` 及空桶场景，全程禁止 `out / in` 除法，确保有限输入的一阶梯度恒为有限且精确。
  - `BF16` / `FP16` 全程升精度到 `FP32` 累乘并可配置 FP32 临时前缀缓冲；`FP64` 通过基于 `uint64_t` 的软件 IEEE-754 binary64 乘法在 AI Core SIMT 引擎原生执行，严格保留 `-0.0` 符号位与 IEEE 舍入语义。

包含以下公共 C API 接口（声明于 `include/cann_ops_sparse.h`）：

| 接口名 | 功能简述 |
|--------|---------|
| `aclSparseScatterReduce_prod` | 7 参公共前向接口（使用 handle 默认或用户绑定 workspace） |
| `aclSparseScatterReduce_prod_bufferSize` | 查询前向所需 workspace 字节数 |
| `aclSparseScatterReduce_prod_withWorkspace` | 显式外部 workspace 前向接口（避免隐式 HBM 分配） |
| `aclSparseScatterReduce_prod_backward_bufferSize` | 查询一阶反向所需 workspace 字节数 |
| `aclSparseScatterReduce_prod_backward` | 无除法前缀×后缀一阶反向接口（按需输出 `grad_self` / `grad_src`） |

## 张量元数据

使用与 sum/mean 相同的轻量结构体 `aclsparseScatterReduceTensor`，无需创建、查询或销毁描述符。各 Tensor 参数均为 `const aclsparseScatterReduceTensor*`，`const` 限定元数据，输出的 `data` 仍可写入。

- `data` 指向视图首个逻辑元素，已计入存储偏移。
- `shape` 和 `strides` 指向长度为 `rank` 的 Host 数组，步长以元素为单位且须非负。
- `storage_bytes` 为从 `data` 起实际可访问的字节数。非连续视图需覆盖最大可访问元素及其完整字节，不能仅填写逻辑元素数乘元素大小。
- 结构体及形状、步长数组须存活至接口返回。设备数据及工作区须存活至 handle stream 完成。接口不取得这些内存的所有权。

## 算子执行接口

### aclSparseScatterReduce_prod

#### 产品支持情况

- Ascend 950PR&950DT 系列产品（arch35 / DAV_3510）：支持
- Atlas A2 / A3 系列产品：不支持

#### 函数原型

```cpp
aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output);

aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_withWorkspace(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* output,
    void *workspace,
    size_t workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_backward_bufferSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* gradOutput,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    bool needGradSelf,
    bool needGradSrc,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_backward(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensor* gradOutput,
    const aclsparseScatterReduceTensor* self,
    int64_t dim,
    const aclsparseScatterReduceTensor* index,
    const aclsparseScatterReduceTensor* src,
    bool include_self,
    const aclsparseScatterReduceTensor* gradSelf,
    const aclsparseScatterReduceTensor* gradSrc,
    void *workspace,
    size_t workspaceSize);
```

#### Ascend 950PR&950DT 系列产品支持数据类型

| 数据类型 | aclDataType | 前向支持 | 一阶反向支持 | 说明 |
|----------|-------------|---------|-------------|------|
| FP32 | `ACL_FLOAT` | 支持 | 支持 | 原生 FP32 累乘 |
| BF16 | `ACL_BF16` | 支持 | 支持 | 内部 FP32 升精度累乘 |
| FP16 | `ACL_FLOAT16` | 支持 | 支持 | 内部 FP32 升精度累乘 |
| FP64 | `ACL_DOUBLE` | 支持 | 支持 | IEEE-754 binary64 软件精确乘法 |
| UINT8 | `ACL_UINT8` | 支持 | 不支持 | 环模回绕乘积，与 PyTorch 2.10 一致 |
| INT8 | `ACL_INT8` | 支持 | 不支持 | 补码回绕乘积 |
| INT16 | `ACL_INT16` | 支持 | 不支持 | 补码回绕乘积 |
| INT32 | `ACL_INT32` | 支持 | 不支持 | 补码回绕乘积 |
| INT64 | `ACL_INT64` | 支持 | 不支持 | 64 位补码回绕乘积 |

索引类型：`index` 必须为 `ACL_INT64`。

#### 多路径片上分层架构（Ascend 950PR）

算子根据张量维度、桶数 `M = self.size(dim)`、归约长度 `K = index.size(dim)`、切片数 `S` 与归约轴步长动态选择 5 条执行路径，并按需配置动态共享内存 `dynUBufSize`（通过 `AscendC::LocalMemAllocator<AscendC::Hardware::UB>` 动态分配，在 256 KiB UB 内保证 ≥ 56 KiB SIMT Data Cache）：

1. **Path 0（Empty / 0D 标量）**：零 workspace、单 kernel 处理 0D 标量与空索引拷贝。
2. **Path 1（UB-Direct 单次融合）**：单 kernel 零额外 HBM workspace（FP32/FP64/整数），在每线程私有 UB 桶缓冲中完成前向归约或反向前缀×后缀两趟扫描，消除全局原子争用。
3. **Path 2（Split-K 块归约）**：切片数较少且 `K >= 256` 时沿 `K` 维切分为多块并发归约，中间块乘积受 36 MiB 上限约束、常驻 128 MiB 片上 L2 Cache；反向 Stage 2 采用零栈溢出两遍流式扫描并预乘 `gradOut`，Stage 3 在 UB 充足时采用双 UB 驻留（`ubSuff` + `ubGoPref`）消除 K 循环随机 GM 访问。
4. **Path 3（GM-Streaming 大桶流式）**：当单线程桶缓冲超过 UB 预算（如 `MEM-001: M = 262144`）时切换流式路径，原地复用 `output` / `grad_self` 与 ≤ 4 MiB 命中掩码（严格远小于 `min(112 MiB, L2)`）。
5. **Path 4（Multi-Slice Sub-Warp Contiguous-K）**：当归约轴步长为 1（`dim == last`，如 `P-003: [8, 256, 4095] -> [8, 256, 257]`）且 `M <= 2048, K >= 128, S >= 16` 时启用 `G = 8` 亚 Warp 多切片融合内核（每 Block 并行 4–16 切片、单 kernel 完成前向或无除法反向、零 UB bank conflict、FP32/FP64 零 workspace）。

#### 约束说明

- `handle` 不可为 `nullptr`，须先绑定有效 `aclrtStream`。
- `self`、`index`、`src`、`output` 必须位于同一 `deviceId`，维度数相同（0D–8D），`dim ∈ [-max(1, ndim), max(1, ndim) - 1]`。
- 形状约束：`output.shape == self.shape`、`index.shape[d] <= src.shape[d]`，且对所有 `d != dim` 满足 `index.shape[d] <= self.shape[d]`；一阶反向额外要求 `src.shape == index.shape` 且为浮点类型。
- 内存重叠约束：`output`（及 `gradSelf`/`gradSrc`）不得存在内部 stride 重叠；除精确原地（`output` 与 `self` 地址/shape/stride 完全一致）外，输出不得与 `self`/`src`/`index` 发生部分别名重叠。
- 索引契约：调用方须保证合法索引满足 `0 <= index[...] < self.size(dim)`；负索引或越界索引按前置条件处理（与 cuSPARSE/PyTorch NPU 零主机同步契约一致）。
- PyTorch 适配：仓库内 `sparse/scatter_reduce_prod/torch_extension/` 提供 `PrivateUse1`（`aten::scatter_reduce.two` / `two_out` / `_.two`）与 `AutogradPrivateUse1` 注册以及 `DECEMBER_NPU_ADAPTER` 适配器；`Ascend/op-plugin` 侧适配通过配套 PR 合入 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`。

#### 返回值

| 返回值 | 含义 |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | 执行成功 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle` 为 `nullptr` |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 描述符为空、参数越界、shape/dtype/deviceId 不一致、非法别名或内部重叠 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 不支持的 dtype 或对整数类型请求反向 |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | 算子可用工作区小于 `bufferSize` 查询值——包括显式传入的 `workspace` 为 `nullptr` 或容量不足，以及通过 `aclsparseSetWorkspace` 绑定到 handle 的用户自管工作区容量不足（库不代为扩容用户自管工作区） |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel 入队失败 |

## 编译与测试

参见 [`test/scatter_reduce_prod/README.md`](../../test/scatter_reduce_prod/README.md)。
