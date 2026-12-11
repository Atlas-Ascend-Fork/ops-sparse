# Ascend 950 CSR SpGEAM

Generic API 计算 `C = alpha * A + beta * B`。A、B、C 同形状，输入按行使用严格递增且无重复的列索引。支持非转置、连续 CSR、同型 FLOAT32 或 COMPLEX64、统一 INT32 或 INT64，以及基数 0 和 1。DEFAULT 和 ALG1 均执行确定性逐行归并。COMPLEX64 在内存中依次存放 float32 实部和虚部。精确为零的系数使该输入不参与结构与数值计算（即使该输入含 NaN/Inf 也不传播）。活跃输入中的显式零和相消坐标保留。

## 产品支持情况

| 产品 | 架构目录 | 是否支持 |
| :--- | :---: | :---: |
| <term>Ascend 950PR&950DT系列产品</term>（Ascend 950PR系列产品） | `arch35` | √ |
| <term>Atlas A3系列产品</term> | - | × |
| <term>Atlas A2系列产品</term> | - | × |

## C API 调用

1. 使用 `aclsparseCreateCsr` 创建 A/B/C。输入行偏移长度是 `m + 1`，非空输入须提供列和值。C 初始 nnz 可为 0，可延迟绑定所有数组。
2. 调用 `aclsparseSpGEAM_createDescr`、`aclsparseSpGEAM_bufferSize`，按返回字节数申请 128 字节对齐的 Device 工作区。`aclsparseSpGEAM_createDescr` 仅校验输出指针非空，不读取未初始化的 `*descr`。系数始终位于 Host，可使用普通 Host 标量。矩阵与工作区均位于同一设备。
3. 将独立的 `m + 1` 个 C 行偏移绑定到描述符，再调用 `aclsparseSpGEAM_nnz`。该函数先按行计数，再计算各组局部前缀及组总数，最后写出带基数的全局行偏移。它同步 handle 的 stream，拷回一个 64 位计数，检查索引溢出，然后更新 C 元数据。通过 `aclsparseSpMatGetSize` 获取 `nnzC`。空结果（包括 `m = 0, n = 0`）同样写齐所有行偏移。
4. 按 `nnzC` 分配输出列与值，使用 `aclsparseCsrSetPointers` 绑定，保持原 C 行指针及其中的内容。调用 `aclsparseSpGEAM` 写回排序列及数值。计算异步下发到同一 stream。完成后再释放工作区、矩阵数组、通用描述符和 `aclsparseSpGEAM_destroyDescr` 所释放的计划描述符。

工作区大小为 `8 * (m + groups + 1)` 字节，其中当 `m <= 128` 时 `rows_per_group = 128`（即 `groups = 1`），当 `m > 128` 时 `rows_per_group = 32` 且 `groups = min(128, ceil(m / 32))`。计划只保存 Host 状态，不持有设备内存。每个设备线程/warp 拥有独立输出行或输出槽位，无原子数值累加，也无需稠密 A/B/C 中间值。

空 handle 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`。非法形状、阶段、输出别名、未对齐的工作区或非法算法返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。转置、非 CSR、混合类型、非连续数组、Device 系数返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。超出可表示索引或字节数返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。原始指针的实际容量、输入索引的内容合法性和数组的生命周期由调用者保证。

同一合同可重复执行 nnz 或计算。签名包含 handle、stream 代次、输入描述符与结构代次、尺寸、类型、基数、算法和系数零类别。行列内容原地修改时，调用方必须重新查询并执行 nnz。不得从另一 stream 并发修改同一计划或覆盖仍在使用的输出结构。

## 构建与测试

在已加载对应 CANN 9.x 的 Ascend 950 环境，于仓库根目录运行以下命令。构建脚本根据 SoC 前缀选择 `arch35` 与 `dav-3510`。更多测试说明见 [SpGEAM 测试说明](../../test/spgeam/README.md)。

```bash
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --soc=ascend950 --ops=spgeam --run --device=0
```

GTest 使用公开 API，覆盖两种值类型、两种索引类型、两种基数、四类系数活跃组合、零系数对 NaN/Inf 的隔离、相消和显式零、`m = 0, n = 0` 空矩阵、多组扫描边界、未绑定输出、错误阶段、工作区保护字节和描述符生命周期。

## ATen 接入

在仓库根目录构建并安装 `cann_ops_sparse` wheel；运行时 `OpBuilder` 仅在首次 NPU 调用时按需 JIT 编译 C++ wrapper。导入 `cann_ops_sparse` 自动完成注册，不触发 JIT 编译。详细接口规格见 [Torch Extension SpGEAM 文档](../../torch_extension/cann_ops_sparse/docs/zh/spgeam.md)。

```bash
bash build.sh --torch_extension --ops=spgeam
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_sparse-*.whl
export OPS_SPARSE_LIB_DIR="$PWD/build_out/lib64"
```

```python
import torch
import torch_npu
import cann_ops_sparse  # 导入即完成 ATen 注册，不触发 JIT 编译

C = torch.add(A, B, alpha=gamma)
torch.add(A, B, alpha=gamma, out=out)
A.add_(B, alpha=gamma)
```

注册基于 `torch.library` 的 `SparseCsrPrivateUse1` 后端，覆盖 `aten::add.Tensor`、`aten::add.out` 与 `aten::add_.Tensor`；`register_aten_spgeam()` 保持幂等且不触发 JIT 编译。在同时包含矩阵乘算子（SpMM/SpGEMM）的 wheel 中，公共路由仅将同设备 2D CSR FP32/COMPLEX64 且（对 `add.out`）非别名的 NPU 张量路由至 SpGEAM，保留 `sparse_add_out`/`sparse_add_inplace` 对 FP16/BF16/FP64/COMPLEX128、CSC/BSR 及别名 `out` 的支持，同时为合法 CSR FP32/COMPLEX64 `add_.Tensor` 消除 CPU 回退。

ATen 路径通过 `AclSparseHandleCache` 复用按 `device + stream` 缓存的 ACLSparse handle（进程退出时由 `release_cached_handles` 统一释放），并通过 `AclSparseWorkspace` 与 `RecordTensors` 管理设备内存生命周期；`aclsparseSpGEAM_nnz` 同步读取 `nnzC`，随后的 `aclsparseSpGEAM` 异步下发，不附加多余的 post-compute 同步。当 `alpha` 窄化到目标 dtype 后等于零时，使用窄化后的零值在设备上缩放 B 并以活跃单位系数归并，保留 PyTorch 要求的 B 侧坐标与 IEEE 语义。
