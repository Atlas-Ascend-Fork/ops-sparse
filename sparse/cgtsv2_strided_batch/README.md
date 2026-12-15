# aclsparseCgtsv2StridedBatch

在昇腾 950 上批量求解 `A × X = B`。每个 `A` 由下对角 `dl`、主对角 `d`、上对角 `du` 表示。RHS 位于 `x`，完成后原地写入 `X`。算子使用 complex64 无主元求解，数值验收覆盖有限、非奇异且稳定的输入。

## 公共接口

声明位于 [`cann_ops_sparse.h`](../../include/cann_ops_sparse.h)。`aclsparseCgtsv2StridedBatch_bufferSizeExt` 查询所需临时空间，`aclsparseCgtsv2StridedBatch` 将求解任务提交到 handle 绑定的流。

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* x, int batchCount, int batchStride,
    size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    aclsparseComplex64* x, int batchCount, int batchStride, void* workspace);
```

| 参数 | 位置 | 约定 |
|---|---|---|
| `handle` | Host | 有效的 ACLSparse handle，并已绑定执行流 |
| `m` | Host | 每个系统的阶数，至少为 3 |
| `batchCount` | Host | 独立系统数，至少为 1 |
| `batchStride` | Host | 相邻系统起点的间隔，按 complex64 元素计，至少为 `m` |
| `dl`、`d`、`du` | Device | 只读的 complex64 系数，均按 `batchStride` 分批 |
| `x` | Device | complex64 RHS 与解共用，填充区保持原值 |
| `bufferSizeInBytes` | Host | 由查询接口写入所需 workspace 字节数 |
| `workspace` | Device | 按查询结果分配。非零大小要求 128 B 对齐 |

第 `b` 个系统的首元素下标为 `b × batchStride`，每个缓冲区至少容纳 `(batchCount - 1) × batchStride + m` 个复数元素。每批 `dl` 的第一个有效元素和 `du` 的最后一个有效元素应为零。`x` 的访问范围不能与任一系数范围重叠。非零 workspace 的访问范围应与所有 I/O 缓冲分离。

## 调用顺序与生命周期

1. 通过 `aclsparseSetStream` 绑定有效执行流，准备四个设备缓冲。
2. 以同一组参数调用 `bufferSizeExt`。查询返回零字节时可传入空 workspace。
3. 分配足够容量并满足 128 B 对齐，再调用求解接口。在流执行完毕前保持 I/O 和 workspace 存活。读取解前同步流或使用相应事件完成依赖。
4. 重复求解同一个系统前，把原始 RHS 恢复到 `x` 的有效区域。

接口成功返回表示任务已经提交。尺寸非法、跨度计算溢出、地址未对齐或缓冲区重叠时返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，空 handle 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`。查询和求解都依赖已初始化的设备与执行流。使用裸指针接口时，调用者须确保各缓冲区容量充足。

## 构建和测试

在 Ascend 950 上配置 CANN 后，按[测试说明](../../test/cgtsv2_strided_batch/README.md)构建并运行测试。正式自验在 950PR 上完成，950DT 为兼容目标。
