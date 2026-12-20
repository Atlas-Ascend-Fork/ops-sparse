# CgtsvInterleavedBatch API 测试

## 测试概述

本目录通过公共接口 `aclsparseCgtsvInterleavedBatch_bufferSizeExt`、`aclsparseCgtsvInterleavedBatch` 在 NPU 上执行测试，覆盖 algo=0（Thomas）、algo=1（部分选主元 LU）和 algo=2（QR）。测试复用 `test/frame` 的 GTest/CSV、句柄和设备缓冲等基础设施；参考解由独立的 complex128 带状 QR 计算，不复用设备运算。

## 构建与运行

在对应 CANN 环境下，从仓库根目录执行：

```bash
bash build.sh --ops=cgtsv_interleaved_batch --soc=ascend950 --run --device=0
```

设备号按实际环境选择。直接运行测试二进制时，应在其构建目录下执行，以便读取 `cgtsv_interleaved_batch_test.csv`。

## 测试文件

| 文件 | 用途 |
| --- | --- |
| `CMakeLists.txt` | 注册 GTest 构建 |
| `arch35/cgtsv_interleaved_batch_test.cpp` | CSV 参数化用例和接口契约测试 |
| `arch35/cgtsv_interleaved_batch_extreme_test.cpp` | 极端场景测试（CgtsvExtremeTest） |
| `arch35/cgtsv_interleaved_batch_test.csv` | 确定性数值参数，共 119 条（L0 18 条、L1 90 条、L2 11 条） |
| `arch35/cgtsv_interleaved_batch_npu_wrapper.h` | Device 输入准备和公共接口调用 |
| `cgtsv_interleaved_batch_param.h` | CSV 参数加载和系统构造方式 |
| `cgtsv_interleaved_batch_golden.h` | 独立的 complex128 带状 QR 参考解 |

## 覆盖说明

共 141 项 GTest：119 条 CSV 参数化用例、15 项接口契约测试和 7 项极端场景测试（CgtsvExtremeTest）。

每条 CSV 用例都会检查查询与求解的返回状态、工作区大小为 128 的倍数、dl/d/du 求解后逐位不变，然后按下面的规则核对解。

CSV 用例按系统的构造方式分类：

- `dominant`：严格对角占优的随机复数系统，三种算法都稳定。
- `known_solution`：有界复数系数，主对角线为 2 + |dl| + |du|，右端项由已知解给出。
- `pivot`：交替做 2^20 和 2^-20 行缩放，使部分选主元真正发生交换。
- `modulus_tie`：|dl[i]| 与 |d[i-1]| 模长相等，选主元比较落在边界上。
- `imaginary`：纯实或纯虚系数，覆盖复数除法的坐标轴快路径。
- `scaled_large`、`scaled_tiny`：按 2^100 或 2^-100 缩放，使 |z|^2 溢出或下溢，必须走 Smith 缩放。
- `zero_pivot`：首个主元恰为零。algo=0 按约定产生非有限值，algo=1/2 仍得到正确解。
- `signed_zero`：解的偶数行为 (-0, 0)。
- `nan_rhs`、`inf_rhs`、`singular`：仅 batch 0 被污染，不参与比较；其余 batch 仍是良定系统，照常核对。

解的判定分三步：

1. 实部、虚部分别按混合容差比较：`|actual - golden| <= 2^-13 + 2^-13 * |golden|` 的比例不低于 0.99，最大有限绝对误差不超过 `max(1e-2, 32 * ULP)`。
2. 参考解的相对残差小于 1e-12。
3. 设备解的相对残差小于 1e-4。

接口契约测试直接调用公共接口，覆盖以下行为：

- 空 handle、空指针和非法规模被拒绝。
- 非法 algo 被明确拒绝，不会被替换成其他算法。
- 尺寸乘法溢出在访问内存之前被拒绝。
- 工作区查询不读取数据指针，查询到的大小足够求解使用。
- 工作区必须非空且按 128 字节对齐，最大规模下不超过 8 MiB。
- 交错寻址 `offset(row, batch) = row * batchCount + batch` 的手算用例。
- 重复调用的结果逐位一致，大批量下多轮处理的结果正确。
- 带外的 `dl[0]`、`du[m-1]` 被写成 NaN 或 Inf 时，三种算法的解都不受影响。
