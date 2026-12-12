# SpVV 架构验证和共用性能测试

将 `test/spvv/arch35/spvv_test.cpp` 分别链接到 arch22 和 arch35 的库，再用 `--arch22-common` 运行相同的输入以进行对照。

在已安装 CANN 的 Linux 主机上，从仓库根目录运行以下示例，并将库目录设置为对应的构建产物目录。

```sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export SPARSE_LIB_DIR=/absolute/path/to/matching/library/directory
g++ -std=c++17 -O2 test/spvv/arch35/spvv_test.cpp \
  -Iinclude -I"$ASCEND_HOME_PATH/include" \
  -L"$SPARSE_LIB_DIR" -L"$ASCEND_HOME_PATH/lib64" \
  -Wl,-rpath,"$SPARSE_LIB_DIR" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
  -lops_sparse -lascendcl -o spvv_fixture
./spvv_fixture --arch22-common --warmup 20 --iterations 100 --batch-size 32 --prime-iterations 64 > common.csv
```

arch22 和 arch35 使用相同的源码、编译参数、预热次数和迭代次数。按 `(case,nnz,size,dtype,index,base,op,order)` 匹配结果，并在 CSV 旁记录 SoC、库版本和 Toolkit 版本。各运行三轮，比较每侧各用例三轮中位数的中位数。逐项对照性能阈值，并保留每轮数据。

采样次数为偶数时，`median_us` 取中间偏大的样本。结果还包括 `mean_us` 和 `min_us`。每批调用通过句柄显式 stream 上的一对 ACL Event 计时，并将耗时除以批次调用次数。计时涵盖该调用在流上下发的全部工作，包括结果清零，且不包含测试数据分配、输入复制、校验复制和预热。测试套件在首次精度检查后、计时采样前进行预运行。这些数据反映设备时间线上的耗时。实际性能数据以硬件运行结果为准。

```sh
# 完整测试矩阵：3 种输入类型 × 2 种索引宽度 × 2 种基址 × 48 个用例。
./spvv_fixture --warmup 10 --iterations 100 > arch35.csv
# 覆盖小规模首次调用、覆盖写入、抵消和边界/尾块。
./spvv_fixture --smoke --iterations 2 --warmup 0
# 选择可重复的指定用例进行测试和定位。
./spvv_fixture --arch22-common --case singleton --case cancel
# 仅运行 arch35 complex64 共轭点积正确性检查。
./spvv_fixture --conjugate
```

设置 `SPARSE_TEST_PRESMOKE=1` 也会选择小规模测试矩阵。测试使用设备 0。arch35 默认使用可重复的无序唯一索引。为符合现有 arch22 契约，`--arch22-common` 在两端均选择升序唯一的 I32、0 基、FP32/FP16、NON_TRANSPOSE 输入，每种数据类型运行 35 个用例。索引覆盖均匀、稠密、带状、簇状和步进分布，包括超过 1600 万元素的向量和 262144 个非零元素两侧的边界。稠密向量按连续内存存储，stride 为 1。arch35 测试矩阵还检查跨 warp 和 tile 的强抵消、有符号无穷、正负无穷相加以及 NaN，并覆盖 131072 个非零元素的下发边界和大幅值乘积抵消。索引均唯一且在有效范围内。

有限输入使用三种输入类型均可精确表示的二进制小数，使 FP64 CPU 求和成为实际存储操作数的参考值。该测试集不覆盖任意 FP16/BF16 舍入和次正规数。确定性 xorshift 种子为 `0x53505656`，不使用标准库随机分布。

实数输入的结果和计算类型为 FP32。验证遵循 `ops-precision-standard/references/float_compute.md` 中的 FP32 列，绝对误差须满足 `2^-16 + 2^-10 * abs(golden)` 和上限 `max(0.01, 32 * ULP(golden_fp32))`。单个标量须独立通过，以满足 0.99 的匹配比例。每组配置在首次下发前将输出设为非零哨兵值，随后取反当前输入并替换输出哨兵值，再次下发，并在所有计时重复结束后再次检查，用于发现陈旧结果或意外累加。每次回读前均同步句柄流。测试覆盖异步接口调用，不检查 Host 返回耗时。

默认 arch35 测试集还以双精度复数参考值检查 complex64 普通点积和共轭点积，对实部和虚部分别应用 FP32 容差。测试覆盖两种索引宽度和基址、空输入、warp 和核边界、抵消、结果复用及输出缓冲区边界。这些检查在 CSV 计时循环外执行。
