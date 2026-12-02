# INT8 Host epilogue 回归

在仓库根目录运行：

```bash
g++ -std=c++17 -O2 -I. test/ltmatmul/host/test_int8_epilogue.cpp -o /tmp/ltmatmul_int8_epilogue
/tmp/ltmatmul_int8_epilogue
```

85 项检查直接调用正式 golden，覆盖标量/逐行向量缩放、bias、GeLU、默认 ReLU、
INT32/INT8 输出、饱和转换、A/B 剪枝输入及回退分支。
32×32×32 输入的点积为 1 时，`alpha=0.4, bias=0.4` 应在最终转换后得到 1；
加上 `GeLU scaling=10` 后应得到 6。测试逐元素精确断言整数结果。
另用 32×2112×32 的 2:4 稀疏矩阵保护无 epilogue 时的 INT32 精确缩放路径。

带 `NpuPrune` 名称的 golden 入口只接收已经在 Host 的数组；此回归不调用 NPU 或模拟剪枝设备行为。
本修复保留 INT8 golden 原有的 ReLU clamp-to-threshold 定义，不解决其与 FP32 golden 的非零阈值契约分歧。
