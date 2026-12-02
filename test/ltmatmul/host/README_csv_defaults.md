# ltmatmul 可选激活参数 Host 回归

从仓库根目录运行：

```bash
g++ -std=c++17 -O2 -I. -Itest/frame test/ltmatmul/host/test_csv_defaults.cpp -o /tmp/ltmatmul_csv_defaults
/tmp/ltmatmul_csv_defaults test/ltmatmul/host/csv_defaults/ltmatmul_test.csv
```

14 行合法 32×32×32 FP32 输入通过真实 CSV 加载及 `LtMatmulGoldenRunWithEpilogue`，
覆盖 ReLU、GeLU、仅 GeLU scaling 和无激活。缺省尾列、显式空值和显式默认值应等价；显式零必须保留。
每行断言参数值以及全部 1024 个输出（绝对误差不超过 `1e-6`）。不运行 NPU。
