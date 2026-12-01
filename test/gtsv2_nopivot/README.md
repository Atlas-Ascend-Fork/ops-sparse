# gtsv2_nopivot 测试

## Host golden 回归

在仓库根目录运行，`CANN_INCLUDE` 指向已有 CANN 安装的 `include` 目录：

```bash
g++ -std=c++17 -O2 -I. -Itest/frame -I"$CANN_INCLUDE" \
    test/gtsv2_nopivot/host/test_golden.cpp -o /tmp/gtsv2_nopivot_golden_test
/tmp/gtsv2_nopivot_golden_test
```

回归直接调用 `Gtsv2NopivotGolden`，断言 FP64 回代后一次转为 FP32 的解析解，
覆盖 RHS 缩放、多个 RHS、`ldb` padding 和普通三对角系统，共 10 项检查。
解析解的首分量在融合乘加下允许 FP64 舍入量级的残差（上限为 `8 × ε_double × RHS 缩放值`）。
其中两项从现有 `L0_3x1_diagdom` CSV 行读取 MERE/MARE 参数，验证解析解不再被错误的参考值拒绝。
本测试仅执行 Host golden 和精度比较，不初始化或访问 NPU。
