# 测试公共入口与可选性能模式

`test/frame/test_main.cpp` 是所有 CSV 驱动 GTest 套件的共享 `main()`；测试文件（`TEST_P`/`TEST_F`）不得自行定义 `main()`。

## 性能计时（issue #633 / #634）

默认行为不变（只跑功能用例）。设置环境变量后，公共 `main()` 会安装一个 `EmptyTestEventListener`，按用例输出墙钟耗时：

```bash
# 编译（以 A2/A3 为例）
bash build.sh --soc=ascend910_93 --ops=spsm,spmv
# 全量测试程序 + 每用例 3 次取最小值
bash scripts/ci/run_perf.sh
# 指定算子
bash scripts/ci/run_perf.sh spsm spmv
# 直接运行单个测试程序
SPARSE_PERF=1 ./build/test/spmv/spmv_test --gtest_repeat=3
```

输出示例：

```text
[PERF] case=SpsmCases/SpsmTest.TestCase/0 min_us=1234.5 avg_us=1500.2 runs=3
```

计时覆盖用例的完整链路（造数、H2D、算子 launch、D2H、golden 与比对），可作为任意架构（arch22/arch35）下的用例级时延基线；绝对值依赖机器，建议在同一台设备上做前后对比。`scripts/ci/run_perf.sh` 只负责输出计时结果，不做阈值判定（性能门禁见 issue #633）。

自动发现时，独立 main 等未输出计时数据的程序会标为 SKIP。显式指定的程序未输出计时数据，或整轮没有样本时，脚本返回非零。
