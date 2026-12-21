# aclSparseScatterReduce_prod 测试与自验证说明

本目录包含 `aclSparseScatterReduce_prod`（Ascend 950PR / arch35）的 C++ GTest 单元测试、契约与边界回归脚本、性能基准脚本以及 native-inclusive HBM / L2 内存验证脚本。

## 目录结构

```text
test/scatter_reduce_prod/
├── CMakeLists.txt                       # GTest 编译配置
├── README.md                            # 本文档
├── arch35/
│   └── scatter_reduce_prod_test.cpp     # C++ GTest（公共 C ABI、9 dtype、4 路径、零因子反向、异常码与 L2 属性查询）
├── verify_contracts.py                  # Torch 注册、9 dtype/0D-4D/strided、零因子/非有限反向、确定性、多流与异常恢复验证
├── run_torch_accuracy_standalone.py     # 官方 ATK Torch 固定 200 + 随机 800 套件（Level1 AI_VECTOR_CORE 路由核验）执行脚本
├── bench_203_cases.py                   # 203 条冻结性能用例（341 phases）Level1 profiler + Event 基准与 GPU 对标脚本
├── native_alloc_trace.c                 # LD_PRELOAD 级 aclrtMalloc/aclrtFree 原生 HBM 峰值追踪库
└── verify_memory_l2.py                  # P-001/P-002/P-003 与 MEM-001（>500 MiB）额外峰值及 L2 工作区验收脚本
```

## 1. 编译算子库与 C++ GTest

执行前将环境变量 `OPS_SPARSE_ROOT` 设置为本仓库的绝对路径。性能和内存验证还需将 `TASK_DIR` 设置为外部官方测试数据所在的任务目录，其下应包含 `test_cases/`。以下仓内脚本均从仓库根目录运行。

```bash
source /usr/local/Ascend/cann/set_env.sh
cd "${OPS_SPARSE_ROOT:?Set OPS_SPARSE_ROOT first}"
bash build.sh --ops=scatter_reduce_prod --soc=ascend950 --run
```

增量构建（建议在 32 GiB 容器中将并发度控制在 `-j8`）：

```bash
cmake --build build --target ops_sparse scatter_reduce_prod_test -j8
cmake --install build --prefix build_out
LD_LIBRARY_PATH="$PWD/build_out/lib64:$LD_LIBRARY_PATH" \
  ./build/test/scatter_reduce_prod/scatter_reduce_prod_test
```

## 2. 构建并加载 Torch C++ 扩展（PrivateUse1 / AutogradPrivateUse1）

```bash
source /usr/local/Ascend/cann/set_env.sh
export MAX_JOBS=8
export LD_LIBRARY_PATH="${OPS_SPARSE_ROOT:?Set OPS_SPARSE_ROOT first}/build_out/lib64:$LD_LIBRARY_PATH"
export PYTHONPATH="${OPS_SPARSE_ROOT:?Set OPS_SPARSE_ROOT first}/sparse/scatter_reduce_prod/torch_extension:$PYTHONPATH"
python3 -c "import scatter_reduce_prod as m; ext = m.load_extension(); print(ext.__file__)"
```

如需在独立子进程（如 ATK、`performance/collect_npu.py --memory-worker`）中自动加载扩展，可将编译生成的 `_cann_ops_sparse_scatter_reduce_prod*.so` 拷贝至当前 venv 的 `site-packages/` 并配置 `.pth` 启动钩子（详见 `sparse/scatter_reduce_prod/torch_extension/scatter_reduce_prod.py`）。

## 3. GoogleTest 固定与随机精度回归

原生测试目标包含 200 个固定用例和 800 个可复现的随机用例。每项均在设备上执行前向和一阶反向，并逐元素校验输出、输入梯度和源梯度。用例由仓内代码生成，不依赖外部 ATK 数据，也不等同于官方验收集。Torch 接口仍通过 Python 测试独立验证。

```bash
# 常规 --run 已包含这两组测试。也可在仓库根目录按组复测。
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
./build/test/scatter_reduce_prod/scatter_reduce_prod_test --gtest_filter='Fixed200/*'
./build/test/scatter_reduce_prod/scatter_reduce_prod_test --gtest_filter='SeededRandom800/*'
```

以下性能和内存采集命令需要另行准备官方测试数据。

## 4. 契约、性能（203 用例 / 341 Phases）与内存 / L2 自验证

```bash
# 全量契约、零因子/非有限反向、确定性与多流验证
python3 test/scatter_reduce_prod/verify_contracts.py /tmp/contracts_report.json

# 203 条冻结性能用例（warmup=10, repeat=30, Level1 Kernel + Event）
python3 test/scatter_reduce_prod/bench_203_cases.py \
  --test-dir "${TASK_DIR:?Set TASK_DIR first}/test_cases" --device 0 --warmup 10 --repeat 30 \
  --output /tmp/npu_perf_203.json

# 编译 native HBM 分配追踪器并运行 P-001/P-002/P-003 与 MEM-001（>500 MiB）内存+L2 验收
gcc -shared -fPIC -O2 test/scatter_reduce_prod/native_alloc_trace.c \
  -o /tmp/libnative_alloc_trace.so -ldl -lpthread
LD_PRELOAD=/tmp/libnative_alloc_trace.so \
  python3 test/scatter_reduce_prod/verify_memory_l2.py \
  --test-dir "${TASK_DIR:?Set TASK_DIR first}/test_cases" --device 0 --output /tmp/memory_l2_report.json
```
