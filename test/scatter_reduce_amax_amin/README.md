# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 测试与复现说明

## 1. 编译算子库与 C++ 单元测试

```bash
bash build.sh --ops=scatter_reduce_amax_amin --soc=ascend950 --run
```

编译产物位于 `build_out/lib64/libops_sparse.so` 与 `build_out/include/cann_ops_sparse.h`。

## 2. 编译并安装 Torch Extension

```bash
export OPS_SPARSE_LIB_DIR=$(pwd)/build_out/lib64
bash build.sh --torch_extension --ops=scatter_reduce_amax_amin
pip install --no-deps --force-reinstall torch_extension/dist/cann_ops_sparse-*.whl
```

## 3. 运行独立 PyTorch NPU 冒烟与契约测试

```bash
# Host 隔离回归（无需 NPU）
python3 test/scatter_reduce_amax_amin/test_scatter_reduce_host.py

# NPU 真机冒烟与契约测试
export OPS_SPARSE_LIB_DIR="$PWD/build_out/lib64"
export LD_LIBRARY_PATH="$OPS_SPARSE_LIB_DIR:$LD_LIBRARY_PATH"
python3 test/scatter_reduce_amax_amin/test_scatter_reduce.py
```

原版 TorchNPU 独立验证需要先在仓库根目录构建并指定 sum/mean 的 ATen 适配库。复用构建目录时显式选择两个算子，并使用同一次构建的主库和适配库。

```bash
cmake -S . -B build -DSOC_VERSION=ascend950 \
  '-DOP_LIST=scatter_reduce;scatter_reduce_amax_amin' \
  -DBUILD_TORCH_SCATTER_REDUCE=ON -DSCATTER_REDUCE_ATEN_REGISTRATION=ON
cmake --build build --target ops_sparse ops_sparse_scatter_torch -j8
export OPS_SPARSE_LIB_DIR="$PWD/build"
export LD_LIBRARY_PATH="$OPS_SPARSE_LIB_DIR:$LD_LIBRARY_PATH"
export OPS_SPARSE_SCATTER_TORCH_LIB="$PWD/build/torch_npu/libops_sparse_scatter_torch.so"
test -f "$OPS_SPARSE_LIB_DIR/libops_sparse.so" && test -f "$OPS_SPARSE_SCATTER_TORCH_LIB"
python3 test/scatter_reduce_amax_amin/test_scatter_reduce.py
```

## 4. GoogleTest 固定与随机精度回归

原生测试目标包含 200 个固定用例和 800 个可复现的随机用例。每项均在设备上执行前向和一阶反向，并逐元素校验输出、输入梯度和源梯度。用例由仓内代码生成，不依赖外部 ATK 数据，也不等同于官方验收集。Torch 接口仍通过 Python 测试独立验证。

```bash
# 常规 --run 已包含这两组测试。也可在仓库根目录按组复测。
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
./build/test/scatter_reduce_amax_amin/scatter_reduce_amax_amin_test --gtest_filter='Fixed200/*'
./build/test/scatter_reduce_amax_amin/scatter_reduce_amax_amin_test --gtest_filter='SeededRandom800/*'
```

以下性能和内存采集命令需要另行准备官方测试工具及数据。

## 5. 运行性能与内存采集对比

`performance/collect_npu.py` 和 `performance/compare_gpu_npu.py` 不在本仓库中。需另行取得包含这些脚本的官方性能测试套件、测试数据及 GPU 基线，并按该套件要求配置环境。在套件根目录执行以下命令，示例中的相对路径均相对于该目录。

```bash
cd "${PERFORMANCE_SUITE_ROOT:?Set PERFORMANCE_SUITE_ROOT first}"
test -f performance/collect_npu.py && test -f performance/compare_gpu_npu.py
python3 performance/collect_npu.py --device 0 --output npu_result
python3 performance/compare_gpu_npu.py \
  --gpu gpu_baseline/gpu_performance.json \
  --npu npu_result/npu_performance.json \
  --output comparison
python3 performance/collect_npu.py --device 0 --memory-only --output npu_memory_500m
```
