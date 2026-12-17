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
export OPS_SPARSE_LIB_DIR=$(pwd)/build_out/lib64
python3 test/scatter_reduce_amax_amin/test_scatter_reduce.py
```

## 4. 运行官方 ATK 精度与功能验收

```bash
export OPS_SPARSE_LIB_DIR=/path/to/ops-sparse/build_out/lib64
export PYTHONPATH=/path/to/ops-sparse/test/scatter_reduce_amax_amin:${PYTHONPATH:-}
export DECEMBER_NPU_ADAPTER=december_npu_adapter

# 原生接口（200 固定 + 800 随机）
bash atk/generate_cases.sh --suite random
bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --suite random --pair cpu_npu --device 0

# Torch 接口（200 固定 + 800 随机，含前向与一阶反向）
bash atk/generate_cases.sh --surface torch --suite random
bash atk/run_accuracy_atk.sh --surface torch --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --surface torch --suite random --pair cpu_npu --device 0
```

## 5. 运行性能与内存采集对比

在具备官方性能测试套件的环境中，可按如下命令采集并比对 NPU 性能与峰值显存：

```bash
python3 performance/collect_npu.py --device 0 --output npu_result
python3 performance/compare_gpu_npu.py \
  --gpu gpu_baseline/gpu_performance.json \
  --npu npu_result/npu_performance.json \
  --output comparison
python3 performance/collect_npu.py --device 0 --memory-only --output npu_memory_500m
```
