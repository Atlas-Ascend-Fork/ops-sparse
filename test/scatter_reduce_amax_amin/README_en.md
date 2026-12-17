# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin Test and Reproduction Guide

## 1. Build Operator Library and C++ Unit Tests

```bash
bash build.sh --ops=scatter_reduce_amax_amin --soc=ascend950 --run
```

Build artifacts are generated at `build_out/lib64/libops_sparse.so` and `build_out/include/cann_ops_sparse.h`.

## 2. Build and Install Torch Extension

```bash
export OPS_SPARSE_LIB_DIR=$(pwd)/build_out/lib64
bash build.sh --torch_extension --ops=scatter_reduce_amax_amin
pip install --no-deps --force-reinstall torch_extension/dist/cann_ops_sparse-*.whl
```

## 3. Run Standalone PyTorch NPU Smoke and Contract Tests

```bash
# Host-isolated dispatch and autograd regression tests (no NPU required)
python3 test/scatter_reduce_amax_amin/test_scatter_reduce_host.py

# NPU smoke and contract tests
export OPS_SPARSE_LIB_DIR=$(pwd)/build_out/lib64
python3 test/scatter_reduce_amax_amin/test_scatter_reduce.py
```

## 4. Run Official ATK Native / Torch Acceptance Suites

```bash
export OPS_SPARSE_LIB_DIR=/path/to/ops-sparse/build_out/lib64
export PYTHONPATH=/path/to/ops-sparse/test/scatter_reduce_amax_amin:${PYTHONPATH:-}
export DECEMBER_NPU_ADAPTER=december_npu_adapter

# Native C API suites (200 fixed + 800 random)
bash atk/generate_cases.sh --suite random
bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --suite random --pair cpu_npu --device 0

# Torch suites (200 fixed + 800 random, forward + first-order backward)
bash atk/generate_cases.sh --surface torch --suite random
bash atk/run_accuracy_atk.sh --surface torch --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --surface torch --suite random --pair cpu_npu --device 0
```
