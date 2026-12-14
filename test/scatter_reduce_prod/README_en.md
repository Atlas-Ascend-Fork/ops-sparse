# aclSparseScatterReduce_prod Test and Verification Guide

This directory contains C++ GTest unit tests, contract/boundary verification scripts, 203-case performance benchmarks, and native-inclusive HBM / L2 memory verification scripts for `aclSparseScatterReduce_prod` on Ascend 950PR (`arch35`).

## Directory Structure

```text
test/scatter_reduce_prod/
├── CMakeLists.txt                       # GTest build configuration (arch35)
├── README.md                            # Chinese test guide
├── README_en.md                         # This document
├── arch35/
│   └── scatter_reduce_prod_test.cpp     # C++ GTest (public C ABI, 9 dtypes, paths, zero-factor backward, errors, L2 query)
├── verify_contracts.py                  # Torch registration, 9 dtypes, 0D-4D strided, zero-factor/non-finite bwd, determinism, multi-stream
├── run_torch_accuracy_standalone.py     # Official ATK Torch fixed-200 + random-800 runner (Level1 AI_VECTOR_CORE route check)
├── bench_203_cases.py                   # Frozen 203-case (341 phases) Level1 profiler + Event benchmark vs GPU CSV
├── native_alloc_trace.c                 # LD_PRELOAD aclrtMalloc/aclrtFree native HBM peak tracer
└── verify_memory_l2.py                  # P-001/P-002/P-003 and MEM-001 (>500 MiB) peak memory & L2 workspace check
```

## 1. Build Operator Library and C++ GTest

```bash
source /usr/local/Ascend/cann/set_env.sh
cd <OPS_SPARSE_ROOT>
bash build.sh --ops=scatter_reduce_prod --soc=ascend950 --run
```

Incremental build (use `-j8` inside 32 GiB containers):

```bash
cmake --build build --target ops_sparse scatter_reduce_prod_test -j8
cmake --install build --prefix build_out
LD_LIBRARY_PATH="$PWD/build_out/lib64:$LD_LIBRARY_PATH" \
  ./build/test/scatter_reduce_prod/scatter_reduce_prod_test
```

## 2. Build and Load Torch C++ Extension

```bash
source /usr/local/Ascend/cann/set_env.sh
export MAX_JOBS=8
export LD_LIBRARY_PATH="<OPS_SPARSE_ROOT>/build_out/lib64:$LD_LIBRARY_PATH"
export PYTHONPATH="<OPS_SPARSE_ROOT>/sparse/scatter_reduce_prod/torch_extension:$PYTHONPATH"
python3 -c "import scatter_reduce_prod as m; ext = m.load_extension(); print(ext.__file__)"
```

## 3. Run Contract, Performance, and Memory Verification

```bash
python3 test/scatter_reduce_prod/verify_contracts.py /tmp/contracts_report.json

python3 test/scatter_reduce_prod/bench_203_cases.py \
  --test-dir <TASK_DIR>/test_cases --device 0 --warmup 10 --repeat 30 \
  --output /tmp/npu_perf_203.json

gcc -shared -fPIC -O2 test/scatter_reduce_prod/native_alloc_trace.c \
  -o /tmp/libnative_alloc_trace.so -ldl -lpthread
LD_PRELOAD=/tmp/libnative_alloc_trace.so \
  python3 test/scatter_reduce_prod/verify_memory_l2.py \
  --test-dir <TASK_DIR>/test_cases --device 0 --output /tmp/memory_l2_report.json
```
