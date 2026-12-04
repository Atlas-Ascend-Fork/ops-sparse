# SpGEMM Test

## Test description

The SpGEMM tests cover the multi-stage interfaces of `aclsparseSpGEMM*`, the supported data types and algorithms, the CSR output structure,
the state machine, and exception parameters, and verify NPU end-to-end invocation through the PyTorch public interfaces registered by `torch_extension`. For the operator interface, supported specifications, and invocation
flow, see [SpGEMM operator description](../../sparse/spgemm/README_en.md).

## Directory structure

```text
test/spgemm/
├── CMakeLists.txt
├── README.md
├── spgemm_golden.h
├── spgemm_param.h
├── arch22/                              # arch22
│   ├── spgemm_harness.h
│   ├── spgemm_ref.h
│   └── spgemm_test.cpp                  # C++ function and interface tests
├── arch35/                              # arch35
│   ├── spgemm_npu_wrapper.h
│   ├── spgemm_test.cpp                  # C++ function and interface tests
│   ├── spgemm_test.csv                  # Original parameterized regression test cases of the repository
│   └── spgemm_perf.cpp                  # Standalone performance test program
└── python/
    └── test_spgemm_torch_extension.py   # Torch Extension registration and end-to-end tests
```

## C++ Tests

Run on a device of the Ascend 950PR products with the CANN development environment installed:

```bash
source /usr/local/Ascend/cann/set_env.sh

cmake -S . -B build \
  -DSOC_VERSION=ascend950 \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TEST=ON \
  -DOP_LIST=spgemm
cmake --build build --target spgemm_test spgemm_perf --parallel

./build/test/spgemm/spgemm_test --gtest_color=no
```

`spgemm_test` covers FP16, BF16, FP32, and Complex64; DEFAULT, ALG1, ALG2, and ALG3;
non-zero beta and preset C accumulation; and scenarios such as insufficient workspace, repeated execution, and illegal stage invocation.

The performance program can specify the matrix size, the number of non-zero elements per row, the data type, the number of warm-up iterations, and the number of samples through the command line. For example:

```bash
./build/test/spgemm/spgemm_perf \
  --n 19717 --d 4 --dtype float32 --warmup 10 --samples 30
```

## PyTorch end-to-end tests

Use mutually matching PyTorch and torch_npu environments. First build the `libops_sparse.so` main library (the `--torch_extension` flow only builds the wheel and does not compile the main library), then build and install the `cann_ops_sparse` wheel,
and finally run with pytest:

```bash
bash build.sh --ops=spgemm --soc=<SOC *model*>
bash build.sh --torch_extension --ops=spgemm
python3 -m pip install build_out/cann_ops_sparse-*.whl --force-reinstall --no-deps

OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64 \
python3 -m pytest test/spgemm/python/ -v
```

The C++-side wrapper is JIT compiled by PyTorch at the first NPU call and needs to link `libops_sparse.so`.
`OPS_SPARSE_LIB_DIR` points to the build output directory; when it is not set, it falls back to the installed run package
under `$ASCEND_HOME_PATH/lib64`.

The tests cover interface registration (including "importing does not trigger JIT compilation"), the CSR/COO public paths, int32/int64 index conversion,
FP16/BF16/FP32/Complex64, `torch.sparse.addmm` with non-zero beta, structure boundaries and invalid inputs,
multiple devices and non-default streams, the wheel package contents, and the `torch_npu.sparse` namespace.
