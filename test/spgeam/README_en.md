# SpGEAM Tests

## Test Description

The SpGEAM tests cover the three-stage `aclsparseSpGEAM*` C API, FP32/COMPLEX64 value types, INT32/INT64 index types, 0/1 index bases, zero-coefficient NaN/Inf isolation, empty-matrix boundaries, descriptor lifecycle, and error validation, together with CPU unit tests and NPU PyTorch end-to-end tests verifying `torch_extension` registration, multi-operator wheel routing, zero-scalar narrowing, and handle caching. For operator interfaces, supported specifications, and usage flows, see [SpGEAM Operator Description](../../sparse/spgeam/README_en.md).

## Directory Structure

```text
test/spgeam/
├── CMakeLists.txt
├── README.md
├── README_en.md
├── arch35/
│   └── spgeam_test.cpp          # C++ functional, boundary, and error tests
├── test_adapter_memory.py       # NPU C-API bridge peak memory lifecycle test
├── test_adapter_scalars.py      # NPU C-API bridge host scalar copy test
├── test_aten_out.py             # NPU ATen add.out / add_.Tensor tests
├── test_csr_indices.py          # CPU CSR/COO index conversion and validation tests
└── test_spgeam_routing.py       # CPU multi-op routing, alpha narrowing, and lazy JIT tests
```

## C++ Tests

Run on an Ascend 950PR device with the CANN 9.x development environment installed:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --soc=ascend950 --ops=spgeam --run --device=0
```

`spgeam_test` covers:

- Combined merges and repeated execution across FP32 and COMPLEX64, INT32 and INT64, 0-based and 1-based indexing, and DEFAULT and ALG1;
- Strict isolation of NaN/Inf entries in A when `alpha = 0, beta != 0`;
- Empty matrices (`m = 0, n = 0`, `m = 0, n > 0`, `m > 0, n = 0`) and multi-group scan boundaries (32/33/127/128/129/16383/16384/16385 rows);
- INT64 column indices beyond `INT32_MAX`, workspace guard bytes, invalid metadata/phase/aliasing checks, and descriptor lifecycle.

## Python and PyTorch End-to-End Tests

CPU-only unit tests can run directly without an NPU:

```bash
python3 -m pytest test/spgeam/test_csr_indices.py test/spgeam/test_spgeam_routing.py -v
```

NPU end-to-end tests require building `libops_sparse.so` first, then building and installing the `cann_ops_sparse` wheel:

```bash
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --torch_extension --ops=spgeam
python3 -m pip install build_out/cann_ops_sparse-*.whl --force-reinstall --no-deps

OPS_SPARSE_LIB_DIR="$PWD/build_out/lib64" \
python3 -m pytest test/spgeam/ -v
```
