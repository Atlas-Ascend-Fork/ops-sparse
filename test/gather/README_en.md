# Gather Test

## Test description

The Gather test covers the low-level C API `aclsparseGather` and the public entry `torch.index_select`, and verifies the value dtype, I32 indexes, base 0/1, dynamic scales, duplicate/disordered indexes, tail blocks, `nnz=0/1`, exception parameters,
input read-only, bitwise consistency, and non-default stream required by the four tasks. For the interface semantics, support scope, and restrictions, see the
[Gather operator description](../../sparse/gather/README_en.md) and the
[Torch Extension interface description](../../torch_extension/cann_ops_sparse/docs/en/gather.md).

## Directory structure

```text
test/gather/
├── CMakeLists.txt
├── README.md
├── gather_golden.h
├── gather_param.h
├── gather_stride_test.h
├── arch22/
│   ├── gather_npu_wrapper.h
│   ├── gather_test.cpp
│   └── gather_test.csv
├── arch35/
│   ├── gather_npu_wrapper.h
│   ├── gather_test.cpp
│   └── gather_test.csv
└── python/
    └── test_gather_torch_extension.py
```

## C++ Tests

On an Ascend 950PR products device with the CANN development environment installed, run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
CMAKE_BUILD_TYPE=Release bash build.sh --ops=gather --soc=ascend950 --run
```

The Atlas A2/A3 (arch22) tests use the same entry; set `--soc` to `ascend910b` or `ascend910_93` according to the actual platform.

The parameterized cases cover FP16, BF16, FP32, Complex64, and the existing FP64 compatibility path, and also cover I32/I64 and
base 0/1. The new contract tests specifically verify the bitwise consistency of the four dtypes required by the tasks, INF/NAN payload, input read-only,
repeated-execution consistency, empty vectors, and invalid descriptors, dtype, shape, base, index type, alias, and device pointers.

## PyTorch end-to-end test

Use mutually matched PyTorch 2.7+ and torch_npu 26.0.0+ environments. First build the main library and the minimal wheel, and then execute the tests from the installed
package:

```bash
CMAKE_BUILD_TYPE=Release bash build.sh --ops=gather --soc=ascend950
bash build.sh --torch_extension --ops=gather
python3 -m pip install --force-reinstall --no-deps build_out/cann_ops_sparse-*.whl

OPS_SPARSE_LIB_DIR=$PWD/build \
TORCH_EXTENSIONS_DIR=$PWD/.torch_extensions \
python3 -m pytest -q test/gather/python/test_gather_torch_extension.py
```

The C++ wrapper is JIT compiled at the first NPU call and needs to link `libops_sparse.so`. If the main library is in
`build_out/lib64`, set `OPS_SPARSE_LIB_DIR` to that directory accordingly.

The end-to-end test covers registration and delayed JIT, bitwise precision of the four dtypes, the public `aten::index_select` dispatch, dynamic boundaries,
disordered/duplicate indexes (including duplicate indexes longer than the input and tail blocks across segments), empty outputs, input read-only, alias,
segmented invocation on a non-default stream, and unsupported dtype, layout, shape,
stride, index type, dim, and autograd. It also verifies that positive and negative out-of-bounds indexes are rejected before the Gather Kernel is dispatched,
and that modifying the indexes in place or changing the input length invalidates the validated range cache.
The test accepts only NPU outputs, and there is no CPU result backfill path.
