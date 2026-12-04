# SpSM Test

## Test description

The SpSM tests cover the multi-stage interfaces of `aclsparseSpSM*` and `aclsparseSpSMUpdateMatrix`, and verify sparse triangular solving with CSR, CSC, and COO on arch35. The coverage includes FP32 and complex64, the N/T/H combinations of `opA`/`opB`, LOWER/UPPER,
UNIT/NON_UNIT, ROW/COL dense layouts, Host/Device pointer mode, in-place solving, value updates, asynchronous stream
semantics, and exception lifecycles. For the operator specifications, interface constraints, and invocation flow, see
[the SpSM operator description](../../sparse/spsm/README_en.md).

## Directory structure

```text
test/spsm/
├── CMakeLists.txt
├── README.md
└── spsm/
    ├── spsm_fp16_util.h                # FP16 data conversion helper functions
    ├── spsm_golden.h                   # Eigen FP64/complex128 Golden
    ├── spsm_param.h                    # CSV parameter parsing
    ├── spsm_verify.h                   # Accuracy criteria of the task document
    └── arch35/
        ├── spsm_npu_wrapper.h          # NPU interface invocation wrapper
        ├── spsm_test.cpp               # Parameterized C++ UT/ST
        ├── spsm_test.csv               # Basic and specific parameter test cases
        ├── spsm_extended_test.cpp       # arch35 specific, boundary, and lifecycle tests
        └── spsm_perf.cpp                # Standalone performance test program
```

## Environment requirements

- A device of the Ascend 950PR products
- A CANN development environment matching the repository version
- Eigen3 (provided by the project dependency configuration when building the tests)

Load the CANN environment before execution, for example:

```bash
source /usr/local/Ascend/cann/set_env.sh
```

When the actual installation path differs, load the `set_env.sh` under the corresponding CANN installation directory.

## Compilation and running

Run in the repository root directory:

```bash
bash build.sh --ops=spsm --soc=ascend950 --run
```

You can also run it separately after the build completes:

```bash
(cd build/test/spsm && ./spsm_test --gtest_color=no)
```

The current complete arch35 test target contains 256 tests. The test results are subject to the GTest process exit code and the generated XML;
to keep the report, run:

```bash
(cd build/test/spsm && ./spsm_test \
  --gtest_color=no \
  --gtest_output=xml:spsm-test-report.xml)
```

The test division is as follows:

| Test category | Test entry | Main coverage |
| --- | --- | --- |
| Parameterized function and accuracy | `spsm_test.cpp`, `spsm_test.csv` | Data types, sparse formats, transposes, fill modes, diagonal types, and dense layouts |
| CSC/COO format regression | `SpsmFormatRegressionTest` | Independent combinations of LOWER/COL and UPPER/ROW, transposes, base 1, out-of-order and repeated diagonal coordinates, compared with the Eigen reference solution |
| Interface contracts and exceptions | `SpsmExceptionTest` | Null pointers, sizes, types, algorithms, leading dimension, stage order, and invalid update |
| Lifecycle and memory boundaries | `SpsmExtendedTest` | Workspace size and lifecycle, plan after destruction, independent stream, address overlap, and asynchronous return |
| Performance | `spsm_perf` | Device-side time of Analysis, Update, and Solve, and the workspace bytes |

## Performance test

The performance program is built as an independent target and does not depend on GTest. First complete the SpSM project configuration, and then run:

```bash
cmake --build build --target spsm_perf -j
./build/test/spsm/spsm_perf \
  --m 4096 --rhs 32 --nnz-per-row 8 \
  --format csr --dtype fp32 --warmup 5 --samples 30
```

`--format` supports `csr`, `csc`, and `coo`, and `--dtype` supports `fp32` and `complex64`. To cover all combinations:

```bash
for format in csr csc coo; do
  for dtype in fp32 complex64; do
    ./build/test/spsm/spsm_perf --format "${format}" --dtype "${dtype}"
  done
done
```

The program uses ACL runtime events for timing and outputs a single-line JSON. `analysis_*_us`, `update_*_us`, and `solve_*_us`
give the min, median, mean, and p90 of each stage; `workspace_bytes` is the workspace size returned by BufferSize,
and `input_output_bytes` is the number of device bytes occupied by the sparse matrix and B/C data of this test case. For performance comparison, fix the device, CANN version,
matrix parameters, number of warm-up iterations, and number of samples.

## Accuracy judgment

The reference result uses the actual FP32 inputs and is computed with Eigen FP64/complex128. The real and imaginary parts are checked separately:

- `rtol = 2^-13`
- `atol = 2^-13`
- The element match rate is not lower than 99%
- The absolute error of each element does not exceed `max(0.01, 32 ULP)`
- NaN must correspond to NaN, and Inf must correspond with the same sign

The specific tests also cover out-of-order and repeated coordinates, different index bases, BufferSize/Analysis with empty values, repeated solving after Update, the workspace lifecycle, an independent stream, B/C address overlap, and deterministic results.
