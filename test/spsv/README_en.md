# SpSV Test (arch22)

The tests use the GTest build and run entry point of the repository. For the production interfaces and restrictions, see
[the arch22 interface description](../../sparse/spsv/arch22/README_en.md).
`ascend910b*` of the Atlas A2 products and `ascend910_93*` of the Atlas A3 products both select arch22;
the existing arch35 tests are built independently in their corresponding directory.

The arch22 source code is organized into `host/` and `kernel/`; this directory keeps the native GTest entry point.
The corresponding internal header file paths are added only to the arch22 build configuration of `spsv_test`.

## Build and run

Run from the repository root directory, using the CANN environment matching the target device. The following environment script paths are subject to the actual installation locations:

```bash
source /usr/local/Ascend/cann/set_env.sh
SOC=ascend910b3
# Atlas A3 products: SOC=ascend910_93; when a specific suffix exists, use the actual SOC name matching the environment
BUILD_DIR="$PWD/build-$SOC"
cmake -S . -B "$BUILD_DIR" -DSOC_VERSION="$SOC" -DOP_LIST=spsv -DBUILD_TEST=ON
cmake --build "$BUILD_DIR" -j2
LD_LIBRARY_PATH="${BUILD_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" SPSV_TEST_DEVICE_ID=0 \
    "$BUILD_DIR/test/spsv/spsv_test"
```

At run time, put the build directory at the front of `LD_LIBRARY_PATH` to ensure that the currently built
`libops_sparse.so` is loaded, avoiding the missing SpSV symbol error when loading the already installed CANN version.
You can also use the repository entry point `bash build.sh --soc=ascend910b --ops=spsv --run` to build and run the tests.

You can use the standard GTest option `--gtest_filter` to select test groups, or use `--gtest_output=xml:*path*`
to save the run results; no additional report directory configuration is needed.

## Test scope

| Content | Entry or filter |
| --- | --- |
| Four formats, N/T/H, dtype, fill/diag, base, pointer mode, in-place, and update | [spsv_test.cpp](arch22/spsv_test.cpp), `CoreMatrix/*:SpSVArch22Matrix.*` |
| Normalization, index and values permutation, protected areas, and repeated Analysis | `SpSVArch22Normalization.*` |
| Parameter exceptions, descriptor binding, and asynchronous resource lifecycle | `SpSVArch22Test.*:SpSVArch22Parameters.*:SpSVArch22Lifecycle.*:SpSVArch22Lifetime.*` |
| Public memory query results, capability degradation, and full buffer boundaries | `SpSVArch22Memory.*:SpSVArch22Test.PublicRangeChecksLiveAllocationAndOffsets:SpSVArch22Test.*Spans` |
| Numerical ranges, cancellation, and repeated diagonal accumulation | [spsv_range_tests.h](arch22/spsv_range_tests.h), [spsv_duplicate_diagonal_tests.h](arch22/spsv_duplicate_diagonal_tests.h), `SpSVArch22Range.*:DuplicateCancellation/*:SpSVArch22DuplicateLowPart.*` |

The CPU reference solutions of FP32/complex64 are computed with FP64/complex128. The numerical specific tests also check finite results,
ULP errors, and repeated execution consistency. The lifecycle negative test cases are executed by the parent test in a separate process with sub-tests, and the exit codes are checked,
without inheriting the runtime threads of the already initialized ACL process.

## Accuracy judgment basis

This directory adopts the specific accuracy requirements of the CANN community task "09-9: aclsparseSpSV operator development (A2/A3)".
For the task source, see [the community task document index](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/docs/README.md#9月份发放的任务).
The specific parameters are also recorded in [the design document "Accuracy standard/Performance standard" of SpSV on the Atlas A2 products and Atlas A3 products](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/tasklist/09-9-aclsparseSpSV-A2A3/qq_69884268/docs/design.md) of the community task repository.
Section 3.2 "Accuracy requirements" of the aclsparseSpSV Operator Development (A2/A3) Task Document stipulates:

- FP32 uses the FP64 Golden; complex64 uses the complex128 Golden, and the real and imaginary parts are compared separately.
- The mixed tolerance is `|actual - golden| <= 2^-16 + 2^-10 * |golden|`, and the match rate is at least 99%.
- The absolute error at each finite value comparison point must also not exceed `max(1e-2, 32 * ULP(golden))`;
  the ULP is computed on the value narrowed to the output FP32 component.

`Verify` in `spsv_test.cpp` performs the preceding tolerance and absolute error checks on each output component,
requiring 100% of components to pass, which is stricter than the 99% match rate required by the specific task; NaN/Inf is checked by the category and sign of the reference result.
The numerical range specific tests also verify the overflow semantics of the finite Golden narrowed to the output type.

The preceding `atol=2^-16` and `rtol=2^-10` come from the SpSV task specific requirements and cannot be referenced as the opbase general FLOAT32 threshold.
The general FLOAT32 threshold of section 2.2 of the current [opbase mixed tolerance standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
is `atol=rtol=2^-13`. The tolerance curves of the two differ, and one standard cannot be broadly regarded as
strictly stricter than the other as a whole; the SpSV task regression of this directory is judged according to the preceding specific parameters.

## Memory boundary tests

The memory boundary tests use the public `aclrtMemGetAddressRange`; the pure Host result judgment test cases cover success,
`ACL_ERROR_RT_FEATURE_NOT_SUPPORT`, other query errors, range out-of-bounds, and integer wraparound, without submitting a Kernel.
The live allocation test cases validate according to the actual range returned by the public query, and allow the allocated range to be greater than the requested number of bytes.
The full buffer test cases place the input or output at the tail of the publicly allocated range, covering the offset/index/value arrays of the four formats,
the FP32/complex64 vectors and the device-side alpha, GENERAL stored values, and the m values of DIAGONAL.
They separately check that the request is rejected when the capacity is 4 bytes less than required, and that Analysis or update and solve work normally when the capacity is exactly sufficient.
When the public range query is not supported, the full buffer test cases are explicitly marked as skipped; the release workspace negative test case is marked as skipped by the parent test,
and no sub-process is started.
The sub-tests query again before and after release; when the public check cannot prove that the released address will be rejected, it reports a failure and stops,
avoiding calling Solve or UpdateMatrix on the released workspace. The caller must still ensure that the buffer capacity and the asynchronous lifecycle are valid.
