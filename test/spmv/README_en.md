# SpMV Test

## Platforms and entry points

SpMV computes `y = alpha * op(A) * x + beta * y`. The platform capabilities are subject to
[the operator description](../../sparse/spmv/README_en.md); supporting a type does not mean that the repository tests have fully covered it.

| Platform | Test source code | Build entry point |
| --- | --- | --- |
| arch22 | `arch22/spmv_test.cpp` | `ops_sparse_add_test`, a standalone test program |
| Ascend 950PR&950DT products (arch35) | `arch35/spmv_test.cpp`, `arch35/spmv_test.csv` | `ops_sparse_add_gtest_tests(spmv ${OPS_SPARSE} EIGEN)` |

arch22 supports DEFAULT and CSR_ALG_CUBE; CUBE supports only non-transpose, FP32/FP16 inputs, and FP32 outputs.
The test case names, CSV files, and GTest commands in the arch35 sections below target arch35 and cannot be directly used for the arch22 program.

## arch22 compilation and running

First load the CANN environment of the actual installation path, for example:

```bash
source /usr/local/Ascend/cann/set_env.sh
```

Build and run the arch22 C++ UT in the repository root directory:

```bash
bash build.sh --ops=spmv --run
```

> Note: `build.sh` builds Release by default. To debug the kernel, explicitly use Debug:
>
> ```bash
> CMAKE_BUILD_TYPE=Debug bash build.sh --ops=spmv --run
> ```

The end of the execution result outputs a summary (`Passed`/`Skipped`/`Failed` count test
executables; each executable reports its own case count); all test cases passing means the accuracy comparison succeeded:

```txt
[PASS] spmv_test

========================================
Test Summary:
  Passed:  1 - spmv_test
  Skipped: 0 -
  Failed:  0 -
========================================
```

Setting `SPARSE_TEST_PRESMOKE=1` shrinks the shapes of the random test cases by 4 times for a pre-smoke test (the regression test cases with built-in fixed arrays are not scaled).

Python/ATen end-to-end tests (requires PyTorch 2.7+ and torch_npu 26.0.0+; first complete the preceding build to generate
`build_out/lib64/libops_sparse.so`):

```bash
bash build.sh --torch_extension --ops=spmv
python3 -m pip install build_out/cann_ops_sparse-*.whl --force-reinstall --no-deps
OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64 python3 -m pytest test/spmv/python/ -v
```

## arch35 implementation and invocation conventions

The implementation is in `sparse/spmv/arch35/`:

- `spmv.h` and `spmv_tiling_data.h` define the workspace layout, tiling, and active plan.
- `spmv_host.cpp` implements GetBufferSize, Preprocess, Execute, and parameter validation.
- `spmv_kernel.cpp` implements row offset normalization and non-transpose and transpose computation.

arch35 supports CSR, I32 indices, and base 0/1, and supports non-transpose N, transpose T, and conjugate transpose H.
The complex H takes the conjugate of the matrix elements; for real numbers, H is equivalent to T. Non-transpose requires
`x.size == A.cols` and `y.size == A.rows`; transpose/conjugate transpose requires
`x.size == A.rows` and `y.size == A.cols`.

The type combinations supported by arch35 are as follows; the alpha/beta types must be consistent with computeType:

| A / x | computeType | y |
| --- | --- | --- |
| INT8 | INT32 | INT32 |
| INT8 | FLOAT | FLOAT |
| FLOAT16 | FLOAT | FLOAT16 or FLOAT |
| BF16 | FLOAT | BF16 or FLOAT |
| FLOAT | FLOAT | FLOAT |
| COMPLEX64 | COMPLEX64 | COMPLEX64 |
| FLOAT | COMPLEX64 | COMPLEX64 |

CSR rowOffsets, colInd, values, and x/y all support a positive element stride, with a default value of 1.
The caller is responsible for ensuring that the CSR content is valid: rowOffsets are monotonically non-decreasing from base to nnz+base,
and colInd is within `[base, cols+base)`. Repeated coordinates are usable, and nnz <= rows*cols is not required.
When rows or cols is 0, nnz must be 0; when nnz is 0, beta*y is executed.

### Workspace and preprocessing

1. GetBufferSize validates the metadata and does not require the CSR and x/y data to be bound. The N/T/H of arch35
   all return a non-zero workspace size, and the caller must allocate sufficient 64-byte aligned device memory according to the queried value.
   The interface does not receive the actual allocated size and cannot guarantee detection of under-allocation.
2. Preprocess is optional. It generates the normalized contiguous rowOffsets and records the active plan,
   without building column-reordered indices. When rows>0, rowOffsets must be bound; values, colInd, and x/y
   can be bound later. Even if preprocessing is skipped, Execute still requires the workspace obtained from the query.
3. Execute checks the actually used data pointers; it can reuse a valid plan, otherwise it reads the original CSR.
   Updating pointers or attributes may invalidate the plan. After modifying the content of rowOffsets/colInd in place, you must run
   Preprocess again, because the Host does not read the device content and cannot identify the modification only by the unchanged address.
   Only modifying values/x/y in place does not require re-preprocessing.
4. The three-stage invocation uses the stream of the handle. The caller must ensure that the related memory is valid during asynchronous operations,
   and synchronize before reading the results, reusing, or releasing the memory. When beta=0, the old y is not read.

The workspace contains a 192-byte header and the normalized row offsets; the transpose additionally has an accumulation area, and each area is 64-byte aligned.
When arch22 DEFAULT queries with transpose and FP16/BF16 output, it returns an FP32 accumulation space of 4 bytes per column,
and other DEFAULT paths return 0; CUBE queries the segmented summation space according to the implementation. This convention differs from arch35.

### Algorithms and determinism

DEFAULT maps to CSR_ALG1. Non-transpose uses the row-wise computation path.
For matrices with `0 < rows <= kSpmvTransposeGatherRowsMax`, the ALG1/DEFAULT transpose checks whether the indices are ordered; when ordered, it gathers by column,
and when unordered, it falls back to the atomic-free path; larger matrices use workspace atomic accumulation.
Floating-point/complex ALG1/DEFAULT does not promise bit-by-bit determinism.

The non-transpose path with FP32 input/output/computation uses the small-matrix implementation when `rows <= kSpmvFloatSmallRowsMax`.
Both thresholds with an inclusive upper bound are subject to [the shared header file](../../sparse/spmv/arch35/spmv_tiling_data.h).

The ALG2 transpose reduces in a fixed row/entry order. The current repository tests do not perform bit-by-bit repeated comparison on it,
and the algorithm design description cannot be used as evidence that the determinism regression has passed.
The INT8→INT32 result is finally saturated to the INT32 range; the scaling preserves cancellation and checks intermediate overflow.

## arch35 in-repo test coverage

`arch35/spmv_test.csv` currently has **6 data records** (excluding the header), all used for the FP32
`SpmvA5Cases/SpmvArch35Test.ThreeStageAndExecute/*` parameterized tests.
The fields are case_name, op, index_base, alg, pointer_mode, alpha, and beta.
The data is provided by the fixed 2×3 CSR fixture in the code, and the CSV does not contain matrix size or dtype fields.
Each test case executes the three-stage invocation and one workspace reuse; the golden of the second execution uses the output of the first execution as the old y.
This is not a bit-by-bit determinism comparison of the same input.

| Current test case | Verified content |
| --- | --- |
| 6 CSV parameterized test cases | N/T, base 0/1, DEFAULT/ALG1/ALG2, Host/Device scalars; the FP32 result uses an absolute tolerance of 1e-5 |
| RejectUnsupportedFormatAndAlgorithm | Unsupported formats and algorithms |
| StridedStoragePreservesPadding | Different strides of FP32, output gap sentinels, and different computation paths |
| SeparateWorkspaceCacheAndStrideIdentity | The impact of workspace ownership and stride on plan hits |
| ReusesWorkspaceAcrossSpmvAndSpmm | SpMV/SpMM cache reuse; enabled only when spmm is built together |
| ZeroNnzAndMisalignedWorkspace | Zero nnz and wrong workspace alignment |
| AllowsRepeatedCsrCoordinates | Repeated coordinates |
| RejectsNonzeroNnzWithZeroDimensions | Zero rows/columns with non-zero nnz for N/T; all three stages reject |
| QueriesWorkspaceBeforeBindingStorage | Data not bound at query time, and values/x/y bound after preprocessing |
| SaturatesPositiveAndNegativeInt32Overflow | INT8→INT32 positive and negative saturation, N/T/H, DEFAULT/ALG2, 2/4096 rows |
| PreservesBfloat16NanClassification | BF16 writeback for three NaN payloads, both infinities and two halfway rounding cases |
| RoundsHalfwayResultsToEven | FP16 midpoint rounding |
| ComplexConjugateTranspose | complex64 conjugate transpose |

The preceding tests cover FP32, INT8→INT32, FP16, BF16, and complex64 scenarios, and are not a complete regression of the nine type combinations.
Finite BF16 values, input read-only/alias assertions, and ALG2 bit-by-bit determinism still lack corresponding in-repo regression test cases.
The accuracy requirements of each test case are determined by assertions such as EXPECT_NEAR, EXPECT_FLOAT_EQ, and EXPECT_EQ in the source code;
this document does not additionally promise a unified match rate, ULP, or NaN/Infinity gate.

The official accuracy, performance, and memory comparison attached to the task document belongs to an independent acceptance process and is not an option of this CSV or GTest.
Use the official tools, case files, and actual raw logs of the version corresponding to the task document; this README does not provide proof of passed acceptance.

## arch35 compilation and running

First load the CANN environment of the actual installation path, for example:

```bash
source /usr/local/Ascend/cann/set_env.sh
```

Build in the repository root directory (build.sh rebuilds the build directory):

```bash
bash build.sh --soc=ascend950 --ops=spmv
```

If you need the SpMV/SpMM cross-reuse test cases, change the operator list above to `--ops=spmv,spmm`.
Compilation requires the target CANN toolchain and dependencies such as GTest, and execution requires the corresponding NPU.

CMake copies the CSV to the test binary directory. The tests read `spmv_test.csv` by relative path,
so you must enter that directory when running manually:

```bash
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
cd build/test/spmv
./spmv_test --gtest_list_tests
./spmv_test
./spmv_test --gtest_filter='SpmvA5Cases/SpmvArch35Test.ThreeStageAndExecute/*'
./spmv_test --gtest_filter='SpmvArch35ExceptionTest.StridedStoragePreservesPadding'
./spmv_test --gtest_filter='SpmvArch35ExceptionTest.SaturatesPositiveAndNegativeInt32Overflow'
./spmv_test --gtest_output=xml:spmv_results.xml
```

This program uses standard GTest parameters and has no independent dedicated acceptance, task JSON, or performance mode command line interface.
First use list_tests to confirm the actually registered test cases, and then use filters as needed. The number of test cases changes with conditional compilation.
The GTest results only prove the repository test cases executed this time and do not mean that the official full-scale accuracy or performance gates have passed.
