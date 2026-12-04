# Cgtsv2 API Test

## Test overview

This directory executes tests on the NPU through the public `aclsparseCgtsv2_bufferSizeExt` and `aclsparseCgtsv2`.
It reuses the infrastructure of `test/frame`, such as GTest/CSV, `AclEnvScope`, `HandleManager`, and `DeviceBuffer`.
The independent complex128 pivoted tridiagonal reference does not depend on Eigen3 and does not reuse device computation.

## Build and run

In the corresponding CANN environment, run from the repository root:

```bash
source /actual/CANN/set_env.sh
bash build.sh --soc=ascend910b3 --ops=cgtsv2 --run --device=0
```

arch35 uses `--soc=ascend950`; select the SoC and device ID according to the actual environment. GTest is required, and Eigen3 is not required.
When you run the test binary directly, execute it in its build directory, so that it can read `cgtsv2_test.csv`.

## Test files

| File | Purpose |
| --- | --- |
| `CMakeLists.txt` | Registers the shared GTest build |
| `arch22/cgtsv2_test.cpp` | Interface, numerical, memory, and comparator contract tests |
| `arch22/cgtsv2_test.csv` | Deterministic numerical parameters, 26 entries in total |
| `arch22/cgtsv2_npu_wrapper.h` | Device input preparation and public query/execution interface calls; follows the frame RAII |
| `cgtsv2_param.h` | Shared CSV parameter loading |
| `cgtsv2_golden.h` | Independent complex128 reference without Eigen3 |
| `../frame/mixed_anchor.h` | Shared FLOAT64 Golden and maximum-error-point cap comparison strategy, invoked through VerifyConfig/Verifier |

## arch22 coverage description

Currently 40 GTest items in total: 26 CSV parameterized cases, 9 targeted interface/numerical regressions, and 5 Host comparator contract tests.
The coverage includes complex numbers/zero pivots, purely imaginary diagonals, multiple RHS, padding, tails, read-only coefficients, workspace sentinels, repeated determinism,
in-place value modification, asynchronous stream ordering, empty RHS, invalid parameters, and singular states; the small/large-size analytical regressions cover forward and backward substitution overflow,
complex cross terms, and cancelled low bits. Small cases output the raw actual values and the un-narrowed reference, for easy independent verification.

Large single-RHS dominant cases use m=2049/4097/8193 and ldb=2052/4100/8196, and check the 64-byte alignment of B,
the Jacobi state, and the original B snapshot, fixed to verify the parallelSingleRhs routing. Large NaN RHS cases check expanded dispatch,
the non-finite value classification of the reference, and padding/read-only coefficients.

The Jacobi boundary includes the dominance ratios 1.26, 1.35, 1.36, 1.5, 2.0, and 2.01, each with single-column m=2049 and multi-column m=4097.
The inputs include large-magnitude cancellation and near-zero solutions; the reference solves the input after actual quantization.
1.26/1.35 assert expanded; 1.36/1.5/2.0/2.01 assert refined Jacobi.
They also check Golden, additional strict boundary errors, padding, workspace sentinels, and byte consistency of two executions.

## Accuracy comparator exception description

Section 3.2 of the [official task description](https://www.hiascend.com/activities/task-center/details/b8289b3a952d4e13a9e79c3a242a8338?menu=tasks)
specifies: keep the complex128 Golden, use `rtol=atol=2^-13` for the real and imaginary parts separately, with a match rate of at least 0.99;
then check `max(0.01,32*ULP(g_low))` at the point of the largest finite absolute error of that component, where `g_low` is the FLOAT32 Golden at that point,
and ULP uses the adjacent value of the signed value toward positive infinity. Non-finite values are handled by independent special value tests.
The arch22 deterministic ST raises the match rate to 1.0, without changing the official acceptance comparator.

arch22 calls the shared `test/frame/VerifyConfig/Verifier` as required by the review. The framework adds an explicit
`MIXED_TOLERANCE_ANCHOR` mode, which receives the FLOAT32 output and the unrounded FLOAT64 Golden,
and uses the tolerance, match rate, and maximum-error-point cap in the configuration; this path reuses the common comparator.
The existing `MIXED_TOLERANCE` mode still maintains the element-wise cap, and the default judgment rules of other operators are unchanged.
The five contract tests cover the differences between the two cap rules, unrounded reference precision, signed ULP, shape/configuration errors,
empty vectors and non-finite values, and the configured tolerance and match rate. The official special value tests still use the original task package comparator.

The original task package acceptance runs independently, with the inputs, Golden, thresholds, and original comparator unchanged; the out-of-repo acceptance count is not counted as the test case count of this directory.

## arch35 files and coverage

| File | Purpose |
| --- | --- |
| `arch35/cgtsv2_test.cpp` | arch35 numerical, interface, guard, and Runtime stale error regressions |
| `arch35/cgtsv2_test.csv` | The original 97 deterministic parameters of arch35 |
| `arch35/cgtsv2_npu_wrapper.h` | arch35 RAII buffers and asynchronous execution flow |

There are 112 GTest instances in total: 97 CSV parameterized cases and 15 independent tests. The loading requires the total count to be exactly 97,
L0=24 and L1=73, and case_name to be unique; missing, added or deleted rows, duplicates, or tier count drift throws runtime_error at the registration stage.
The original m/n/ldb, seed, uniform/normal distributions, and dispatch expectations are unchanged, and the log records the actual cases and seeds.

The coverage includes general complex matrices, pivot selection, PCR, 1024/1025 rows and 129-column slot reuse, independent real/imaginary exponents,
extreme RHS, non-finite value classification, singular systems, read-only coefficients, padding, buffer guards, three repetitions, and non-default streams.
The real Runtime stale error regression also covers the batched PCR and multi-RHS paths, verifying that the dispatch chain entry clears the error state.

The common parameter header keeps both the Param of arch22 and the Cgtsv2Param of arch35. The common Golden keeps the
`Golden(Input)` of arch22 (ldb*n output including padding) and the `SolveGolden` of arch35 (compact m*n output),
and both perform pivoted solving in complex128. This consolidation keeps the operation order and precision criteria of both reference functions.
arch35 keeps the 99% mixed tolerance for the real and imaginary parts separately, the finite ULP upper limit at the maximum error position, and the FLT_MAX outlier rejection regression.

The arch35 compile command: `bash build.sh --soc=ascend950 --ops=cgtsv2 --run --device=0`.
