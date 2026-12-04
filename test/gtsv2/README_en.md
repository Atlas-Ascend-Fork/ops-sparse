# aclsparseSgtsv2 Test Description

## Overview

This directory verifies the complete invocation flow of the FP32 `aclsparseSgtsv2` Legacy API: querying the workspace, allocating 128-byte aligned buffers, asynchronously solving on the stream bound to the handle, and writing the solution back to the column-major `B` in place.

The tests automatically select the implementation by SOC:

- `ascend910b` and `ascend910_93` use `arch22/` (Atlas A2 products and Atlas A3 products);
- `ascend950` uses `arch35/` (Ascend 950PR&950DT products).

## Directory structure

```text
test/gtsv2/
├── CMakeLists.txt
├── README.md
├── gtsv2_golden.h          # CPU Golden with FP64 throughout and pivoting
├── gtsv2_param.h           # CSV parameter parsing
├── arch22/
│   ├── gtsv2_test.cpp      # Common regression + arch22 specific tests
│   └── gtsv2_test.csv      # arch22 shapes, pivots, and performance shapes
└── arch35/
    ├── gtsv2_npu_wrapper.h
    ├── gtsv2_test.cpp
    └── gtsv2_test.csv
```

## arch22 Coverage

`arch22/gtsv2_test.cpp` reuses the common API, numerical, and exception tests of arch35 and adds arch22 implementation-specific checks. The current coverage is as follows:

- 30 groups of CSV test cases: `m=3`, `n=0/1/*multiple* RHS`, `ldb=m/*with* padding`, unaligned shapes, deterministic pivot branches, singular matrices, UB/GM path boundaries, and the functional regression of the formal performance shapes P-01/P-02/P-03;
- The single-RHS fused path additionally covers the UB/GM boundaries of `4096×1, ldb=4112` and `m=8192/8193`, consecutive/first/last pivots, and extreme pivot ratios;
- 19 groups of common exception test cases: empty handles/pointers, invalid `m/n/ldb`, empty or unaligned workspace, and the `n=0` priority;
- arch22 specific tests: the compact workspace formula and wide-integer operations for the maximum dimension, read-only input diagonals, `ldb` padding preservation, the workspace guard, and the sequential semantics of asynchronous `D2D -> aclsparseSgtsv2 -> D2D` on the same stream.

The new comprehensive single-RHS test repeats three times under the zero-first-pivot condition and verifies FP64 Golden accuracy, determinism, read-only coefficients, padding, the workspace guard, and the asynchronous sequence on the same stream.
There is also an elimination-cancellation accuracy regression of the original seed-8 elimination-cancellation matrix on 17/129/8193 rows and single/multiple RHS paths.
Vector Jacobi adds 6 specific tests: the 127/128/129, 6143/6144/6145, and 8191/8192/8193 boundaries; contraction margins close to 1/2; positive and negative diagonal coefficients; inside and outside the RHS normalization range threshold; event reuse with a 17-column unaligned leading dimension; normal execution of the next column after an Inf/NaN fallback; and multi-round execution on multiple cores with 65 columns. All of them re-verify repeated results, read-only coefficients, padding, and workspace sentinels.
The extended-exponent path adds 4 specific tests: intermediate overflow of the Schur complement/RHS with finite inputs (pivot/nonpivot, single/multiple RHS, 127/128/129, 6144/6145, and 8192/8193 boundaries); coexistence of FLT_MAX and the smallest subnormal coefficient in the same matrix; the fallback when only the RHS is extremely large, reuse across non-finite columns, positive zero, and coefficient/padding/workspace guards; and rounding of the final subnormal output.
Mixed row scaling adds 3 specific tests: the complete FP32 hexadecimal coefficients and RHS of the fixed m=12 independent regression input are frozen, and an independent solving with 150 decimal digits generates the reference solution. The tests cover normal/mixed row scaling, single/multiple RHS, and size boundaries, and check the solution error, the row-wise component-wise backward error, and padding. In addition, exact values are used to check that small coefficients are not lost due to normalization when the largest finite number and the smallest subnormal coefficient coexist in the same row. This independent input does not impersonate the original input that has not yet been provided by the review.
Independent counterexamples with 3/4/12 rows are also frozen to check that smaller solution components are still preserved when normalization changes the pivot, and to check factor reuse across RHS values; the reference solutions of these counterexamples are solved with 500 decimal digits.
The row-wise component-wise backward error is `abs(A*x-b)/(abs(b)+abs(A)*abs(x))`, the new regression threshold is `1e-5`, and the solution error remains `1e-4*(1+abs(expected))`; failures are not eliminated by relaxing thresholds.
A new fixed 4×4 ill-conditioned regression is added: the old version has a large solution error although the backward error is very small. It covers 4/129/8193 rows, single/multiple RHS, and padding, and simultaneously checks the solution error and the equation residual.

The complete arch22 set contains 71 test cases in total: 30 numerical test cases, 19 exception test cases, and 22 specific tests. The current workspace is `align_up(align_up(17*m,128)+85*m,128)` and is still independent of the number of RHS values.

Normal non-singular results are compared with the FP64 Golden according to the FP32 mixed-precision standard of the project; singular systems verify the positions where Inf/NaN propagates. `dl`, `d`, and `du` must not be modified.

## Compilation and Running

First load the environment of CANN 9.1.0 or a later matching version, for example:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

Run the following commands in the repository root directory according to the actual hardware:

```bash
# Atlas A2 products (record the actual 910B3 and 910B4 models separately in the report)
bash build.sh --ops=gtsv2 --soc=ascend910b --run

# Atlas A3 products
bash build.sh --ops=gtsv2 --soc=ascend910_93 --run

# arch35 cross regression
bash build.sh --ops=gtsv2 --soc=ascend950 --run
```

Before running, confirm the actual SOC, driver, and firmware versions in `npu-smi info`; the self-test report also needs to record the CANN version, the code commit ID, all test results, and failed items. Performance, peak memory, and Profiler collection should use the dedicated scripts provided in the task package; do not replace them with the wall-clock time of this GTest.
