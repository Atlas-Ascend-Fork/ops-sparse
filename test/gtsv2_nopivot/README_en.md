# gtsv2_nopivot Test

## Host golden regression

Run in the repository root directory, where `CANN_INCLUDE` points to the `include` directory of an existing CANN installation:

```bash
g++ -std=c++17 -O2 -I. -Itest/frame -I"$CANN_INCLUDE" \
    test/gtsv2_nopivot/host/test_golden.cpp -o /tmp/gtsv2_nopivot_golden_test
/tmp/gtsv2_nopivot_golden_test
```

The regression directly calls `Gtsv2NopivotGolden` and asserts the analytical solution that is converted to FP32 at one time after FP64 back substitution. It covers RHS scaling, multiple RHS values, `ldb` padding, and normal tridiagonal systems, with 10 checks in total.
The first component of the analytical solution allows a residual at the FP64 rounding magnitude under fused multiply-add (with an upper limit of `8 × ε_double × RHS *scaling value*`).
Two of the checks read the MERE/MARE parameters from existing `L0_3x1_diagdom` CSV rows and verify that the analytical solution is no longer rejected by wrong reference values.
This test only performs Host golden execution and accuracy comparison, and does not initialize or access the NPU.
