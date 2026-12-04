# ltmatmul Host Regression for Optional Activation Parameters

Run from the repository root directory:

```bash
g++ -std=c++17 -O2 -I. -Itest/frame test/ltmatmul/host/test_csv_defaults.cpp -o /tmp/ltmatmul_csv_defaults
/tmp/ltmatmul_csv_defaults test/ltmatmul/host/csv_defaults/ltmatmul_test.csv
```

The 14 valid 32×32×32 FP32 input rows go through real CSV loading and `LtMatmulGoldenRunWithEpilogue`, covering ReLU, GeLU, GeLU scaling only, and no activation. A missing trailing column, an explicit empty value, and an explicit default value should be equivalent; an explicit zero must be preserved.
Each row asserts the parameter values and all 1024 outputs (absolute error not greater than `1e-6`). The NPU is not run.
