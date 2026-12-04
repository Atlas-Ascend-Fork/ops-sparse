# INT8 Host epilogue regression

Run in the repository root directory:

```bash
g++ -std=c++17 -O2 -I. test/ltmatmul/host/test_int8_epilogue.cpp -o /tmp/ltmatmul_int8_epilogue
/tmp/ltmatmul_int8_epilogue
```

The 85 checks directly call the official golden and cover scalar/row-wise vector scaling, bias, GeLU, default ReLU,
INT32/INT8 outputs, saturation conversion, A/B pruned inputs, and fallback branches.
When the dot product of the 32×32×32 input is 1, `alpha=0.4, bias=0.4` should yield 1 after the final conversion;
after `GeLU scaling=10` is added, it should yield 6. The test asserts the integer results exactly element by element.
In addition, a 32×2112×32 2:4 sparse matrix protects the exact INT32 scaling path when there is no epilogue.

The golden entries with `NpuPrune` in the name only receive arrays that are already on the host; this regression does not call the NPU or simulate the device pruning behavior.
This fix retains the original ReLU clamp-to-threshold definition of the INT8 golden and does not resolve its nonzero-threshold contract divergence from the FP32 golden.
