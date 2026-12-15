# aclsparseCgtsv2StridedBatch Tests

With CANN configured on Ascend 950, build and run the tests from the repository root.

```bash
bash build.sh --soc=ascend950 --ops=cgtsv2_strided_batch --run
```

The native C++ GoogleTest suite covers minimum system size, complex division with large numerators, padded strides, and repeated calls. It checks that the solver preserves coefficients and padding, updates the RHS in place, validates workspace requirements, and rejects invalid arguments.
