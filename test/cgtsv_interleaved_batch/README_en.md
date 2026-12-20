# CgtsvInterleavedBatch API Tests

## Overview

This directory tests the public interfaces `aclsparseCgtsvInterleavedBatch_bufferSizeExt` and `aclsparseCgtsvInterleavedBatch` on the NPU for algo=0 (Thomas), algo=1 (LU with partial pivoting) and algo=2 (QR). The tests reuse the GTest/CSV infrastructure, handles and device buffers of `test/frame`. Reference solutions come from an independent complex128 banded QR and never from the device code.

## Build and Run

From the repository root, in a matching CANN environment:

```bash
bash build.sh --ops=cgtsv_interleaved_batch --soc=ascend950 --run --device=0
```

Choose the device index of your environment. When the test binary is started directly, run it from its build directory so that `cgtsv_interleaved_batch_test.csv` is found.

## Files

| File | Purpose |
| --- | --- |
| `CMakeLists.txt` | Registers the GTest build |
| `arch35/cgtsv_interleaved_batch_test.cpp` | CSV-driven cases and interface contract tests |
| `arch35/cgtsv_interleaved_batch_extreme_test.cpp` | Extreme-scenario tests (CgtsvExtremeTest) |
| `arch35/cgtsv_interleaved_batch_test.csv` | Deterministic numerical parameters, 119 cases (18 at L0, 90 at L1, 11 at L2) |
| `arch35/cgtsv_interleaved_batch_npu_wrapper.h` | Device input preparation and public interface calls |
| `cgtsv_interleaved_batch_param.h` | CSV parameter loading and system construction kinds |
| `cgtsv_interleaved_batch_golden.h` | Independent complex128 banded QR reference |

## Coverage

There are 141 GTest instances: 119 CSV-driven cases, 15 interface contract tests, and 7 extreme-scenario tests (CgtsvExtremeTest).

Every CSV case checks the status returned by the workspace query and the solve, that the workspace size is a multiple of 128, that dl/d/du are bit-identical after the solve, and then verifies the solution with the rules below.

The CSV cases are grouped by the way the systems are built:

- `dominant`: strictly diagonally dominant random complex systems, stable for every algorithm.
- `known_solution`: bounded complex coefficients with main diagonal 2 + |dl| + |du|; the right-hand side is computed from a known solution.
- `pivot`: alternating row scalings by 2^20 and 2^-20, so partial pivoting really swaps rows.
- `modulus_tie`: |dl[i]| and |d[i-1]| have equal modulus, which puts the pivot comparison on its boundary.
- `imaginary`: purely real or purely imaginary coefficients, covering the axis fast paths of the complex division.
- `scaled_large`, `scaled_tiny`: scaled by 2^100 or 2^-100 so that |z|^2 overflows or underflows and the Smith scaling is mandatory.
- `zero_pivot`: the first pivot is exactly zero. algo=0 produces non-finite values by contract; algo=1/2 still return the correct solution.
- `signed_zero`: the even rows of the solution are (-0, 0).
- `nan_rhs`, `inf_rhs`, `singular`: only batch 0 is poisoned and left out of the comparison; the other batches remain well defined and are verified as usual.

The solution is verified in three steps:

1. Real and imaginary parts are compared separately with the mixed tolerance: the fraction of components satisfying `|actual - golden| <= 2^-13 + 2^-13 * |golden|` must be at least 0.99, and the maximum finite absolute error must not exceed `max(1e-2, 32 * ULP)`.
2. The relative residual of the reference solution is below 1e-12.
3. The relative residual of the device solution is below 1e-4.

The interface contract tests call the public interfaces directly and cover the following behaviour:

- A null handle, null pointers and invalid dimensions are rejected.
- An invalid `algo` is rejected explicitly and is never replaced by another algorithm.
- A size whose element count is not representable is rejected before any memory is accessed.
- The workspace query does not read the data pointers, and the queried size is sufficient for the solve.
- The workspace must be non-null and aligned to 128 bytes, and stays below 8 MiB at the largest scale.
- A hand-computed case of the interleaved addressing `offset(row, batch) = row * batchCount + batch`.
- Repeated calls are bit-identical, and a large batch that needs several rounds is solved correctly.
- NaN or Inf stored in the out-of-band positions `dl[0]` and `du[m-1]` does not affect the solution of any algorithm.
