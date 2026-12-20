# SpMMOp Operator Test

## Overview

The SpMMOp operator tests in the ops-sparse repository are based on the GTest + CSV driven parameterized test framework, correspond to the semantics of the cuSPARSE `cusparseSpMM()` Generic API, and cover the 7-function descriptor/plan lifecycle (bufferSize → createDescr → createPlan → [setGlobalUserData] → execute → destroyPlan → destroyDescr).

The corresponding mathematical formula is:

$$
C = \alpha \cdot op(A) \cdot op(B) + \beta \cdot C
$$

In the formula, A is a sparse matrix in CSR format (m×k), B is a dense matrix (k×n), C is a dense matrix (m×n), and alpha/beta are scalars.

## Product support

| Product | Supported |
|------|---------|
| Ascend 950PR&950DT products | ✓ |

> `spmm_op_test` is skipped when compiling for platforms other than `ascend950*`.

## Directory structure

```
test/spmm_op/
├── CMakeLists.txt                    // calls ops_sparse_add_gtest_tests(spmm_op ...)
├── README.md                         // this document
├── spmm_op_golden.h                  // FP64 CPU golden reference implementation + CSR generator
├── spmm_op_param.h                   // CSV parameter parsing structure SpmmOpTestParam
└── arch35/
    ├── spmm_op_test.cpp              // GTest test body (TEST_P + TEST_F)
    ├── spmm_op_test.csv              // CSV-driven test case data (158 test cases)
    ├── spmm_op_npu_wrapper.h         // RAII wrapper of the NPU 7-function lifecycle
    └── spmm_op_perf.cpp              // Standalone performance collection program (60 test cases)
```

## Test framework

- **Driving method**: GTest TEST_P + CSV parameterization (`test/frame/csv_loader.h`); CSV test cases are loaded through `GetCasesFromCsv<SpmmOpTestParam>`; exception/value update/determinism test cases are hardcoded with TEST_F
- **Accuracy verification**: MIXED_TOLERANCE mode (`test/frame/verify.h`), dtype-driven atol/rtol + per-element max(abs_err) limit = max(fixedValue, 32\*ULP)
- **Entry point**: `test/frame/test_main.cpp` (shared main)
- **Build**: `bash build.sh --ops=spmm_op --soc=ascend950 --run`

### Accuracy thresholds

| dtype | rtol | atol | fixedValue | mantissaBits | emin |
|-------|------|------|------------|--------------|------|
| ACL_FLOAT | 1.22e-4 | 1.22e-4 | 1e-2 | 23 | -126 |
| ACL_FLOAT16 | 9.77e-4 | 9.77e-4 | 1e-1 | 10 | -14 |

The judgment condition (per element) is `|npu - golden| <= (atol + rtol * |golden|)` and `|npu - golden| <= max(fixedValue, 32 * ULP)`, with a match rate >= 99%.

## Test case classification (183 tests)

| Category | Count | Description |
|------|------|------|
| L0 basic functions | 10 | FP32/FP16 basic sizes, beta=0/1, HOST/DEVICE pointerMode |
| L1 function coverage | 43 | opB=T, RC/CR/CC orders, ALG2, unaligned sizes, HOST pointerMode, alpha/beta boundaries |
| L2 large sizes | 8 | 2048×1024×2048 and so on, FP32/FP16 × ALG1/ALG2 |
| WB boundaries | 16 | Empty matrices (m/k/n=0), single row/column, fully dense, BetaC, deadlock avoidance |
| P1 accuracy | 15 | Large value ranges, large K, small value ranges, mixed magnitudes (4 skip_precision cases) |
| P2 FP16 accuracy | 14 | Saturation boundaries, underflow, mixed sign cancellation |
| I64 index | 4 | int64_t rowOffsets × ALG1/ALG2/opB=T |
| indexBase=ONE | 3 | ZERO/ONE × I32/I64 combinations |
| Kahan high precision | 4 | ALG1_HIGH_PRECISION FP32 (large K/large value range) + FP16 silent ignore |
| unsorted | 4 | colInd shuffled within rows × FP32/FP16/ALG1/ALG2 |
| G generalization combinations | 20 | G01-G20, cross-covering dtype, algorithm, transpose, index type, and sparsity |
| ZS zero dimension and BetaC | 9 | BetaC boundaries, m/n=0 and opB=T combinations |
| ST multi-core and stress | 8 | Multiple blocks/tiles, high density, large shapes, and I64 combinations |
| E01-E19 exceptions | 19 | null handle/matA/matB/matC/alpha/beta/bufferSize/descr/plan, dimension mismatch, unsupported types |
| Value update | 2 | ALG1 in-place csrValues update (FP32/FP16) |
| Determinism | 3 | bit-identical 5 repetitions, ALG1 vs ALG2 consistency, 5-seed stability |
| Golden reference | 1 | element-wise agreement with the scalar reference at column-tile boundaries (MatchesScalarReferenceAtColumnTileBoundaries) |

> Among them, 158 test cases of L0-L2, WB, P1, P2, I64, IB, KH, US, G, ZS, and ST are CSV driven (TEST_P); the 24 test cases of E01-E19 exceptions, value update, and determinism are hardcoded with TEST_F; one additional bare-TEST golden-reference case (SpmmOpGoldenTest) is included.

## CSV column definitions

| Column name | Description |
|------|------|
| case_name | Test case identifier |
| description | Test case description |
| m, k, n | Matrix dimensions (A: m×k, B: k×n, C: m×n) |
| sparsity_ratio | Sparsity (0.0~1.0) |
| alpha, beta | Scalar parameters |
| dtype | ACL_FLOAT / ACL_FLOAT16 |
| compute_type | ACL_FLOAT (fixed) |
| op_b | ACL_SPARSE_OP_NON_TRANSPOSE / ACL_SPARSE_OP_TRANSPOSE |
| order_b, order_c | ACL_SPARSE_ORDER_ROW / ACL_SPARSE_ORDER_COL |
| alg | ACL_SPARSE_SPMMOP_ALG_DEFAULT / _ALG1 / _ALG2 / _ALG1_HIGH_PRECISION |
| pointer_mode | HOST / DEVICE |
| value_lo, value_hi | Value range |
| expect_result | ACL_SPARSE_STATUS_SUCCESS |
| random_seed | Random seed |
| skip_precision | Whether to skip accuracy verification (0/1) |
| index_base | ACL_SPARSE_INDEX_BASE_ZERO / ACL_SPARSE_INDEX_BASE_ONE |
| row_offset_type | ACL_SPARSE_INDEX_32I / ACL_SPARSE_INDEX_64I |
| unsorted | Whether to shuffle the colInd order (0/1) |

## Golden reference implementation

The `SpmmGolden` function in `spmm_op_golden.h` computes the reference result with an FP64 triple loop:

- Iterates over the CSR row offset interval [rowOffsets[i], rowOffsets[i+1])
- Accumulates dot(A_row, B_col) for each row
- Supports opB=TRANSPOSE and indexBase=ZERO/ONE
- The FP16 path quantizes to FP16 first and then computes with FP64, aligning with the FP16 input precision of the NPU

The CSR generator `MakeSpmmSparsity` uses a deterministic sparsity pattern: position (i, j) is non-zero if and only if `(i * 7 + j * 13) % 100 < int(ratio * 100)`, and values are generated by `std::mt19937` + `uniform_real_distribution<double>` according to `random_seed`, ensuring that the data on the golden and NPU sides is bit-for-bit identical.

## NPU lifecycle wrapper

The `SpmmOpNpu` template function in `spmm_op_npu_wrapper.h` wraps the complete 7-function lifecycle:

1. `aclsparseSpMMOp_bufferSize` → obtains the workspace size
2. `aclsparseSpMMOp_createDescr` → creates the descriptor and binds matA (CSR)
3. `aclsparseSpMMOp_createPlan` → creates the execution plan
4. `aclsparseSpMMOp_setGlobalUserData` → optional, no-op
5. `aclsparseSpMMOp` → performs the computation
6. `aclsparseSpMMOp_destroyPlan` → destroys the plan (RAII)
7. `aclsparseSpMMOp_destroyDescr` → destroys the descriptor (RAII)

Supports I32/I64 rowOffsets conversion, indexBase ZERO/ONE, and ROW/COL order repack. `SpmmOpDescrGuard` / `SpmmOpPlanGuard` provide RAII automatic destruction; when the NPU crashes, `release()` skips destroy to avoid a second segfault.

## Compilation and running

### Configure environment variables

Select the command for configuring environment variables according to the installation method of the CANN development kit package in the current environment.

- Default path, with the CANN software package installed by the root user

  ```bash
  source /usr/local/Ascend/cann/set_env.sh
  ```

- Default path, with the CANN software package installed by a non-root user

  ```bash
  source $HOME/Ascend/cann/set_env.sh
  ```

- CANN software package installed at the specified path install_path

  ```bash
  source ${install_path}/cann/set_env.sh
  ```

### Sample execution

```bash
bash build.sh --ops=spmm_op --soc=ascend950 --run
```

Expected output:

```
[==========] 183 tests from 5 test suites ran.
[  PASSED  ] 183 tests.
[PASS] spmm_op_test
```

The 4 test suites correspond to:

| test suite | Driving method | Number of test cases |
|------------|---------|--------|
| SpmmOpCases (SpmmOpTest) | TEST_P + CSV | 158 |
| SpmmOpExceptionTest | TEST_F | 19 |
| SpmmOpValueUpdateTest | TEST_F | 2 |
| SpmmOpDeterminismTest | TEST_F | 3 |

## Performance collection

`spmm_op_perf.cpp` is a standalone performance collection program that reuses the golden sparsity generator and the 7-function lifecycle, but pre-allocates all device buffers / descriptors / plans and times only the Execute stage (`aclsparseSpMMOp`) with `aclrtEvent`, isolating the host-side setup and H2D copy overhead.

Each test case outputs the kernel time (min / median / mean, us), FLOPs and achieved GFLOPS, HBM bytes and achieved bandwidth (GB/s), and bandwidth utilization.

### Compile the performance program

```bash
source /usr/local/Ascend/cann/set_env.sh

# Build the native library before linking the standalone benchmark.
bash build.sh --soc=ascend950

g++ -std=c++17 -O2 \
    -I test/frame \
    -I test/spmm_op \
    -I test/spmm_op/arch35 \
    -I sparse/spmm_op/arch35 \
    -I include \
    -I ${ASCEND_HOME_PATH}/$(uname -m)-linux/include \
    test/spmm_op/arch35/spmm_op_perf.cpp \
    -o build/spmm_op_perf \
    -L build -lops_sparse \
    -L ${ASCEND_HOME_PATH}/lib64 -lascendcl
```

### Run

```bash
export LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH
./build/spmm_op_perf --warmup=5 --iters=20 --peak=1421
```

The performance test case matrix contains 60 test cases in total:

- 4 shapes × 2 dtypes × 2 ALGs (ALG1, ALG2) × 3 sparsities = 48
- 4 shapes × 1 dtype(FP32) × 1 ALG(HIGH_PRECISION) × 3 sparsities = 12
- (HIGH_PRECISION is meaningful only for FP32; FP16 silently ignores Kahan, which is equivalent to normal ALG1, and is skipped)

Optional parameters:

| Parameter | Default value | Description |
|------|--------|------|
| `--warmup` | 5 | Number of warm-up iterations |
| `--iters` | 20 | Number of timed iterations |
| `--peak` | 0 | Peak HBM bandwidth (GB/s), used to calculate the BW utilization; 0 means no calculation |
| `--only` | Empty | Runs only the test cases whose label contains the substring |
| `--bwbench` | false | Exits after running the HBM bandwidth benchmark |
