---
name: repo-test-develop
description: |
  Repository test development guidance for the ops-sparse test framework and test code.
  Develop GTest + CSV accuracy STs for Sparse operators: param / golden / npu_wrapper / test.cpp / test.csv / CMake.
  Load when implementing golden references, writing tiered functional cases, adding white-box tests, or running accuracy tests.
  Code templates are in references/ and can be copied as needed.
---

# Sparse Operator ST Development Skill

ops-sparse accuracy STs use **GTest parameterization + CSV case tables**, with **Eigen SparseMatrix&lt;double&gt;** as the sole CPU golden reference. For a new operator, start with the template in `references/test/{op}/`, copy it to the operator directory, and fill it in according to the API.

## Reference System (Single Eigen Golden)

```
                      ┌─────────────────────────────┐
                      │     NPU operator execution  │
                      └──────────┬──────────────────┘
                                 │ NPU result
                                 ▼
                      ┌─────────────────────────────┐
                      │       Accuracy validation   │
                      └──────────┬──────────────────┘
                                 │
                      ┌──────────▼──────────────────┐
                      │   Eigen Golden (FP64)        │
                      │   (sole CPU reference)       │
                      └─────────────────────────────┘
```

| Implementation | Purpose | Dependency |
|------|------|------|
| Eigen SparseMatrix&lt;double&gt; | Sole CPU golden reference, aligned with cuSPARSE results | Eigen3 (header-only) |

**Why Eigen is the test reference**: native C++ (the same language as the test code), header-only (no complex build dependencies), SparseMatrix (CSR) directly corresponds to the cuSPARSE CSR format, community recognition, and FP64 computation to avoid precision loss.

## Test Deliverable Directory Structure

An operator's test deliverables are in `test/{op_name}/`, with six files (three chip-independent files and three in `archXX/`).

```
test/{op_name}/
├── {op_name}_param.h          -- Parameter structure (chip-independent), derived from SparseTestParamBase
├── {op_name}_golden.h         -- CPU golden (chip-independent), using Eigen SparseMatrix<double> FP64
├── CMakeLists.txt             -- Test registration
└── archXX/
    ├── {op_name}_npu_wrapper.h  -- NPU wrapper (chip-specific ACL operations), using RAII Managers
    ├── {op_name}_test.cpp       -- GTest entry (TEST_F exceptions + TEST_P CSV-driven cases)
    └── {op_name}_test.csv       -- CSV case table, with API parameter names as column names
```

> **Reminder**: Remove performance tests, white-box tests, and other non-ST deliverables from the test directory before submitting a PR, to keep them out of the formal deliverables.

## Code Templates

The template directory `references/test/{op}/` follows the structure above. File names use the `op_` prefix as a placeholder, and the contents mark substitutions with `{{op}}` / `{{Op}}` placeholders and `// TEMPLATE:` comments.

| Deliverable | Template |
|---------|------|
| `{op}_param.h` | [references/test/{op}/op_param.h](references/test/{op}/op_param.h) |
| `{op}_golden.h` | [references/test/{op}/op_golden.h](references/test/{op}/op_golden.h) (SpMV / SpMM variants) |
| `CMakeLists.txt` | [references/test/{op}/CMakeLists.txt](references/test/{op}/CMakeLists.txt) |
| `archXX/{op}_npu_wrapper.h` | [references/test/{op}/archXX/op_npu_wrapper.h](references/test/{op}/archXX/op_npu_wrapper.h) (Generic RAII + Legacy variants) |
| `archXX/{op}_test.cpp` | [references/test/{op}/archXX/op_test.cpp](references/test/{op}/archXX/op_test.cpp) (TEST_P CSV-driven cases + TEST_F exceptions) |
| `archXX/{op}_test.csv` | [references/test/{op}/archXX/op_test.csv](references/test/{op}/archXX/op_test.csv) |

## ST Framework Headers (`test/frame/`)

| Header | Responsibility |
|--------|------|
| `types.h` | `PrecisionMode` enumeration (ABS/REL/COMBINED/MERE_MARE/EXACT/INTEGER/MIXED_TOLERANCE/MIXED_TOLERANCE_ANCHOR) + `VerifyConfig` accuracy configuration (incl. `SetMixedTol(atol, rtol)`) + `CaseSummary` statistics |
| `verify.h` | `Verifier` comparison class (strategy pattern: AbsStrategy / RelStrategy / MereMareStrategy / ExactStrategy / IntegerStrategy / MixedToleranceStrategy) + `applyMixedTolerance` providing per-dtype mixed-tolerance defaults |
| `mixed_anchor.h` | `EvaluateMixedAnchor` / `MixedAnchorResult`: anchor comparison for MIXED_TOLERANCE_ANCHOR mode (FLOAT64 golden), locating the maximum finite-error position |
| `fill.h` | `SparseFillGenerator` + `CsrMatrix/CooMatrix/CscMatrix` structures + `makeSparseCsr/Coo/Csc/makeDense/makeDenseFloat/makeDiagCsr/makeEmptyCsr` fill helpers |
| `descriptor_manager.h` | Generic RAII descriptor wrappers: `SpMatManager/DnVecManager/DnMatManager/HandleManager/DeviceBuffer`, with automatic Create/Destroy |
| `sparse_test.h` | `AclEnvScope` RAII environment initialization + `SparseTestParamBase` parameter base class + `aclDataTypeOf<T>()` template + `SPARSE_CHECK_RET/SPARSE_LOG` macros |
| `csv_loader.h` | `csv_map` / `ReadMap` / `GetCasesFromCsv<ParamType>` / `parseBool/parseInt/parseFloat` and other CSV parsers |

### Mandatory Rules

- All new operator tests **must** use the shared headers in `test/frame/`. Do not redefine the same functionality in operator tests.
- Accuracy configuration must use `VerifyConfig` + `Verifier`. Do not write a custom `Verify()` function.
- Descriptor lifetimes must use RAII Managers (Handle/SpMat/DnVec/DnMat/DeviceBuffer). Do not manually destroy raw pointers.
- ACL environment initialization must use `AclEnvScope`. Do not write custom Init/Finalize logic.
- Add new shared functionality to the appropriate header in `test/frame/` before using it in an operator test.

## Development Workflow

1. **Analyze the API**: Read `include/cann_ops_sparse.h` and the operator implementation to confirm the signatures and API family (Generic/Legacy). The NPU wrapper encapsulates all ACL operations, while the test prepares only host `std::vector` data.
2. **Write Param** (`{op}_param.h`): Derive from `SparseTestParamBase`, implement `fillCustom()` + `caseId()`, and arrange fields in API parameter order.
3. **Write Golden** (`{op}_golden.h`): Implement with Eigen SparseMatrix&lt;double&gt; FP64, match the operator API signature, and retain parameter validation.
4. **Write NPU Wrapper** (`{op}_npu_wrapper.h`): Use RAII Managers (Handle/SpMat/DnVec/DnMat/DeviceBuffer) and validate the return status of every ACL call.
5. **Write CSV + GTest** (`{op}_test.csv` / `{op}_test.cpp`): Add tiered CSV cases (L0/L1), GTest `TEST_F` exception paths, and the five-step `TEST_P` CSV-driven flow.
6. **CMake + Build Validation**: Register with `ops_sparse_add_gtest_tests`. `test/frame/test_main.cpp` provides the shared main.

   ```bash
   source <CANN>/set_env.sh
   cd ops-sparse
   bash build.sh --ops={op} --run              # Card 0 by default
   bash build.sh --ops={op} --run --device=1   # Select card 1
   ```
   Passing criterion: `[  PASSED  ] N tests.`, with `Failed: 0` in the Summary.

## Precision Mode Selection

`VerifyConfig.mode` must be **set explicitly**. Do not rely on the default value.

| Operator Type | Recommended Mode | Configuration |
|----------|----------|----------|
| Format conversion / pack-unpack | EXACT | Set `cfg.mode = PrecisionMode::EXACT` in `TEST_P` |
| Floating-point operations (SpMV/SpMM, etc.) | MERE_MARE | Add `mereThreshold`/`mareMultiplier` fields to param and `mere_threshold`/`mare_multiplier` columns to CSV |
| Floating-point operations with a FLOAT64 golden anchor comparison (e.g., A5 solver tests) | MIXED_TOLERANCE_ANCHOR | Set `cfg.SetMode(PrecisionMode::MIXED_TOLERANCE_ANCHOR).SetMixedTol(atol, rtol)` in `TEST_P`; golden is `std::vector<double>` |
| Floating-point operations with per-dtype tolerance tiers | MIXED_TOLERANCE | `cfg.SetMode(PrecisionMode::MIXED_TOLERANCE).SetMixedTol(atol, rtol)`; or `applyMixedTolerance` from verify.h for per-dtype defaults |
| Integer operations (sorting / format conversion indices) | INTEGER | `cfg.mode = PrecisionMode::INTEGER` |

> **Note**: `PrecisionMode::COMBINED` currently behaves exactly like `MERE_MARE` — `createStrategy()` in `verify.h` maps it to `MereMareStrategy`, reusing the same `mereThreshold` and `mareMultiplier`. It is not an independent mixed-tolerance mode; mixed-tolerance semantics are provided by `MIXED_TOLERANCE` / `MIXED_TOLERANCE_ANCHOR`.

### Eigen Accuracy Tolerances

Eigen computes in FP64 while the NPU uses type T, so tolerances differ by dtype.

| NPU dtype | Eigen golden rtol | Eigen golden atol | Description |
|-----------|-------------------|-------------------|------|
| FP32 | 1e-5 | 1e-5 | FP32 standard |
| FP16 | 1e-3 | 1e-3 | FP16 standard |
| BF16 | 5e-3 | 5e-3 | BF16 standard |
| INT32 | 0 (bit-exact) | 0 | Integer computation |

## Test Case Design Guide

### L0 Cases (Basic Functional Validation)

| Shape | nnz | dtype | Format | Description |
|-------|-----|-------|------|------|
| 4×4 | 8 | FP32 | CSR | Basic square matrix |
| 8×16 | 24 | FP32 | CSR | Wide matrix |
| 16×8 | 24 | FP32 | CSR | Tall matrix |

### L1 Cases (Coverage + Boundaries + Large Shapes)

| Shape | nnz | dtype | Format | Description |
|-------|-----|-------|------|------|
| 2048×2048 | 32768 | FP32 | CSR | Large shape |
| 1×100 | 10 | FP32 | CSR | Single row |
| 100×1 | 10 | FP32 | CSR | Single column |
| 10×10 | 0 | FP32 | CSR | Empty matrix |
| 64×64 | 128 | FP16 | CSR | Half precision |
| 64×64 | 128 | FP32 | CSR(T) | Transpose |

## Legacy Operators (spmv / spmm Only, Retain the Current Approach)

Legacy operators retain their custom main + TestRegistry statistics and are registered with `ops_sparse_add_test` (instead of `ops_sparse_add_gtest_tests`). New operators must use GTest + CSV.

## Frequently Asked Questions

| Symptom | Action |
|------|------|
| Eigen headers cannot be found | Check that CMake enables `TEST_USE_EIGEN=ON` and that Eigen3 is installed |
| CSV loading fails | Ensure the CSV has the same base name and directory as the .cpp file. The `ops_sparse_add_gtest_tests` macro copies it to the build directory automatically |
| Redundant code in null-handle tests | Use a separate `TEST_F` instead of a CSV case |
| `gtest_main` link conflict | The framework uses `test/frame/test_main.cpp`. Do not write a custom `main()` |
| Descriptor leak | Check that every `aclsparseCreate*` is paired with an `aclsparseDestroy*`. RAII Managers are recommended |
| RAII double free | Check for simultaneous use of a RAII Manager and manual `aclsparseDestroy*`. Use only one ownership method |
| Accuracy failure | Inspect MERE/MARE or exact mismatch counts in the Verifier logs, and compare the maximum-error positions between the NPU output and golden |
