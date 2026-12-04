# CooSetPointers Test

## Test description

`aclsparseCooSetPointers` corresponds to cuSPARSE `cusparseCooSetPointers`: it rebinds the rowIndices / colIndices / values three pointers of the COO sparse
matrix descriptor (for the signature, see
`include/cann_ops_sparse.h`). The expected value is the pointers passed in by the caller themselves (roundtrip oracle,
EXACT zero tolerance): Set(P1) → `aclsparseCooGet` reads back the nine fields (pointers == P1), and the internal
structure white-box checks the reuse field synchronization (`ptrs==rowInds`, `idxs==colInds`—CooGet reads back exactly the
reuse fields) and that `structureGeneration` is unchanged (the COO path does not call
`AclsparseMarkSpMatStructureChanged`, locking the behavioral difference from CSR).

This interface is a pure Host-side descriptor setter and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`). Guards: null / signature mismatch / non-COO format /
nnz>0 with any pointer null → INVALID_VALUE (when nnz=0, all null is allowed, and the legal complement is covered in pairs);
any pointer change triggers `ResetSpmvActivePlan`, and no change does not trigger it.

The tests are pure GTest with NO_SRC_DIR, 15 test cases in total:

- `arch35/coo_set_pointers_test.csv` drives 9 success test cases: basic / idxBase 1 / I64
  indexes / fp16 / nnz=0 all null (legal complement) / nnz=0 all valid / tall / wide / large;
  each case includes the CooGet nine-field roundtrip + white-box ptrs/idxs reuse synchronization + generation unchanged;
- 2 semantics TEST_F cases: a pointer change triggers ResetSpmvActivePlan (the three sentinels activeBuffer/
  activeSpmvBuffer/activeRowOffsets are cleared, COP-S01) / a second call with the same parameters does not trigger it
  (the sentinels are kept, COP-S02), with bidirectional assertions that generation is unchanged;
- 4 exception TEST_F cases (COP-E01~E04): null descr / wrong-type DnMat handle / non-COO format
  (CSR) / nnz>0 with any pointer null (three assertions); after failures, the cases assert that the CooGet read-back still gives the old pointer group
  P0 (a failure does not change the state).

Note: the roundtrip carrier `aclsparseCooGet` is implemented in `sparse/coo_get/arch35/` (not in the common
library); in a `--ops` filtered build, the symbol is not in libops_sparse, and CMakeLists compiles its sources directly into
the test target (precedent: the embedded getter source in test/csr_set_strided_batch).

## Directory structure

```text
test/coo_set_pointers/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR) + embedded CooGet carrier source
└── arch35/
    ├── coo_set_pointers_param.h              # CSV parameter structure
    ├── coo_set_pointers_npu_wrapper.h        # CreateCoo(P0) -> SetPointers(P1) -> CooGet read-back + white-box
    ├── coo_set_pointers_test.cpp             # CSV-driven roundtrip + Reset two-state white-box + exception paths
    └── coo_set_pointers_test.csv             # Test case list (9 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=coo_set_pointers --soc=ascend950 --run
```

The expected output is that all 15 tests pass (9 CSV parameterized + 2 semantics + 4 exception cases):

```txt
[==========] 15 tests from 3 test suites ran.
[  PASSED  ] 15 tests.
```
