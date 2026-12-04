# CsrSetPointers Test

## Test description

`aclsparseCsrSetPointers` corresponds to cuSPARSE `cusparseCsrSetPointers`: it rebinds the rowOffsets / colIndices / values three pointers of the CSR sparse
matrix descriptor (for the signature, see
`include/cann_ops_sparse.h`). The expected value is the pointers passed in by the caller themselves (roundtrip oracle,
EXACT zero tolerance): Set(P1) → `aclsparseCsrGet` reads back the ten fields (pointers == P1) + the white-box
`structureGeneration+1` (through the structureChanged branch of the shared `SetCompressedPointers`,
descr.cpp:1006-1008; it shares the code path with `aclsparseCscSetPointers` but has different entry/format
guards).

This interface is a pure Host-side descriptor setter and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`). Guards: null / signature mismatch / non-CSR format /
offsets==null with rows>0 and cols>0 / nnz>0 with indices or values null →
INVALID_VALUE (a zero-dimension matrix allows offsets=null, and nnz=0 allows indices/values to be null; the legal
complement is covered in pairs). The write semantics are stateful: structureChanged (ptrs or idxs changes) →
`AclsparseMarkSpMatStructureChanged`; any pointer change → `ResetSpmvActivePlan`;
a ptrs change → DenseToSparse analysis invalidation; the tail unconditionally clears activeBuffer/
activeSpmvBuffer + rolls spmmWorkspaceOwnerId + sets spmvCubeMaxRowLengthValid=false.

The tests are pure GTest with NO_SRC_DIR, 19 test cases in total:

- `arch35/csr_set_pointers_test.csv` drives 10 success test cases: basic / idxBase 1 /
  I64 indexes / fp16 / nnz=0 with idx+val null (legal complement) / rows=0, cols=0 with offsets null
  (zero-dimension legal complement) / tall / wide / large; each case includes the CsrGet ten-field roundtrip +
  white-box generation+1;
- 4 semantics TEST_F cases (white-box of the five change values by state, with the all-change case already covered by the CSV): offsets-only
  (generation+1 + DenseToSparse invalidation, ptrs axis isolation, CSP-S01) / idxs-only
  (generation+1 + DenseToSparse kept, CSP-S02) / values-only (generation unchanged +
  Reset triggered, CSP-S03) / all the same (generation unchanged + Reset not triggered + the four tail effects unconditionally
  all asserted: activeBuffer/activeSpmvBuffer cleared + ownerId rolled +
  maxRowLengthValid=false, CSP-S04);
- 5 exception TEST_F cases (CSP-E01~E05): null descr / wrong-type DnMat handle / non-CSR format
  (COO) / non-zero-dimension offsets null / nnz>0 with idx·val null; after failures, the cases assert that the CsrGet read-back
  still gives the old pointer group P0 (a failure does not change the state).

Note: the roundtrip carrier `aclsparseCsrGet` is implemented in `sparse/csr_get/arch35/` (not in the common
library); in a `--ops` filtered build, the symbol is not in libops_sparse, and CMakeLists compiles its sources directly into
the test target (precedent test/csr_set_strided_batch); op_common is a transitive dependency
(csr_get_host.cpp → aclsparse_descr_guard.h → log/log.h).

## Directory structure

```text
test/csr_set_pointers/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR) + embedded CsrGet carrier source
└── arch35/
    ├── csr_set_pointers_param.h              # CSV parameter structure
    ├── csr_set_pointers_npu_wrapper.h        # CreateCsr(P0) -> SetPointers(P1) -> CsrGet read-back + white-box generation
    ├── csr_set_pointers_test.cpp             # CSV-driven roundtrip + white-box of the five change values by state + exception paths
    └── csr_set_pointers_test.csv             # Test case list (10 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=csr_set_pointers --soc=ascend950 --run
```

The expected output is that all 19 tests pass (10 CSV parameterized + 4 semantics + 5 exception cases):

```txt
[==========] 19 tests from 3 test suites ran.
[  PASSED  ] 19 tests.
```
