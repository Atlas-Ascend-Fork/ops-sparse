# SpMatGetIndexBase Test

## Test description

`aclsparseSpMatGetIndexBase` corresponds to cuSPARSE `cusparseSpMatGetIndexBase`: it reads the index base value passed in when the sparse matrix
descriptor is created (`ACL_SPARSE_INDEX_BASE_ZERO` / `ACL_SPARSE_INDEX_BASE_ONE`).
This interface is a pure Host-side descriptor accessor and does not start an NPU kernel; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library; there is no independent operator source directory). For the interface semantics, see
[the API document](../../docs/en/api_list.md#aclsparsespmatgetindexbase).

The tests are pure GTest with NO_SRC_DIR (arch-independent) and use the repository standard GTest + CSV driven form. The coverage is as follows:

- `spmat_get_indexbase_test.csv` drives 22 roundtrip test cases: the Create-Get
  consistency of 11 SpMat creation entries with the `idxBase` input parameter
  (CSR/CSC/COO/BSR/BlockedELL/SlicedEll, mutable/const variants) × base 0/1,
  each case including a second-Get idempotence assertion;
- idxBase remains unchanged after `aclsparseCsrSetPointers` / `aclsparseSpMatSetValues`
  (the Set series does not touch this field; black-box liveness verification);
- Exception paths: null descriptor, null output pointer (the tolerance criterion is consistent with `aclsparseSpMatGetFormat` /
  `aclsparseSpVecGetIndexBase`; it returns success without writing back), and a non-SpMat descriptor (the SpVec signature does not match);
  all error paths assert that the OUT output parameter is not polluted.

## Directory structure

```text
test/spmat_get_indexbase/
├── CMakeLists.txt                    # ops_sparse_add_gtest_tests(... NO_SRC_DIR)
├── README.md
├── spmat_get_indexbase_param.h       # CSV parameter structure
├── spmat_get_indexbase_test.cpp      # CSV-driven roundtrip + liveness/exception paths
└── spmat_get_indexbase_test.csv      # Test case list (11 entries × base 0/1 = 22 test cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=spmat_get_indexbase --soc=ascend950 --run
```

The expected output is that all 26 tests pass (22 CSV parameterized + 1 liveness + 3 exception cases):

```txt
[==========] 26 tests from 3 test suites ran.
[  PASSED  ] 26 tests.
```
