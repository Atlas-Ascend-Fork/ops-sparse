# SpMatGetAttribute Test

## Test description

`aclsparseSpMatGetAttribute` / `aclsparseSpMatSetAttribute` correspond to cuSPARSE
`cusparseSpMatGetAttribute` / `cusparseSpMatSetAttribute`: they read and write the
`FILL_MODE` / `DIAG_TYPE` attributes of the sparse matrix descriptor (`ACL_SPARSE_SPMAT_FILL_MODE` /
`ACL_SPARSE_SPMAT_DIAG_TYPE`, see `include/cann_ops_sparse.h`). Set(value) → Get
read-back forms a metadata roundtrip: the expected value is the value written by the caller itself, and the judgment criterion is exact equality of the enumeration value
(EXACT, zero tolerance).

This interface is a pure Host-side descriptor attribute operation and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library; there is no independent operator source directory). The shared guard
`ValidateAttributeAccess` validates a null descriptor / null data / `dataSize` and alignment /
an invalid attribute enumeration. The default values of a new descriptor are `fillMode=ACL_SPARSE_FILL_MODE_LOWER` and
`diagType=ACL_SPARSE_DIAG_TYPE_NON_UNIT`.

The tests are pure GTest with NO_SRC_DIR (the sources are in `arch35/`, and the NO_SRC_DIR
fallback search of cmake/test.cmake hits the arch sources). All symbols (Create*/Get/Set/Destroy) come from the common library, so no other operator sources need to be
embedded. Test case composition (22 test cases in total):

- `arch35/spmat_get_attribute_test.csv` drives 12 success test cases: the full combinations of 3 mutable creation entries
  (csr / bsr / sliced_ell) × fill{LOWER,UPPER} × diag{NON_UNIT,UNIT};
  each case includes a default value assertion (Get before Set), Set→Get read-back consistency, and second-Get idempotence;
- 4 semantics TEST_F cases: default values of a new descriptor (GA-S01), the Get
  signature paths of const_csr/const_bsr (GA-S02), attribute isolation and overwrite with latest-wins (GA-S03), and Get reading back the old value unchanged after an
  invalid value Set is rejected (GA-S04, deduplicated with the return code assertions of test/spsm, adding only the state preservation assertion);
- 6 exception TEST_F cases (GA-E01~E06): null descriptor / null data / dataSize 2·8 /
  misaligned 1-byte pointer / invalid attribute enumeration{2,99,-1} / sampling of the shared guard symmetry on the Set side;
  after an error return, the test cases assert that the OUT sentinel value is not polluted.

## Directory structure

```text
test/spmat_get_attribute/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR)
└── arch35/
    ├── spmat_get_attribute_param.h           # CSV parameter structure
    ├── spmat_get_attribute_npu_wrapper.h     # Entry creation + roundtrip wrapper (RAII + DeviceBuffer)
    ├── spmat_get_attribute_test.cpp          # CSV-driven roundtrip + semantics/exception paths (the kEntries registry is here)
    └── spmat_get_attribute_test.csv          # Test case list (3 entries × fill × diag = 12 test cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=spmat_get_attribute --soc=ascend950 --run
```

The expected output is that all 23 tests pass (12 CSV parameterized + 1 signature-validation + 4 semantics + 6 exception cases):

```txt
[==========] 23 tests from 4 test suites ran.
[  PASSED  ] 23 tests.
```
