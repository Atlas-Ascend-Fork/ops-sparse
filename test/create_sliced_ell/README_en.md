# CreateSlicedEll Test

## Test description

`aclsparseCreateSlicedEll` / `aclsparseCreateConstSlicedEll` correspond to cuSPARSE
`cusparseCreateSlicedEll`: they create SELL (Sliced-Ellpack) format sparse matrix descriptors;
for the signature, see `include/cann_ops_sparse.h`. The verification method is a metadata roundtrip—the expected values are
the parameters passed in by the Create caller themselves (EXACT, zero tolerance): the read-back is checked through the common accessors
`aclsparseSpMatGetFormat` (== `ACL_SPARSE_FORMAT_SLICED_ELL`),
`aclsparseSpMatGetSize` (rows/cols/nnz read-back), `aclsparseSpMatGetIndexBase`,
and `aclsparseSpMatGetStridedBatch` (default 1 for a newly created descriptor).

This interface is a pure Host-side descriptor creation and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`, and the fallback search of cmake/test.cmake hits the arch sources).
The repo has no SlicedEllGet accessor, and the `sliceNnz` / `numSlices` / index and value types are checked through the internal structure
white-box (precedent: the stride fields of test/csr_set_strided_batch); the implementation does not validate data pointers
(delayed binding semantics), and the test side creates device buffers only as pointer placeholders, with their content never accessed.

The tests are pure GTest with NO_SRC_DIR, 22 test cases in total:

- `arch35/create_sliced_ell_test.csv` drives 12 success test cases: basic 4×4 / tall 32×4 /
  wide 4×64 / large shape 1024 / 0 dimensions (0,0,0,0,0) / nnz=0 + null pointers / single slice /
  sliceNnz>nnz (behavior locked that no cross-validation exists) / I64 indexes / fp16 value type / const variants;
- 1 semantics TEST_F case (SE-S01): creation succeeds when nnz>0 and the three array pointers are all null (delayed binding);
- 9 exception TEST_F cases (SE-E01~E09): null OUT handle (mutable+const), negative rows/cols/nnz/
  sliceNnz/numSlices, invalid sellIdxType, invalid idxBase / valueType; after failures, the cases assert that OUT stays nullptr.

Note: TEST_P asserts `aclsparseSpMatGetStridedBatch` (implemented in
`sparse/spmat_get_strided_batch/arch35/`, not in the common library); in a `--ops` filtered build, the symbol
is not in libops_sparse, and CMakeLists compiles its sources directly into the test target (precedent
test/csr_set_strided_batch).

## Directory structure

```text
test/create_sliced_ell/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR) + embedded getter source
└── arch35/
    ├── create_sliced_ell_param.h             # CSV parameter structure
    ├── create_sliced_ell_npu_wrapper.h       # SpMatManager factory wrapper + white-box field read-back
    ├── create_sliced_ell_test.cpp            # CSV-driven roundtrip + semantics/exception paths
    └── create_sliced_ell_test.csv            # Test case list (12 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=create_sliced_ell --soc=ascend950 --run
```

The expected output is that all 22 tests pass (12 CSV parameterized + 1 semantics + 9 exception cases):

```txt
[==========] 22 tests from 3 test suites ran.
[  PASSED  ] 22 tests.
```
