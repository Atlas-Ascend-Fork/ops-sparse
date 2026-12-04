# CreateBsr Test

## Test description

`aclsparseCreateBsr` / `aclsparseCreateConstBsr` correspond to cuSPARSE
`cusparseCreateBsr`: they create BSR format sparse matrix descriptors; for the interface semantics, see the
[API documentation](../../docs/en/api_list.md#aclsparsecreatebsr). The verification method is a metadata
roundtrip—the expected values are computed by the block expansion formula (EXACT, zero tolerance): `GetSize` reads back
rows=blockRows×bs, cols=blockCols×bs, and nnz=blockNnz (number of non-zero blocks), and additional checks are made through
`aclsparseSpMatGetFormat` (== `ACL_SPARSE_FORMAT_BSR`),
`aclsparseSpMatGetIndexBase`, and `aclsparseSpMatGetStridedBatch` (default 1 for a newly created
descriptor).

This interface is a pure Host-side descriptor creation and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`, and the fallback search of cmake/test.cmake hits the arch sources).
The repo has no BsrGet accessor, and the block geometry fields (blockRows/blockCols/blockNnz/rowBlockSize/
colBlockSize/bsrValuesCount/bsrOrder) are checked through the internal structure white-box (precedent
test/csr_set_strided_batch); the validation chain requires the block size to be square and in {2,4,8,16,32,64,128},
the index to be 32I only, valueType ∈ {FP16,BF16,FLOAT,COMPLEX64}, offsets to always be non-null
(including nnzb=0), and the INT32 geometry upper bound; Create performs only address arithmetic and does not dereference pointers.

The tests are pure GTest with NO_SRC_DIR, 31 test cases in total:

- `arch35/create_bsr_test.csv` drives 14 success test cases: full coverage of the four value types (FP32/
  FP16/BF16/COMPLEX64), ROW+COL, block sizes 2~128 (including the maximum 128), 0 dimensions (0,0,0) +
  a single-endpoint offsets, nnzb=0 + non-zero geometry (colInd/values can be null), tall/wide/1×1 block
  grid/rect, idxBase 0/1, and const variants;
- 4 semantics TEST_F cases: a maximum value within the INT32 geometry boundary (blockRows=INT32_MAX-1,
  blockCols=INT32_MAX, nnzb=0) is created successfully and GetSize reads back the block expansion (BSR-S01, with
  pointers not dereferenced); batch roundtrip—`aclsparseBsrSetStridedBatch(4,3,2,8)` with the minimal non-broadcast
  stride + GetStridedBatch read-back + white-box three strides (BSR-S02, distinguished from
  the broadcast (0,0,8) scenario of spmat_get_strided_batch E8); overwrite latest-wins
  (BSR-S03); single batch disables batch semantics (BSR-S04);
- 13 exception TEST_F cases (BSR-E01~E13): null OUT handle (mutable+const), negative block dimensions,
  non-positive/non-square/unsupported block sizes, 64I indexes (NOT_SUPPORTED), invalid idxBase/order,
  DOUBLE/INT32 value types (NOT_SUPPORTED), four assertions on INT32 geometry out of range, zero-dimension geometry with non-zero blocks,
  three assertions on null storage pointers (offsets always non-null / colInd/values non-null when nnzb>0),
  three assertions on `UINTPTR_MAX` high-bit pointer injection triggering the CheckedAddressExtent address wraparound
  (the same checked-overflow injection idea as csr/coo_set_strided_batch E9); after failures, the cases assert that OUT
  stays nullptr.

Note: TEST_P / BSR-S02~S04 assert `aclsparseSpMatGetStridedBatch` (implemented in
`sparse/spmat_get_strided_batch/arch35/`, not in the common library); in a `--ops` filtered build, the symbol
is not in libops_sparse, and CMakeLists compiles its sources directly into the test target (precedent
test/csr_set_strided_batch).

## Directory structure

```text
test/create_bsr/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR) + embedded getter source
└── arch35/
    ├── create_bsr_param.h                    # CSV parameter structure
    ├── create_bsr_npu_wrapper.h              # unique_ptr+Destroy RAII + white-box block geometry read-back + dtype/order parsing
    ├── create_bsr_test.cpp                   # CSV-driven roundtrip + batch roundtrip semantics/exception paths
    └── create_bsr_test.csv                   # Test case list (14 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=create_bsr --soc=ascend950 --run
```

The expected output is that all 31 tests pass (14 CSV parameterized + 4 semantics + 13 exception cases):

```txt
[==========] 31 tests from 3 test suites ran.
[  PASSED  ] 31 tests.
```
