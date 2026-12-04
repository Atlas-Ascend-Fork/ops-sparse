# BsrSetStridedBatch Test

## Test description

`aclsparseBsrSetStridedBatch` corresponds to cuSPARSE `cusparseBsrSetStridedBatch`: it sets the strided-batch
attributes of the BSR descriptor (for the interface semantics, see the
[API documentation](../../docs/en/api_list.md#aclsparsebsrsetstridedbatch)). It writes the number of batch matrices
and the address intervals of the three arrays between adjacent batches into the descriptor; the three strides are counted in
elements (span semantics:
`offsetsSpan=blockRows+1`, `columnsSpan=blockNnz`, `valuesSpan=blockNnz×bs²`),
a 0 in offsets / columns means broadcast structure across batches, and when `batchCount>1` and the block values are non-empty, values
broadcasting is not allowed. Set(value) → `aclsparseSpMatGetStridedBatch` read-back forms a metadata roundtrip:
the expected value is the value written by the caller itself, and the judgment criterion is bitwise exact equality of int64 / return codes
(EXACT, zero tolerance).

This interface is a pure Host-side descriptor setter and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`, and the fallback search of cmake/test.cmake hits the arch sources). Validation chain:
entry guard (null / signature mismatch / non-BSR format) → `ValidateBsrBatchLayout` (batchCount
∈ [1,65535], non-negative strides, checked addition of `blockRows+1`, overlapping strides of offsets/columns,
values broadcasting and overlapping prohibition) → `ValidateBsrBatchStorage` (three-component
overflow of `CheckedStridedExtent`, checked multiplication of the byte extent, address wraparound of `CheckedAddressExtent`). The public getter reads back only
batchCount, and the three strides are checked through the internal structure white-box (precedent test/csr_set_strided_batch).

The tests are pure GTest with NO_SRC_DIR, 23 test cases in total:

- `arch35/bsr_set_strided_batch_test.csv` drives 10 success test cases: batchCount
  1/2/4/8/65535 (upper boundary), minimal non-broadcast (stride==span), spaced layout (stride>span),
  offsets+columns broadcast + values non-broadcast, bc>1 all-0 broadcast and partial
  non-broadcast for the nnzb=0 empty-value matrix, fp16/bf16, large valuesSpan with bs=8/128; each case includes a Get default value assertion (before Set,
  batchCount==1), Set/Get read-back + white-box field-by-field assertions on the four batch fields (guarding against int64 truncation);
- 2 semantics TEST_F cases: overwrite latest-wins white-box field-by-field on the three strides (BSRB-S01, upgrading
  the Get-only assertion of create_bsr BSR-S03); white-box of changed conditional cache invalidation (BSRB-S02:
  when changed=true, structureGeneration+1, activeBuffer/activeSpmvBuffer cleared,
  and sddmmPrepared.prepared set to false; when changed=false, everything is kept);
- 11 exception TEST_F cases (BSRB-E01~E11): null / wrong-type DnMat handle / non-BSR format
  (COO/CSR) / batchCount 0·negative·65536 out of range / negative stride / overlapping stride / empty values
  broadcasting prohibition / `blockRows=INT64_MAX` white-box constructed span overflow (save→corrupt→assert→
  restore, precedent spmat_get_strided_batch E7) / three components of checked span overflow
  (2^50 multiplication, INT64_MAX+span addition, precedent csr E9) / byte extent overflow at three call sites
  (2^61×4B) / `UINTPTR_MAX` high-bit pointer injection (ptrs/idxs/values item by item, with the remaining pointers kept as
  valid device pointers); after failures, all cases assert that the descriptor state is not polluted (the GetStridedBatch read-back still gives the
  existing values).

Note: the read-back verification carrier `aclsparseSpMatGetStridedBatch` is implemented in
`sparse/spmat_get_strided_batch/arch35/` (not in the common library); in a `--ops` filtered build, the symbol is not in
libops_sparse, and CMakeLists compiles its sources directly into the test target (precedents
test/csr_set_strided_batch / test/coo_set_strided_batch).

## Directory structure

```text
test/bsr_set_strided_batch/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR) + embedded getter source
└── arch35/
    ├── bsr_set_strided_batch_param.h         # CSV parameter structure
    ├── bsr_set_strided_batch_npu_wrapper.h   # CreateBsr -> Get(default) -> Set -> Get read-back + white-box three strides
    ├── bsr_set_strided_batch_test.cpp        # CSV-driven roundtrip + overwrite/cache-invalidation semantics + exception paths (white-box construction + restore)
    └── bsr_set_strided_batch_test.csv        # Test case list (10 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=bsr_set_strided_batch --soc=ascend950 --run
```

The expected output is that all 23 tests pass (10 CSV parameterized + 2 semantics + 11 exception cases):

```txt
[==========] 23 tests from 3 test suites ran.
[  PASSED  ] 23 tests.
```
