# DestroySpMat Test

## Test description

`aclsparseDestroySpMat` corresponds to cuSPARSE `cusparseDestroySpMat`: it destroys the sparse matrix
descriptor (for the signature, see `include/cann_ops_sparse.h`; `aclsparseConstSpMatDescr_t` with the same signature
can be passed). Branch semantics: null → **SUCCESS** (null tolerance, aligned with cuSPARSE); signature mismatch
(wrong-type handle) → INVALID_VALUE and **no delete**; valid → zero the signature + delete →
SUCCESS. The judgment criterion is bitwise exact equality of return codes (EXACT, zero tolerance).

This interface is a pure Host-side descriptor destruction operation and does not start an NPU kernel or perform floating-point computation; the implementation is in
`sparse/common/aclsparse_descr.cpp` (built with the common library, with no independent operator source directory), so it uses the
NO_SRC_DIR registration (the sources are in `arch35/`), with no need to embed other operator sources.

The tests are pure GTest with NO_SRC_DIR, 14 test cases in total:

- `arch35/destroy_spmat_test.csv` drives 11 success test cases: Create → manual Destroy (guard release semantics:
  called explicitly after the RAII manager releases ownership, to avoid double release) → SUCCESS for the 11 creation
  entries (the six mutable entries coo / csr / csc / bsr / blocked_ell / sliced_ell + the five const variants
  const_csr /
  const_coo / const_csc / const_bsr / const_sliced_ell,
  with no const variant for blocked_ell);
- 3 exception TEST_F cases: null tolerance (DS-E01, SUCCESS without crash) / rejection of SpVec + DnMat wrong-type
  handles, with each then destroyed normally through `aclsparseDestroySpVec` / `aclsparseDestroyDnMat`
  (DS-E02, an observable proof of no delete and no leak on the error path) / white-box corrupted signature
  (0xDEADBEEF) → INVALID_VALUE → restore the signature → normal Destroy SUCCESS (DS-E03,
  an observable proof of no delete on the failure path; save→corrupt→assert→restore, precedent
  spmat_get_strided_batch E7).

Note: double destroy (a dangling handle after a valid destroy) has no test case—Destroy zeroes the signature and then deletes immediately, and a second call is use-after-free UB that cannot be injected; its signature rejection branch is covered equivalently by DS-E02/E03.

## Directory structure

```text
test/destroy_spmat/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(... NO_SRC_DIR)
└── arch35/
    ├── destroy_spmat_param.h                 # CSV parameter structure
    ├── destroy_spmat_npu_wrapper.h           # 11-entry creation + guard release semantics Destroy wrapper
    ├── destroy_spmat_test.cpp                # CSV-driven destroy roundtrip + null/wrong-type/corrupted-signature exceptions
    └── destroy_spmat_test.csv                # Test case list (11 success cases)
```

## C++ Tests

On a device with the CANN development environment installed (for example, a device of the Ascend 950PR products), run from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=destroy_spmat --soc=ascend950 --run
```

The expected output is that all 14 tests pass (11 CSV parameterized + 3 exception cases):

```txt
[==========] 14 tests from 2 test suites ran.
[  PASSED  ] 14 tests.
```
