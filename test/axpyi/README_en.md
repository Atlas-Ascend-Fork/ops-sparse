# Axpyi Tests

## Overview

`test/axpyi` contains the functional and accuracy tests for `aclsparseAxpyi`
(the cuSPARSE `cusparseAxpyi` / Sparse BLAS Level-1 `cblas_?axpyi` counterpart).
Coverage includes FP32 / FP16 / BF16 value types, `INDEX_32I` / `INDEX_64I`
index types, both index bases (ZERO / ONE), multi-core partitioning and
unaligned tail tiles, degenerate inputs (`nnz = 0`, `alpha = 0`, single
element) and the error-code contract.

The tests use a single-reference check: the CPU reference accumulates in FP64
and rounds once to the value type; the NPU result is compared element-wise
with `fp32: rtol 1e-4 / atol 1e-5`, `fp16: 1e-3 / 1e-3` and
`bf16: 5e-3 / 5e-3`. The kernel accumulates in FP32 and rounds once at the end,
so it differs from the FP64 reference by at most 1 ulp.

Two test constraints that are easy to mistake for kernel bugs are encoded in
the cases:

- **`aclsparseSetStream` is required**: before launching, `aclsparseAxpyi` checks
  the stream bound to the handle; with no stream bound it returns
  `ACL_SPARSE_STATUS_INVALID_VALUE` directly and never launches a kernel or falls
  back to the default stream. Every case binds its own stream before the call.
- **Synchronise the stream bound to the handle**: `aclrtSynchronizeStream(nullptr)`
  synchronises the default stream, not the stream bound by `aclsparseSetStream`.

## Layout

```text
test/axpyi/
├── CMakeLists.txt              # ops_sparse_add_test(axpyi ${OPS_SPARSE})
├── README.md                   # Chinese documentation
├── README_en.md                # this file
├── arch22
│   └── axpyi_test.cpp          # Atlas A2/A3 functional and accuracy tests (39 cases)
└── arch35
    └── axpyi_test.cpp          # Ascend 950 functional and accuracy tests (same cases)
```

The operator implementation lives in `sparse/axpyi/arch22` and
`sparse/axpyi/arch35`; see
[`sparse/axpyi/README_en.md`](../../sparse/axpyi/README_en.md) and
[`include/cann_ops_sparse.h`](../../include/cann_ops_sparse.h).

## Case list

39 cases in 7 groups:

| Group | Cases | Checks |
|---|---|---|
| [1] dtype / index type | `coverage/{fp32,fp16,bf16}/{i32,i64}` (6) | 3 value types × 2 index types, `N = 100000`, `nnz = 1000` |
| [2] shapes | `shape/{1_1, 7_3, 9_9, 1000_999, 4097_4097, 65537_3333, 1000000_100000, 250000_250000}` (8) | single element, dense degenerate `nnz = N`, multi-core split, non-32B tail, partial last `Brcb` group, million scale |
| [3] index base | `idxbase/{one_fp32_i32, one_fp16_i64}` (2) | `ACL_SPARSE_INDEX_BASE_ONE` requires subtracting 1 from indices |
| [3b] mixed FP32 accumulation | `mixed/{fp16_fp32_i32, bf16_fp32_i64, fp16_fp32_tail1, fp16_fp32_tail7, bf16_fp32_tail9}` (5) | 2-byte `x_val` promoted in-kernel into an FP32 `Y` (PyTorch 2-byte path); `tail1/7/9` cover padding of a partial last `Brcb` group |
| [4] degenerate inputs | `degenerate/{nnz_zero, alpha_zero, alpha_zero_nonfinite, single_element, alpha_negative_bf16, alpha_nan_pos_bf16, alpha_nan_neg_bf16, alpha_nan_pos_fp16}` (8) | `nnz = 0` and `alpha = 0` must not launch a kernel and keep `Y` bit-exact; `alpha = 0` with NaN/Inf in `X.values` still keeps `Y` bit-exact (the documented no-NaN-propagation deviation); single element; negative alpha + BF16; positive/negative NaN alpha must stay NaN through the 2-byte write-back |
| [5] error contract | `error/{null_handle, null_alpha, null_sparse_vector, wrong_spvec_descr, wrong_dnvec_descr, dtype_mismatch, size_exceeds_y, idxbase_mismatch}` (8) | return `HANDLE_IS_NULLPTR(10)`, `INVALID_VALUE(3)` or `NOT_SUPPORTED(8)` matching cuSPARSE semantics; wrong-type descriptors (DnVec passed as SpVec, SpVec passed as DnVec) return `INVALID_VALUE` on signature mismatch; every setup return value is checked and failures clean up and stop the group |
| [6] host-side checks | `boundary/tiling_64bit`, `alpha_pack/rounding` (2) | `boundary`: `nnz` in `1/1023/1024/1025/0xFFFFFFF0/UINT32_MAX` (plus `255/256/257` on arch35), verifying 64-bit core ranges / grid-stride thread steps cover every entry exactly once, correct last-core/idle-thread boundaries and loop termination without wrap; `alpha_pack`: BF16/FP16 RNE (ties-to-even), subnormal carry to the smallest normal, Inf and positive/negative NaN keep a non-zero mantissa in the wrapper PackAlpha |

Every numeric case also verifies that untouched `Y` elements stay unchanged,
that `alpha = 0` leaves `Y` bit-identical and that the output pointer and shape
are preserved (in-place update).

## Build and run

Run from the ops-sparse repository root with the CANN environment configured:

```bash
source /usr/local/Ascend/cann/set_env.sh        # root default installation
source $HOME/Ascend/cann/set_env.sh             # non-root default installation
source ${install_path}/cann/set_env.sh          # custom installation path
```

### Build and run in one step

```bash
bash build.sh --ops=axpyi --soc=ascend910b --run
```

`--soc` selects `ascend910b` (Atlas A2/A3) or `ascend950` (Ascend 950); the
corresponding `arch22` / `arch35` directory is compiled and the case set is
identical.

### Run the compiled test

```bash
./build/test/axpyi/axpyi_test
```

Expected output (Atlas 910B4 with CANN 9.1.0; the arch35 binary prints
`aclsparseAxpyi test (arch35)`):

```text
aclsparseAxpyi test (arch22)

[1] dtype / index type coverage
  [ OK ] coverage/fp32/i32                                    n=100000   nnz=1000    fp32/i32
  ...
[5] error contract
  [ OK ] error/null_handle                                    rejected (10)
  ...
========================================
Total: 39 passed, 0 failed
========================================
```

Exit code 0 means all cases passed; any failure exits with code 1 and prints
`[FAIL]` with the actual and expected values.

## Relation to the Python cases

This directory is the build-time smoke test (built by `build.sh` and runnable
by CI). The full parameterised cases TC-01 ~ TC-11 live outside the operator
repository in `test_cases/test_aclsparseAxpyi.py` and are also part of the
acceptance submission.
