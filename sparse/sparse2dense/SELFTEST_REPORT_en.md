# aclsparseSparseToDense Self-Test Report

> This report corresponds to the "Self-Test Report" deliverable of the task specification. For arch35 actual testing, the strict delivery stamp **`20260902_153138`** (P+memory) and the ATK closed-loop stamp **`20260902_154106`** are authoritative.

## 0. Task Specification Compliance Overview

| Task Specification Clause | Requirement Summary | Status | Evidence |
|------------|----------|------|------|
| §2.0 / §3.5 | Python/ATen: `to_dense`→`aten::_to_dense`, no CPU fallback on NPU | **Met** | `sparse/sparse2dense/torch_extension/` (unified torch_extension); pytest `test/sparse2dense/python/` |
| §3.2 | Accuracy exact / bit-wise; 200 task-package cases | **Met** | ATK **200/200**; ACC_FB 200; CSV ST |
| §3.3 | P-01/02/03 ≥0.3×, warmup≥10 / samples≥30 | **Met** | `P_RATIO 90/90` (stamp `153138`) |
| §3.3+ | Generalized extra 200 ≥0.3× (same warmup/samples) | **Met** | stamp `20260907_090339`: `EXTRA_RATIO 200/200` (`0672c50`) |
| §3.4 | Memory: IO>500MB extra≤50% **or** workspace≤L2 | **Met** | All 290 cases pass: 12 cases use peak_50%; the remaining cases have workspace=0≤L2 |
| Deliverable "Self-Test Cases" | Cover the core self-verification scenarios (CSR/CSC/COO×5 dtype×base×layout + boundary) | **Met** | **Main self-test set 500/500** (plus 200 task-package cases) |
| §4 Design Document | competitions design PR | **Available** | cann-ops-competitions design MR |
| §3.5 Cross-validation of Atlas A2 products and Atlas A3 products | Regression of Atlas A2 products and Atlas A3 products | **Not Run** | Additional compute resources need to be requested (not part of the arch35 gate) |

Note: The task specification text does not hard-code "exactly 500 cases"; in §3.4, "500" refers to the **500MB memory threshold**. The main self-test set of 500 cases is the deliverable case set completed according to §3.5 and the deliverable requirement of "covering the core scenarios".

## 1. Environment

| Item | Value |
|----|-----|
| Hardware | Ascend 950PR (arch35 measured model) |
| CANN | 9.1.0 |
| Code repository | https://gitcode.com/longcat_chen/ops-sparse |
| Branch | `feature/aclsparse-sparsetodense-950` |
| Verification HEAD | ATK: `9f57680`; report document: `7997810`+ |
| Programming model | arch35 SIMT |

## 2. Self-Test Cases (Added According to Task Specification Coverage)

| Set | Count | File | Coverage |
|------|------|------|------|
| **Main self-test set** | **500** | `selftest_500_cases.json` | 480=CSR/CSC/COO×5dtype×base0/1×ROW/COL×8 shapes + 20 boundary cases |
| Task-package accuracy | 200 | `accuracy_cases.json` | ATK / ACC_FB (task specification §5) |
| CSV ST | gtest | `sparse2dense_test` | C++ BitwiseGolden + L2 negative cases |
| P / Memory | 90+290 | `performance_cases.json` | §3.3 / §3.4 |
| PTA/ATen UT | pytest | `tests/test_sparsetodense_npu.py` | hook + `to_dense` CSR/CSC/COO + exceptions |

The table records the historical delivery. To run the current repository's PTA/ATen tests, follow the [SparseToDense Torch Extension test instructions](../../test/sparse2dense/python/README_en.md).

Generate / run the 500 cases (the following scripts are provided with the self-test delivery package and are not in the repository `scripts/ci/`; run them from the delivery package root directory):

```bash
python3 scripts/ci/generate_selftest_500.py
python3 scripts/ci/run_sparsetodense_selftest_500.py
```

## 3. Gate Results

### 3.1 Task Specification Strict P + Memory (`20260902_153138`, warmup=10 / samples=30)

| Item | Result |
|----|------|
| BUILD / PKG / INSTALL / ACC / PYTEST | **0** |
| SELFTEST_500 | **500/500** |
| **P_RATIO** | **90/90 ≥0.3** |
| **EXTRA_RATIO** | **200/200 ≥0.3** (stamp `20260907_090339`) |
| **P_MEM_COMPARE** | **ok=290 fail=0** (>500MB: 12 cases have peak extra ratio = 0; workspace is always 0) |

### 3.2 ATK (`20260902_154106`)

| Item | Result |
|----|------|
| ATK | **Total Task: 200, success 200** |
| ACC_FB / SELFTEST_500 | **0** |

## 4. PyTorch / ATen (§2.0)

- Binding: unified `torch_extension` (isomorphic to SpGEMM)
- Dispatcher: `aten::_to_dense` SparseCsrPrivateUse1 / SparsePrivateUse1 → aclsparse
- UT: `test/sparse2dense/python/test_sparse2dense_torch_extension.py` (arch35: 12 passed)

## 5. Memory (§3.4)

- `aclsparseSparseToDense_bufferSize` **always returns 0**, which satisfies "workspace ≤ L2"
- The 12 P scenarios with IO>500MB: NPU peak ≤ GPU peak (`extra_ratio=0`), which also satisfies "extra ≤50%"
- Collection / comparison: `collect_sparse_ops_*_memory.py` and `scripts/ci/compare_sparsetodense_memory_taskbook.py` in the delivery package

## 6. Implementation Highlights

- Kernel: same-stream SIMT zero → scatter (CSR rows / CSC columns / COO nnz)
- Host: the nnz>0 hot path does not call `aclrtMemsetAsync`
- torch_extension: `OpBuilder` JIT + `aten::_to_dense`
