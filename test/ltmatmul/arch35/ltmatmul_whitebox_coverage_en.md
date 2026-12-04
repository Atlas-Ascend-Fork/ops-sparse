# ltmatmul White Box Test Branch Coverage Description

## 1. Overview

This document records the original design of the bias+ReLU+GeLU epilogue chain added in phase 1 in `sparseLt/matmul/arch35/matmul_kernel.cpp` and retains the branch and white box test case mapping at that time (case_id 400-415).

> **Current baseline note**: The mappings, coverage status, verification conclusions, and statistics in this document are historical records of the original design and do not represent the test cases currently loaded by the CSV or the current branch coverage rate. Of the original set 400—415, the current `ltmatmul_test.csv` retains only case 400, 403, 406, 412, and 413; the other 11 cases are no longer in the current parameterized test data. The CSV is the source of truth for the current test case set.

**Target chip**: Ascend 950PR (arch35 / DAV_3510), CANN 9.1.0
**Test framework**: GTest + CSV parameterized driver, Eigen FP64 golden

## 2. Branch List and Coverage Mapping

### 2.1 Path selection branches (host: launch_matmul_kernels)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B01 | Fused path (splitK==1) | `td.splitK == 1` → `splt_fused_matmul_kernel_launch` | 200-209, 300-399, 400-414 (excluding 404,405,415) | Covered |
| B02 | Non-fused path (splitK>1) | `td.splitK > 1` → memset + matmul + epilogue | 210, 371-373, 394, 404, 405, 415 | Covered |

### 2.2 FastPath vs GeneralPath (fused: SpltFusedEpilogueTileLoop L1634-1651)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B03 | FastPath (no bias/act) | `alphaVec==0 && alpha==1 && beta==0 && biasDevPtr==0 && act==0` | 1-6, 14-17, 94, 98 (non-epilogue test cases) | Covered |
| B04 | GeneralPath (bias or act present) | Any of the preceding conditions is not met | 200-209, 300-399, 400-415 | Covered |

### 2.3 INT32 fast path bypass (non-fused: SpltEpilogueProcessChunk L800-807)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B05 | INT32 fast path (direct int32 output) | `TempType!=float && alphaVec==0 && alpha==1 && beta==0 && biasDevPtr==0 && act==0` | 117, 118, 119 | Covered |
| B06 | INT32 fast path bypass (triggered by bias/act) | The preceding conditions are not met (bias or act exists) | 207, 208, 373, 415 | Covered |

> Note: The B06 test case design is correct and covers the branch where bias/act triggers the INT32 fast path bypass (the original bias defect has been fixed in commit 96bf47b; see §4).

### 2.4 Bias loading paths (fused: SpltFusedEpilogueImpl L1761-1820)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B07 | Full load biasChunkMode=0, FP32 direct load | `biasDevPtr!=0 && biasChunkMode==0 && (T==float \|\| T==int8_t)` → `DataCopyPad(biasVecUB, biasVecGM[0], ..., sizeof(float))` | 200, 203, 340-347, 407-409, 413 | Covered |
| B08 | Full load biasChunkMode=0, FP32 direct load (FP16 input) | `biasDevPtr!=0 && biasChunkMode==0 && T==__fp16` → FP32 direct load (after the BUGFIX, no longer `Cast`, unified as `sizeof(float)`) | 205, 312, 332, 337, 403, 410 | Covered |
| B09 | Full load biasChunkMode=0, FP32 direct load (BF16 input) | `biasDevPtr!=0 && biasChunkMode==0 && T==__bf16` → FP32 direct load (after the BUGFIX, no longer `SpltCastBf16ToFp32Vec`, unified as `sizeof(float)`) | 206, 314, 333, 346, 401 | Covered |
| B10 | per-chunk degradation biasChunkMode=1, FP32 direct load | `biasDevPtr!=0 && biasChunkMode==1 && (CType==float \|\| CType==int8_t)` | 302, 309, 335, 406 | Covered |
| B11 | per-chunk degradation biasChunkMode=1, FP32 direct load (FP16 input) | `biasDevPtr!=0 && biasChunkMode==1 && CType==__fp16` → FP32 direct load (after the BUGFIX, no longer `Cast`, unified as `sizeof(float)`) | **400** | Covered |
| B12 | per-chunk degradation biasChunkMode=1, FP32 direct load (BF16 input) | `biasDevPtr!=0 && biasChunkMode==1 && CType==__bf16` → FP32 direct load (after the BUGFIX, no longer `SpltCastBf16ToFp32Vec`, unified as `sizeof(float)`) | **401** | Covered |

> Bias is uniformly loaded directly as FP32 on all dtype paths (BUGFIX in commit 96bf47b). Previously, the FP16/BF16 paths read bias by `sizeof(T)`, which caused half of the data to be lost. After the fix, the type conversion branch is no longer needed. See §4 for details.

### 2.5 Bias loading paths (non-fused: SpltEpilogueImpl L975-1009)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B13 | Non-fused FP32/INT8 bias direct load | `biasDevPtr!=0 && (T==float \|\| T==int8_t)` → `DataCopyPad(biasVecUB, biasVecGM)` | 210, 371, 404 | Covered |
| B14 | Non-fused FP16 bias FP32 direct load | `biasDevPtr!=0 && T==__fp16` → FP32 direct load (after the BUGFIX, no longer `Cast`, unified as `sizeof(float)`) | 372, 410(non-fused) | Covered |
| B15 | Non-fused BF16 bias FP32 direct load | `biasDevPtr!=0 && T==__bf16` → FP32 direct load (after the BUGFIX, no longer `SpltCastBf16ToFp32Vec`, unified as `sizeof(float)`) | **405** | Covered |

### 2.6 Activation branches (SpltEpilogueProcessChunk L836-841 / SpltFusedEpilogueGeneralPath L1552-1562)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B16 | No activation (act==0) | `activationType == 0` | 200, 408, 414 | Covered |
| B17 | ReLU (act==1) | `activationType == 1` → `SpltApplyReLU(dFp32UB, count, reluThreshold, reluUpperBound)` | 201, 203, 205, 340-343, 407, 408 | Covered |
| B18 | GeLU (act==2) | `activationType == 2` → `SpltApplyGeLU(dFp32UB, geluTemp, count, geluScaling)` | 202, 204, 206, 344-346, 402, 409, 410, 413 | Covered |

> Case 402 (GeLU without bias) in B18 was originally used for comparative verification of the correctness of the no-bias path. After the bias defect was fixed, all GeLU test cases containing bias also pass (see §4).

### 2.7 GeLU Exp clamp z≤20 (SpltApplyGeLU L725)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B19 | GeLU Exp clamp triggered | `Mins(geluTemp, geluTemp, 20.0f, count)` — when the input value \|x\|>6, z>20 triggers the clamp | **402**(range[-10,10]), **403**(range[-10,10]), **404**(range[-10,10]), **410**(range[-5,5]), **413**(range[-10,10]) | Covered |

> Case 402 (without bias) verifies that the GeLU clamp works correctly when there is no bias.

### 2.8 ReLU parameter variations (SpltApplyReLU L690-698)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B20 | ReLU default parameters (thr=0, ub=FLT_MAX) | `reluThreshold==0.0f && reluUpperBound==FLT_MAX` | 201, 340, 380 | Covered |
| B21 | ReLU custom thr>0 | `reluThreshold > 0.0f` | 343 (thr=1), **407** (thr=5) | Covered |
| B22 | ReLU custom thr<0 | `reluThreshold < 0.0f` | 342 (thr=-1), **408** (thr=-5) | Covered |
| B23 | ReLU custom ub (finite value) | `reluUpperBound < FLT_MAX` | 212 (ub=6), 341 (ub=6), 343 (ub=100), **407** (ub=50), **408** (ub=5) | Covered |
| B24 | ReLU ub=0 (all-zero output) | `reluUpperBound == 0.0f` | 347, 385 | Covered |

### 2.9 GeLU scaling variations (SpltApplyGeLU L731)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B25 | GeLU default scaling=1.0 | `geluScaling == 1.0f` | 202, 344, 402 | Covered |
| B26 | GeLU scaling<1.0 | `geluScaling < 1.0f` | 213 (scale=0.5), 345 (scale=0.5), **410** (scale=0.25) | Covered |
| B27 | GeLU scaling>1.0 | `geluScaling > 1.0f` | 346 (scale=2.0), **409** (scale=3.0) | Covered |
| B28 | GeLU scaling=0 (all-zero output) | `geluScaling == 0.0f` | 388 | Covered |

### 2.10 INT8 path bias + activation

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B29 | INT8 INT32 + bias + ReLU (int32→float Cast in GeneralPath) | `AccType==int32_t && biasDevPtr!=0 && act==1` → `Cast(dFp32UB, accUB, CAST_NONE)` + ReLU | 207, **406** | Covered |
| B30 | INT8 INT32 + bias + GeLU (int32→float Cast + GeLU) | `AccType==int32_t && biasDevPtr!=0 && act==2` | 208, 318, 319 | Covered |
| B31 | INT8 INT8 + bias + activation (saturation Cast) | `OutType==int8_t && biasDevPtr!=0` → Mins/Maxs clamp to [-128,127] before Cast | 208, 316, 317, **412** | Covered |
| B32 | INT8 INT32 splitK>1 + bias + activation (non-fused INT32-domain epilogue) | `splitK>1 && T==int8_t && biasDevPtr!=0` → `ApplyEpilogueInt32` path | 373, **415** | Covered |

### 2.11 Epilogue chain combinations

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B33 | alpha=0 + beta=1 + bias + GeLU (D=C+bias→GeLU) | `alpha==0 && beta==1 && biasDevPtr!=0 && act==2` | **411**, 384(act=2,alpha=0,beta=0) | Covered |
| B34 | alpha=1 + beta=0 + bias only (no act) | `alpha==1 && beta==0 && biasDevPtr!=0 && act==0` | 200, 350 | Covered |
| B35 | 3vec + bias + ReLU (alphaVec+betaVec+bias three vectors) | `alphaVec==1 && betaVec==1 && biasDevPtr!=0 && act==1` | 209, 300, 304, 350, 353, **400** | Covered |
| B36 | 3vec + bias + GeLU (three vectors + GeLU) | `alphaVec==1 && betaVec==1 && biasDevPtr!=0 && act==2` | 301, 305, 353, **401** | Covered |

### 2.12 Tail core/unaligned shapes

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B37 | Small m (m=16, minimum 2:4 sparse row count) + bias + GeLU | `m==16 && biasDevPtr!=0 && act==2` → tail core curM < baseM | **413** | Covered |
| B38 | Small n (n=16, L0C C0 alignment) + bias + ReLU | `n==16 && biasDevPtr!=0 && act==1` → per-row bias broadcast n=16 | **414** | Covered |
| B39 | Large m (m=15737) + 3vec + bias → biasChunkMode degradation | `m==15737 && alphaVec==1 && betaVec==1 && biasDevPtr!=0` → degradation when UB exceeds the limit | 302, 309, 335, **400**, **401**, **406** | Covered |
| B40 | Unaligned m/k/n (37/151/1793) + bias + activation | `m=37, k=37, n=151` → curM/curN/curKL1 tail blocks | 300-309, 330-339 | Covered |

### 2.13 Bias special values (corresponding to golden SP1~SP10)

| # | Branch | Condition | Covered test cases | Status |
|---|------|------|----------|------|
| B41 | All-zero bias (biasVec=[0,...]) | `bias_enabled==1 && biasSeed%10==0` | 380 (SP1), 200(seed=2230→pattern=0) | Covered |
| B42 | All-positive bias (biasVec=[2.0,...]) | `bias_enabled==1 && biasSeed%10==1` | 381 (SP2) | Covered |
| B43 | All-negative bias (biasVec=[-2.0,...]) | `bias_enabled==1 && biasSeed%10==2` | 382 (SP3) | Covered |
| B44 | INT8 bias=127 (saturation upper bound) | `bias_enabled==1 && biasSeed%10==3` | 388 (SP9) | Covered |
| B45 | INT8 bias=-128 (saturation lower bound) | `bias_enabled==1 && biasSeed%10==4` | 389 (SP10) | Covered |

## 3. Branch coverage statistics of the original design baseline (historical record)

| Branch group | Total branches | Covered | Newly covered | Not covered |
|--------|---------|--------|---------|--------|
| Path selection (B01-B02) | 2 | 2 | 0 | 0 |
| FastPath/GeneralPath (B03-B04) | 2 | 2 | 0 | 0 |
| INT32 fast path bypass (B05-B06) | 2 | 2 | 1 (B06) | 0 |
| Bias loading-fused (B07-B12) | 6 | 6 | 2 (B11,B12) | 0 |
| Bias loading-non-fused (B13-B15) | 3 | 3 | 1 (B15) | 0 |
| Activation branches (B16-B18) | 3 | 3 | 0 | 0 |
| GeLU Exp clamp (B19) | 1 | 1 | 1 | 0 |
| ReLU parameters (B20-B24) | 5 | 5 | 2 (B21,B22) | 0 |
| GeLU scaling (B25-B28) | 4 | 4 | 2 (B26,B27) | 0 |
| INT8 bias+act (B29-B32) | 4 | 4 | 2 (B31,B32) | 0 |
| Epilogue chain combinations (B33-B36) | 4 | 4 | 1 (B33) | 0 |
| Tail core/unaligned (B37-B40) | 4 | 4 | 3 (B37,B38,B39) | 0 |
| Bias special values (B41-B45) | 5 | 5 | 0 | 0 |
| **Total** | **45** | **45** | **15** | **0** |

**Branch coverage rate statement in the original design record: 45/45 = 100%** (historical statistics; it does not represent the current coverage rate)

> The newly added white box test cases (case_id 400-415) additionally cover 15 branches that were not covered before:
> - B11: per-chunk FP16 bias FP32 direct load (case 400)
> - B12: per-chunk BF16 bias FP32 direct load (case 401)
> - B15: non-fused BF16 bias FP32 direct load (case 405)
> - B19: GeLU Exp clamp z≤20 (case 402, 403, 404, 410, 413)
> - B21-B22: ReLU custom thr>0/thr<0 (case 407, 408)
> - B26-B27: GeLU scaling<1.0/>1.0 (case 410, 409)
> - B31-B32: INT8 INT8 bias+act / INT8 splitK2 bias+act (case 412, 415)
> - B33: alpha=0+beta=1+bias+GeLU chain (case 411)
> - B37-B39: small m/small n/large m biasChunkMode degradation (case 413, 414, 400/401/406)

## 4. Known operator defects and fix records (historical)

> **Historical fix record (not verified in this round)**: The systematic bias+activation epilogue defects originally recorded in this section have been fixed through multiple `[BUGFIX]` changes in commit 96bf47b. The following defect descriptions and fix records are retained for traceability.

**Original defect description**: The bias+activation epilogue paths once had systematic defects. The NPU results of all test cases with `bias_enabled=1` did not match the golden results; the test cases without bias (for example, case 2, 22, 41, and 402) all passed.

**Original root cause**: When `biasDevPtr != 0`, the FastPath condition is false and GeneralPath is triggered. In GeneralPath, the bias loading/application after `Muls(dFp32UB, accUB, alpha, ...)` conflicts with the CrossCore synchronization of the tile loop or the V pipeline, causing the matmul result (acc) to be corrupted.

**Fix items (commit 96bf47b)**:

1. **accBuf allocation order fix** (`matmul_kernel.cpp:1779-1784`): Adjusts the UB allocation priority of accBuf to avoid conflicts with the bias UB.
2. **bias FP32 direct load fix** (`matmul_kernel.cpp:1796-1801, 1804-1820`): Fix of the bias UB allocation order + bias is always loaded directly as FP32 (`sizeof(float)`). Previously, the FP16/BF16 paths read bias by `sizeof(T)`, which caused half of the data to be lost. After the fix, all dtype paths uniformly load FP32, and the `Cast(biasVecUB, biasLoadUB, ...)` type conversion branch is no longer needed.
3. **CrossCore localTileIdx per-batch reset fix** (`matmul_kernel.cpp:1213-1241`): `localTileIdx` is reset to 0 for each batch, aligning with the per-batch reset of `SpltFusedEpilogueTileLoop` on the AIV side. Previously, localTileIdx accumulated across batches, causing a mismatch between the AIC parity flip and the AIV and triggering a CrossCore deadlock. After the fix, residual flags are drained at the end of each batch, and blocks without tiles skip CrossCoreSetFlag to avoid residual flags.

**Original verification record**: This section recorded at that time that after the fix, the NPU results of all bias+activation test cases (including test cases 200-399 and 400-415 at that time) were consistent with the golden results, and the historical branch coverage status in §2 was updated accordingly. This record does not mean that all these test cases still exist in the current CSV, nor that these results come from this round of CI.

## 5. List of newly added white box test cases (historical record of the original design; not the list currently loaded by the CSV)

| case_id | Test case name | Target branches | dtype | shape (m×k×n) | bias | act | splitK | Key parameters |
|---------|--------|---------|-------|---------------|------|-----|--------|---------|
| 400 | WB1-FP16-perchunk-bias-Cast-ReLU | B11 | FP16 | 15737×37×151 | 1 | ReLU | 1 | 3vec, transAB, B-sparse, biasChunkMode=1 |
| 401 | WB2-BF16-perchunk-bias-Cast-GeLU | B12 | BF16 | 15737×37×151 | 1 | GeLU | 1 | 3vec, transAB, B-sparse, biasChunkMode=1 |
| 402 | WB3-GeLU-ExpClamp-z20-range10 | B19 | FP32 | 128×128×128 | 0 | GeLU | 1 | range=[-10,10], Exp clamp z≤20 |
| 403 | WB4-FP16-bias-GeLU-ExpClamp-range10 | B08,B19 | FP16 | 128×128×128 | 1 | GeLU | 1 | range=[-10,10], FP16 bias FP32 direct load + Exp clamp |
| 404 | WB5-splitK2-bias-GeLU-ExpClamp-range10 | B13,B19 | FP32 | 128×128×128 | 1 | GeLU | 2 | non-fused bias + Exp clamp |
| 405 | WB6-BF16-splitK2-bias-ReLU-Cast | B15 | BF16 | 128×128×128 | 1 | ReLU | 2 | non-fused BF16 bias FP32 direct load |
| 406 | WB7-INT8-perchunk-bias-ReLU-int32cast | B10,B29 | INT8/INT32 | 15737×37×151 | 1 | ReLU | 1 | 3vec, transAB, B-sparse, INT8 biasChunkMode + int32→float |
| 407 | WB8-ReLU-thr5-ub50-range1 | B21,B23 | FP32 | 128×128×128 | 1 | ReLU | 1 | thr=5.0, ub=50.0 |
| 408 | WB9-ReLU-symm-clamp-neg5-pos5-range1 | B22,B23 | FP32 | 128×128×128 | 1 | ReLU | 1 | thr=-5.0, ub=5.0 (symmetric clamp) |
| 409 | WB10-GeLU-scale3-range1 | B27 | FP32 | 128×128×128 | 1 | GeLU | 1 | geluScaling=3.0 |
| 410 | WB11-FP16-GeLU-scale025-ExpClamp-range5 | B08,B19,B26 | FP16 | 128×128×128 | 1 | GeLU | 1 | geluScaling=0.25, range=[-5,5], Exp clamp |
| 411 | WB12-beta1-bias-GeLU-chain-range1 | B33 | FP32 | 128×128×128 | 1 | GeLU | 1 | alpha=0, beta=1 (D=C+bias→GeLU) |
| 412 | WB13-INT8-INT8-bias-GeLU-saturation-range5 | B31 | INT8/INT8 | 128×128×128 | 1 | GeLU | 1 | INT8 output saturation Cast + GeLU |
| 413 | WB14-m16-bias-GeLU-ExpClamp-minRow | B19,B37 | FP32 | 16×128×128 | 1 | GeLU | 1 | m=16 (minimum 2:4 sparse rows), Exp clamp |
| 414 | WB15-n16-bias-ReLU-smallN-broadcast | B38 | FP32 | 128×128×16 | 1 | ReLU | 1 | n=16 (L0C C0 alignment), per-row bias broadcast |
| 415 | WB16-INT8-INT32-splitK2-bias-ReLU-transB | B06,B32 | INT8/INT32 | 128×128×128 | 1 | ReLU | 2 | non-fused INT32-domain epilogue, transB=true |
