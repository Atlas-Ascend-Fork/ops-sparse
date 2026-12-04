# aclsparseLtSpMMAPruneCheck White Box Test Branch Coverage Description

> Delivery date: 2026-10-08 (batch support update: 2026-10-09; B-side batch patching update: 2026-10-13;
> third batch review fix update: 2026-10-13 — d_in alignment 16B→32B (E7b added),
> tiling removes the groupSize field (the kernel derives it by sizeof(U)), alongRow changed to bool,
> kernel hot-loop modulo-division refactored to incremental advancement, host validation/comments synchronized;
> padding ld patching update: 2026-10-14 — review comment 193726682: the forward path of ld > physical row length had zero coverage; 4 PruneCheckPaddingLdTest cases added (RowScan/ColScan ×
> valid/violating two states) + wrapper ldOverride extension, K31 registers the srcStride padding
> consumption point;
> batchStride alignment domain 32B→16B update: 2026-10-30 — PR review "prunable but not checkable":
> #6 batch alignment divisor 32B→16B (consistent with prune V2; the d_in 16B criterion is verified by D5 measurement,
> with similar evidence of per-batch 16B source base addresses), the negative test case probe changed from 16384+8→16384+4 (the original value
> became legal in the 16B domain), 4 two-state cases added in the 16B domain (FP16/INT8 × valid/violating) +
> 1 Prune→PruneCheck chain case (registered in H8/K29)).
> Environment: Ascend950PR_9589
>(NpuArch=3510, **64 AI Vector**), CANN 9.2.0 (environment entry point
> `source /usr/local/Ascend/cann/set_env.sh`; for a non-default installation path, use
> `source ${install_path}/cann/set_env.sh`).
>
> Coverage targets:
> - `sparseLt/prune_check/arch35/prune_check_kernel.cpp` (449 lines: u32/u16/u8 kernel + launcher, including batch tile claiming)
> - `sparseLt/prune_check/arch35/prune_check_host.cpp` (475 lines: three-stage validate/tiling/launch, including batch parameter validation)
>
> Batch support change (2026-10-09): The original D-3 "numBatches>1 → NOT_SUPPORTED" was replaced by batch
> semantics (d_valid = OR(all batch judgments)); the validation table numbering was adjusted accordingly — the original #5
> (numBatches rejection) was deleted, #5=dtype whitelist (original #6), #6=batch parameters (newly added).
> B-side batch patching (2026-10-13): Batch parameters are assembled through the sparse-side descriptor (DeriveBatchParams
> reads sparse->numBatches/batchStride; the B side goes through the batchStride assembly chain of md->matB).
> Previously, all batch test cases were on the A side (18 non-batch B-side cases and 12 A-side batch cases existed; B sparse×batch
> was an orthogonal coverage gap); the wrapper `PruneCheckNpuBatchBSparse` (B-side batch execution chain)
> and 4 B-side batch test cases were added (the 16 batch test cases are carried by the A/B sides respectively).
> Line number baseline: The line numbers in this document are the post-batch-support version; branch content and mapping relationships are synchronized with the code.
>
> The mapping relationship between this description and the test cases is part of the deliverable; it must be updated in sync when test cases change.

## 1. Deliverable list

| Deliverable | Location | Count | Content |
|---|---|---|---|
| CSV white box rows (level=WB) | `arch35/prune_check_test.csv` case 101-112 | 12 | kernel-side branches: tiling column tail block / grid-stride / scan geometry×dtype / groupMask / multiple writers |
| CSV minimum alignment granularity boundary rows (level=L1) | `arch35/prune_check_test.csv` case 69-80 | 12 | Shapes of the minimum 32B/elem alignment multiple for each dtype (and not multiples of larger granularities: FP32{8,24}/BF16{16,48}/INT8{32,96}) × coupled blind spots: full scan of the four BF16×B-side combinations (the two states of T+COL must be included), the two states of INT8×B-side T+ROW+N+COL, {BF16,INT8}×T+COL×A side, FP32×B side+T+COL, with balanced two states (6 valid and 6 violating cases); constructive measurement 35/35 PASS (all four BF16 combinations are constructible; on the INT8 B side only T+ROW/N+COL are constructible, and T+COL/N+ROW are rejected by `IsValidOpLayoutCombination`) |
| TEST_F white box test cases | `arch35/prune_check_test.cpp` `PruneCheckWhiteboxTest` | 10 | Host-side validation table #3(matB)/#6(numBatches<1 defense)/#9/#11/#12 defense branches + cross-return-code ordering + error injection (including the ld upper bound assertion) |
| TEST_F batch semantics test cases | `arch35/prune_check_test.cpp` `PruneCheckBatchTest` | 21 | A side 17 cases: E13 redo (numBatches=2 all batches valid→SUCCESS/d_valid=0) + batch functions (batch0/last batch/all violating, T+ROW transposed physical layout, FP32, padding batchStride, numBatches=16 cross-batch grid-stride) + batch parameter interception (batchStride 0/negative/non-16B aligned, #11 total span overflow, tiling totalTiles overflow) + numBatches consistency (descriptor layer) + **4 two-state cases of 16B-domain batchStride (FP16/INT8 × valid/violating, with the batch-1 source 16B non-32B base address anchor) + 1 Prune→PruneCheck chain case (prunable and checkable: detected before pruning → prune → must pass after pruning, same descriptor and same stride)**; **B-side batch patching 4 cases (B-side assembly chain: BATCH_STRIDE lands on matB, host reads md->matB)**: numBatches=2 all batches valid (FP16 N+COL, ColScan×batch) → 0, T+ROW transposed physical layout×3 batches with only the last violating → 1, batchStride non-16B aligned (B-side assembly) → INVALID_VALUE, FP32 N+COL with only the second batch violating → 1 |
| TEST_F padding ld test cases | `arch35/prune_check_test.cpp` `PruneCheckPaddingLdTest` | 4 | **Forward path of ld > physical row length (review comment 193726682 patching)**: FP16 128×144, ld=160 (16 non-zero garbage padding elements per row), 2 cases each on the A side for N+ROW (RowScan)/N+COL (ColScan) — valid data area + all-non-zero padding → d_valid=0 (positive evidence that padding is ignored), violating data area + all-non-zero padding → d_valid=1 (two-state carrier); golden dual-criteria cross check (logical golden == PruneCheckGoldenBatch physical ld golden); wrapper-side `SparseSideSpecOf`/`PrepareSparseSideData`/`PruneCheckNpu(BSparse)` extended with ldOverride pass-through |
| Branch coverage description (this document) | `prune_check_whitebox_coverage.md` | — | Branch list, mapping, and unreachable item descriptions |

Merge and deduplication principle: The (dtype, shape, op, order, side, pattern) combinations of the 12 WB CSV rows all differ from
the existing 68 CSV rows (checked one by one; see the row descriptions in §4); the 12 minimum alignment granularity boundary L1 rows
(case 69-80) likewise have no duplication with the existing 80 CSV rows or with each other (the existing BF16×B side has 0 rows, the FP32×B side
has 0 rows, FP32 T+COL has only the valid state, INT8 B-side T+ROW has only the valid state / N+COL has only the violating state; all are blind-spot
increments); the 10 TEST_F white box cases supplement only defense branches not covered by existing TEST_F cases (the matB
operand of #3, numBatches<1 of #6, all sub-conditions of #9 (including the ld upper bound), #11, #12); the batch
A-side 12 cases are new semantics/interception paths added by batch support (no duplication with existing single-batch test cases) and do not duplicate
items already covered by E1-E14; **the 4 B-side batch cases are orthogonal patching for B sparse×batch (all 12 A-side batch cases are
on the A sparse side, and all 18 non-batch B-side cases have numBatches=1; there were 0 existing cases of this combination) — the batch parameter assembly
side (BATCH_STRIDE lands on the sparse-side matB) and descriptor derivation (m=md_k, k=md_n) are independent nodes of the B-side chain,
and the kernel judgment chain keeps the single-batch semantics unchanged**; **the 4 padding ld cases are patching for the ld>physical-row-length
dimension (all existing 136 cases have ld always equal to the physical row length — automatically derived by the wrapper; this dimension had
0 existing cases): the (dtype, shape, op, order) combinations duplicate existing CSV rows (FP16 N+ROW/N+COL
128×144), but the ld=160 padding layout is an independent coverage dimension (K31), and the non-zero
garbage padding area + two-state assertion is a construction specific to this dimension, semantically not duplicating existing test cases**.

## 2. Design baseline (basis for tiling derivation)

Host tiling (`prune_check_host.cpp` L348-399): `kTileRows=16`, `kMaxBlockDim=64`,
`kUbLimit=248KB`, `kUbReserve=4096`, reduceBuf=256B. The local machine has 64 AIV cores.
Batch fields: `numBatches` (≥1, sparse-side descriptor), `batchStride` (when numBatches>1, it
must be >0 and an integer multiple of 32B/elem elements).

| dtype | lanes(=256B/elem) | maxCols(budget=249600B) | Grouping g/keep (derived at compile time by the kernel per sizeof(U)) |
|---|---|---|---|
| FP32 (u32) | 64 | 3840 | 2 / 1 (1:2) |
| FP16/BF16 (u16) | 128 | 7680 | 4 / 2 (2:4) |
| INT8 (u8) | 256 | 15360 | 4 / 2 (2:4) |

Key formulas: `tileCols = max(lanes, min(ceil(cols/lanes)×lanes, maxCols))`;
`blockDim = clamp(min(64 *cores*, totalTiles), 1, 64)`;
`tilesPerMatrix = ceil(rows/16) × ceil(cols/tileCols)`; `totalTiles = tilesPerMatrix × numBatches`.

> This also holds for devices with smaller UB: maxCols only becomes smaller, and the branch condition conclusions of "cols > maxCols" (mixed column blocks) and
> "cols not a multiple of lanes" (column tail zeroing) do not change; the descriptor layer enforces
> rows/cols/ld to be multiples of 32B/elem elements (FP32:8 / FP16,BF16:16 / INT8:32),
> and all WB shapes in this table satisfy this (constructible), with `blockLen = validCols×elem` always a multiple of 32B.

## 3. Branch list and test case mapping

### 3.1 Kernel side (prune_check_kernel.cpp)

| # | Branch / path | Source location | Covered test cases (including existing) |
|---|---|---|---|
| K1 | `GroupViolation2` (u32 judgment chain, keep=1) | L48-65 | All existing FP32 (3,4,13,14,19,29,49,56,67) + WB 101/102/103/108/111 + batch FP32 (MultiBatchFp32SecondBatchViolation / **B-side MultiBatchBSparseFp32ColScanSecondBatchViolation**) |
| K2 | `GroupViolation4` `sizeof(U)==1` (INT8 omits the magnitude And) | L79-83 | Existing 7,8,16,50,58,62,68 + WB 110/112 |
| K3 | `GroupViolation4` else (u16 magnitude And chain) | L84-94 | All existing FP16/BF16 + WB 104-107/109 + all batch FP16 (including the **B-side MultiBatchBSparse\* FP16 two states**) |
| K4 | `PruneCheckClearInput` zeroing loop body | L110-119 | Executed by all column tail block test cases (see K11) |
| K5 | RowScan `groupSize==2` (single-level DeInterleave) | L162-165 | Same as K1 |
| K6 | RowScan `groupSize==4` (three-level DeInterleave) | L166-172 | Same as K2/K3 |
| K7 | **groupMask `VL32`** (groupLanes=32: prefix subset mask of u32/u16 RowScan) | L141-142 | Existing FP32/FP16/BF16 N+ROW, T+COL, T+ROW test cases + WB 101-107 + batch N+ROW/T+ROW (including B-side T+ROW) |
| K8 | **groupMask `VL64`** (groupLanes=64: only u8 RowScan) | L143-144 | Existing 7,8,16,50,58,68 + **WB 110** (63 chunks per row, multiple accumulated ORs; 256 tiles in multiple rounds) |
| K9 | RowScan multiple chunks within a row (offset loop ≥2 rounds) | L156-176 | Existing 29,65, and so on + WB 103/107/110 |
| K10 | ColScan multiple chunks along columns (offset loop ≥2 rounds) | L199-214 | Existing 13 (FP32 T+COL, 2 chunks) + **WB 109 (u16 2 chunks) / 112 (u8 2 chunks)** — multiple chunks of u16/u8 ColScan was an existing gap |
| K11 | **O2 conditional pre-zeroing of column tail blocks** (`validCols < tileCols` → ClearInput) | L365-369 | Per instantiation: u32 existing 67 + WB 101/111; u16 existing 63 + WB 104 + **padding ld P1-P4 (144 < tileCols256, u16×ld padding combination)**; u8 existing 68 + WB 110; L1 boundaries 69-80 (for the minimum alignment granularity of each dtype, all cols<tileCols go through zeroing, including B-side/T+COL coupling) |
| K12 | **Whole-block copy skips zeroing** (`validCols == tileCols`) | L365 condition is false | Per instantiation: u32 existing 3 + WB 102/103(tile0) + **batch B-side FP32 (64=tileCols)**; u16 existing 1 + WB 107(tile0) + **batch B-side FP16 (128=tileCols)**; **u8 had none existing (all INT8 test cases have cols≤64 < tileCols256 and go through zeroing) → WB 110(tile0) fills the gap** |
| K13 | grid-stride single round (blockDim ≥ tpm: block j < tpm claims 1 tile per batch, j ≥ tpm idles; when totalTiles < blockDim, some cores are not started) | L322/L326 | Existing 63/67/68 (blockDim=1/1/2) + WB 101/104/111/112 (blockDim=2/1/2/2) + L1 boundaries 69-80 + batch numBatches=2/3 (tpm=8 < blockDim=16/24: block j<8 claims 1 tile per batch across batches, j≥8 idles; including **B-side tpm=16/24/8**) |
| K14 | **grid-stride multi-round tile claiming** (tpm > blockDim: each block claims ≥2 tiles with incremental advancement inside the while loop) | L326 | Existing 27/28/29 (128/128/256 tiles) + **WB 103/105/106/110** + **batch MultiBatchGridStrideAcrossBatches (numBatches=16, tpm=8 < blockDim=64: block j<8 claims 1 tile per batch, 16 tiles in total interleaved across batches — the multi-round carrier of batch-dimension claiming)** |
| K15 | **V_S event synchronization** (`PipeBarrier<PIPE_V>` + `SetFlag/WaitFlag<V_S>`, acc→scalar read visibility) | L333-334 | Required by all SUCCESS test cases (once per tile); WB 103/105/106/110 + batch 16-batch test cases execute ≥2 times per block (repeated synchronization of consecutive tiles) |
| K16 | V_MTE2 WAR protection (before the next tile overwrites inputBuf) + DMA visibility after zeroing | L339 / L368 | Multi-round test cases (27/28/29, WB 103/105/106/110, batch 16-batch) + column tail block test cases (all of K11) |
| K17 | `blockViolation` cross-round accumulation (a tile processed later is the violating one, false→true) | L298, L335-337 | Existing 27 (N+ROW, round 2) + **WB 105 (block63 tile127 in round 2)** + **batch MultiBatchGridStrideAcrossBatches (the 16th tile of block j<8 falls in the last batch, accumulating across batches)** |
| K18 | **Multiple writers conditionally writing d_valid for violating blocks** (`SetValue(0,1)`, writing the same value) | L353-355 | Existing 26 (8 writers, single round)/2/8/64 + **WB 106** + **batch MultiBatchAllBatchesViolating (multiple writers across batches)** |
| K19 | Non-violating blocks do not write (memset pre-zeroing keeps 0) | L353 condition is false | All existing VALID test cases (1,3,12, and so on) + WB 102/103/104/107/110 + batch MultiBatchTwoBatchesAllValid (all batches valid → d_valid=0, cross-batch pre-zeroing preserved) + **B-side MultiBatchBSparseTwoBatchesAllValid (all batches valid on the B-side chain → 0)** |
| K20 | `Compute alongRow != 0` (RowScan dispatch) | L397-398 | All existing N+ROW/T+COL/T+ROW + WB 101-107/110 + batch N+ROW/T+ROW (including **B-side T+ROW**) |
| K21 | `Compute alongRow == 0` (ColScan dispatch) | L399-400 | Existing 9,13,15,17,18,20,22,23,52,54,60,62 + WB 108/109/111/112 + **batch B-side N+COL (MultiBatchBSparseTwoBatchesAllValid / MultiBatchBSparseFp32ColScanSecondBatchViolation — first proof of the ColScan×batch dimension; all A-side batch cases are RowScan)** |
| K22 | `MakeTilePosition` row band tail (validRows < tileRows=16) | L245-246 | Existing 67 (FP32 8×8) + **WB 101/102/111** + L1 boundaries 77-79 |
| K23 | `MakeTilePosition` column block tail (validCols < tileCols) | L247-248 | Same as K11 (including **padding ld P1-P4**: the 144 < 256 column tail block × ld padding srcStride combination) |
| K24 | launcher `dataBytes==4 → prune_check_u32` | L442-443 | All FP32 test cases (including batch FP32 on both A/B sides) |
| K25 | launcher `dataBytes==2 → prune_check_u16` | L444-445 | All FP16/BF16 test cases (including batch FP16 on both A/B sides + **padding ld P1-P4**) |
| K26 | launcher else `→ prune_check_u8` | L446-447 | All INT8 test cases |
| K27 | `MTE2_V` copy-in→compute visibility synchronization | L388 | Required by all SUCCESS test cases |
| **K28** | **Batch tile claiming derivation** (outer batch loop + inner tile-in-matrix grid-stride, `tim = blockIdx + k·blockNum`; incremental advancement of the row-band/column-block 2D coordinate counters — `colChunk += colStep` conditional subtraction with carry + `rowBand += rowStep`; division is used only O(1) times per kernel for initialization, and the hot loop has zero modulo operations; when numBatches==1, batchIdx is always 0 and it degenerates to a single batch, with a coverage set equivalent to the original "linear tileId integer-divide restoration" implementation) | L312-321, L340-349 | Required by all test cases (the numBatches=1 degenerate path is carried by the existing 92 CSV rows); **batchIdx>0 addressing is carried by batch test cases: MultiBatchLastBatchViolationTransposed (last batch) / MultiBatchFp32SecondBatchViolation (second batch) / MultiBatchGridStrideAcrossBatches (batchIdx 0-15) + B-side counterparts MultiBatchBSparseLastBatchViolationTransposed (last batch) / MultiBatchBSparseFp32ColScanSecondBatchViolation (second batch)** |
| **K29** | **Batch base address offset** (CopyIn source `tile.batch×batchStride + rowOffset×ld + colOffset`; host #6 guarantees batchStride alignment of 16B/dataBytes (32B→16B, consistent with prune) → the source address of each batch stays ≥ 16B aligned, and per-batch 16B non-32B sources are verified usable by measurement) | L383-386 | Same batch test cases as K28 (including the T+ROW transposed physical layout × batch offset combination and padding batchStride=20480 non-compact layout; **B-side batch includes T+ROW transposed physical layout × B-side batch offset and N+COL ColScan × batch offset; 16B-domain batchStride test case family: MultiBatchStride16BGranularity* (two states of the batch-1 source 16B non-32B base address) + PruneThenCheckChainStride16BGranularity (chain)**) |
| **K30** | **Init total span includes the batch term** (`(numBatches−1)×batchStride + (rows−1)×ld + cols` as the SetGlobalBuffer length) | L284-285 | Required by all test cases (when numBatches=1, identical to before the extension); the batch span semantics are carried by the batch function test cases (both A/B sides) |
| **K31** | **CopyIn srcStride padding skip (ld > physical row length, the only consumer of the padding capability)**: `DataCopyExtParams.srcStride = (ld − validCols)×sizeof(U)` makes the inter-row source stride skip over the padding area — padding data does not enter the UB and does not participate in the judgment (implementation carrier of the README statement "when ld is greater than the physical row length, padding area data does not participate in the judgment"). In all existing test cases ld == physical row length: single column block shapes (cols ≤ tileCols) have srcStride=0, and the inter-block advancement of multi-column-block shapes does not involve row-end padding — **the forward path of ld > physical row length previously had zero coverage (review comment 193726682)** | L375-379 | **padding ld P1 (RowScan) / P2 (ColScan)**: FP16 128×144, ld=160; valid data area + padding area [144,160) all non-zero garbage (1.0 bit pattern) → d_valid=0 (if padding participated in the judgment, the 16 padding elements per row would form 4 all-non-zero groups / the vertical groups of padding columns would be all non-zero → d_valid=1 necessarily, and the assertion conflict would expose it); **P3/P4 (hardening)**: violating data area + all-non-zero padding → d_valid=1 (two-state carrier; the judgment looks only at the data area). Golden dual-criteria cross check (logical golden == PruneCheckGoldenBatch physical ld golden; padding does not enter the group judgment) |

### 3.2 Scan geometry × dtype full combination matrix (kernel instantiation × `Compute` dispatch)

Along the row direction `alongRow = (trans != isRowOrder)`: N+ROW / T+COL → RowScan(R=m,C=k);
T+ROW → RowScan(R=k,C=m, physical transpose); N+COL → ColScan(R=m,C=k).
"✓"= covered by the existing 68 CSV rows, "WB"= newly added by the white box batch (101-112), "L1b"= newly added by the minimum alignment granularity
boundary batch (69-80), "—"= the combination does not exist.

| Geometry | FP32(u32) | FP16(u16) | BF16(u16) | INT8(u8) |
|---|---|---|---|---|
| N+ROW (RowScan) | ✓ 3,4,29,49,56,67 + WB101,102,103 + L1b78 (B side) | ✓ 1,2,24-28,44-48,51,55,63-65 + WB104,106,107 | ✓ 5,6,57 + L1b80 (B side) | ✓ 7,8,58,68 |
| T+COL (RowScan) | ✓ 13 + L1b77 (violating state),79 (B-side violating state) | ✓ 17,22,54 | ✓ 15 + L1b69,70 (B-side two states),75 (violating state) | ✓ 50 + L1b76 (valid state) |
| T+ROW (RowScan, physical transpose) | ✓ 14,19 | ✓ 10,21,30,53,66 + **WB105** (>64 tiles, multiple rounds) | ✓ 61 + L1b72 (B side) | ✓ 16 + **WB110** (B-side large shape, multiple rounds; the only carrier path of the u8 whole-block skip) + L1b73 (B-side violating state, minimum boundary) |
| N+COL (ColScan) | **existing gap → WB108,111** | ✓ 9,18,20,23,52 | ✓ 60 + **WB109** (violating state + multiple chunks) + L1b71 (B-side violating state) | ✓ 62 + **WB112** (multiple chunks + whole-block skip + violating state) + L1b74 (B-side valid state, minimum boundary) |

B-side derivation (`SelectSparseSide` sparse=matB path): existing 11,16,20-23,62 + WB 110/112
+ L1 boundaries 69-74,78-80 (full scan of the four BF16 B-side combinations T+COL/N+COL/T+ROW/N+ROW,
INT8 T+ROW/N+COL, FP32 N+ROW/T+COL, minimum alignment granularity boundary shapes — constructive
measurement: all four combinations of BF16 without low-precision layout constraints are constructible and the kernel judgment is three-way consistent;
on the INT8 B side only T+ROW/N+COL are constructible) + **4 B-side batch cases (TEST_F
MultiBatchBSparse\*: B-side assembly chain of batch parameters; FP16/FP32 have no low-precision layout constraints,
and N+COL / T+ROW are both constructible)**.
The reasons for using the B side for WB 110/112 (INT8 low-precision layout constraint `IsValidOpLayoutCombination`:
on the B side only T+ROW (ROW\|ROW→opA=N,opB=T) and N+COL (ROW\|COL→opA=N,opB=N) are constructible;
the placeholder matB of A-side N+ROW/T+COL is dense COL(k,128,ld=128), which violates
`IsLdValid` (COL order ld≥rows) when k>128 and is not constructible): the large-column path of u8 RowScan (the
whole-block skip when C>maxCols + multiple chunks + multiple rounds) can be carried only by B-side T+ROW; the kernel dispatch and scan geometry are not
affected by the side (the side only determines the m/k derivation source).

### 3.3 Host side (prune_check_host.cpp, validation table #1-#12 + tiling + launch)

> Validation table numbering (after batch support): #1 handle / #2 matmulDescr / #3 matA·matB null /
> #4 no unique sparse side (D-1) / **#5 dtype whitelist (original #6) / #6 batch parameters (newly added, replacing the
> original #5 "numBatches>1 → NOT_SUPPORTED" D-3 rejection)** / #7 pointers / #8 alignment /
> #9 dimension defense re-check / #10 ld lower bound (D-2) / #11 total span overflow (including the batch term) /
> #12 launch.

| # | Validation table/branch | Source location | Covered test cases |
|---|---|---|---|
| H1 | #1 handle null / *handle null → HANDLE_IS_NULLPTR | L313-316 | Existing E1 / E2 |
| H2 | #2 matmulDescr null / *null → INVALID_VALUE | L318-321 | Existing E3 / E4 |
| H3 | #3 `matA==nullptr` operand | L84-87 | Existing E4b (forged) |
| H4 | #3 `matB==nullptr` operand | Same as above (\|\| second operand) | **WB ForgedNullMatB** (forged; not constructible through the public API) |
| H5 | #4 no unique sparse side (double sparse/double dense) → NOT_SUPPORTED (D-1) | L90-94 | Existing E8b / E9b (forged; descriptor layer E8/E9) |
| H6 | #5 dtype whitelist (FP32/FP16/BF16/INT8 + default→NOT_SUPPORTED) | L155-169 | The four supported dtypes are fully covered by the CSV; the default branch has existing E10 (INT32) |
| H7 | **#6 batch parameters: numBatches<1 → INVALID_VALUE** (SetAttribute rejects <1; defense re-check against forging) | DeriveBatchParams L113-116 | **WB ForgedZeroBatchesRejected** (forged 0/-1; not constructible through the public API) |
| H8 | **#6 batch parameters: when numBatches>1, batchStride<0 / not a multiple of 16B/elem → INVALID_VALUE** (constructible through the public API; alignment domain 32B→16B — consistent with prune V2 "prunable and checkable"; D5 measured per-batch 16B sources) | DeriveBatchParams L119-138 (called by DeriveCheckShape L171-174, after dtype #5) | **Batch MultiBatchStrideNegativeRejected (negative) / MultiBatchStrideUnalignedRejected (16384+4 is not a multiple of 16B/elem=8; the original 16384+8 became legal with 32B→16B, and the probe moved to the non-16B domain) + B-side MultiBatchBSparseStrideUnalignedRejected (batchStride assembled through the B-side matB; intercepted after the host reads md->matB) + forward 16B-domain MultiBatchStride16BGranularity{,Violating,Int8Valid,Int8Violating} (FP16/INT8 two states) + PruneThenCheckChainStride16BGranularity (chain: detected before pruning→prune→must pass after pruning)**. The B-side batch function test cases (valid batchStride → SUCCESS/d_valid three-way consistent) also prove that the B-side assembly chain has no "reading the field from the wrong side" defect (reading the default batchStride=0 of matA from the wrong side would be rejected by #6 instead of SUCCESS) |
| H9 | #7 d_in / d_valid null | L254-257 | Existing E5 / E6 |
| H10 | #8 d_in 32B alignment (implementation requirement, stricter than the official 16B convention: d_in is the GM source base address of the kernel DataCopyPad, which requires 32B in hardware; 16B non-32B enters an undefined movement path) | L258-266 | Existing E7 (not 16B/32B aligned) + **E7b (16B aligned but not 32B → INVALID_VALUE, added by the 32B fix)** |
| H11 | #9 `rows==0`/`cols==0`/`ld==0` | L268-283 | **WB ForgedZeroScanDimsRejected** (the 3 sub-conditions forged one by one; E12 only covers descriptor-layer interception, and the PruneCheck defense re-check was previously unreachable) |
| H12 | #9 `rows/cols/ld % divisor != 0` | L270-273 | **WB ForgedNonDivisibleScanDimsRejected** (FP16 divisor=16; 130 forged one by one) |
| H13 | #9 `rows/cols/ld > int32Max` (the ld upper bound intercepts the huge-ld + small-rows scenario: in this scenario spanBytes falls within int64 and bypasses #11, causing the kernel to read out of bounds) | L271-272 | **WB ForgedInt32OverflowDimsRejected** + **WB ForgedLdUpperBoundRejected** (P1 upper-bound interception / P2 negative / P3 including the boundary; "≤INT32_MAX is not mistakenly intercepted by the upper bound" is carried by WB-H5) |
| H14 | #10 ld < physical row length → INVALID_VALUE (D-2) | L284-293 | Existing E14 (constructible as a black box, N+COL) |
| H15 | **#11 total span overflow (including the batch term)**: `(numBatches−1)×batchStride + (rows−1)×ld + cols` is rejected item by item by CheckedMulAdd (when numBatches=1, the batch term is 0, consistent with before the extension) | ValidateScanSpan L211-246 (#11 split into a separate function) | Single-batch overflow **WB ForgedSpanOverflowRejected** (FP32 rows=ld=2^31-8) + **batch MultiBatchSpanOverflowRejected** (numBatches=2 + batchStride=INT64_MAX rounded down to a multiple of 16: #6 fully passes, and the batch term overflows int64 — the carrier of the batch-term sub-branch) |
| H16 | #11 third sub-condition `spanBytes > uintptr_max − dIn` | L227 | Unreachable (see §5) |
| H17 | tiling `coreCount==0` / insufficient UB → INSUFFICIENT_RESOURCES | L351-357 | Not constructible (see §5) |
| H18 | tiling `maxCols==0` → INSUFFICIENT_RESOURCES | L362-366 | Not constructible (same as above) |
| H19 | **tiling `tilesPerMatrix`/`totalTiles` CheckedMulAdd overflow → INVALID_VALUE** | L386-393 | **Batch MultiBatchTotalTilesOverflowRejected** (originally "mathematically unreachable"; constructible through the public API after batch support: INT8 rows=cols=ld=2^31−32 + numBatches=INT32_MAX + batchStride=32 → #6/#9-#11 all pass (totalElems≈4.61e18 < int64max), but tilesPerMatrix(≈1.88e13)×numBatches(≈2.15e9)≈4.0e22 overflows int64 → rejected by tiling; returns before device access) |
| H20 | tiling blockDim clamp: =1 / ∈(1,64) / =64 | L395-397 | =1: 63,67,WB104; ∈(1,64): 68,WB101/111/112, batch numBatches=2/3 (A side 16/24; B side 16/24/8); =64: 27,28,29,WB103/105/106/110, batch 16-batch (128) |
| H21 | Dimension mapping three branches (alongRowPrune / sparseTrans / else) | L187-199 | All combinations of the four CSV geometries (§3.2) + B-side derivation + batch T+ROW (MultiBatchLastBatchViolationTransposed) + **B-side batch N+COL/T+ROW (MultiBatchBSparse\*: B-side m=md_k, k=md_n derivation × batch dimension)** |
| H22 | #12 pre-existing thread error → EXECUTION_FAILED (no task enqueued) | L410-415 | **WB PreExistingThreadErrorNotEnqueued** (trigger: memset on a destroyed stream; assert rejection → `aclrtGetLastError` cleanup → recovery proof) |
| H23 | #12 `aclrtMemsetAsync` failure → EXECUTION_FAILED | L416-420 | **WB DestroyedStreamMemsetRejected** (synchronous table lookup fails on the destroyed stream handle) |
| H24 | #12 post-launch error detection → EXECUTION_FAILED | L444-449 | Not deterministically constructible (see §5) |
| H25 | The validation order is the priority (observable combinations across return codes) | L308-337 orchestration | **WB ValidationOrderPriority**: #1>#3 (HANDLE_IS_NULLPTR precedes INVALID_VALUE), #4>#7, **#5>#6 (INT32 dtype coexisting with numBatches=2/batchStride=0 → NOT_SUPPORTED; dtype precedes batch validation)**, #5>#8 (NOT_SUPPORTED precedes INVALID_VALUE) |

> The order between adjacent items with the same return code (for example, #8 vs #9 and among the sub-conditions of #9) is not externally observable and is not asserted in test cases; the ordering is carried by cross-return-code combinations (H25).

## 4. White box test cases vs branch key points (item-by-item response to the 7 task items + batch support increments)

| Task branch key point | Carrying test cases |
|---|---|
| 1. groupMask VL32/VL64 + V_S event synchronization | VL32: K7 (existing FP32/FP16/BF16 RowScan + WB101-107 + batch FP16/FP32); VL64: K8 (existing INT8 RowScan + WB110 multiple chunks and multiple rounds); V_S: K15 (required by all test cases; WB103/105/106/110 + batch 16-batch with ≥2 repeated synchronizations per block) |
| 2. O2 conditional pre-zeroing of column tail blocks / whole-block skip | K11/K12 per dtype instantiation: u32 (67+WB101/102/103/111+batch FP32), u16 (63+WB104/107+batch FP16), u8 (68+**WB110 fills the whole-block skip gap**) |
| 3. grid-stride multiple rounds / idling when totalTiles<64 | Multiple rounds K14: existing 27/28/29 + WB103/105/106/110 + **batch 16-batch (interleaved multiple rounds across batches)**; idling K13: 63/67/68 + WB104 (blockDim=1)/101/111/112 + batch numBatches=2/3 |
| 4. RowScan/ColScan geometry full combinations | §3.2 matrix: all four geometries covered for all dtypes; WB supplements FP32-N+COL (108/111), the BF16-N+COL violating state (109), and T+ROW multiple rounds (105/110); the batch supplements T+ROW transposed physical layout × batch offset (MultiBatchLastBatchViolationTransposed) |
| 5. Full paths of u32/u16/u8 kernel dispatch | K24-K26: all test cases of the three dtypes; WB makes each of the three instantiations have RowScan+ColScan+zeroing/whole-block+violating/valid at the same time; the batch supplements the batch-dimension instantiations of u32/u16 |
| 6. Ordered validation of host validation table #1-#12 | §3.3: existing E1-E14 cover #1-#2, #3(matA), #4, #7-#8, and #10; WB supplements #3(matB), #5(default), #6(numBatches<1 defense), #9 (4 groups of sub-conditions, including the ld upper bound), #11 (single batch), #12 (two branches), and ordering (H25); the batch supplements #6 validity interception (batchStride 0/negative/unaligned), the #11 batch term, and tiling overflow (H19) |
| 7. Multiple writers conditionally writing d_valid for violating blocks | K18: existing 26 (8 writers, single round) + WB106 (64 writers × 2 rounds) + **batch MultiBatchAllBatchesViolating (multiple writers across batches)**; K17 cross-round accumulation: 27 + WB105 + batch 16-batch (cross-round + cross-batch) |
| 8. (batch increment) Batch tile claiming / base address offset / OR reduction | K28/K29/K30 + H7/H8: E13 redo (all batches valid→0) + batch0/last batch/all violating + T+ROW transposed physical layout + FP32 + padding batchStride + numBatches=16 multiple rounds + 4 interception cases (#6×3 + the #11 batch term) + tiling overflow + numBatches consistency (descriptor layer) + **4 B-side patching cases (assembly chain with BATCH_STRIDE landing on matB: all batches valid / last-batch violating T+ROW / batchStride unaligned interception / FP32 N+COL second-batch violating)** |

## 5. Unreachable / not-covered item descriptions (defensive branches with no public construction path)

| Item | Unreachable reason |
|---|---|
| H16 (the third sub-condition of #11) | On 64-bit platforms `uintptr_max(2^64-1) > int64max(2^63-1)`, and the preceding CheckedMulAdd already guarantees `spanBytes ≤ int64max`; `spanBytes > uintptr_max − dIn` requires d_in to be higher than 2^64−1−2^63 ≈ 9.2e18, which is unreachable in the device address space |
| H17/H18 (insufficient platform resources) | `GetAivCoreCount/GetUbSize` is guaranteed non-zero/sufficient by the platform (64 cores / UB≥248KB on this machine); no API can inject values |
| H24 (post-launch error detection) | Requires the kernel to fail to start after memset succeeds (runtime fault injection); the public API has no deterministic construction. WB DestroyedStreamMemsetRejected is rejected at the memset stage, and the kernel does not start |
| kernel grid-stride 0-tile block (started but idle) | Under the incremental advancement implementation, when tpm < blockDim, blocks with blockIdx ≥ tpm idle (a known limitation for multi-batch small matrices: coverage completeness is not affected — each (batch, tileInMatrix) is claimed exactly by the block with tim%blockDim, and the full grid has no loss and no duplication; see K13); when numBatches==1, host blockDim ≤ totalTiles=tpm guarantees no idling; there are also "cores that are not started" (blockDim < 64, carried by K13) |

> Before batch support, H19 (tiling totalTiles overflow) was "mathematically unreachable" (for a single batch,
> rowBands×tilesPerRowBand ≤ 2^52 < int64max); after batch support, totalTiles contains the
> numBatches (≤ INT32_MAX) factor, and under extreme legal parameters the product can overflow int64. It has been converted to
> a public-API-constructible case and is carried by MultiBatchTotalTilesOverflowRejected (§3.3 H19).

## 6. Execution and acceptance

- Build/run: `source /usr/local/Ascend/cann/set_env.sh && bash build.sh --ops=prune_check --run --soc=ascend950` (adjust the CANN environment entry point to the actual installation path, `${install_path}/cann/set_env.sh`; the default ascend910b3 is skipped due to interception by ENABLE_SPARSELT, so `--soc=ascend950` must be specified explicitly)
- Expected scale: 80 (existing CSV L0/L1 68 + minimum alignment granularity boundaries 12) + 12 (CSV WB) + 18 (existing TEST_F = E series 17 (including E7b: d_in 16B aligned but not 32B → INVALID_VALUE) + defect exposure 1, with E13 replaced by the batch redo) + 10 (TEST_F WB, including ForgedLdUpperBoundRejected + ForgedZeroBatchesRejected) + 16 (TEST_F batch: E13 redo + A-side B series 11 + **B-side batch patching 4**) + **4 (TEST_F padding ld: PruneCheckPaddingLdTest, review comment 193726682 patching — RowScan/ColScan × valid/violating two states, ld=160 > physical row length 144)** + **5 (TEST_F batchStride 16B domain: 4 two-state cases FP16/INT8 × valid/violating + 1 Prune→PruneCheck chain case, added by the 2026-10-30 alignment domain fix)** = **145 cases**
- Regression constraint: All 140 cases must pass (including zero regression of the 136 cases before the padding ld patching: the 92 CSV rows unchanged + the semantics of the existing 44 TEST_F cases unchanged), and the d_valid three-way consistency (EXACT zero tolerance) and return code enumeration assertions must all be satisfied.
- Measured conclusions: see §8

## 7. Notes and known limitations

1. WB-H4 (int32 upper-bound forging) relies on the `static_cast<int32_t>` two's complement wraparound of `md_m/md_k`
   (well-defined behavior of x86-64 gcc); the comment already notes this.
2. WB-H7/H8 (#12 error injection) executes at the end of the suite: gtest runs in registration order (declaration order
   within the file), CSV (INSTANTIATE first) → E series → defect exposure → WB group, and the potential contamination surface of error-state injection
   converges within the WB group; WB-H7 internally contains the dual anti-contamination assertions of "cleanup + recovery proof".
3. **Constructive measured conclusion on the thread error setting mechanism** (CANN 9.2.0): parameter-validation-type failures
   (for example, `aclrtMemsetAsync(dst=nullptr)` returning 100000)
   **do not set** the thread-level last error (peek=0); runtime handle-lookup-type failures (destroyed
   stream/event, returning 107017) **set it synchronously** (peek=107017); `aclrtGetLastError`
   reads and clears it (peek=0 after clearing). Based on this, the WB-H7 trigger uses memset on a destroyed stream.
4. level=WB is one of the values of the CSV `level` column (used only for the caseId suffix and log distinction; the framework performs no
   enumeration validation on level); the L0/L1 semantics are unchanged.
5. Construction decision record (useful for later maintainers): ① INT8 B-side N+ROW is not constructible
   (`IsValidOpLayoutCombination`: ROW|ROW requires opB=T), so case110 uses the constructible
   `16000×2048 T+ROW(B)` (`32×16000 N+ROW(B)` is rejected at MatmulDescriptorInit with
   INVALID_VALUE); ② the WB-H7 trigger must set the thread error, and the dst=null memset is a parameter-validation-type
   failure and does not set it (see note 3), so memset on a destroyed stream is used.
6. Constructive measured conclusion of the minimum alignment granularity boundary test cases (case 69-80) (35/35 PASS;
   no operator defect found):
   ① BF16 does not belong to `IsLowPrecisionType` and has no op/layout combination constraints; the four B-side combinations
   (T+COL/N+COL/T+ROW/N+ROW) of descriptor chains are all constructible, and the minimum-boundary kernel judgments in
   both states (VALID/VIOLATION) are three-way consistent with the golden — the key observation items "B-side T+COL
   descriptor derivation" and "BF16 B-side kernel judgment" show no anomalies; ② on the INT8 B side only T+ROW
   (ROW|ROW→opA=N,opB=T) / N+COL (ROW|COL→opA=N,opB=N) are constructible, and T+COL/
   N+ROW are rejected at MatmulDescriptorInit (same root cause as note 5 ①), so among the 12 cases
   the INT8 B side carries only these two combinations and the A-side T+COL fills the third group; ③ the minimum alignment granularity
   boundary shapes (FP32{8,24}/BF16{16,48}/INT8{32,96}, none being multiples of larger granularities)
   are all constructible through StructuredDescriptorInit (the 32B/elem integer division is exactly satisfied), with no
   false interception at the descriptor layer.
7. Construction decision record of the B-side batch test cases (useful for later maintainers): FP16/FP32 do not belong to
   `IsLowPrecisionType`; in the B-side batch descriptor chain (matA dense ROW square matrix + matB
   structured), both N+COL / T+ROW are constructible (on the INT8 B side only T+ROW/N+COL are constructible,
   see note 5 ①; the INT8 variant is not selected this time to avoid that constraint); the B-side batch selects N+COL
   (B1/B4), which also fills the ColScan×batch dimension (all 12 A-side batch cases are RowScan geometries),
   and T+ROW (B2) is the dual of the A-side last-batch violating test case.
8. Construction decision record of the padding ld test cases (useful for later maintainers; review comment 193726682):
   ① shape 128×144 / ld=160 — both 144 and 160 are multiples of FP16 structured 32B/elem
   (16 elements); the N+ROW (ROW order ld≥cols: 160≥144) / N+COL (COL order
   ld≥rows: 160≥128) descriptors are both constructible; 144 ∈ (lanes=128, tileCols=256)
   makes the single column block a column tail block (K11/K23), and the srcStride=(160−144)×2B=32B padding
   skip path is directly exercised (K31); ② the wrapper is extended with an optional parameter (the
   `ldOverride` of `SparseSideSpecOf`, default 0 = automatic derivation), with existing call sites (CSV normal/DESC_INVALID
   paths, the batch chain, and the E series) having zero changes and zero regression; ③ the padding garbage uses the 1.0 bit pattern
   (`PruneCheckPaddingGarbage`, deterministic non-zero for all dtypes), and the host-side assembly
   (`PrepareSparseSideData`) and the device buffer row pitch (`physElems = *row count*×ld`) are extended in sync;
   ④ the golden needs no function extension — the physical extraction of `PruneCheckGoldenBatch`
   takes only the data area [0, physical row length) (non-transposed j∈[0,k), transposed i∈[0,m)); padding does not
   enter the group judgment, which is solidified by the dual-criteria cross assertion of P1-P4 "logical golden == physical ld golden";
   ⑤ the B-side chain (`PruneCheckNpuBSparse`) is extended in sync with ldOverride pass-through
   (symmetric capability; all test cases in this batch use A-side geometries, and the chain is selected by the test case geometry).

## 8. Full run conclusions (backfilled from measurements)

**Current baseline (2026-10-30, after the batchStride alignment domain 32B→16B fix)**:

```
$ source /usr/local/Ascend/cann/set_env.sh   # non-default installation path: ${install_path}/cann/set_env.sh
$ bash build.sh --ops=prune_check --run --soc=ascend950

[==========] 149 tests from 6 test suites ran. (73667 ms total)
[  PASSED  ] 149 tests.
```

- **149/149 PASSED**: CSV 92 rows (L0/L1 80 + WB 12, zero regression) + TEST_F 57 cases
  (E series 17 + defect exposure 1 + white box 10 + batch 21 (including **16B-domain batchStride 5**:
  4 two-state + 1 chain) + padding ld 4) all pass, and the d_valid three-way consistency (EXACT zero tolerance)
  and return code enumeration assertions are all satisfied.
- **New measurements in this batch** (16B-domain batchStride 5/5 PASS; no anomalies in the key observation items):
  ① FP16 batchStride=16392 (=span 16384 + 8, 16B granularity but not the 32B domain) two states: all batches
  valid → SUCCESS/d_valid=0 (the batch-1 source base address +32784B (16B non-32B) has no false violation),
  violation in batch 1 → d_valid=1 (violation detected at the 16B base address); ② the INT8 dual batchStride=16400
  (+16 elements) has the same two-state judgment semantics (u8 kernel path); ③ the chain test case
  PruneThenCheckChainStride16BGranularity: re-check before pruning (violation detected → 1) → prune
  (STRIP, same descriptor and same stride, SUCCESS) → the output batch gap [16384,16392) sentinel
  is preserved as is (layout preserved) → re-check after pruning SUCCESS/d_valid=0 (the prune product must pass the check)
  — before the fix, steps 1/4 were rejected by the #6 32B domain (INVALID_VALUE, "prunable but not checkable"),
  and it is now a regression anchor. Full regression: 7 suites 945/945 (baseline 940 + 5 in this batch).
- **Negative boundary migration measurement**: The probes of MultiBatchStrideUnalignedRejected /
  MultiBatchBSparseStrideUnalignedRejected changed from 16384+8 to 16384+4 (not
  a multiple of 16B/elem=8 elements) → INVALID_VALUE (the #6 alignment sub-branch, carried by the A/B side assemblies respectively;
  the original 16384+8 is legally allowed in the 16B domain and is carried by the forward two-state test cases).

**Historical baseline (2026-10-14, after the padding ld patching)**: 140/140 PASSED (four full re-runs with the same criteria 140/140: 62903 / 81788 / 66289 / 76040 ms; zero regression of the 92 CSV rows + TEST_F
48 cases = E series 17 + defect exposure 1 + white box 10 + batch 16 + padding ld 4). The measured details of the padding ld in this batch:

- **New measurements in this batch** (padding ld 4/4 PASS; no anomalies in the key observation items):
  ① P1 RowScan (FP16 128×144, ld=160, N+ROW A side): valid data area + padding area
  [144,160) all non-zero garbage (1.0 bit pattern) → SUCCESS/d_valid=0 — the CopyIn of the kernel uses
  srcStride=(160−144)×2B=32B to skip the padding (K31), and padding data does not participate in the judgment
  (the README statement is corroborated by the test case; if padding participated in the judgment, the 16 padding elements per row would form 4
  all-non-zero groups → d_valid=1 necessarily, and the conflict with the measured 0 would expose it); ② P2 ColScan (same geometry
  N+COL): the vertical groups of padding columns are all non-zero → likewise d_valid=0 (padding ignored in the ColScan
  geometry); ③ P3/P4 hardening: violating data area + all-non-zero padding → d_valid=1 (two-state carrier,
  the judgment looks only at the data area); ④ the golden dual-criteria cross check (logical golden == PruneCheckGoldenBatch
  physical ld golden) is fully consistent — the ld extraction semantics of the golden (padding does not enter the group judgment)
  align with the kernel behavior.
- **Zero regression**: Of the 136-case baseline (2026-10-13) before the padding ld patching, the 92 CSV rows +
  the existing 44 TEST_F cases all pass unchanged (the wrapper ldOverride is an optional parameter with default 0,
  and existing call sites have zero changes).
- Note: During the re-runs, `aclrtSetDevice failed: 507033` occurred once (a transient environment error of the device-occupied
  type, occurring between consecutive fast re-runs; after waiting, the re-run of the same binary passed 140/140).
  It is unrelated to the code changes in this batch.

**Historical baseline (2026-10-13, after the third batch of review fixes, 136 cases)**:

```
$ source /usr/local/Ascend/cann/set_env.sh   # non-default installation path: ${install_path}/cann/set_env.sh
$ bash build.sh --ops=prune_check --run --soc=ascend950

[==========] 136 tests from 5 test suites ran. (58448 ms total)
[  PASSED  ] 136 tests.
```

- **136/136 PASSED** (second re-run with the same criteria 136/136): CSV 92 rows (L0/L1 80 + WB 12,
  zero regression) + TEST_F 44 cases (E series 17 — including **E7b (d_in 16B aligned but not 32B →
  INVALID_VALUE, added by the 32B alignment fix)**, with E13 replaced by the batch redo + defect exposure 1 +
  white box 10 + batch 16) all pass, and the d_valid three-way consistency (EXACT zero tolerance) and return code
  enumeration assertions are all satisfied.
- **Measured results of the fix items in this batch**: ① E7 (offset 4B, not 16B/32B aligned) and E7b (offset 16B,
  16B aligned but not 32B) are both intercepted by validation table #8 (INVALID_VALUE) — the two
  illegal alignment forms are independently verified under the 32B criterion; ② after tiling removes the groupSize field and alongRow is changed to bool,
  all dtype/direction test cases have zero regression (the kernel derives the grouping by sizeof(U), and the three
  dispatches of u32/u16/u8 work normally); ③ after the kernel hot-loop incremental advancement (zero modulo operations) refactoring, the grid-stride/cross-batch/
  multiple-writer test cases (WB 103/105/106/110, batch 16-batch, and the 4 B-side batch cases)
  all pass — the coverage set equivalence (each (batch, tileInMatrix) claimed by exactly one block) is corroborated by the full test cases.
- **Baseline before the fix (2026-10-13, after the B-side batch patching)**: 135/135 PASSED (this batch
  adds E7b 1 case → 136, with zero regression of the existing 135 cases).

**Historical baseline (2026-10-13, after the B-side batch patching, 135 cases)**:

```
[==========] 135 tests from 5 test suites ran. (55489 ms total)
[  PASSED  ] 135 tests.
Test Summary: Passed: 1 - prune_check / Failed: 0
```

- **135/135 PASSED** (second re-run with the same criteria 135/135, 56404 ms): CSV 92 rows
  (L0/L1 80 + WB 12, zero regression) + TEST_F 43 cases (E series 16 — E13 replaced by the batch redo
  + defect exposure 1 + white box 10 + batch 16) all pass, and the d_valid three-way consistency
  (EXACT zero tolerance: actual == golden == expect_valid) and return code enumeration assertions are all satisfied.
- **Measured results of the B-side batch patching** (4/4 PASS; no anomalies in the key observation items):
  ① B-side numBatches=2 all batches valid (FP16 N+COL) → SUCCESS/d_valid=0 —
  the assembly chain where host DeriveBatchParams reads the batchStride of md->matB works correctly (if it read
  the wrong side, the default batchStride=0 of matA would be rejected by #6 instead of SUCCESS, ruling out the "host reads the field
  from the wrong side" suspicion); ② B-side T+ROW transposed physical layout × 3 batches with only the last batch violating →
  d_valid=1 (batchIdx>0 base address offset × transposed assembly, the dual of the B-side chain); ③ B-side
  batchStride=16384+8 (not a multiple of 32B/elem=16 elements, assembled through matB) →
  INVALID_VALUE (the #6 alignment sub-branch); ④ B-side FP32 (u32) N+COL with only the second batch
  violating → d_valid=1 (ColScan×batchIdx>0 addressing) — no operator defect found (the B-side
  batchStride assembly chain / matmul descriptor B-side derivation are both correct).
- **Batch semantics measurements** (A side 12/12 + B side 4/4 PASS): numBatches=2 all batches
  valid → SUCCESS/d_valid=0 (E13 redo, public API path); only batch0 / only the last
  batch (T+ROW transposed physical layout) / all batches violating → 1; FP32 (u32) batch violation → 1;
  padding batchStride=20480 non-compact layout → 1; numBatches=16 (totalTiles=128
  > 64, each block claims tiles in 2 rounds interleaved across batches) with only the last batch violating → 1; batchStride
  0/negative/not 32B aligned → INVALID_VALUE (#6, carried by the A/B side assemblies respectively); batchStride=
  INT64_MAX rounded down to a multiple of 16 → INVALID_VALUE (#11 batch term overflow); INT8 extreme
  geometry + numBatches=INT32_MAX → INVALID_VALUE (tiling totalTiles overflow);
  numBatches set only on the A side → MatmulDescriptorInit INVALID_VALUE (consistency is carried by the descriptor
  layer).
- **Zero regression**: Of the 131-case baseline (2026-10-09) before the B-side batch patching, all 92 CSV rows
  pass unchanged; all existing 39 TEST_F cases pass unchanged (the semantics of the 12 A-side batch cases are unchanged after the common tail-segment
  sparseIsA is made explicit).
- Constructive measurement (35/35 PASS): all four BF16×B-side combinations are constructible and the kernel judgment is
  consistent with the golden (the key observation items B-side T+COL descriptor derivation and BF16 B-side kernel judgment
  show no anomalies); INT8×B-side T+COL/N+ROW are rejected at MatmulDescriptorInit
  (INVALID_VALUE, the `IsValidOpLayoutCombination` low-precision constraint), and only T+ROW/N+COL
  are constructible — no operator defect found.
- The longest-running case is case110_WB (host-side 8.2M group construction + 32MB H2D); all others are < 2s.

**Historical baseline (2026-10-09, after batch support)**:

```
[==========] 131 tests from 5 test suites ran. (55728 ms total)
[  PASSED  ] 131 tests.
Test Summary: Passed: 1 - prune_check / Failed: 0
```

- 131/131 PASSED (second re-run with the same criteria 131/131, 56208 ms); zero regression for the single batch
  (the pre-batch-support baseline of 119 cases (2026-10-08) passes unchanged, and the numBatches=1 numeric path
  is fully identical to before the extension). For details, see "Batch semantics measurements" above in this section (the criteria of the 12 cases
  before B-side patching).
