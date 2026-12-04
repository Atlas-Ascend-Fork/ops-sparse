# SpGEMM arch22 Implementation Description (Atlas A2 products, Atlas A3 products, dav-2201)

This directory contains the SpGEMM implementation on Atlas A2 products and Atlas A3 products (`NPU_ARCH=dav-2201`), which uses the **Ascend C vector
programming model** (`TPipe` / `TQue` / `DataCopyPad`), consistent with `spmm/arch22` in the repository.

The hardware-independent descriptors, state machines, and input parameter validation are located in `../common/`; this directory is responsible only for arch22 tiling
planning, workspace layout, and Kernel dispatch.

## Kernel Division

| Kernel | Stage | dtype Related | Responsibility |
|--------|------|-----------|------|
| `spgemm_arch22_count` | WorkEstimation | **Independent** | `rowProducts[r] = Σ_{k∈A.cols(r)} nnz(B.row(k))`, int64 counting |
| `spgemm_arch22_symbolic` | Compute pass 1 | **Independent** | k-way merge deduplication to compute `rowNnz[r]`; the two-level prefix sum produces `C.rowOffsets` |
| `spgemm_arch22_numeric_{fp32,fp16,bf16,c64}` | Compute pass 2 | Template specialization | Merged accumulation writes out `colIndices` / `values` |

All three Kernels are `KERNEL_TYPE_AIV_ONLY` (pure vector/scalar, without Cube); blockDim is queried at runtime by the Host-side
`GetAivCoreCount()`.

**The symbolic stage is completely dtype independent** — it reads only the `rowOffsets`/`colIndices` of A/B and does not read `values`.
This is the fundamental reason why the incremental cost of complex64 is low: adding a new type requires only extending the template instances of the numeric Kernel.

## Core Partitioning Strategy

The strategy performs **equal-work contiguous-interval partitioning** by the number of intermediate products per row `P_i`, and writes the boundaries into `binEdge[blockDim+1]`.

Contiguous intervals are used instead of `spmm`-style reorder greedy bin packing for the following reasons: the output rows of SpGEMM must be written contiguously into
`C.colIndices`/`C.values` in row-number order (offsets are given by the prefix sum); contiguous intervals make the output of each core a contiguous segment,
the write-back can use batched `DataCopyPad`, and B-row access remains local within a core. Under a long-tail row distribution, equal-work partitioning
can likewise carve out "a few extremely large rows" as intervals for a single core, achieving the same balancing effect as greedy bin packing.

Each row counts at least 1 unit of cost, ensuring that all-zero rows are also spread evenly and avoiding the degenerate partition where "one core gets M empty rows and another core gets
all non-empty rows".

## Two-Level Prefix Sum

The generation of `C.rowOffsets` is completed **inside** the symbolic Kernel, without dispatching an extra kernel:

1. Each core serially scans its own row interval, computes its local sum, and writes it into `coreSum[blockId+1]`;
2. After `SyncAll()`, each core accumulates the local sums of the preceding cores as base offsets and writes the global `C.rowOffsets`;
3. `C.rowOffsets[M]` is `nnz(C)`, which the Host reads with a single D2H transfer.

`blockDim ≤ 64`, so the scalar accumulation overhead of step 2 is negligible.

## UB Budget (192KB, with 24KB reserved for compiler temporaries and the stack)

### T1 Merge Capacity `mergeCapacity`

UB required for single-row merging (element count cap):

| Buffer | fp32 / fp16 / bf16 | complex64 |
|------|-------------------|-----------|
| B-segment column index staging | cap × 4 | cap × 4 |
| B-segment value staging | cap × 4 | cap × 8 |
| Merged output column indices | cap × 4 | cap × 4 |
| Merged output values (fp32 accumulator) | cap × 4 | cap × 8 |

`mergeCapacity = floor(available UB / perElem)`, aligned to 32 elements, with an upper limit of 4096. For complex64,
`perElem` increases from 16B to 24B, and the capacity is about 2/3 of the real-number path — **complex64 automatically shrinks the capacity**,
which is the easiest pitfall to hit. Therefore, `SpgemmArch22MergeCapacity()` computes it dynamically according to the dtype byte width,
and the constant is never hard-coded.

### T3 Column Chunk Width `chunkWidth`

Each column of the dense accumulator requires `accBytes` of values + a 4-byte hit marker:

```
chunkWidth = floor((*available_UB* / 2) / (accBytes + 4))
```

The `accBytes` of complex64 is 8, so `chunkWidth` shrinks automatically. The UB usage is fixed and **independent of N**;
therefore, no N and no expanded row will overflow UB.

## Workspace Layout (64B Alignment)

### buffer1 (Requested by WorkEstimation, must not be released before Copy ends)

```
[header 64B][SpgemmArch22TilingData][binEdge int32×(blockDim+1)]
[rowProducts int64×M]
[rowNnz int32×M][coreSum int32×(blockDim+1)]
[scratchBase int64×(blockDim+1)][bApStride int32×max(K,1)]
[bHead int32×max(K,1)][bStat int32×(blockDim×16)][sync int32×(blockDim×8)]
```

Each segment is aligned to 64B. The Host still performs full CSR content validation on A/B/C (monotonic offsets, column index range,
non-decreasing within rows), but no longer tightens the Band certificate of B according to the A row length or the column spacing of complex64.

Band segment construction parses only the segment range and the first column of B; successful vector emission directly batch-transfers A values. Only if a row falls back to
scalar or General merging does the Kernel load the corresponding A values into `seg.val*` at once. Therefore, non-arithmetic segment starts with da=1/5 and
complex64 da=8, as well as other rows that miss the vector path, can all use correct values, while the normal
Band fast path does not read A values redundantly.

At the end of WorkEstimation, only the core partitioning boundaries are uploaded, and the tiling is not uploaded again.
The product count and capacity queries use the host descriptor and `rowProducts`; before Compute executes, the tiling is reconstructed and
uploaded in full. Therefore, both normal and risky inputs save one H2D upload that has no consumer.

### buffer2 (Requested by Compute, must not be released before Copy ends)

```
[C.rowOffsets int32×(M+1)][C.colIndices int32×nnzUB][C.values sizeof(T)×nnzUB]
```

`nnzUB` is the upper bound of nnz(C), computed as the sum of `min(P_i, N)` over rows (plus `nnz(C_in)` when `beta != 0`).

`min(P_i, N)` is used instead of `P_i` directly: the `P_i` of highly expanded rows may far exceed N (the same column is hit multiple times),
and after deduplication each row has at most N non-zeros. This bound is much tighter than `numProds` and directly determines the size of buffer2 —
it is necessary for the largest task-specification case (`nnz(C)=6.7e7`); otherwise, the workspace would be over-allocated according to `numProds`.

## Intra-Row Duplicate Columns

The CSR column indices of A/B allow duplicates within a row but must still be in non-decreasing order. The output keeps only one entry for the same coordinate,
and its value accumulates all products of that coordinate; FP16/BF16 are accumulated in FP32 first and then converted to the output type.

WorkEstimation detects duplicate columns of B in the existing Host CSR validation and stores the result in the context of the current
SpGEMM descriptor. Based on this, Compute selects an independent symbolic Kernel template: without duplicate columns,
the normal fast merging is used; with duplicate columns, consecutive equal columns are merged in the counting and fused merging. This selection adds no
extra D2H copies or scans, and adds no deduplication checks to the merge inner loops of normal inputs. Arithmetic rows with
positive tolerance are fully validated and can continue to use the rotation fast path; when the merge capacity is exceeded or beta is non-zero, column chunking is still used.

Like the cross-stage reused row product counts and core partitioning information, this flag corresponds to the structure at WorkEstimation time.
If the row offsets or column indices of A/B are modified, WorkEstimation needs to be executed again; modifying values does not change the flag.
Every WorkEstimation performs the detection again, so inputs with duplicate columns and inputs with unique columns can reuse the same SpGEMM descriptor.

## Boundary Handling

| Scenario | Handling |
|------|------|
| M=0 or N=0 | `rowOffsets` is all zeros, `nnz(C)=0`, and the symbolic/numeric Kernels are not started |
| K=0 and beta=0 | Same as above |
| K=0 and beta!=0 | The CSR structure of `C_in` is retained, `nnz(C)=nnz(C_in)`, and the values are `beta*C_in` |
| nnz(A)=0 or nnz(B)=0 (and beta=0) | Same as above |
| A row of A is empty | `rowNnz[i]=0`, and merging skips it directly |
| A referenced row of B is empty | The segment length is 0, and merging ignores it automatically |
| No intersecting products | `rowNnz[i]=0` |
| Column index out of bounds | Defensively skipped inside the Kernel and excluded from computation (the Host has validated dimensions) |
| Value cancels to 0 | **Explicit zeros are retained** (structure is determined by coordinates, no value judgment) |
| INF/NAN input | Propagates normally according to IEEE754; structure is not affected |

## Coexistence with the arch35 Implementation

- `common/` holds only hardware-independent logic; the SIMT details of arch35 do not enter the common layer;
- The `arch22/` and `arch35/` directories do not overlap; CMake automatically selects according to `SOC_VERSION`
  (`ascend910b*` / `ascend910_93*` → `arch22`);
- The only shared file `include/cann_ops_sparse.h` reuses the same set of `aclsparseSpGEMM*` declarations,
  and no duplicate interfaces with the same name or function are added;
- The core count is never hard-coded: `GetAivCoreCount()` is always used for runtime queries, and tiling parameters are derived from the query results;
  therefore, the implementation tuned on Atlas A2 products requires no code changes on Atlas A3 products (different core count and bandwidth).
