# aclsparseAxpyi (Sparse Vector AXPY: y[i] += alpha * xVal[k])

Sparse vector addition: accumulates `alpha * xVal[k]` into `y[xInd[k] - idxBase]`. Only the `y` positions addressed by non-zero entries are touched; no full `y` scan is performed.

## Operator Overview

For each `k in [0, nnz)`:

```text
i = xInd[k] - idxBase
y[i] = y[i] + alpha * xVal[k]
```

When `nnz == 0` the call performs no work and returns success.

## Product support

| Product | Architecture directory | Status |
| --- | --- | --- |
| Atlas A2 training/inference series (Ascend 910B) | `arch22/` | Implemented; **10/10** passed on real hardware; 1 of 8 performance points meets budget (re-measured 2026-12-07) |
| Atlas A3 series | `arch35/` | Planned (A3 provides a native `Scatter`, allowing the scalar write-back to be removed) |

Supported data types: `float32`, `float16`, `bfloat16`. bf16 has no vectorized Cast path on this architecture (`Cast<float, bfloat16_t>` and `Cast<int32_t, int16_t>` are both rejected by bisheng), so the conversion is done with scalar bit operations and the kernel is forced onto `SlowPath` — **correct, but not a performance path** (see section 7).

## Interface description

### aclsparseAxpyi

#### Function prototype

```c
aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t      handle,
                                 int64_t                nnz,
                                 const void            *alpha,
                                 const void            *xVal,
                                 const void            *xInd,
                                 void                  *y,
                                 int64_t                yLen,
                                 aclsparseIndexBase_t   idxBase,
                                 aclDataType            valueType);
```

> The signature in `include/cann_ops_sparse.h` is authoritative; the table below follows the parameter order of the host-side `ValidateAxpyiParams`.

#### Parameter description

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `handle` | Input | Sparse computation handle; cannot be `nullptr` |
| `nnz` | Input | Number of non-zero entries; must be `>= 0` |
| `alpha` | Input | Host-side scalar pointer (consistent with the cuSPARSE host pointer mode); cannot be null; **its C type follows `valueType`** (4-byte float for FP32, 2 bytes for FP16/BF16); decoded to float on the host side before being passed to the kernel |
| `xVal` | Input | Array of non-zero values, length `nnz`, element type given by `valueType` |
| `xInd` | Input | Array of non-zero indices, length `nnz`, `int32_t`, valid range `[idxBase, idxBase + yLen)` |
| `y` | Input/Output | Dense vector of length `yLen`; accumulated in place |
| `yLen` | Input | Length of `y`; must be `>= 0` |
| `idxBase` | Input | Index base: `ACL_SPARSE_INDEX_BASE_ZERO` or `ACL_SPARSE_INDEX_BASE_ONE` |
| `valueType` | Input | Element type of `xVal` / `y` |

#### Return value

`ACL_SPARSE_STATUS_SUCCESS` indicates success. On invalid arguments the corresponding `ACL_SPARSE_STATUS_*` value is returned and a single locatable message is printed to `stderr` (for example `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`).

## Semantics

### Boundary conventions

| Case | Behavior |
| --- | --- |
| `nnz == 0` | Returns success; `y` is unchanged |
| `yLen == 0` with `nnz > 0` | Invalid argument (the indices must be out of range); intercepted on the host side, returns `ACL_SPARSE_STATUS_INVALID_VALUE` |
| Index out of range (`i < 0` or `i >= yLen`) | **Intercepted by a per-tile min/max pre-check in the kernel**: the whole tile is skipped and not written back, avoiding dirty writes; no D2H validation is performed on the host side |
| Duplicate indices | Defined as undefined behavior by the task book; the caller must guarantee uniqueness. The kernel performs no de-duplication. Within a tile the last occurrence wins; across tiles the update is a read-modify-write accumulation; `SlowPath` accumulates element by element. All such differences fall under undefined behavior and must not be relied upon |
| Sorted indices | Not required. When sorted, each tile's span is approximately `tn` and reliably stays on `FastPath`; an unsorted or overly wide span falls to `SlowPath` with a significant performance loss |

**No D2H copy is issued on the host side**, so index range checking, duplication and ordering are all outside the scope of host validation — this is deliberate, so that a single validation pass does not push host overhead into the microsecond range.

## Parameter validation order (consistent with task book §2.5)

1. `handle` is not null
2. `nnz` and `yLen` are non-negative
3. `alpha` is not null
4. `xVal` / `xInd` / `y` are checked for null by size activity (`xVal` / `xInd` must be non-null only when `nnz > 0`; `y` must be non-null only when `yLen > 0`)
5. `valueType` and `idxBase` are valid enumerators

## Implementation (arch22 / A2)

### Core partitioning

`nnz` is split evenly across cores (`nnzPerCore = ceil(nnz / coreNum)`, and never smaller than `AXPYI_MIN_NNZ_PER_CORE`). Each core processes `nnzCount` elements starting at `nnzStart = blockIdx * nnzPerCore`.

### Tiling and path selection

Each core works on tiles of `AXPYI_TILE_LENGTH = 1024` elements. Within a tile the kernel selects **exactly one of four paths in a fixed order**; once a path succeeds the remaining ones are not tried:

| Order | Path | Trigger condition | Approach |
| --- | --- | --- | --- |
| ① | **SpanSweep** | fp32, uniform stride, `s >= 2`, `tn >= 32` | Read whole 16 KB blocks into UB → patch the hit positions with scalar writes → write the whole block back; the number of descriptors is about `2 × ceil(span/16KB)` |
| ② | **StridedWrite** | fp32, uniform stride, and either `s = 1` (dense window) or `s >= 8` | One strided descriptor issues `tn` 4 B blocks (for `s = 1`, two whole-segment descriptors instead) |
| ③ | **FastPath** | `span <= AXPYI_GATHER_SPAN_MAX` (8000) **and not bf16** | `DataCopyPad` reads `y[minIdx .. maxIdx]` as one segment; `Gather` fetches, vector add-multiply; **per-element 32 B slot write-back** |
| ④ | **SlowPath** | Everything else (including `valueType == ACL_BF16`, non-uniform stride, `span > 8000`) | Per-element 32 B slot read-modify-write (one synchronization chain per `AXPYI_SCALAR_BATCH = 1024` elements); bf16 is converted here with scalar bit operations |

Why ①②: on benchmark points with uniform stride `s = 10–100`, a single 4 B block measures about **34 ns per block** (dominated by fixed overhead and independent of byte count), whereas a contiguous 16 KB block reaches the GB/s range. "Move more bytes, issue fewer descriptors" is therefore a net win. At `s = 10` a single 16 KB block contains only 410 hit positions and still yields more than 2.5×.

`AXPYI_GATHER_SPAN_MAX = 8000` (`span * 4 B = 32 KB`) is a **hard constraint, not a tuning parameter**: on A2 a single 128 KB block (`span = 32000`) in `DataCopyPad` hangs the kernel, reducing 128 KB to 64 KB reproducibly removes the hang, and 64 KB to 32 KB was chosen to leave margin. This limit constrains only ③ FastPath and does not affect ①; the block size of ① is bounded separately by `AXPYI_SPAN_CHUNK`.

> **Version note (2026-12-07 evening)**: ① SpanSweep and ② StridedWrite were added that day; both compiled (`rc=0`) and passed **12/12** on real hardware in container `7223b600488c`. The earlier whole-segment write-back branch guarded by `bOrdered` (root cause of D-1) was removed at the same time. The local staging copy matches the remote files by per-file MD5.
>
> **Version note (2026-12-08)**: Review pointed out that SpanSweep's **whole-segment write-back** can overwrite the accumulated results of other cores (the same class of defect as D-1). It was reproduced (old code 12/13, `TC13` reporting a wrong value at `idx 9542`) and changed to **write only the hit positions**; a compile-time switch `AXPYI_ASSUME_SORTED_IDX` (default 0) was added. Cost on the same machine: P8 249.40 → 329.50 µs, P7 131.62 → 168.28 µs. See `docs/design.md` §6.8.

### Write-back

`Scatter` on A2 is an empty stub in `dav_c220/kernel_operator_vec_scatter_impl.h` (only `ASCEND_REPORT_NOT_SUPPORT`) and is **unusable**. In addition, `SetAtomicAdd` is silently ineffective with `DataCopyPad` (no error, no effect), so atomic add cannot be used to avoid the read-back. There are therefore three write-back routes:

- **SpanSweep (①)**: a 16 KB block is read back as one segment → patched in place with scalar writes → written back as one segment; the read-modify-write window is contiguous and there is no cross-core overwrite (each `y` position is hit by exactly one tile).
- **StridedWrite (②)**: a strided multi-block descriptor is issued once and writes only the hit elements; for `s = 1` it reads back → vector multiply-add → writes the whole segment.
- **Slot write-back (③④)**: each element is placed in its own 32 B slot (`StoreSlots`). The former "contiguous-index fast path" (a whole-segment `DataCopyPad` when `span == tn`, saving `tn` scalar writes) was removed on 2026-12-06 — it was exactly what caused the cross-core whole-segment overwrite (D-1).

### Key constants

| Macro | Value | Meaning |
| --- | --- | --- |
| `AXPYI_TILE_LENGTH` | 1024 | Elements per tile |
| `AXPYI_MIN_NNZ_PER_CORE` | **16** | Minimum number of elements handled by one core; `nnzPerCore` below this value is raised to it. 16 is used because 16 elements per core already amortize the launch overhead; the earlier value of 512 meant a 1K workload only used 2 cores (measured about 30× slower on P1). The host side references this macro directly and must not use a bare literal |
| `AXPYI_GATHER_SPAN_MAX` | 8000 | Maximum index span allowed on FastPath (hard limit) |
| `AXPYI_SCALAR_SLOT_BYTES` | 32 | Bytes per element slot on SlowPath (`DataCopyPad` UB-side alignment requirement) |
| `AXPYI_SCALAR_BATCH` | **1024** | Elements processed per batch on SlowPath (formerly 64; faster once the event overhead is amortized) |
| `AXPYI_SCAN_VEC` | **1** | Vectorized index scan (`Cast` + `Reduce` + `ArithProgression`); set to 0 to fall back to per-element `ScalarScan`, with identical results |
| `AXPYI_STRIDED_WRITE` | **1** | Enable strided multi-block write-back; set to 0 to fall back to FastPath/SlowPath |
| `AXPYI_SPAN_SWEEP` | **1** | Enable whole-segment sweep write; set to 0 to use strided write-back directly |
| `AXPYI_ASSUME_SORTED_IDX` | **0** | Allow whole-segment write-back in the sweep (requires the caller to guarantee `xInd` is non-decreasing); the default 0 writes only hit positions and is safe |
| `AXPYI_SPAN_CHUNK` | **4096** | Upper bound on elements per sweep chunk (4096 × 4 B = 16 KB) |

## Testing

```bash
bash build.sh --ops=axpyi --soc=ascend910b3
export LD_LIBRARY_PATH=$PWD/build_out/lib64:$LD_LIBRARY_PATH
./build/test/axpyi/axpyi_test
```

Coverage: `fp32` basic, `idxBase=1`, `alpha=0`, `fp16`, **`bf16`**, `nnz=0`, a 37-element tail block, `yLen=1`, error paths (including `yLen==0 && nnz>0`), the **D-1 cross-core span overlap regression (TC10)**, **fully dense (TC11)**, **uniform stride 20 / span > 8000 (TC12)**, the **sweep cross-core overwrite regression (TC13)**, and the **fp16/bf16 `alpha` decoding regressions (TC14/TC15)**. Currently **15/15 pass** (CANN 9.1.0 and 9.2.2, each rebuilt from a fresh clone, with identical results).

### Performance (measured, wall-clock, including host overhead)

Container `7223b600488c` (the same container as HiDevLab WebIDE), CANN 26.2 rc1 / Ascend910 ×2; `--bench` (formerly the `AXPYI_BENCH=1` environment variable; the table below was measured with the old switch). The official evaluation uses `msprof` device time, which is a different measurement basis from the table below.

> **Basis change (2026-12-07 evening)**: the table below is a **v6 → current comparison on the same machine** and supersedes data from other instances. Absolute microsecond figures drift heavily between machines (the same v6 build measures P8 = 857 µs on instance `7808831aca1a` and 3418.7 µs in this container, a 4× difference), **so numbers may only be compared on the same machine and must never be mixed across machines**.

| Point | yLen | nnz | v6 µs | Current µs | Speedup | Budget µs | Ratio | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | 100K | 1K | 22.14 | **13.42** | 1.65× | 23.3 | **0.58×** | Meets budget |
| P2 | 10K | 100K | 126.58 | **35.20** | 3.60× | 19.3 | 1.82× | Over budget |
| P3 | 1M | 10K | 76.41 | **37.14** | 2.06× | 19.3 | 1.92× | Over budget |
| P4 | 1M | 50K | 352.23 | **113.14** | 3.11× | 21.3 | 5.31× | Over budget |
| P5 | 1M | 100K | 691.35 | **232.43** | 2.97× | 26.7 | 8.71× | Over budget |
| P6 | 5M | 50K | 358.35 | **133.48** | 2.68× | 21.3 | 6.27× | Over budget |
| P7 | 5M | 250K | 1720.90 | **518.22** | 3.32× | 40.0 | 12.96× | Over budget |
| P8 | 10M | 500K | 3418.70 | **1019.97** | **3.35×** | 83.3 | 12.24× | Over budget |

**1 point meets budget (P1), while every point is 2.68×–3.60× faster than v6.** Three repeats of P8 gave 1016.33 / 1017.46 / 1019.97 (0.2% deviation).

> **Re-measurement on 2026-12-08 (container `31cc51fcf0d8`, after fixing the cross-core overwrite)**: the table above is the **pre-fix** data from `7223b600488c` and is not comparable with the new machine (the same code measures P8 1019.97 µs in the old container and 249.40 µs before the fix in the new one). Before/after comparison on the new machine: P5 56.79 → 83.73 µs, P6 46.62 → 48.62 µs, P7 131.62 → 168.28 µs, P8 249.40 → 329.50 µs (single sample each). That is, P7/P8 are about 28%/32% slower, in exchange for correctness of the sweep path under unsorted indices (`docs/design.md` §6.8, self-test report §0.8). The absolute verdict is unchanged: P8 remains 3.96× its 83.3 µs budget.

**Attainable ceiling (ablation)**: with the read-back and accumulation of the sweep removed entirely and only the write descriptor retained, P8 still needs **818.6 / 821.6 µs = 9.8× the budget** — zeroing the read side is still not enough to meet it.

## Known limitations

1. **Performance does not fully meet budget**: P2–P8 exceed budget by 1.82×–12.96×, while being 2.68×–3.60× faster than v6 on the same machine (P8 3418.7 → 1019.97 µs). Causes already ruled out: tile length, redundant `V_S` synchronization, and the number of scalar write-backs (each measured at 4% or less). **A refactor based on segmenting by `y` was implemented on 2026-12-07, run on hardware, falsified and rolled back**: it passed 5/8 points and made P2–P8 89×–1258× worse. The root cause is that A2 has no `Scatter`, so scattered accumulation inside UB can only go through the scalar path, measured at **~230 ns per element**, against **~1.7 ns per element** for per-element DMA (135× slower). Also measured: **with the read side zeroed, P8 still needs 819 µs (9.8× the budget)**, so meeting the budget is blocked by hardware constraints, not by untuned parameters.
2. **`SlowPath` is genuinely exercised**: `TC05_bf16_basic` forces SlowPath, and `TC12_fp32_stride20` (`span ≈ 20460 > 8000`) now covers the large-span fp32 case and passes. Benchmarks P2–P8 also hit this branch (`hI[i] = i % yLen`).
   - **Confirmed on 2026-12-06**: the benchmark data really is `hI[i] = i % yLen`, so every point with `yLen > 8000` **definitely** has tiles falling into this branch (96 tiles at P3 alone, 256 across P2–P8), which is incompatible with "never executed once"; that result also contradicts the 9.38 µs reading. See self-test report §4.5. This is no longer an open item but rather the reason the earlier performance data was voided and re-measured.
3. **`SlowPath` performs poorly**: two single-element DMAs per element plus one `PipeBarrier<PIPE_ALL>` per 64 elements. If a real matrix sends a large fraction of its work to this branch, the cost reaches milliseconds.
4. **`bf16` is supported but has no vectorized route**: `Cast<float, bfloat16_t>` reports `not support bf16 type cast` and `Cast<int32_t, int16_t>` reports `no matching CastIntrinsicsImpl`, so the conversion was changed to scalar bit operations (bf16 shares the layout of the high 16 bits of fp32; write-back uses RNE) and the kernel is forced onto SlowPath. **Correct but slow**, and all 8 benchmark points are fp32, so the performance table basis is unaffected.
5. **~~Whole-segment write-back assumes spans do not overlap across cores~~ Fixed and verified on hardware (2026-12-07, 12/12, including the dedicated TC10)**: FastPath no longer writes back the whole segment but only the `tn` elements hit by its own tile. An address-level simulation (unique indices + overlapping spans across cores) showed **11.3% wrong elements** before the fix and **0 errors** after it.
   - Residual risk: duplicate indices remain undefined behavior; concurrent read-modify-write across cores is non-deterministic and uniqueness must be guaranteed by the caller.
   - **Sweep path completed on 2026-12-08**: the same defect still existed in `SpanSweep` (whole-segment write-back), was raised in review, reproduced (old code 12/13) and fixed to write only the hit positions; `TC13` passes as a regression. **Any citation of the performance benefit of the whole-segment sweep must state this cost as well** (P7/P8 about 30% slower).
6. **Duplicate indices are undefined behavior**: the two paths handle duplicates differently (see Semantics), and uniqueness must be guaranteed by the caller.

## Directory structure

```text
sparse/axpyi/
├── README.md                 Chinese documentation
├── README_en.md              This file (English documentation)
└── arch22/
    ├── axpyi_tiling_data.h   Tiling structures and constants
    ├── axpyi_kernel.h        Kernel class declaration
    ├── axpyi_kernel.cpp      Kernel implementation (FastPath / SlowPath / write-back)
    └── axpyi_host.cpp        Host-side validation, tiling and dispatch
```
