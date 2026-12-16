# SPVV Operator

## Overview

The SPVV (Sparse Vector-Vector Dot Product) operator in the ops-sparse repository implements the dot product of a sparse vector and a dense vector:

$$
\text{result} = \sum_{i=0}^{\text{nnz}-1} x\_values[i] \cdot y[x\_indices[i]]
$$

In the formula, x is a sparse vector containing nnz non-zero elements and y is a dense vector. Real inputs produce an FP32 scalar, and arch35 also supports complex64 input and output. Index requirements depend on the architecture. The operator uses the aclsparse unified interface.

## Supported AI processors

| Product                                        | Supported |
| ------------------------------------------- | :------: |
| Atlas A2 products |    √    |
| Atlas A3 products |    √    |
| Ascend 950PR&950DT products                      |    √    |

> arch22 (DAV-2201) covers Atlas A2 products (ascend910b) and Atlas A3 products (ascend910_93). Ascend 950PR&950DT products use arch35 (DAV-3510). See the [arch35 validation guide](README.arch35_en.md) for test instructions.

## Directory structure description

```
sparse/spvv/arch22/
├── spvv_tiling_data.h                // Tiling data structures and constants
├── spvv_kernel.h                     // kernel_do launcher declarations (shared by Host/Kernel)
├── spvv_host.cpp                     // Host-side API implementation (aclsparseSpvv)
└── spvv_kernel.cpp                   // Kernel-side vectorized implementation

sparse/spvv/arch35/
├── spvv_host.cpp                     // Host-side validation and dispatch
├── spvv_kernel.h                     // Kernel launcher and tiling data
└── spvv_kernel.cpp                   // Kernel-side dot product and reduction

test/spvv/
├── CMakeLists.txt                    // calls ops_sparse_add_test(spvv ${OPS_SPARSE})
├── README.md                         // description document
├── arch22/spvv_test.cpp              // arch22 correctness and performance tests
└── arch35/spvv_test.cpp              // arch35 test cases and input generation
```

> The creation/destruction of the SpVec descriptor (`aclsparseCreateSpVec` / `aclsparseDestroySpVec`, and so on) is implemented uniformly by `sparse/common/aclsparse_descr.cpp` and is not in the spvv directory.
>
> The operator behavior, build commands, and interface details below apply to arch22. See the [arch35 validation guide](README.arch35_en.md) for arch35 parameters and test commands.

## Operator description

### Functions

The SPVV operator computes the dot product of the sparse vector x and the dense vector y, and the result is a single FP32 scalar. The non-zero elements of x are represented by `(index, value)` pairs; the indices must be strictly ascending and unique, with the value range `[0, yLen-1]`.

### Supported type combinations

| valueType (x/y) | computeType (accumulation/output) | Description |
| :-------------: | :---------------------: | :--- |
|    float32      |        float32          | FP32 input, FP32 accumulation |
|    float16      |        float32          | FP16 input, cast to FP32 before multiplication and accumulation (avoiding the half×half precision loss) |

> **Note**: `computeType` is fixed to `ACL_FLOAT` (the accumulation and output are always FP32); `valueType` (the element type of x/y) can be FP32 or FP16, and the kernel dispatches by `valueType`. The `valueType` of x and y must be consistent.

### Implementation principles

1. **No D2H copy + tiling direct pass**: following cuSPARSE, the kernel side splits cores evenly by nnz itself, and the host side no longer copies indices to the host for tiling; `SpvvTilingData` is passed directly as a kernel function parameter, without going through a device buffer.
2. **Core splitting by nnz + AtomicAdd cross-core reduction**: `blockNum = ceil(nnz / nnzPerCore)`, and each core processes a contiguous segment of nnz; the host side zeroes the output with `aclrtMemsetAsync` (same stream) before launch, and the partialSum of each core is accumulated to the output GM through `SetAtomicAdd`; `PipeBarrier<PIPE_ALL>` ensures that DMA completes before exit. No built-in kernel zeroing or inter-core synchronization is needed.
3. **Vectorized Gather + Mul + ReduceSum**: each tile loads the required y segment into the UB, Gathers the corresponding y elements, multiplies them with the x values, and accumulates with ReduceSum.
4. **fast path**: when the y-span of a tile is ≤ `YSLICE_MAX`, a single load + single Gather is used, skipping the segment loop.
5. **y segment chunking + 32B aligned concatenation**: when the y segment is too long, it is chunked by `YSLICE_MAX`, and count is rounded down to `ALIGN_ELEM` (32B) to ensure that the Gather dst offset is aligned, then concatenated into the same `yGathered`.
6. **Binary search for segment boundaries**: the indices are sorted, and upper_bound binary search (O(log n)) replaces the linear scan.
7. **Muls precomputation + idxUb reuse**: the whole tile computes `idx*InputSz` at one time, and each segment performs only one `Adds`; the offsets are converted in place on the `idxUb[nnzPos]` sub-tensor, avoiding GM reloading for each segment.
8. **segYEnd clipping**: after count is determined, segYEnd is clipped to the actual last index, reducing the DMA load amount of y.
9. **Scalar fallback**: when extremely sparse (the number of indices in a segment is < `ALIGN_ELEM`), the scalar `GetValue` manually gathers, supporting any sparsity.
10. **FP16 accuracy**: the FP16 path casts both inputs to FP32 before Mul (FP32 product), eliminating the accumulated error/sign flip of half×half with large nnz.
11. **Minimum nnz per core**: when nnz is small, each core processes at least `SPVV_MIN_NNZ_PER_CORE` (512) elements, reducing the number of started cores and amortizing the per-core overhead.
12. **Core count acquisition**: the number of AIV cores is obtained through `PlatformAscendCManager::GetCoreNumAiv()` (the conventional kernel direct-call usage).

### Operator specification parameter description

| Parameter name     | Input/Output/Attribute | Description                                                   | Data type           | Data format |
| ---------- | -------------- | ------------------------------------------------------ | ------------------ | -------- |
| x (SpVec)  | Input           | Sparse vector descriptor (indices in ascending unique order, range [0,yLen-1])   | float / half       | ND       |
| y (DnVec)  | Input           | Dense vector descriptor                                         | Consistent with x          | ND       |
| result     | Output           | Dot product result (device pointer, 1 float)                    | float32            | scalar   |
| op         | Attribute           | Operation type (only `ACL_SPARSE_OP_NON_TRANSPOSE`)           | enum               | —        |
| computeType| Attribute           | Accumulation/output type (only `ACL_FLOAT`)                        | enum               | —        |

### Constraints

- **op**: only `ACL_SPARSE_OP_NON_TRANSPOSE` is supported
- **idxType**: only `ACL_SPARSE_INDEX_32I` is supported
- **idxBase**: only `ACL_SPARSE_INDEX_BASE_ZERO` is supported
- **indices**: must be strictly ascending and unique, with values in `[0, yLen-1]` (**not validated**; out-of-bounds causes an out-of-bounds read of y and an undefined result/crash, guaranteed by the caller)
- **Lengths**: the host validates `x.size == yLen`, `nnz ≤ yLen`, and `nnz ≤ UINT32_MAX`
- **computeType**: fixed to `ACL_FLOAT`
- No device buffer requirement

### Test implementation

- **Test flow** (`spvv_test.cpp`)

1. **Generate test data**: Fisher-Yates partial shuffling generates unique ascending indices and random x/y values
2. **CPU reference computation**: `compute_golden_fp32` / `compute_golden_fp16` (double accumulation, high-precision reference values)
3. **Initialize the ACL environment**: aclInit + aclrtSetDevice
4. **Create descriptors**: `aclsparseCreateSpVec` + `aclsparseCreateDnVec`
5. **Execute SpVV**: `aclsparseSpvv`, and read back the result after synchronization
6. **Result verification**: compare with the golden; the FP32 tolerance is 1e-3 relative, and the FP16 tolerance is 1e-2 relative

- **Test coverage**

| Test group            | Number of test cases | Description                                         |
| ----------------- | :----: | -------------------------------------------- |
| Correctness (table driven)  |  10×2  | tiny/zero/sparse/small/medium/large × FP32+FP16 |
| benchmark         | 10×2  | scalar fallback + small/medium/large sizes × FP32+FP16     |
| Random fuzz         | 100×2 | random nnz∈[0,yLen], yLen∈[256,2M] × FP32+FP16 |

- **Error handling**: when the `CHECK_ACL` / `CHECK_ACL_SPARSE` macros detect an error, they print the reason and `return false`, without continuing execution.
- **dtype filtering**: the test binary supports the optional parameter `./spvv_test [fp32|fp16|all]` (default `all`), which can separately verify a specific dtype path, facilitating isolation of FP32/FP16-specific issues.

### Accuracy verification method

- **FP32**: relative error `|npu - golden| < 1e-3 * max(1, |golden|)`
- **FP16**: relative error `|npu - golden| < 1e-2 * max(1, |golden|)` (FP16 input, FP32 product accumulation)
- The golden accumulates with `double`, eliminating the accumulated error of the reference value itself with large nnz

## Compilation and running

Run in the ops-sparse repository root directory:

### Configure environment variables

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### Sample execution

```bash
bash build.sh --ops=spvv --run
```

The execution result is as follows, indicating that the accuracy comparison succeeded:

```txt
=== FP32 SpVV [large-1M]: nnz=100000, yLen=1000000 ===
  FP32 [large-1M] nnz=100000 yLen=1000000: golden=-47.697754 npu=-47.697735 diff=1.91e-05 → PASS
...
========================================
Total: 22 passed, 0 failed
========================================
```

### Performance reference (ascend910b3, 48 cores, FP32, nnz=100K)

| yLen | Latency (min) | Throughput (Mnnz/s) |
|------|-----------|---------------|
| 1M   | ~0.07 ms  | ~1400         |
| 10M  | ~0.11 ms  | ~900          |

> The latency is the minimum of 20 benchmark iterations (including the host-side `aclrtMemsetAsync` overhead); the avg is about 20-40% higher.

## Interface description

### aclsparseSpvv

**Function prototype**:

```cpp
aclsparseStatus_t aclsparseSpvv(
    aclsparseHandle_t handle,
    aclsparseOperation_t op,
    aclsparseConstSpVecDescr_t x,
    aclsparseConstDnVecDescr_t y,
    void *result,
    aclDataType computeType);
```

**Parameter description**:

| Parameter        | Direction | Description                                                       |
| ----------- | :--: | ---------------------------------------------------------- |
| handle      |  IN  | aclsparse handle                                             |
| op          |  IN  | Operation type (only `ACL_SPARSE_OP_NON_TRANSPOSE`)              |
| x           |  IN  | Sparse vector descriptor (indices in ascending unique order, range [0,yLen-1])      |
| y           |  IN  | Dense vector descriptor                                             |
| result      | OUT | Device pointer, 1 float (FP32, independent of valueType)        |
| computeType |  IN  | Accumulation/output type (only `ACL_FLOAT`)                           |

**Returns**:

| Return value                                  | Description                                        |
| --------------------------------------- | ------------------------------------------- |
| `ACL_SPARSE_STATUS_SUCCESS`           | Success                                        |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is null                                 |
| `ACL_SPARSE_STATUS_INVALID_VALUE`     | x/y/result is null, or the x/y valueTypes are inconsistent    |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED`     | op/computeType/idxType/idxBase/valueType is not supported |

> **Note**: The ascending uniqueness and value range `[0, yLen-1]` of the indices are **not validated** and are guaranteed by the caller; out-of-bounds causes an out-of-bounds read of y, an undefined result, or a crash.

### aclsparseCreateSpVec / aclsparseCreateConstSpVec / aclsparseDestroySpVec

The creation/destruction of the sparse vector descriptor is implemented uniformly by `sparse/common/aclsparse_descr.cpp`. For details, see `include/cann_ops_sparse.h`.
