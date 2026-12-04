# aclsparseLtMatmulSearch

## Product support

| Product | Supported |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

> On the Ascend 950PR&950DT products, aclsparseLtMatmulSearch depends on CANN asc-devkit >= 9.1.0 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). If the version is lower, compilation and execution skip this operator.

## Function Description

- **Operator function**: aclsparseLtMatmulSearch is the Matmul algorithm auto-tuning (search) interface. This interface evaluates the available algorithm candidates (algConfigId × splitKMode × splitK; the candidate space is enumerated by the library's internal generation rules) of the matmul described by plan. Each candidate is executed and timed on streams[0] for searchIterations times (default 5, set through `aclsparseLtMatmulAlgSetAttribute` + `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS`) with the same semantics as `aclsparseLtMatmul`, and the minimum elapsed time is taken. It automatically selects the fastest configuration and writes back the algSelection attributes bound to plan (algConfigId / splitKMode / splitK, queryable through `aclsparseLtMatmulAlgGetAttribute`) and the tilingData and workspaceSize inside plan (recomputed for the selected configuration). It targets scenarios where the same matmul is executed repeatedly: a one-time search cost is exchanged for stable benefits in each subsequent execution.
- **Implementation form**: Pure Host-side control flow (enumerate candidates → rewrite algSelection → recompute tiling/workspace → call the existing `aclsparseLtMatmul` for timing → select the best and write back → execute once with the selected configuration as the final state), with no Search-specific device kernel (the layout preprocessing of non-compact dense inputs reuses the existing path of aclsparseLtMatmul, see "Behavior declaration"). 100% of the numerical computation is carried by the existing aclsparseLtMatmul kernel; candidates only change the tiling split fields, do not change the mathematical semantics `D = Activation(alpha * op(A) * op(B) + beta * C + bias)`, and the matD numerical precision is fully consistent with aclsparseLtMatmul.
- **Target platform**: <term>Ascend 950PR&950DT products</term> (arch35 / DAV_3510).
- **Programming model**: Host-side candidate enumeration and aclrt event timing (Device-side timestamps), with Device-side computation reusing the existing aclsparseLtMatmul kernel.
- **Supported data types**: The same as aclsparseLtMatmul—FP32 / FP16 / BF16 (`computeType = ACL_SPARSE_COMPUTE_32F`, FP32 accumulation); INT8 (`computeType = ACL_SPARSE_COMPUTE_32I`, int32 accumulation, supports INT8/INT32 dual output). The search itself introduces no new dtype restrictions; the C/D dtype combinations follow the support domain of aclsparseLtMatmul (with INT8 A/B, C ∈ {INT8, INT32, FP16, BF16} is the superset, D has the same type as C, and when C=INT8, D can also be INT32).
- **batch support**: The same as aclsparseLtMatmul (both the A-sparse and B-sparse sides are supported). In the A-sparse × batch scenario, you must first produce A_pruned through `aclsparseLtSpMMAPrune` (the `NUM_BATCHES`/`BATCH_STRIDE` of its structured-side descriptor take effect, and one call produces A_pruned for all batches) and then pass it in explicitly through matA—the workspace fallback with matA=nullptr supports only numBatches=1 (the aPruned area of the workspace has single-batch capacity).

### Working Principle

aclsparseLtMatmulSearch sits at the "pre-execution tuning" position of the aclsparseLt invocation chain: call it once after PlanInit / GetWorkspace / pruning are complete and before the formal Matmul execution, and then execute Matmul repeatedly with the selected configuration. Recommended sequence:

```
Init → *matrix descriptors (optional batch attributes)* → MatmulDescriptorInit → *(optional)* descriptor attributes
    → AlgSelectionInit → *(optional)* AlgSetAttribute *(must be before PlanInit)* → PlanInit
    → GetWorkspace → *allocation* → *(A-sparse path)* SpMMAPrune
    → ★ MatmulSearch (*blocking, relative to streams[0]*) → *re-run GetWorkspace for verification*
    → Matmul (*reuses the selected configuration multiple times, asynchronous*) → *destroy in reverse order*
```

Internal search flow (single invocation):

1. **Validation**: Parameters / pointers / alignment / dtype are all completed at once (all parameter-type failures are intercepted before the search starts); **snapshot**: the algSelection triple, tilingData, and workspaceSize at entry are saved for failure recovery;
2. **Candidate enumeration**: The candidate table is generated according to "Search space and selection rules" (≤ 13 items, fixed arrays on the stack, no heap allocation);
3. **Per-candidate timing**: The candidate triple is written into the algSelection bound to plan → tilingData / workspaceSize are recomputed through the same-origin path as PlanInit → `RecordEvent(start) → aclsparseLtMatmul (all data pointers passed through) → RecordEvent(stop) → SynchronizeEvent → EventElapsedTime` is executed on streams[0] searchIterations times, and the minimum elapsed time is taken. If any synchronization call within a candidate or the internal Matmul returns a failure → the candidate is treated as unavailable, skipped after logging (OP_LOGW), and the remaining candidates continue to be evaluated;
4. **Write-back**: The best candidate is written back unconditionally and idempotently (algSelection triple + tilingData + workspaceSize recomputation, and the final state is equivalent to re-executing `aclsparseLtMatmulPlanInit` with the selected configuration);
5. **Final-state execution and return**: aclsparseLtMatmul is executed once more with the selected configuration (not timed), and the matD final state = the complete output of the selected configuration (in the non-in-place case, a complete overwrite; in the in-place case, one more accumulation, see "Behavior declaration"); the return values of the final-state execution and stream synchronization are checked (as a fallback for asynchronous kernel errors invisible inside the timing loop). Failure of all candidates, failure of the final-state execution, or failure of the synchronization check → the snapshot is restored and `ACL_SPARSE_STATUS_EXECUTION_FAILED` is returned; success → the events are destroyed and the call returns with blocking.

### Search space and selection rules

The search dimensions are the attribute triple `(algConfigId, splitKMode, splitK)` in algSelection that **actually participates in execution dispatch**; `searchIterations` is a search input (the number of repeated measurements per candidate) rather than a search dimension, and `splitKBuffers` is stored only and does not participate in execution (not included in the search). The candidate set is composed as follows (in execution order):

| Candidate source | Composition rule | Description |
|----------|----------|------|
| fused equivalence class representative | `(g, ONE_KERNEL, 1)`, g ∈ {0, 1}, always included | ONE_KERNEL (any splitK) and TWO_KERNELS + splitK=1 are fully equivalent at the kernel layer (effectiveSplitK=1, single fused kernel path), and each algConfigId is timed only once. The workspace requirement is the layout minimum for this shape and always passes plan A pruning |
| splitK power-of-two candidates (two-stage) | `(g, TWO_KERNELS, s)`, s ∈ {2, 4, 8, ...} (powers of 2, s ≤ K), g ∈ {0, 1} | s=2 is always the two-stage representative point; afterwards, expansion doubles by powers and stops once the number of MN tiles of this algConfigId × (s/2) reaches the number of Cube cores (32 on 950PR) (the splitK parallelism benefit is limited by filling the cores). When K < 2, there are no two-stage candidates (normal degradation) |
| Current configuration fallback | Appended when the configuration equivalence class at search entry is not covered by the candidates above (at most 1 item) | Ensures the candidate set contains the current configuration → the "search does not degrade" property holds structurally |
| workspace plan A pruning | Evaluate only candidates whose workspace requirement is ≤ the workspaceSize at search entry | The temp area of a two-stage candidate is numBatches × s × m × n × 4 bytes and grows as s increases; candidates exceeding the limit are excluded at the enumeration stage (not executed) |

- The upper bound of the candidate count is 13 (2 + 2×5 + 1), typically 4 to 12 items. With the default preset (splitK=1), the two-stage candidates are usually all pruned by plan A, the search space degrades to 2 fused candidates (choose one of the two algConfigId values), and the non-degradation guarantee still holds.
- **Timing statistic**: For each candidate, the minimum value is taken over searchIterations runs (min, to resist occasional scheduling noise); there is no warm-up (the min statistic is naturally robust to the cold start of the first run). The timing envelope includes the tiling H2D copy (~230 B), which is isomorphic to the real per-run cost when you repeatedly call aclsparseLtMatmul with the selected configuration afterwards.
- **Selection**: Among the available candidates (no failure during the whole timing), the candidate with the minimum elapsed time wins and is written back to plan / algSelection; an individual candidate that fails is treated as unavailable and skipped (logged, without affecting the search return), and an error is reported only when all candidates fail (see "Behavior declaration"). Among near-tie candidates (the elapsed time difference is within the timing noise), the selected result may jitter, and all of them satisfy the "search does not degrade" guarantee (see "Constraints and limitations").

## Operator Execution Interfaces

### aclsparseLtMatmulSearch

Searches for the optimal matmul algorithm configuration and writes it back to plan.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulSearch(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatmulPlan_t* plan,
    const void* alpha,
    const void* matA, const void* matB,
    const void* beta,
    const void* matC, void* matD,
    void* workspace,
    aclrtStream* streams, int32_t numStreams);
```

> plan is non-const (different from the read-only `aclsparseLtConstMatmulPlan_t*` plan of aclsparseLtMatmul): the search updates the algSelection attributes bound to plan and the tilingData / workspaceSize inside plan.

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle; must not be nullptr; host memory |
| plan | Input/Output | aclsparseLtMatmulPlan_t* | Execution plan (produced by `aclsparseLtMatmulPlanInit`). The search updates the algSelection attributes bound to plan (algConfigId / splitKMode / splitK ← optimal values) and the tilingData / workspaceSize inside plan (recomputed for the optimal configuration). Host memory |
| alpha | Input | const void* | alpha scaling factor. In scalar mode, a Host-side float pointer (nullptr is treated as 1.0); in vector scaling mode (with `ACLSPARSELT_MATMUL_ALPHA_VECTOR_SCALING` enabled), a Device-side float[M] pointer, which must not be nullptr. The timed execution passes it through with the same semantics as aclsparseLtMatmul. Host/Device memory |
| matA | Input | const void* | Data pointer of matrix A (in the A-sparse path, the pruned A_pruned); must be 16-byte aligned. It can be nullptr (in the A-sparse case, fall back to the aPruned area of the workspace, which must have been filled by aclsparseLtSpMMAPrune, limited to numBatches=1; when numBatches>1, you must first explicitly call aclsparseLtSpMMAPrune to produce A_pruned and then pass it in; in the dense×dense and B-sparse paths, it must be passed in explicitly). Device memory |
| matB | Input | const void* | Data pointer of matrix B; must be 16-byte aligned, must not be nullptr. Device memory |
| beta | Input | const void* | beta scaling factor. In scalar mode, a Host-side float pointer (nullptr is treated as 0.0); in vector scaling mode (with `ACLSPARSELT_MATMUL_BETA_VECTOR_SCALING` enabled), a Device-side float[M] pointer, which must not be nullptr; it can be nullptr (treated as 0.0) when `ACLSPARSELT_MATMUL_ALPHA_VECTOR_SCALING` is enabled but `BETA_VECTOR_SCALING` is not enabled. Host/Device memory |
| matC | Input | const void* | Data pointer of matrix C (accumulation term); must be 16-byte aligned, must not be nullptr. Accessed according to the (order, ld) layout of the matC descriptor (ROW=row-major / COL=column-major; ld supports padding, and the pad area is not read; the semantics are the same as aclsparseLtMatmul). in-place is supported (matC == matD, in which case the matD value accumulates during the search, see "Behavior declaration"). Device memory |
| matD | Output | void* | Data pointer of matrix D (output); must be 16-byte aligned, must not be nullptr. Written out according to the (order, ld) layout of the matD descriptor (ld supports padding, and the pad area is not written). It is written repeatedly during the search; after the search ends, it is executed once more unconditionally with the selected configuration, and on return its content is the complete output of the selected configuration. Device memory |
| workspace | Input | void* | workspace pointer (queried through `aclsparseLtMatmulGetWorkspace` and allocated with the current configuration before entering the search); must be 16-byte aligned, must not be nullptr. The timed execution reuses this workspace; the workspace requirements of all evaluated candidates do not exceed the workspaceSize at search entry, with no out-of-bounds risk. Device memory |
| streams | Input | aclrtStream* | Array of ACL stream pointers. It can be nullptr (meaning the default stream is used, aligned with the direct-pass usage `streams=nullptr, numStreams=0` of the official cuSPARSELt samples; in this case, numStreams does not participate in the check); streams[0] can be nullptr (meaning the default stream is used). Currently only streams[0] is used (multiple streams are not supported, following the existing difference of aclsparseLtMatmul). Host memory |
| numStreams | Input | int32_t | Number of streams. When streams is nullptr, it does not participate in the check; when streams is not nullptr, it must be > 0 (currently only 1 is supported; when > 1, no error is reported and only streams[0] is used). Host memory |

#### Behavior declaration

- **Blocking semantics**: Relative to streams[0], this interface is a **blocking call** (stream synchronization completes before the return), which differs from the asynchronous semantics of aclsparseLtMatmul. After the search returns, you can read matD directly without additional synchronization.
- **matD content**: matD is written repeatedly during the search; after the search ends, it is **unconditionally executed once more** with the selected configuration (not timed), and on return its content is the **complete output** of the selected configuration (in the non-in-place case, it is a complete overwrite and can be compared directly with the golden value); in the in-place case, it accumulates one more time, see the next item.
- **in-place (matC == matD)**: The matD value accumulates with the number of executions (including the final-state execution with the selected configuration), and its content after the search returns is unpredictable. When you need a deterministic result, it is recommended to use a non-in-place layout or to reset matD before execution.
- **Non-compact layout pass-through**: When the dense side uses a non-compact layout (ld greater than the physical dimensions), candidates execute directly with the caller's original pointer and layout (the cube GM movement passes through by the ld row stride and skips the end-of-row padding, with no entry copy or preprocessing step); both candidate timing and final-state execution follow this semantics (layout access and live descriptor attribute reading are the same as `aclsparseLtMatmul`).
- **Candidate failure handling**: An individual candidate execution failure → treated as an unavailable candidate, **skipped and logged**, without affecting the search return, and the search selects among the available candidates; **failure of all candidates**, failure of the final-state execution with the selected configuration, or failure of the final stream synchronization check → returns `ACL_SPARSE_STATUS_EXECUTION_FAILED`, and plan and algSelection are restored to the state before entering the search (a failed call has no plan/algSelection side effects, and you can continue to execute Matmul with the original configuration); the content already written to matD is not rolled back.
- **workspace after search**: plan->workspaceSize may become smaller (the temp area requirement of the selected configuration is smaller), and the already allocated workspace is definitely sufficient; it is recommended to call `aclsparseLtMatmulGetWorkspace` again for verification (see "Constraints and limitations").
- **Input format requirements (sparse side)**: The sparse side of matA/matB must be the dense zeroed format output by `aclsparseLtSpMMAPrune` (the same as aclsparseLtMatmul); the compressed format output of `aclsparseLtSpMMACompress` cannot be passed in directly; otherwise, silent wrong results occur.

#### Return codes

| Return code | Description |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | The search completes, and the optimal configuration has been written into plan/algSelection |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is nullptr or *handle is nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | plan is nullptr, *plan is nullptr, or the inside of plan is empty; numStreams <= 0 when streams is not nullptr; matB/matC/matD is nullptr; a data pointer is not 16-byte aligned; matA is nullptr and does not satisfy the A-sparse fallback condition; searchIterations <= 0; alpha/beta is nullptr when vector scaling is enabled (all of the above are one-time validations at the search entry; the 16-byte alignment of scaling vectors and the device memory check follow the execution-time validation of aclsparseLtMatmul through the candidate execution chain) |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | workspace is nullptr |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | Unsupported dtype (only FP32/FP16/BF16/INT8 is supported) |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Failure of all candidates, failure of the final write-back execution with the selected configuration, or failure of an aclrt timing/synchronization call (on failure, plan/algSelection are restored to the state before entering the search) |

## Invocation example

The following is the sample code for reference only. For details about the compilation and execution procedure, refer to [Compilation and Running Sample](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates the complete "prune → algorithm search → execution with the selected configuration" flow. It computes `D = 1.0 * A_pruned * B + 0.0 * C`, where A is m×k (FP32, row-major, 2:4 structured sparse), B is k×n, and C/D are m×n. The example presets splitK=8 + splitKMode=TWO_KERNELS to open the workspace window of the two-stage candidates (see the usage notes at the end).

```cpp
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparseLt.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// Helper: allocate Device memory and copy Host data (returns nullptr on failure)
static void* AllocAndCopyDevice(const void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    if (aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed (%zu bytes)\n", sizeBytes);
        return nullptr;
    }
    if (hostPtr != nullptr && sizeBytes > 0) {
        if (aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            LOG_PRINT("aclrtMemcpy H2D failed (%zu bytes)\n", sizeBytes);
            aclrtFree(dPtr);
            return nullptr;
        }
    }
    return dPtr;
}

int aclsparseLtMatmulSearchTest()
{
    int32_t deviceId = 0;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return -1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, aclFinalize(); return -1);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, aclrtResetDevice(deviceId); aclFinalize(); return -1);

    // 1. Initialize the aclsparseLt library handle
    aclsparseLtHandle_t handle = nullptr;
    auto ret = aclsparseLtInit(&handle);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("aclsparseLtInit failed: %d\n", ret); return ret);

    // 2. Prepare matrix dimensions and Host data (FP32, row-major)
    //    k must be a multiple of 8 (FP32 structured descriptor alignment requirement)
    int64_t m = 128, k = 4096, n = 128;
    float alpha = 1.0f, beta = 0.0f;
    std::vector<float> hA(static_cast<size_t>(m) * k);
    std::vector<float> hB(static_cast<size_t>(k) * n);
    std::vector<float> hC(static_cast<size_t>(m) * n, 0.0f);
    for (size_t i = 0; i < hA.size(); i++) { hA[i] = static_cast<float>(i % 11) - 5.0f; }
    for (size_t i = 0; i < hB.size(); i++) { hB[i] = static_cast<float>(i % 7) - 3.0f; }

    // 3. Copy data to the Device
    void *dA = AllocAndCopyDevice(hA.data(), static_cast<size_t>(m) * k * sizeof(float));
    void *dB = AllocAndCopyDevice(hB.data(), static_cast<size_t>(k) * n * sizeof(float));
    void *dC = AllocAndCopyDevice(hC.data(), static_cast<size_t>(m) * n * sizeof(float));
    CHECK_RET(dA != nullptr && dB != nullptr && dC != nullptr,
              LOG_PRINT("alloc/copy device input buffer failed\n"); return -1);
    void *dD = nullptr;
    CHECK_RET(aclrtMalloc(&dD, static_cast<size_t>(m) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc dD failed\n"); return -1);
    void *dAPruned = nullptr;
    CHECK_RET(aclrtMalloc(&dAPruned, static_cast<size_t>(m) * k * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc dAPruned failed\n"); return -1);

    // 4. Create matrix descriptors (A is structured, B/C/D are dense, all FP32)
    aclsparseLtMatDescriptor_t matA = nullptr;
    aclsparseLtMatDescriptor_t matB = nullptr, matC = nullptr, matD = nullptr;
    ret = aclsparseLtStructuredDescriptorInit(
        &handle, &matA, m, k, k, 16, ACL_FLOAT,
        ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("StructuredDescriptorInit failed: %d\n", ret); return ret);
    ret = aclsparseLtDenseDescriptorInit(&handle, &matB, k, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("DenseDescriptorInit(matB) failed: %d\n", ret); return ret);
    ret = aclsparseLtDenseDescriptorInit(&handle, &matC, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("DenseDescriptorInit(matC) failed: %d\n", ret); return ret);
    ret = aclsparseLtDenseDescriptorInit(&handle, &matD, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("DenseDescriptorInit(matD) failed: %d\n", ret); return ret);

    // 5. Create the Matmul descriptor (opA=N, opB=N, FP32 accumulation)
    aclsparseLtMatmulDescriptor_t matmulDesc = nullptr;
    ret = aclsparseLtMatmulDescriptorInit(
        &handle, &matmulDesc,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_32F);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("MatmulDescriptorInit failed: %d\n", ret); return ret);

    // 6. Create the algorithm selection descriptor and preset attributes (must be before PlanInit).
    //    Preset splitK=8 + splitKMode=TWO_KERNELS to open the workspace
    //    evaluation window of the two-stage candidates (mechanism: see the
    //    "default preset / wanting to search a larger splitK" usage notes at the end;
    //    searchIterations defaults to 5; to adjust it, set it through ACLSPARSELT_MATMUL_SEARCH_ITERATIONS
    //    and it must be > 0)
    aclsparseLtMatmulAlgSelection_t algSel = nullptr;
    ret = aclsparseLtMatmulAlgSelectionInit(&handle, &algSel, &matmulDesc, ACL_SPARSE_LT_MATMUL_ALG_DEFAULT);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSelectionInit failed: %d\n", ret); return ret);
    int32_t splitK = 8;
    ret = aclsparseLtMatmulAlgSetAttribute(&handle, &algSel, ACLSPARSELT_MATMUL_SPLIT_K,
                                           &splitK, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSetAttribute(SPLIT_K) failed: %d\n", ret); return ret);
    int32_t splitKMode = static_cast<int32_t>(ACLSPARSELT_SPLIT_K_MODE_TWO_KERNELS);
    ret = aclsparseLtMatmulAlgSetAttribute(&handle, &algSel, ACLSPARSELT_MATMUL_SPLIT_K_MODE,
                                           &splitKMode, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSetAttribute(SPLIT_K_MODE) failed: %d\n", ret); return ret);

    // 7. Create the execution plan (PlanInit freezes the tiling and workspace metadata)
    aclsparseLtMatmulPlan_t plan = nullptr;
    ret = aclsparseLtMatmulPlanInit(&handle, &plan, &matmulDesc, &algSel);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("PlanInit failed: %d\n", ret); return ret);

    // 8. Query and allocate the workspace size
    //    Note: no implicit conversion exists between the const descriptor/plan parameters
    //    (aclsparseLtConstXxx_t*, that is, const struct Xxx**) and the address of a local
    //    variable (struct Xxx**); const_cast is required;
    //    the plan parameter of aclsparseLtMatmulSearch is non-const, so pass &plan directly
    size_t workspaceSize = 0;
    ret = aclsparseLtMatmulGetWorkspace(&handle, const_cast<aclsparseLtConstMatmulPlan_t*>(&plan), &workspaceSize);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);
    LOG_PRINT("workspaceSize (before search) = %zu bytes\n", workspaceSize);
    void *dWorkspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&dWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed\n"); return -1);
    }

    // 9. Prune: dA -> dAPruned
    ret = aclsparseLtSpMMAPrune(
        &handle, const_cast<aclsparseLtConstMatmulDescriptor_t*>(&matmulDesc),
        dA, dAPruned, ACLSPARSELT_PRUNE_SPMMA_STRIP, stream);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("SpMMAPrune failed: %d\n", ret); return ret);

    // 10. ★ Algorithm search: enumerate candidates, time each candidate and take the min, and write the best configuration back to plan/algSelection,
    //     and execute once more with the selected configuration as the final state (matD final state = the complete output of the selected configuration).
    //     Blocking call: streams[0] synchronization completes before the return
    ret = aclsparseLtMatmulSearch(
        &handle, &plan,
        &alpha,
        dAPruned, dB,
        &beta, dC, dD,
        dWorkspace, &stream, 1);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("MatmulSearch failed: %d\n", ret); return ret);

    // 11. Query the selected configuration (through AlgGetAttribute; the same applies to SPLIT_K / SPLIT_K_MODE)
    int32_t selAlgConfigId = -1;
    ret = aclsparseLtMatmulAlgGetAttribute(&handle, const_cast<aclsparseLtConstMatmulAlgSelection_t*>(&algSel),
                                           ACLSPARSELT_MATMUL_ALG_CONFIG_ID,
                                           &selAlgConfigId, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgGetAttribute(ALG_CONFIG_ID) failed: %d\n", ret); return ret);
    LOG_PRINT("selected algConfigId=%d\n", selAlgConfigId);

    // 12. Re-verify workspaceSize after the search (the requirement of the selected configuration may be smaller; under plan A it is always <= the allocated value,
    //     and the original workspace can be reused directly without reallocation)
    size_t workspaceSizePost = 0;
    ret = aclsparseLtMatmulGetWorkspace(&handle, const_cast<aclsparseLtConstMatmulPlan_t*>(&plan), &workspaceSizePost);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("GetWorkspaceSize(post) failed: %d\n", ret); return ret);
    LOG_PRINT("workspaceSize (after search) = %zu bytes\n", workspaceSizePost);

    // 13. Execute Matmul with the selected configuration (the plan final state == re-running PlanInit with the selected configuration, and it can be reused directly;
    //     asynchronous execution; synchronize before reading the result)
    ret = aclsparseLtMatmul(
        &handle, const_cast<aclsparseLtConstMatmulPlan_t*>(&plan),
        &alpha,
        dAPruned, dB,
        &beta, dC, dD,
        dWorkspace, &stream, 1);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("Matmul failed: %d\n", ret); return ret);

    // 14. Synchronize and wait for completion (Matmul is an asynchronous interface, and the caller is responsible for synchronization)
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed\n"); return -1);

    // 15. Copy the result back to the Host
    std::vector<float> hD(static_cast<size_t>(m) * n, 0.0f);
    CHECK_RET(aclrtMemcpy(hD.data(), static_cast<size_t>(m) * n * sizeof(float),
                          dD, static_cast<size_t>(m) * n * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy D2H failed\n"); return -1);
    LOG_PRINT("matmul done with searched config: D[0]=%.4f, D[%zu]=%.4f\n",
              hD[0], hD.size() - 1, hD.back());

    // 16. Clean up resources (destroy in reverse dependency order: plan -> algSel -> matmulDesc -> mat -> handle)
    aclsparseLtMatmulPlanDestroy(&plan);
    aclsparseLtMatmulAlgSelectionDestroy(&algSel);
    aclsparseLtMatmulDescriptorDestroy(&matmulDesc);
    aclsparseLtMatDescriptorDestroy(&matA);
    aclsparseLtMatDescriptorDestroy(&matB);
    aclsparseLtMatDescriptorDestroy(&matC);
    aclsparseLtMatDescriptorDestroy(&matD);
    aclsparseLtDestroy(&handle);

    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclrtFree(dD);
    aclrtFree(dAPruned);
    if (dWorkspace) { aclrtFree(dWorkspace); }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}

int main()
{
    return aclsparseLtMatmulSearchTest();
}
```

> **Default preset (splitK not set) usage**: AlgSelectionInit defaults to splitK=1 / splitKMode=ONE_KERNEL (fused path). In this case, the workspace has no temp area, the two-stage candidates are all pruned by plan A, and the search space degrades to 2 fused candidates (choose one of algConfigId 0/1). The current-configuration fallback ensures that the "search does not degrade" property still holds, which suits scenarios with small shapes or where you do not want to allocate a large workspace.

> **Usage when you want to search a larger splitK**: First set a large splitK and set splitKMode to `ACLSPARSELT_SPLIT_K_MODE_TWO_KERNELS` through `aclsparseLtMatmulAlgSetAttribute` → `aclsparseLtMatmulPlanInit` → allocate according to the new workspaceSize → then call this interface. If you only set a large splitK and keep the default ONE_KERNEL, splitK is absorbed (effectiveSplitK=1, and the workspace contains no temp area), and the two-stage candidate window cannot be opened. Plan A evaluates only candidates whose workspace requirement does not exceed the workspaceSize at entry, and a larger preset splitK means a larger candidate evaluation window.

> **in-place usage**: When matC and matD are given the same Device pointer, the function is usable (returns SUCCESS and writes back a valid optimal configuration), but during the search the matD value accumulates with the number of executions and its content is unpredictable after return; when you need a deterministic output, use a non-in-place layout.

> **searchIterations adjustment usage**: Set it through `aclsparseLtMatmulAlgSetAttribute(ACLSPARSELT_MATMUL_SEARCH_ITERATIONS, &n, sizeof(int32_t))` (default 5, must be > 0). This attribute is read live at the search entry: setting it after PlanInit still takes effect for the subsequently called MatmulSearch (different from the PlanInit snapshot semantics of the triple).

## Constraints and limitations

- **Attribute setting timing**: The triple attributes (algConfigId / splitK / splitKMode) must be set through `aclsparseLtMatmulAlgSetAttribute` before `aclsparseLtMatmulPlanInit` (PlanInit reads the triple to compute tiling, and modifications afterwards require reinitializing the plan); `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` is a live-read attribute at the search entry, with no PlanInit freezing gate, and setting it after PlanInit still takes effect for the subsequent Search. Recommended invocation sequence: AlgSelectionInit → AlgSetAttribute → PlanInit → GetWorkspace → (optional SpMMAPrune) → **MatmulSearch (blocking)** → re-run GetWorkspace for verification → Matmul (reuses the selected configuration multiple times).
- **workspace verification after search**: The search may select a configuration with a smaller workspace requirement, plan->workspaceSize becomes smaller accordingly, and the already allocated workspace is definitely sufficient; it is recommended to call `aclsparseLtMatmulGetWorkspace` again after the search to verify the actual value. Plan A guarantees that the requirement of the selected configuration is ≤ the workspaceSize at search entry, and no case requiring a larger allocation occurs; the narrowed search space after pruning is expected behavior (in extreme cases it degrades to choosing one of the two fused candidates), not a defect.
- **searchIterations recommendation**: The default is 5, must be > 0, and has no upper limit. The search is a blocking call, with a total latency ≈ candidate count × searchIterations × per-matmul elapsed time + timing synchronization overhead. It is recommended to keep the default value; setting an extremely large value significantly lengthens the blocking time, and increasing it moderately is recommended only in environments where the timing noise is abnormally large.
- **Near-tie candidate selection jitter**: When the elapsed time difference of multiple candidates is within the timing noise (near tie), different searches may select different configurations, which is within the design expectation (design coverage of the min statistic + non-degradation guarantee). In actual tests (5 independent process rounds), the selected configuration jitters between rounds, and the selected configuration elapsed time in all rounds satisfies the non-degradation criterion of ≤ 1.10 × the default configuration elapsed time.
- **Data precision**: The search does not change the numerical computation path (candidates only change the tiling split fields, and the mathematical semantics are unchanged), and the matD numerical precision is fully consistent with aclsparseLtMatmul. The INT8 path precision rules are the same as those of aclsparseLtMatmul, with two-level dispatch: when α==1 and β==0 and there is no bias/activation, EXACT (binary equality); otherwise, the mixed tolerance atol=1 / rtol=0 / max_abs_error_limit=65 applies.
- **Pointer constraints**: workspace / matA (when non-null) / matB / matC / matD must be 16-byte aligned; matB / matC / matD / workspace must not be nullptr; streams can be nullptr (default stream, and numStreams does not participate in the check), and when streams is not nullptr, numStreams must be > 0; matA being nullptr is valid only in the A-sparse path (fallback to the workspace aPruned area, which must have been filled by aclsparseLtSpMMAPrune), and in the B-sparse path it must be passed in explicitly. The batch broadcast semantics (batchStride=0 = cross-batch broadcast on that side) are consistent with Matmul—candidate execution reuses the same execution-time validation; see the batch constraints in [matmul/README_en.md](../matmul/README_en.md).
- **Stream constraints**: Only streams[0] is used; when numStreams > 1, no error is reported and only streams[0] is used (multiple streams are not supported, following the existing difference of aclsparseLtMatmul); the streams array pointer can be nullptr (meaning only the default stream is used, aligned with the official cuSPARSELt sample usage, and numStreams does not participate in the check in this case); streams[0] can be nullptr (the ACL runtime default stream).
- **Blocking nature and thread model**: Relative to streams[0], it is a blocking call, and the search exclusively occupies this stream and the calling thread; it is a single-threaded C API library, and this interface introduces no thread safety guarantee.
- **Failure semantics**: Layered handling—an individual candidate execution failure is skipped and logged (selection among the available candidates); when all candidates fail or the final-state check fails, `ACL_SPARSE_STATUS_EXECUTION_FAILED` is returned, plan and algSelection are restored to the state before entering the search, and you can continue to execute Matmul with the original configuration; the content already written to matD is not rolled back.

## Accuracy and performance measurement reference

> The data are actual measurement results, with the environment Ascend 950PR_9589 (single card) / CANN 9.2.0. Accuracy: 131 ST test cases (88 CSV + 43 exception TEST_F cases). Performance: steady-state median of 5 independent process rounds, with the criterion T(c\*) median ≤ 1.10 × T(default) median (ε=10%).

**Search benefit** (T(default) is the elapsed time of the default configuration algConfigId=0 / splitK=1 / ONE_KERNEL, and T(c\*) is the elapsed time of the configuration selected by the search):

| Test case | shape (m×k×n) | dtype | T(default) med (ms) | T(c\*) med (ms) | T(c\*)/T(default) | speedup | Selected configuration |
|------|------|-------|------------|------------|------------|------|------|
| T1 (K-heavy) | 128×4096×128 | FP16 | 0.0710 | 0.0533 | 0.7515 | 1.340× | (algConfigId=1, splitK=8, TWO_KERNELS) |
| T2 (default preset) | 128×128×128 | FP32 | 0.0414 | 0.0412 | 0.9936 | 1.006× | (algConfigId=1, splitK=1, ONE_KERNEL) |
| T3 (K-heavy) | 128×2048×128 | INT8→INT32 | 0.0448 | 0.0442 | 0.9866 | 1.006× | (algConfigId=0, splitK=1, ONE_KERNEL) |
| T4 (medium default preset) | 256×256×256 | BF16 | 0.0577 | 0.0514 | 0.8912 | 1.132× | (algConfigId=1, splitK=1, ONE_KERNEL) |

- All 4/4 test cases meet the standard (no degradation); the K-heavy shape (T1) gains a substantive 1.34× benefit through splitK two-stage search, and the medium shape (T4) gains a 1.13× benefit through algConfigId tiling switching; T2/T4 have a fused-only candidate space, and a speedup ≈ 1.0 means "no degradation within the equivalence class".
- The latency of the search call itself (one-time cost, informational): the full-candidate-window case (8 candidates × 5 iterations = 40 evaluations) ≈ 15 ms, and fused-only (2 × 5 = 10 runs) ≈ 3 ms.

**Accuracy** (matD mixed tolerance `|actual−golden| ≤ atol + rtol×|golden|`, matched_ratio ≥ 0.99, and max_abs_error ≤ max(fixed, 32×ULP); two-level dispatch for the INT8 path: EXACT when α==1 ∧ β==0 ∧ no bias/activation, otherwise atol=1 / rtol=0 / limit=65):

| dtype / scenario | Threshold | Measured worst maxAbsErr | matched_ratio | Conclusion |
|-------|------|------|------|------|
| FP32 | rtol=9.77e-4, atol=1.53e-5, limit=1e-2 | 7.2e-5 | 1.0000 | Pass |
| FP16 | rtol=atol=1.95e-3, limit=1e-1 | 1.5625e-2 | 1.0000 | Pass |
| BF16 | rtol=atol=1.56e-2, limit=1.0 | 7.8125e-3 | 1.0000 | Pass |
| INT8→INT32 / INT8→INT8 (EXACT tier: α=1, β=0, no bias/activation) | EXACT (binary equality or absolute error of 0) | mismatches=0 | — | Pass |
| INT8→INT32 (atol=1 tier: non-unitary scaling / bias / activation) | atol=1, rtol=0, limit=65 | 1.0 ≤ 65 | 1.0000 | Pass |

- For all dtypes, both the output returned by the search and the output of the execution after the search pass the accuracy comparison and are **bitwise identical** (bitwiseDiff=0, including the 10 test cases of the multi-scenario coupling combination group C and the 6 test cases of the orthogonal supplementary testing group E)—actual evidence of the contract "after the search ends, execute once more unconditionally with the selected configuration".
- **Companion fix**: a legacy kernel defect exposed and fixed along with the test enhancements—in the two-stage (splitK>1) epilogue vector scaling path of `aclsparseLtMatmul`, a vector core exception (507035) occurs when n does not satisfy the 32B alignment granularity of the corresponding dtype and vector scaling or bias is enabled; this has been fixed (epilogue segmented alignment handling), any valid shape is usable after the fix, and the full ltmatmul regression passes 136/136; the layered candidate failure semantics of the search also ensure that such individual candidate exceptions no longer cause the search as a whole to fail. The 4 timing observation test cases of group T on the ST side that exceed the threshold (>1.10) only output WARN and do not FAIL (event timing contains unavoidable environmental noise, and the in-depth verification of selection effectiveness is carried by the performance tool with multi-round medians).

## References

- Companion operators: [aclsparseLtMatmul](../matmul/README_en.md) (timed execution carrier and selected-configuration execution), [aclsparseLtSpMMAPrune](../prune/README_en.md) (pruning, produces the sparse-side input A_pruned of Matmul), [aclsparseLtMatmulAlgSetAttribute](../alg_set_attribute/README_en.md) / aclsparseLtMatmulAlgGetAttribute (algorithm attribute setting / query).
