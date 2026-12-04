# aclsparseLtMatmulAlgSetAttribute

## Product support

| Product | Supported |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

> On the Ascend 950PR&950DT products, aclsparseLtMatmulAlgSetAttribute depends on CANN asc-devkit >= 9.1.0 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). If the version is lower, compilation and execution skip this operator.

## Function Description

- **Operator function**: You use aclsparseLtMatmulAlgSetAttribute to set the configuration attributes of the Matmul algorithm selection descriptor (`aclsparseLtMatmulAlgSelection_t`) before `aclsparseLtMatmulPlanInit`, including the algorithm configuration ID (`algConfigId`), the splitK split factor (`splitK`), and the number of search iterations (`searchIterations`). These attributes affect the cube tiling strategy and workspace layout computed by the subsequent PlanInit. The companion interface `aclsparseLtMatmulAlgGetAttribute` queries the current attribute values. Both interfaces perform pure Host-side metadata operations and start no kernel. This operator corresponds to `cusparseLtMatmulAlgSetAttribute` / `cusparseLtMatmulAlgGetAttribute` in cuSPARSELt.
- **Target platform**: <term>Ascend 950PR&950DT products</term> (arch35 / DAV_3510).
- **Programming model**: Host-side attribute read and write, which directly operates on the fields of the `aclsparseLtMatmulAlgSelection` structure. It does not involve Device memory access and does not consume NPU computing resources.

### Working Principle

The attribute setting occurs in the "algorithm selection" stage of the aclsparseLt invocation chain, after Matmul descriptor initialization and before plan initialization:

```
aclsparseLtMatmulAlgSelectionInit  (*default algConfigId=0, splitK=1, searchIterations=5*)
        ↓
aclsparseLtMatmulAlgSetAttribute   (*overrides the default values*)
        ↓
aclsparseLtMatmulPlanInit          (*reads algConfigId/splitK to compute tiling*)
```

The effects of the attributes on Matmul execution are as follows:

| Attribute | Effect |
|------|------|
| `algConfigId` | Determines baseM/baseN/baseK of cube tiling. Different configurations deliver different performance for different matrix shapes, and PlanInit selects tiling parameters accordingly |
| `splitK` | splitK=1 uses the fused path (L0C→UB→GM, no temp buffer); splitK>1 uses the two-stage path (each Cube segment writes temp → epilogue reduces and writes D), and the workspace needs a temp area of splitK×m×n×4 bytes |
| `searchIterations` | Currently the value is stored only and does not participate in execution (reserved for future automatic search) |
| `splitKMode` | Participates in the effectiveSplitK computation: in ONE_KERNEL mode, effectiveSplitK=1 (fused path, no temp buffer); in TWO_KERNELS mode, effectiveSplitK=splitK (two-stage path, with a temp buffer) |
| `splitKBuffers` | Currently the value is stored only and does not participate in execution (reserved) |

> PlanInit freezes the tiling and workspace metadata into the plan. Attribute modifications after PlanInit do not take effect, and you need to reinitialize the plan.

## Operator Execution Interfaces

### aclsparseLtMatmulAlgSetAttribute

Sets algorithm selection attributes.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulAlgSetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtMatmulAlgSelection_t* algSelection,
    aclsparseLtMatmulAlgAttribute_t attr,
    const void* attrValue,
    size_t attrValueSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle; host memory |
| algSelection | Input | aclsparseLtMatmulAlgSelection_t* | Algorithm selection descriptor, created by `aclsparseLtMatmulAlgSelectionInit`; host memory |
| attr | Input | aclsparseLtMatmulAlgAttribute_t | Attribute enumeration to set; host memory |
| attrValue | Input | const void* | Pointer to the attribute value, which points to an int32_t value; host memory |
| attrValueSize | Input | size_t | Size of the attrValue buffer (bytes); must be sizeof(int32_t); host memory |

#### Settable attributes

| Attribute enumeration | Value type | Value range | Description |
|----------|--------|---------|------|
| `ACLSPARSELT_MATMUL_ALG_CONFIG_ID` | int32_t | 0 / 1 | Algorithm configuration ID, which affects cube tiling (baseM/baseN/baseK). Set it before PlanInit |
| `ACLSPARSELT_MATMUL_SPLIT_K` | int32_t | [1, K] | splitK split factor. Set it before PlanInit |
| `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` | int32_t | > 0 | Number of search iterations (5 by default), which is consumed live by the `aclsparseLtMatmulSearch` search entry |
| `ACLSPARSELT_MATMUL_SPLIT_K_MODE` | int32_t | 0 / 1 | splitK mode (ONE_KERNEL / TWO_KERNELS), which participates in the effectiveSplitK computation: in ONE_KERNEL mode, effectiveSplitK=1 (fused path); in TWO_KERNELS mode, effectiveSplitK=splitK (two-stage path) |
| `ACLSPARSELT_MATMUL_SPLIT_K_BUFFERS` | int32_t | [0, splitK-1] | Number of splitK buffers; currently the value is stored only and does not participate in execution |
| `ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID` | — | Read-only | Cannot be set; returns `ACL_SPARSE_STATUS_NOT_SUPPORTED` |

#### Constraints

- handle must not be nullptr and *handle must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- algSelection must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- attrValue must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- attrValueSize must match the size of the attribute value type (int32_t is 4 bytes). Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- `ACLSPARSELT_MATMUL_ALG_CONFIG_ID` only accepts 0 or 1. Other values return `ACL_SPARSE_STATUS_INVALID_VALUE`.
- `ACLSPARSELT_MATMUL_SPLIT_K` must be ≥ 1. If algSelection is bound to matmulDesc and K > 0, splitK must be ≤ K. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` must be > 0. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- `ACLSPARSELT_MATMUL_SPLIT_K_BUFFERS` must be in the range [0, splitK-1]. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- `ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID` is a read-only attribute and returns `ACL_SPARSE_STATUS_NOT_SUPPORTED` when set.
- **Attribute setting timing**: You must call the interface before `aclsparseLtMatmulPlanInit`. PlanInit reads algConfigId and splitK to compute tiling. Attribute modifications after PlanInit do not take effect (you need to reinitialize the plan).

### aclsparseLtMatmulAlgGetAttribute

Queries the current values of algorithm selection attributes.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulAlgGetAttribute(
    aclsparseLtConstHandle_t handle,
    aclsparseLtConstMatmulAlgSelection_t* algSelection,
    aclsparseLtMatmulAlgAttribute_t attr,
    void* attrValue,
    size_t attrValueSize);
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description |
|--------|----------|---------|------|
| handle | Input | aclsparseLtConstHandle_t | const pointer to the aclsparseLt library handle; host memory |
| algSelection | Input | aclsparseLtConstMatmulAlgSelection_t* | Algorithm selection descriptor; host memory |
| attr | Input | aclsparseLtMatmulAlgAttribute_t | Attribute enumeration to query; host memory |
| attrValue | Output | void* | Output buffer of the attribute value; must be of the int32_t type; host memory |
| attrValueSize | Input | size_t | Size of the attrValue buffer (bytes); must be sizeof(int32_t); host memory |

#### Queryable attributes

| Attribute enumeration | Return value | Description |
|----------|--------|------|
| `ACLSPARSELT_MATMUL_ALG_CONFIG_ID` | int32_t (0 / 1) | Current algorithm configuration ID |
| `ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID` | int32_t (2) | Total number of algorithm configurations (algConfigId 0 and 1 give 2 in total) |
| `ACLSPARSELT_MATMUL_SPLIT_K` | int32_t | Current splitK split factor |
| `ACLSPARSELT_MATMUL_SEARCH_ITERATIONS` | int32_t | Current number of search iterations (5 by default) |
| `ACLSPARSELT_MATMUL_SPLIT_K_MODE` | int32_t | Current splitK mode |
| `ACLSPARSELT_MATMUL_SPLIT_K_BUFFERS` | int32_t | Current number of splitK buffers |

#### Constraints

- handle must not be nullptr and *handle must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` is returned.
- algSelection must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- attrValue must not be nullptr. Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- attrValueSize must be sizeof(int32_t). Otherwise, `ACL_SPARSE_STATUS_INVALID_VALUE` is returned.
- An unsupported attr enumeration value returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`.

### Return codes

| Return code | Description |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | The operation succeeds |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle is nullptr or *handle is nullptr |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | algSelection/attrValue is nullptr, *algSelection is nullptr (destroyed), attrValueSize does not match, or algConfigId/splitK/searchIterations/splitKBuffers has an invalid value |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | Setting a read-only attribute (ALG_CONFIG_MAX_ID) or an unsupported attr enumeration value |

## Invocation example

The following is the sample code for reference only. For details about the compilation and execution procedure, refer to [Compilation and Running Sample](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates setting `algConfigId=1` and `splitK=2` through `aclsparseLtMatmulAlgSetAttribute`, reading the values back through `aclsparseLtMatmulAlgGetAttribute` for verification, and finally executing the complete prune + structured sparse matrix multiplication flow. It computes `D = 1.0 * A_pruned * B + 0.0 * C`, where A is m×k (FP32, row-major), B is k×n, C/D are m×n, and splitK=2 splits the K dimension into 2 segments computed in parallel.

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

// Helper: allocate Device memory and copy Host data
static void* AllocAndCopyDevice(const void *hostPtr, size_t sizeBytes)
{
    void *dPtr = nullptr;
    aclrtMalloc(&dPtr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (hostPtr != nullptr && sizeBytes > 0) {
        aclrtMemcpy(dPtr, sizeBytes, hostPtr, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    return dPtr;
}

int aclsparseLtAlgSetAttributeTest()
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
    //    k must be a multiple of 2 (FP32 pruning groups in 2); splitK=2 must be ≤ k
    int64_t m = 64, k = 64, n = 128;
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
    void *dD = nullptr;
    aclrtMalloc(&dD, static_cast<size_t>(m) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    void *dAPruned = nullptr;
    aclrtMalloc(&dAPruned, static_cast<size_t>(m) * k * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    // 4. Create matrix descriptors
    aclsparseLtMatDescriptor_t matA = nullptr;
    aclsparseLtMatDescriptor_t matB = nullptr, matC = nullptr, matD = nullptr;
    aclsparseLtStructuredDescriptorInit(
        &handle, &matA, m, k, k, 16, ACL_FLOAT,
        ACL_SPARSE_ORDER_ROW, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    aclsparseLtDenseDescriptorInit(&handle, &matB, k, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matC, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    aclsparseLtDenseDescriptorInit(&handle, &matD, m, n, n, 16, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

    // 5. Create the Matmul descriptor (opA=N, opB=N, FP32 accumulation)
    aclsparseLtMatmulDescriptor_t matmulDesc = nullptr;
    ret = aclsparseLtMatmulDescriptorInit(
        &handle, &matmulDesc,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_32F);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("MatmulDescriptorInit failed: %d\n", ret); return ret);

    // 6. Create the algorithm selection descriptor (default algConfigId=0, splitK=1, searchIterations=5)
    aclsparseLtMatmulAlgSelection_t algSel = nullptr;
    ret = aclsparseLtMatmulAlgSelectionInit(&handle, &algSel, &matmulDesc, ACL_SPARSE_LT_MATMUL_ALG_DEFAULT);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSelectionInit failed: %d\n", ret); return ret);

    // 7. ★ Core interface: set algConfigId=1 and splitK=2
    int32_t algConfigId = 1;
    int32_t splitK = 2;
    ret = aclsparseLtMatmulAlgSetAttribute(&handle, &algSel, ACLSPARSELT_MATMUL_ALG_CONFIG_ID,
                                           &algConfigId, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSetAttribute(ALG_CONFIG_ID) failed: %d\n", ret); return ret);
    ret = aclsparseLtMatmulAlgSetAttribute(&handle, &algSel, ACLSPARSELT_MATMUL_SPLIT_K,
                                           &splitK, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgSetAttribute(SPLIT_K) failed: %d\n", ret); return ret);

    // 8. ★ Read back through AlgGetAttribute to verify that the settings take effect
    aclsparseLtConstMatmulAlgSelection_t constAlgSel = algSel;
    int32_t getAlgConfigId = -1;
    int32_t getSplitK = -1;
    ret = aclsparseLtMatmulAlgGetAttribute(&handle, &constAlgSel, ACLSPARSELT_MATMUL_ALG_CONFIG_ID,
                                           &getAlgConfigId, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgGetAttribute(ALG_CONFIG_ID) failed: %d\n", ret); return ret);
    ret = aclsparseLtMatmulAlgGetAttribute(&handle, &constAlgSel, ACLSPARSELT_MATMUL_SPLIT_K,
                                           &getSplitK, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgGetAttribute(SPLIT_K) failed: %d\n", ret); return ret);
    LOG_PRINT("algConfigId: set=%d, get=%d\n", algConfigId, getAlgConfigId);
    LOG_PRINT("splitK: set=%d, get=%d\n", splitK, getSplitK);

    //    Query ALG_CONFIG_MAX_ID (read-only, returns 2, indicating 2 configurations in total: algConfigId 0 and 1)
    int32_t maxId = 0;
    ret = aclsparseLtMatmulAlgGetAttribute(&handle, &constAlgSel, ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID,
                                           &maxId, sizeof(int32_t));
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("AlgGetAttribute(MAX_ID) failed: %d\n", ret); return ret);
    LOG_PRINT("ALG_CONFIG_MAX_ID = %d\n", maxId);

    // 9. Create the execution plan (PlanInit reads algConfigId=1 and splitK=2 to compute tiling)
    aclsparseLtMatmulPlan_t plan = nullptr;
    ret = aclsparseLtMatmulPlanInit(&handle, &plan, &matmulDesc, &algSel);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("PlanInit failed: %d\n", ret); return ret);

    // 10. Query and allocate the workspace size (includes the temp area when splitK>1)
    aclsparseLtConstMatmulPlan_t constPlan = plan;
    size_t workspaceSize = 0;
    ret = aclsparseLtMatmulGetWorkspace(&handle, &constPlan, &workspaceSize);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);
    LOG_PRINT("workspaceSize = %zu bytes (splitK=2 includes temp buffer)\n", workspaceSize);
    void *dWorkspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&dWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 11. Prune: dA -> dAPruned
    aclsparseLtConstMatmulDescriptor_t constMatmulDesc = matmulDesc;
    ret = aclsparseLtSpMMAPrune(
        &handle, &constMatmulDesc, dA, dAPruned, ACLSPARSELT_PRUNE_SPMMA_STRIP, stream);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("SpMMAPrune failed: %d\n", ret); return ret);

    // 12. Execute Matmul: D = alpha * A_pruned * B + beta * C
    //     When splitK=2, the Cube splits the K dimension into 2 parallel segments, and the epilogue reduces the sums and writes D
    ret = aclsparseLtMatmul(
        &handle, &constPlan,
        &alpha,
        dAPruned, dB,
        &beta, dC, dD,
        dWorkspace, &stream, 1);
    CHECK_RET(ret == ACL_SPARSE_STATUS_SUCCESS, LOG_PRINT("Matmul failed: %d\n", ret); return ret);

    // 13. Synchronize and wait for completion (the caller is responsible for synchronization; the operator does not synchronize internally)
    aclrtSynchronizeStream(stream);

    // 14. Copy the result back to the Host
    std::vector<float> hD(static_cast<size_t>(m) * n, 0.0f);
    aclrtMemcpy(hD.data(), static_cast<size_t>(m) * n * sizeof(float),
                dD, static_cast<size_t>(m) * n * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    LOG_PRINT("matmul done: D[0]=%.4f, D[%zu]=%.4f\n", hD[0], hD.size() - 1, hD.back());

    // 15. Clean up resources (destroy in reverse dependency order: plan -> algSel -> matmulDesc -> mat -> handle)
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
    return aclsparseLtAlgSetAttributeTest();
}
```

> splitK=1 usage: change splitK to 1 in the preceding example. PlanInit then uses the fused path (L0C→UB→GM), the workspace contains no temp area, and the size decreases accordingly.

> Attribute query usage: You can call AlgGetAttribute at any time (before or after PlanInit). It returns the current value stored in the algSelection structure. The `ALG_CONFIG_MAX_ID` query always returns 2 (algConfigId 0 and 1 give 2 configurations in total).

## Constraints and limitations

- **Attribute setting timing**: You must call `aclsparseLtMatmulAlgSetAttribute` before `aclsparseLtMatmulPlanInit`. PlanInit reads algConfigId and splitK to compute tiling and freezes the results into the plan. Attribute modifications after PlanInit do not take effect, and you need to reinitialize the plan.
- **algConfigId value**: Only 0 or 1 is supported. Different configurations correspond to different cube tilings (baseM/baseN/baseK) and deliver different performance for different matrix shapes. The `ACLSPARSELT_MATMUL_ALG_CONFIG_MAX_ID` query returns 2 (2 configurations in total).
- **splitK value**: The value must be in the range [1, K]. splitK=1 uses the fused path (no temp buffer); splitK>1 uses the two-stage path (each Cube segment writes temp → epilogue reduces and writes D), and the temp area size is splitK×m×n×4 bytes.
- **searchIterations**: The default value is 5 (set by AlgSelectionInit). Currently the value is stored only and does not participate in execution; it is reserved for the future automatic search function.
- **splitKMode**: splitK mode (0=ONE_KERNEL, 1=TWO_KERNELS). It participates in the effectiveSplitK computation: in ONE_KERNEL mode, effectiveSplitK=1 (fused path, no temp buffer); in TWO_KERNELS mode, effectiveSplitK=splitK (two-stage path, with a temp buffer).
- **splitKBuffers**: Number of splitK buffers; value range [0, splitK-1]. Currently the value is stored only and does not participate in execution; it is reserved to align with the API completeness of cuSPARSELt.
- **ALG_CONFIG_MAX_ID read-only**: You cannot set this attribute through AlgSetAttribute; an attempt returns `ACL_SPARSE_STATUS_NOT_SUPPORTED`. You can only query it through AlgGetAttribute, and the query returns 2.
- **attrValueSize match**: For all int32_t attributes, attrValueSize must be sizeof(int32_t) (4 bytes). A mismatch returns `ACL_SPARSE_STATUS_INVALID_VALUE`.
- **Dependency**: algSelection must be created by `aclsparseLtMatmulAlgSelectionInit` and bound to a valid matmulDesc. The splitK upper bound check (≤ K) depends on the K value in the matmulDesc bound to algSelection.
- **Version dependency**: CANN asc-devkit >= 9.1.0 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`) is required. In environments with lower versions, compilation and execution skip this operator.

## References

- Corresponding interfaces: cuSPARSELt [cusparseLtMatmulAlgSetAttribute](https://docs.nvidia.com/cuda/cusparselt/index.html#cusparseltmatmulalgsetattribute) / [cusparseLtMatmulAlgGetAttribute](https://docs.nvidia.com/cuda/cusparselt/index.html#cusparseltmatmulalggetattribute).
- Companion operators: [aclsparseLtMatmul](../matmul/README_en.md) (consumes algSelection attributes to execute structured sparse matrix multiplication), [aclsparseLtSpMMAPrune](../prune/README_en.md) (pruning, produces the sparse-side input A_pruned of Matmul).
