# sparseLtMatmulPlan Class Interfaces

## Interface overview

The sparseLtMatmulPlan class interfaces are used to create and destroy the preparation objects before matmul computation: algSelection (algorithm selection) and plan (execution plan).

algSelection selects the algorithm mode used by this matmul operation before computation execution and binds it to the matmul descriptor involved in the operation; plan records the complete execution preparation information, binds the matmul descriptor and algSelection together, and is directly used by the subsequent matmul execution interfaces. This class of interfaces only creates and destroys these two types of objects, performs no numerical computation, and the actual computation is completed by the subsequent matmul computation interfaces.

It includes the following interfaces:

| Interface | Function summary |
|--------|---------|
| aclsparseLtMatmulAlgSelectionInit | Initializes algSelection |
| aclsparseLtMatmulAlgSelectionDestroy | Destroys algSelection |
| aclsparseLtMatmulPlanInit | Initializes plan |
| aclsparseLtMatmulPlanDestroy | Destroys plan |

**Destruction order note**: both plan and algSelection hold references to the matmul descriptor, and destroying them does not destroy the referenced matmul descriptor. After use, destroy plan first, then algSelection, and then the matmul descriptor. If the order is reversed, the algSelection reference saved in plan will point to freed memory, creating a risk of illegal access.

## Interface description

### aclsparseLtMatmulAlgSelectionInit

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Initializes an algSelection object, which binds the matmul descriptor and the algorithm mode together for use when the subsequent plan is created.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulAlgSelectionInit(
    const aclsparseLtHandle_t*             handle,
    aclsparseLtMatmulAlgSelection_t*       algSelection,
    const aclsparseLtMatmulDescriptor_t*   matmulDescr,
    aclsparseLtMatmulAlg_t                 alg)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| handle | Input | const aclsparseLtHandle_t* | aclsparseLt library handle | Host |
| algSelection | Input/Output | aclsparseLtMatmulAlgSelection_t* | Initialized algSelection object | Host |
| matmulDescr | Input | const aclsparseLtMatmulDescriptor_t* | matmul descriptor | Host |
| alg | Input | aclsparseLtMatmulAlg_t | Algorithm mode | Host |

#### Constraints

- handle must not be nullptr.
- algSelection must not be nullptr, and *algSelection must be nullptr before the call, to prevent overwriting an existing algSelection.
- matmulDescr must not be nullptr and must be initialized (created by aclsparseLtMatmulDescriptorInit).
- For the values supported by alg, see the [Supported algorithm modes](#supported-algorithm-modes) section; a value outside the table returns ACL_SPARSE_STATUS_INVALID_VALUE.

### aclsparseLtMatmulAlgSelectionDestroy

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Destroys the algSelection object, releases its memory, and sets *algSelection to nullptr.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulAlgSelectionDestroy(aclsparseLtMatmulAlgSelection_t* algSelection)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| algSelection | Input/Output | aclsparseLtMatmulAlgSelection_t* | Pointer to the algSelection object to destroy; after successful destruction, *algSelection is set to nullptr | Host |

#### Constraints

- If the algSelection pointer itself is nullptr, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR is returned.
- If *algSelection is nullptr, the call is treated as a no-op and ACL_SPARSE_STATUS_SUCCESS is returned.
- This interface does not destroy the matmul descriptor referenced by it.

### aclsparseLtMatmulPlanInit

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Initializes a plan object, which binds the matmul descriptor and algSelection together to form a complete plan that the subsequent matmul execution interfaces can use.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulPlanInit(
    const aclsparseLtHandle_t*             handle,
    aclsparseLtMatmulPlan_t*               plan,
    const aclsparseLtMatmulDescriptor_t*   matmulDescr,
    const aclsparseLtMatmulAlgSelection_t* algSelection)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| handle | Input | const aclsparseLtHandle_t* | aclsparseLt library handle | Host |
| plan | Input/Output | aclsparseLtMatmulPlan_t* | Initialized plan object | Host |
| matmulDescr | Input | const aclsparseLtMatmulDescriptor_t* | matmul descriptor | Host |
| algSelection | Input | const aclsparseLtMatmulAlgSelection_t* | algSelection object | Host |

#### Constraints

- handle must not be nullptr.
- plan must not be nullptr, and *plan must be nullptr before the call, to prevent overwriting an existing plan.
- matmulDescr must not be nullptr and must be initialized (created by aclsparseLtMatmulDescriptorInit).
- algSelection must not be nullptr and must be initialized (created by aclsparseLtMatmulAlgSelectionInit).
- The matmulDescr passed in must be the same as the matmulDescr bound inside algSelection (that is, the matmulDescr passed in when algSelection was created); otherwise, ACL_SPARSE_STATUS_INVALID_VALUE is returned.

### aclsparseLtMatmulPlanDestroy

#### Product support

- Ascend 950PR&950DT products: supported
- Atlas A3 products: not supported
- Atlas A2 products: not supported

#### Function description

Destroys the plan object, releases its memory, and sets *plan to nullptr.

#### Function prototype

```cpp
aclsparseStatus_t aclsparseLtMatmulPlanDestroy(aclsparseLtMatmulPlan_t* plan)
```

#### Parameter description

| Parameter | Input/Output | Parameter type | Description | Memory location |
|--------|----------|---------|------|---------|
| plan | Input/Output | aclsparseLtMatmulPlan_t* | Pointer to the plan object to destroy; after successful destruction, *plan is set to nullptr | Host |

#### Constraints

- If the plan pointer itself is nullptr, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR is returned.
- If *plan is nullptr, the call is treated as a no-op and ACL_SPARSE_STATUS_SUCCESS is returned.
- This interface does not destroy the matmul descriptor and algSelection referenced by it.

## Supported algorithm modes

| Algorithm | Enumeration name | Description |
|------|------|------|
| DEFAULT | ACL_SPARSE_LT_MATMUL_ALG_DEFAULT | Default algorithm |

## Returns

| Return value | Meaning |
|--------|------|
| ACL_SPARSE_STATUS_SUCCESS | The operation completes successfully. |
| ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR | The library handle passed in is nullptr, or the object pointer passed in to a destroy interface itself is nullptr. |
| ACL_SPARSE_STATUS_INVALID_VALUE | Parameter validation fails: the output pointer is nullptr or is already non-null before the call (to prevent overwriting), the referenced object passed in is nullptr or not initialized, the algorithm mode is invalid, or algSelection does not match matmulDescr. |
| ACL_SPARSE_STATUS_ALLOC_FAILED | Memory allocation fails. |

## Invocation example

The following is the sample code for reference only. For details about the compilation and execution procedure, refer to [Compilation and Running Sample](../../docs/en/develop/compile_and_run_example.md).

> The combination of `ACL_SPARSE_COMPUTE_16F` and the FP16 matrix in the example is valid usage (computeType↔valueType binding: 16F↔FP16 only; 32F↔FP32/FP16/BF16; 32I↔INT8; a mismatch returns NOT_SUPPORTED. For the binding rules, see [matmul_descriptor/README_en.md](../matmul_descriptor/README_en.md)). This implementation executes 16F with FP32 accumulation, with precision identical to the 32F path.

```cpp
#include "cann_ops_sparseLt.h"
#include "acl/acl.h"
#include <cstdio>

int main()
{
    // 0. Initialize the ACL runtime
    aclError aclRet = aclInit(nullptr);
    if (aclRet != ACL_SUCCESS) {
        printf("aclInit failed: %d\n", aclRet);
        return -1;
    }
    aclRet = aclrtSetDevice(0);
    if (aclRet != ACL_SUCCESS) {
        printf("aclrtSetDevice failed: %d\n", aclRet);
        aclFinalize();
        return -1;
    }

    // 1. Create the library handle
    aclsparseLtHandle_t handle = nullptr;
    aclsparseStatus_t st = aclsparseLtInit(&handle);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        printf("aclsparseLtInit failed: %d\n", st);
        return -1;
    }

    // 2. Initialize matrix descriptors (continuing the prerequisite work of aclsparseLtMatmulDescriptorInit)
    //    A is structured sparse (structured, FP16), B/C/D are dense (dense, FP16), column-major
    aclsparseLtMatDescriptor_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    const int64_t rows = 32, cols = 32, ld = 32;
    const uint32_t alignment = 16;

    st = aclsparseLtStructuredDescriptorInit(
        &handle, &matA, rows, cols, ld, alignment,
        ACL_FLOAT16, ACL_SPARSE_ORDER_COL, ACL_SPARSE_LT_SPARSITY_50_PERCENT);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matA failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matB, cols, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_COL);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matB failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matC, rows, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_COL);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matC failed: %d\n", st); return -1; }

    st = aclsparseLtDenseDescriptorInit(&handle, &matD, rows, rows, ld, alignment, ACL_FLOAT16, ACL_SPARSE_ORDER_COL);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matD failed: %d\n", st); return -1; }

    // 3. Assemble the matmul descriptor
    aclsparseLtMatmulDescriptor_t matmulDescr = nullptr;
    st = aclsparseLtMatmulDescriptorInit(
        &handle, &matmulDescr,
        ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
        &matA, &matB, &matC, &matD, ACL_SPARSE_COMPUTE_16F);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("matmulDescr failed: %d\n", st); return -1; }

    // 4. Initialize algSelection: bind the matmul descriptor and the algorithm mode together
    aclsparseLtMatmulAlgSelection_t algSelection = nullptr;
    st = aclsparseLtMatmulAlgSelectionInit(
        &handle, &algSelection, &matmulDescr, ACL_SPARSE_LT_MATMUL_ALG_DEFAULT);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("algSelection failed: %d\n", st); return -1; }

    // 5. Initialize plan: bind the matmul descriptor and algSelection together
    aclsparseLtMatmulPlan_t plan = nullptr;
    st = aclsparseLtMatmulPlanInit(&handle, &plan, &matmulDescr, &algSelection);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { printf("plan failed: %d\n", st); return -1; }

    // 6. Destroy (order: plan first, then algSelection, then the matmul descriptor, then the mat descriptors, and finally the library handle)
    aclsparseLtMatmulPlanDestroy(&plan);
    aclsparseLtMatmulAlgSelectionDestroy(&algSelection);
    aclsparseLtMatmulDescriptorDestroy(&matmulDescr);
    aclsparseLtMatDescriptorDestroy(&matD);
    aclsparseLtMatDescriptorDestroy(&matC);
    aclsparseLtMatDescriptorDestroy(&matB);
    aclsparseLtMatDescriptorDestroy(&matA);
    aclsparseLtDestroy(&handle);

    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

A successful interface call returns 0 with no output.
