# Descriptor Creation and Attribute Interface Tests

The Create/Get/Set contract of descriptors follows the existing test suites. When you add creation-time validation or attribute behavior, supplement direct interface assertions in the corresponding suite in the following table: verify the creation result on the success path, and verify the return code and output state on the failure path.

| Interface | Responsible suite | Existing direct regressions |
| --- | --- | --- |
| `aclsparseCreateCoo` / `aclsparseCreateConstCoo` | [coo_get](coo_get/arch35/coo_get_test.cpp) | Creation and Get roundtrip, I32/I64 indexes, const variants, null output handle, negative dimensions, invalid `idxBase` / `valueType` |
| `aclsparseCreateCsc` / `aclsparseCreateConstCsc` | [csc_get](csc_get/arch35/csc_get_test.cpp) | Creation and Get roundtrip, const variants, null output handle, negative dimensions, invalid index type, invalid `idxBase` / `valueType` |
| `aclsparseCreateBlockedEll` | [blockedell_get](blockedell_get/arch35/blockedell_get_test.cpp) | Creation and Get roundtrip, I64 indexes, null pointer with zero capacity, null output handle, negative dimensions, block size and capacity checks |
| `aclsparseCreateSlicedEll` / `aclsparseCreateConstSlicedEll` | [create_sliced_ell](create_sliced_ell/README_en.md) | Metadata roundtrip, delayed binding, const variants, null output handle, negative shape and capacity parameters, invalid index type, invalid `idxBase` / `valueType` |
| `aclsparseSpMatSetAttribute` / `aclsparseSpMatGetAttribute` | [spmat_get_attribute](spmat_get_attribute/README_en.md) | Default attributes, Set/Get roundtrip, attribute isolation and overwrite, keeping the old value after rejecting an invalid value, null pointers, size and alignment checks |

`coo_get`, `csc_get`, and `create_sliced_ell` each contain two creation-time enumeration regressions, which call the creation interface directly with `idxBase=99` or `valueType=999` and assert that `ACL_SPARSE_STATUS_INVALID_VALUE` is returned and the output handle stays null. These six regressions pass the out-of-range enumeration values through the shared [C ABI wrapper](spmat_descr_common/raw_enum_api.c), avoiding constructing out-of-range enumerations in C++ in the tests themselves.

The preceding interfaces operate on Host descriptors, and the test fixture still initializes the ACL environment. With the CANN environment of Ascend 950PR/950DT, build and run the corresponding suites from the repository root:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=coo_get,csc_get,blockedell_get,create_sliced_ell,spmat_get_attribute --run
```

When you check only the six creation-time enumeration regressions, use the following GTest filters for the corresponding built programs:

| Program | `--gtest_filter` |
| --- | --- |
| `coo_get_test` | `CooGetExceptionTest.CreateCooInvalidIndexBase:CooGetExceptionTest.CreateCooInvalidValueType` |
| `csc_get_test` | `CscGetExceptionTest.CreateCscInvalidIndexBase:CscGetExceptionTest.CreateCscInvalidValueType` |
| `create_sliced_ell_test` | `CreateSlicedEllExceptionTest.InvalidIndexBase:CreateSlicedEllExceptionTest.InvalidValueType` |

When you run the test programs directly, put the directory of the `libops_sparse.so` built this time at the front of `LD_LIBRARY_PATH`, to prevent the installed library with the same name in the environment from being loaded first.
