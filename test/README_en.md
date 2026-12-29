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

## HostUT coverage (#636)

Run the following entry point from the repository root. It requires Bash, Python 3, g++, CMake, Make and Ninja, with no CANN or NPU requirement. Ninja Multi-Config regressions require CMake 3.17 or newer.

```bash
bash scripts/ci/run_py_ut.sh
```

HostUT runs Python unittest and Bash suites from the manifest within one overall timeout. The default entry also collects `test/host/test_cmake_*.sh` when present. `HOST_UT_MANIFEST` restricts execution to a custom manifest. Failures return a nonzero status, as do Python suites with zero cases or entirely skipped cases. “HostUT” below means included in this entry point; check the HostUT job for the actual commit's online result. “Pending” means this entry point does not run the file. Prepare its dependencies and run it according to its directory's test instructions. Some suites require PyTorch, torch_npu, build tools or a device. Passing this entry point does not validate those suites.

| Python suite | Integration |
| --- | --- |
| `test/build/test_sdk_path.py` | Pending |
| `test/coo2csr/python/test_coo2csr_torch_extension.py` | Pending |
| `test/csr2coo/python/test_csr2coo_torch_extension.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_adapter.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_atk_collector.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_contract.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_lifecycle.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_memory.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_msprof.py` | Pending |
| `test/csrgeam2/python/test_ccsrgeam2_output_sizes.py` | Pending |
| `test/densetosparse/python/test_aten.py` | Pending |
| `test/densetosparse/python/test_coo_dense_dim_host.py` | Pending |
| `test/densetosparse/python/test_densetosparse_torch_extension.py` | Pending |
| `test/gather/python/test_gather_torch_extension.py` | Pending |
| `test/host/test_bell_steady_cache.py` | HostUT |
| `test/host/test_ci_dispatch_paths.py` | HostUT |
| `test/host/test_fp16_utils.py` | HostUT |
| `test/host/test_gather_arch22.py` | HostUT |
| `test/host/test_host_ut_runner.py` | HostUT |
| `test/host/test_verify_nonfinite.py` | HostUT |
| `test/scatter_reduce_amax_amin/test_scatter_reduce_host.py` | Pending |
| `test/scatter_reduce_amax_amin/test_scatter_reduce.py` | Pending |
| `test/scatter/test_torch_extension.py` | Pending |
| `test/sddmm/python/test_sddmm_bsr.py` | Pending |
| `test/sddmm/python/test_sddmm_cached_entry.py` | Pending |
| `test/sddmm/python/test_sddmm_torch_extension_arch22.py` | Pending |
| `test/sddmm/python/test_sddmm_torch_extension.py` | Pending |
| `test/sparse2dense/python/test_sparse2dense_torch_extension.py` | Pending |
| `test/sparse2dense/python/test_sparse2dense_torch.py` | Pending |
| `test/spgeam/test_adapter_memory.py` | Pending |
| `test/spgeam/test_adapter_scalars.py` | Pending |
| `test/spgeam/test_aten_out.py` | Pending |
| `test/spgeam/test_csr_indices.py` | Pending |
| `test/spgeam/test_spgeam_routing.py` | Pending |
| `test/spgemm/python/test_spgemm_torch_extension.py` | Pending |
| `test/spmm/python/test_op_builder_lifecycle.py` | Pending |
| `test/spmm/python/test_sparse_addmm_registry.py` | Pending |
| `test/spmm/python/test_spmm_algorithm.py` | Pending |
| `test/spmm/python/test_spmm_torch_extension.py` | Pending |
| `test/spmm/python/test_torch_extension.py` | Pending |
| `test/spmv/python/test_spmv_torch.py` | Pending |
| `test/torch_extension/python/test_matmul_autograd.py` | Pending |
| `test/torch_extension/python/test_matmul_dispatch.py` | Pending |
| `test/torch_extension/python/test_spgemm_backward.py` | Pending |
| `test/torch_extension/python/test_spmm_backward.py` | Pending |
| `test/torch_extension/python/test_wheel_checkout_space_path.py` | Pending |
| `test/torch_extension/python/test_wheel_stale_operator.py` | Pending |

Build regressions include the manifest entries `test_sparse_jit_sources.sh` and `test_eigen_discovery.sh` and, when present, automatically registered `test_cmake_sdk_paths.sh`, `test_cmake_csv_output.sh` and `test_cmake_presmoke.sh`. SDK checks combine relative library and CSR/CSC platform paths. A nonzero Python or Bash status stops subsequent suites. The overall timeout defaults to 2340 seconds and can be overridden with `UT_TIMEOUT_SECONDS`. When the temporary directory is mounted with `noexec`, the entry point creates a temporary directory in the working directory, which must be writable and allow execution of build outputs.

After adding or removing files, run this command to list all suites and the manifest difference. MISSING identifies a stale manifest entry that must be fixed.

```bash
python3 - <<'PY'
from pathlib import Path
root = Path(".")
manifest = {
    line.strip() for line in (root / "test/host_ut_manifest.txt").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
}
manifest.update(path.as_posix() for path in (root / "test/host").glob("test_cmake_*.sh"))
files = {path.as_posix() for suffix in ("test*.py", "test*.sh")
         for path in (root / "test").rglob(suffix)}
for path in sorted(files | manifest):
    status = "MISSING" if path not in files else "HostUT" if path in manifest else "MANUAL"
    print(status, path)
PY
```

## PreSmoke platforms and packages

| Job | Architecture | Package | Smoke step timeout |
|---|---|---|---|
| PreSmoke_A900 | A2 aarch64 | cann-ops-sparse-A2_linux-aarch64.run | 30 min |
| PreSmoke_A5 | A5 x86_64 | cann-ops-sparse-A5_ubuntu24_linux-x86_64.run | 30 min |
