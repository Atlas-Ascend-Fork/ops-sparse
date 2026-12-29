# 描述符创建与属性接口测试

描述符的 Create/Get/Set 契约沿用现有测试套件。增加创建期校验或属性行为时，在下表对应套件补充直接接口断言，成功路径核对创建结果，失败路径核对返回码及输出状态。

| 接口 | 责任套件 | 已有直接回归 |
| --- | --- | --- |
| `aclsparseCreateCoo` / `aclsparseCreateConstCoo` | [coo_get](coo_get/arch35/coo_get_test.cpp) | 创建与 Get 往返、I32/I64 索引、const 变体、空输出句柄、负维度、非法 `idxBase` / `valueType` |
| `aclsparseCreateCsc` / `aclsparseCreateConstCsc` | [csc_get](csc_get/arch35/csc_get_test.cpp) | 创建与 Get 往返、const 变体、空输出句柄、负维度、非法索引类型、非法 `idxBase` / `valueType` |
| `aclsparseCreateBlockedEll` | [blockedell_get](blockedell_get/arch35/blockedell_get_test.cpp) | 创建与 Get 往返、I64 索引、零容量空指针、空输出句柄、负维度、块大小与容量检查 |
| `aclsparseCreateSlicedEll` / `aclsparseCreateConstSlicedEll` | [create_sliced_ell](create_sliced_ell/README.md) | 元数据往返、延迟绑定、const 变体、空输出句柄、负形状及容量参数、非法索引类型、非法 `idxBase` / `valueType` |
| `aclsparseSpMatSetAttribute` / `aclsparseSpMatGetAttribute` | [spmat_get_attribute](spmat_get_attribute/README.md) | 默认属性、Set/Get 往返、属性隔离与覆盖写、拒绝非法值后保留旧值、空指针、大小和对齐检查 |

`coo_get`、`csc_get` 和 `create_sliced_ell` 分别包含两条创建期枚举回归，用 `idxBase=99` 或 `valueType=999` 直接调用创建接口，断言返回 `ACL_SPARSE_STATUS_INVALID_VALUE` 且输出句柄保持为空。这六条回归通过共享的 [C ABI 包装](spmat_descr_common/raw_enum_api.c) 传入越界枚举值，避免测试本身在 C++ 中构造越界枚举。

上述接口操作 Host 描述符，测试 fixture 仍会初始化 ACL 环境。使用 Ascend 950PR/950DT 的 CANN 环境，从仓库根目录构建和运行对应套件：

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=coo_get,csc_get,blockedell_get,create_sliced_ell,spmat_get_attribute --run
```

仅核对六条创建期枚举回归时，可对构建后的对应程序使用以下 GTest 过滤器：

| 程序 | `--gtest_filter` |
| --- | --- |
| `coo_get_test` | `CooGetExceptionTest.CreateCooInvalidIndexBase:CooGetExceptionTest.CreateCooInvalidValueType` |
| `csc_get_test` | `CscGetExceptionTest.CreateCscInvalidIndexBase:CscGetExceptionTest.CreateCscInvalidValueType` |
| `create_sliced_ell_test` | `CreateSlicedEllExceptionTest.InvalidIndexBase:CreateSlicedEllExceptionTest.InvalidValueType` |

直接运行测试程序时，将其本次构建的 `libops_sparse.so` 所在目录放在 `LD_LIBRARY_PATH` 首位，防止环境中同名的已安装库被优先加载。

## HostUT 接入范围（#636）

从仓库根目录运行以下入口。需要 Bash、Python 3、g++、CMake、Make 和 Ninja，无需 CANN 或 NPU。Ninja Multi-Config 回归需要 CMake 3.17 或更新版本。

```bash
bash scripts/ci/run_py_ut.sh
```

HostUT 按清单执行 Python unittest 和 Bash 套件，默认还收集 `test/host/test_cmake_*.sh`，整轮共用超时。无匹配的 CMake 脚本时可独立执行。`HOST_UT_MANIFEST` 指定自定义清单时只执行该清单。测试失败返回非零，Python 套件零用例或全部跳过也返回非零。下表中的“HostUT”表示已纳入该入口；线上执行结果以对应提交的 HostUT 任务为准。“待接入”表示本入口不会执行该文件，需按所属目录的测试说明准备依赖并手工运行。部分套件依赖 PyTorch、torch_npu、构建工具或设备，不能用本入口的通过结果代表这些套件通过。

| Python 套件 | 接入状态 |
| --- | --- |
| `test/build/test_sdk_path.py` | 待接入 |
| `test/coo2csr/python/test_coo2csr_torch_extension.py` | 待接入 |
| `test/csr2coo/python/test_csr2coo_torch_extension.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_adapter.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_atk_collector.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_contract.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_lifecycle.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_memory.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_msprof.py` | 待接入 |
| `test/csrgeam2/python/test_ccsrgeam2_output_sizes.py` | 待接入 |
| `test/densetosparse/python/test_aten.py` | 待接入 |
| `test/densetosparse/python/test_coo_dense_dim_host.py` | 待接入 |
| `test/densetosparse/python/test_densetosparse_torch_extension.py` | 待接入 |
| `test/gather/python/test_gather_torch_extension.py` | 待接入 |
| `test/host/test_bell_steady_cache.py` | HostUT |
| `test/host/test_ci_dispatch_paths.py` | HostUT |
| `test/host/test_fp16_utils.py` | HostUT |
| `test/host/test_gather_arch22.py` | HostUT |
| `test/host/test_host_ut_runner.py` | HostUT |
| `test/host/test_verify_nonfinite.py` | HostUT |
| `test/scatter_reduce_amax_amin/test_scatter_reduce_host.py` | 待接入 |
| `test/scatter_reduce_amax_amin/test_scatter_reduce.py` | 待接入 |
| `test/scatter/test_torch_extension.py` | 待接入 |
| `test/sddmm/python/test_sddmm_bsr.py` | 待接入 |
| `test/sddmm/python/test_sddmm_cached_entry.py` | 待接入 |
| `test/sddmm/python/test_sddmm_torch_extension_arch22.py` | 待接入 |
| `test/sddmm/python/test_sddmm_torch_extension.py` | 待接入 |
| `test/sparse2dense/python/test_sparse2dense_torch_extension.py` | 待接入 |
| `test/sparse2dense/python/test_sparse2dense_torch.py` | 待接入 |
| `test/spgeam/test_adapter_memory.py` | 待接入 |
| `test/spgeam/test_adapter_scalars.py` | 待接入 |
| `test/spgeam/test_aten_out.py` | 待接入 |
| `test/spgeam/test_csr_indices.py` | 待接入 |
| `test/spgeam/test_spgeam_routing.py` | 待接入 |
| `test/spgemm/python/test_spgemm_torch_extension.py` | 待接入 |
| `test/spmm/python/test_op_builder_lifecycle.py` | 待接入 |
| `test/spmm/python/test_sparse_addmm_registry.py` | 待接入 |
| `test/spmm/python/test_spmm_algorithm.py` | 待接入 |
| `test/spmm/python/test_spmm_torch_extension.py` | 待接入 |
| `test/spmm/python/test_torch_extension.py` | 待接入 |
| `test/spmv/python/test_spmv_torch.py` | 待接入 |
| `test/torch_extension/python/test_matmul_autograd.py` | 待接入 |
| `test/torch_extension/python/test_matmul_dispatch.py` | 待接入 |
| `test/torch_extension/python/test_spgemm_backward.py` | 待接入 |
| `test/torch_extension/python/test_spmm_backward.py` | 待接入 |
| `test/torch_extension/python/test_wheel_checkout_space_path.py` | 待接入 |
| `test/torch_extension/python/test_wheel_stale_operator.py` | 待接入 |

构建回归包括清单中的 `test_sparse_jit_sources.sh` 和 `test_eigen_discovery.sh`，以及存在时自动注册的 `test_cmake_sdk_paths.sh`、`test_cmake_csv_output.sh` 和 `test_cmake_presmoke.sh`。SDK 路径测试合并相对库目录与 CSR/CSC 平台路径场景。Python 或 Bash 套件非零退出时均停止后续套件。整轮默认超时为 2340 秒，可通过 `UT_TIMEOUT_SECONDS` 覆盖。临时目录挂载为 `noexec` 时，入口会在工作目录创建临时目录，因此工作目录必须可写且允许执行构建产物。

增删文件后，用以下命令重新列出全部套件与清单差集。MISSING 表示清单包含失效路径，应先修复清单。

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

## PreSmoke 平台与制品

| 任务 | 架构 | 安装包 | 冒烟步骤时限 |
|---|---|---|---|
| PreSmoke_A900 | A2 aarch64 | cann-ops-sparse-A2_linux-aarch64.run | 30 min |
| PreSmoke_A5 | A5 x86_64 | cann-ops-sparse-A5_ubuntu24_linux-x86_64.run | 30 min |
