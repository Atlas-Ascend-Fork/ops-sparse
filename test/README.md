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
