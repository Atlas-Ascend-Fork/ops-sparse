# SparseToDense Torch Extension 测试

## 测试说明

本目录验证 SparseToDense 通过统一 `torch_extension` 注册的 `aten::_to_dense`
（CSR/CSC/COO → `Tensor.to_dense()`）。算子接口与规格见
[SparseToDense 算子说明](../../../sparse/sparse2dense/README.md) 与
[Torch Extension 接口说明](../../../torch_extension/cann_ops_sparse/docs/zh/sparse2dense.md)。

## 前置环境

在已安装 CANN、匹配的 PyTorch / `torch_npu` 的 Ascend 设备上执行前，先配置环境：

```bash
source /usr/local/Ascend/cann/set_env.sh
# 或：source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

以下环境设置用于下方示例：

| 变量 | 含义 | 未设置时的行为 |
| --- | --- | --- |
| `SOC` | `build.sh --soc` 的目标芯片 | 示例命令选择 `ascend950` |
| `OPS_SPARSE_LIB_DIR` | 优先查找 `libops_sparse.so` 的目录 | 在 CANN 安装目录下查找 |
| `TORCH_EXTENSIONS_DIR` | JIT 扩展缓存目录 | 使用 PyTorch 默认目录 |

[JIT 构建器](../../../torch_extension/cann_ops_sparse/op_builder/builder.py) 先检查 `OPS_SPARSE_LIB_DIR`。未设置或该目录不含目标库时，依次检查 CANN 根目录下的 `lib64` 和 `<arch>-linux/lib64`。如需验证本地构建，请保留下方对 `build_out/lib64` 的显式设置；构建器不会自动搜索这个目录。

## 运行

在仓库根目录执行以下构建和测试步骤：

```bash
CMAKE_BUILD_TYPE=Release bash build.sh --ops=sparse2dense --soc="${SOC:-ascend950}"
python3 -m pip install -r torch_extension/requirements.txt
bash build.sh --torch_extension --ops=sparse2dense
python3 -m pip install --force-reinstall --no-deps build_out/cann_ops_sparse-*.whl
export OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64
export TORCH_EXTENSIONS_DIR=$PWD/.torch_extensions
python3 -m pytest -q test/sparse2dense/python/test_sparse2dense_torch_extension.py -v
```
