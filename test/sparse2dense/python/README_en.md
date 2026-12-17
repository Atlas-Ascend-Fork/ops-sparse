# SparseToDense Torch Extension Test

## Test description

This directory verifies `aten::_to_dense` registered by SparseToDense through the unified `torch_extension`
(CSR/CSC/COO → `Tensor.to_dense()`). For the operator interface and specifications, see
[SparseToDense operator description](../../../sparse/sparse2dense/README_en.md) and
[Torch Extension interface description](../../../torch_extension/cann_ops_sparse/docs/en/sparse2dense.md).

## Prerequisites

Before running on an Ascend device with CANN and matching PyTorch / `torch_npu` installed, configure the environment first:

```bash
source /usr/local/Ascend/cann/set_env.sh
# Or: source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

Environment settings for the example below:

| Variable | Meaning | When unset |
| --- | --- | --- |
| `SOC` | Target for `build.sh --soc` | The example selects `ascend950` |
| `OPS_SPARSE_LIB_DIR` | First directory searched for `libops_sparse.so` | Search the CANN installation |
| `TORCH_EXTENSIONS_DIR` | JIT extension cache directory | Use the PyTorch default |

The [JIT builder](../../../torch_extension/cann_ops_sparse/op_builder/builder.py) checks `OPS_SPARSE_LIB_DIR` first. If it is unset or lacks the library, the builder checks `lib64` and then `<arch>-linux/lib64` under the CANN root. To test the local build, keep the explicit `build_out/lib64` setting below. The builder does not search that directory automatically.

## Run

Run the following build and test steps in the repository root directory:

```bash
CMAKE_BUILD_TYPE=Release bash build.sh --ops=sparse2dense --soc="${SOC:-ascend950}"
python3 -m pip install -r torch_extension/requirements.txt
bash build.sh --torch_extension --ops=sparse2dense
python3 -m pip install --force-reinstall --no-deps build_out/cann_ops_sparse-*.whl
export OPS_SPARSE_LIB_DIR=$PWD/build_out/lib64
export TORCH_EXTENSIONS_DIR=$PWD/.torch_extensions
python3 -m pytest -q test/sparse2dense/python/test_sparse2dense_torch_extension.py -v
```
