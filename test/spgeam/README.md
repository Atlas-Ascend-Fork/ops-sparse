# SpGEAM 测试

## 测试说明

SpGEAM 测试覆盖 `aclsparseSpGEAM*` 三阶段 C API、FP32/COMPLEX64 值类型、INT32/INT64 索引类型、0/1 索引基址、零系数 NaN/Inf 隔离、空矩阵边界、描述符生命周期与异常校验，并通过 CPU 单元测试及 NPU PyTorch 端到端测试验证 `torch_extension` 注册、多算子 wheel 路由、零标量窄化与句柄复用。算子接口、支持规格和调用流程见 [SpGEAM 算子说明](../../sparse/spgeam/README.md)。

## 目录结构

```text
test/spgeam/
├── CMakeLists.txt
├── README.md
├── README_en.md
├── arch35/
│   └── spgeam_test.cpp          # C++ 功能、边界与异常测试
├── test_adapter_memory.py       # NPU C-API 桥峰值内存生命周期测试
├── test_adapter_scalars.py      # NPU C-API 桥 Host 标量拷贝测试
├── test_aten_out.py             # NPU ATen add.out / add_.Tensor 测试
├── test_csr_indices.py          # CPU CSR/COO 索引转换与校验测试
└── test_spgeam_routing.py       # CPU 多算子路由、alpha 窄化与延迟 JIT 测试
```

## C++ 测试

在已安装 CANN 9.x 开发环境的 Ascend 950PR 系列产品设备上执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --soc=ascend950 --ops=spgeam --run --device=0
```

`spgeam_test` 覆盖：

- FP32 与 COMPLEX64、INT32 与 INT64、0-based 与 1-based、DEFAULT 与 ALG1 的组合归并及重复执行；
- `alpha = 0, beta != 0` 下 A 含 NaN/Inf 的严格隔离；
- `m = 0, n = 0`、`m = 0, n > 0`、`m > 0, n = 0` 空矩阵及多组扫描边界（32/33/127/128/129/16383/16384/16385 行）；
- 超过 `INT32_MAX` 的 INT64 列索引、工作区保护字节、非法参数/阶段/别名与描述符生命周期校验。

## Python 与 PyTorch 端到端测试

纯 CPU 单元测试可在无 NPU 环境直接运行：

```bash
python3 -m pytest test/spgeam/test_csr_indices.py test/spgeam/test_spgeam_routing.py -v
```

NPU 端到端测试需先构建 `libops_sparse.so` 主库，再构建并安装 `cann_ops_sparse` wheel：

```bash
bash build.sh --soc=ascend950 --ops=spgeam
bash build.sh --torch_extension --ops=spgeam
python3 -m pip install build_out/cann_ops_sparse-*.whl --force-reinstall --no-deps

OPS_SPARSE_LIB_DIR="$PWD/build_out/lib64" \
python3 -m pytest test/spgeam/ -v
```
