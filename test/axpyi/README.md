# Axpyi 测试

## 测试说明

`test/axpyi` 是 `aclsparseAxpyi`（对标 cuSPARSE `cusparseAxpyi` / Sparse BLAS
Level-1 `cblas_?axpyi`）的功能与精度测试，覆盖 FP32 / FP16 / BF16 三种值类型与
`INDEX_32I` / `INDEX_64I` 两种索引类型，两种索引基址（ZERO / ONE），多核切分与
非 32B 对齐尾块，退化输入（`nnz = 0`、`alpha = 0`、单元素）以及错误码契约。

测试为「单标杆精度」判定：真值由测试内的 CPU 参考实现给出（FP64 累加、末端一次
舍入到值类型），NPU 结果与之逐元素比对，容差按《生态算子开源精度标准》取
`fp32: rtol 1e-4 / atol 1e-5`、`fp16: 1e-3 / 1e-3`、`bf16: 5e-3 / 5e-3`。
kernel 内部在 FP32 上累加、末端单次舍入，因此与 FP64 参考最多相差 1 ulp。

两处容易被误当成 kernel 缺陷的测试约束，在用例里已固化：

- **必须 `aclsparseSetStream`**：`aclsparseAxpyi` 在启动前会检查 handle 绑定的 stream，
  未绑定（stream 为空）时直接返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，不会下发 kernel，
  也不会使用默认流；测试用例在调用前都会先绑定自己创建的流。
- **同步等 handle 绑定的流**：`aclrtSynchronizeStream(nullptr)` 同步的是默认流，
  不是 `aclsparseSetStream` 绑定的流，不能用来替代用例里的同步。

## 目录结构

```text
test/axpyi/
├── CMakeLists.txt              # ops_sparse_add_test(axpyi ${OPS_SPARSE})
├── README.md                   # 本文档
├── arch22
│   └── axpyi_test.cpp          # A2/A3 功能与精度测试（39 用例）
└── arch35
    └── axpyi_test.cpp          # Ascend 950 功能与精度测试（同用例集）
```

算子实现位于 `sparse/axpyi/arch22`、`sparse/axpyi/arch35`，接口说明见
[`sparse/axpyi/README.md`](../../sparse/axpyi/README.md) 与
[`include/cann_ops_sparse.h`](../../include/cann_ops_sparse.h)。

## 用例清单

共 39 个用例，分 7 组：

| 组 | 用例 | 校验点 |
|---|---|---|
| [1] dtype / 索引类型 | `coverage/{fp32,fp16,bf16}/{i32,i64}`（6） | 三种值类型 × 两种索引类型的组合，`N = 100000`、`nnz = 1000` |
| [2] 形状 | `shape/{1_1, 7_3, 9_9, 1000_999, 4097_4097, 65537_3333, 1000000_100000, 250000_250000}`（8） | 单元素、`nnz = N` 稠密退化、多核切分、非 32B 对齐尾块、`Brcb` 末组不足 8 的 tile、百万级规模 |
| [3] 索引基址 | `idxbase/{one_fp32_i32, one_fp16_i64}`（2） | `ACL_SPARSE_INDEX_BASE_ONE` 下访问 `Y` 需减 1 |
| [3b] 混合 FP32 累加 | `mixed/{fp16_fp32_i32, bf16_fp32_i64, fp16_fp32_tail1, fp16_fp32_tail7, bf16_fp32_tail9}`（5） | 2 字节 `x_val` 核内升精度后累加到 FP32 `Y`（PyTorch 层 2 字节路径）；`tail1/7/9` 覆盖 `Brcb` 末组补齐（tile 内 1/7/9 项） |
| [4] 退化输入 | `degenerate/{nnz_zero, alpha_zero, alpha_zero_nonfinite, single_element, alpha_negative_bf16, alpha_nan_pos_bf16, alpha_nan_neg_bf16, alpha_nan_pos_fp16}`（8） | `nnz = 0` 与 `alpha = 0` 不得启动 kernel 且 `Y` 逐位不变；`alpha = 0` 且 `X.values` 含 NaN/Inf 时 `Y` 仍逐位不变（已声明不传播 NaN 的语义差异）；单元素；负 `alpha` + BF16；正/负 NaN `alpha` 经 2 字节路径写回后仍为 NaN |
| [5] 错误码契约 | `error/{null_handle, null_alpha, null_sparse_vector, wrong_spvec_descr, wrong_dnvec_descr, dtype_mismatch, size_exceeds_y, idxbase_mismatch}`（8） | 分别返回 `HANDLE_IS_NULLPTR(10)`、`INVALID_VALUE(3)`、`NOT_SUPPORTED(8)`，与 cuSPARSE 语义对齐；错型描述符（DnVec 当 SpVec、SpVec 当 DnVec）因签名不匹配返回 `INVALID_VALUE`；准备阶段逐项检查返回值，失败即清理并停止本组 |
| [6] Host 侧检查 | `boundary/tiling_64bit`、`alpha_pack/rounding`（2） | `boundary`：`nnz` 取 `1/1023/1024/1025/0xFFFFFFF0/UINT32_MAX`（arch35 另加 `255/256/257`），验证 64 位分核区间 / grid-stride 线程步进覆盖全部 entry 且每个 entry 只访问一次、末核/空闲线程边界正确、循环终止无回绕；`alpha_pack`：PyTorch 层 `PackAlpha` 的 BF16/FP16 RNE（含 tie-even）、次正规数进位到最小正规数、Inf 与正/负 NaN 保持非零尾数 |

每个数值用例都同时校验：`Y` 的其余元素保持不变（未命中索引不得被改写）、`alpha = 0`
时 `Y` 与输入逐位相同、`Y` 的 `values` 指针与形状不变（原地更新）。

## 编译运行

在 ops-sparse 仓库根目录执行。先按当前环境的 CANN 安装路径配置环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh        # root 用户默认安装路径
source $HOME/Ascend/cann/set_env.sh             # 非 root 用户默认安装路径
source ${install_path}/cann/set_env.sh          # 指定 install_path
```

### 一键编译并运行

```bash
bash build.sh --ops=axpyi --soc=ascend910b --run
```

`--soc` 取 `ascend910b`（A2）/ `ascend910b` 的 A3 变体，或在 Ascend 950 上取
`ascend950`；两套架构各编各的 `arch22` / `arch35` 目录，用例集一致。

### 单独运行已编译的测试

```bash
./build/test/axpyi/axpyi_test
```

预期输出（Atlas A2 910B4 / CANN 9.1.0 实测，arch35 同用例集，首行标题为 `aclsparseAxpyi test (arch35)`）：

```text
aclsparseAxpyi test (arch22)

[1] dtype / index type coverage
  [ OK ] coverage/fp32/i32                                    n=100000   nnz=1000    fp32/i32
  ...
[5] error contract
  [ OK ] error/null_handle                                    rejected (10)
  ...
========================================
Total: 39 passed, 0 failed
========================================
```

退出码 0 表示全部通过；任一用例失败时退出码为 1，且失败行以 `[FAIL]` 打印实际与
期望值。

## 与 Python 用例的关系

本目录是编译期冒烟测试（随 `build.sh` 一起构建，CI 可直接跑）；任务书 TC-01 ~ TC-11
的完整参数化用例在算子仓之外的 `test_cases/test_aclsparseAxpyi.py`（99 个 pytest
用例，含 bf16、非连续输入、大规模压力、非法参数等），提交验收时两者都要给出结果。
