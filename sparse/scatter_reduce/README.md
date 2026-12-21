# ScatterReduce sum / mean（Ascend 950）

`aclSparseScatterReduce_sum` 和 `aclSparseScatterReduce_mean` 在 handle 的流上提交计算。张量描述符使用从首个逻辑元素开始的设备地址、shape、以元素计的 stride、dtype、设备编号和从该地址可访问的字节数。输出形状和 dtype 取自 `self`。原地调用传入与 `self` 相同的视图，独立输出使用不重叠的存储区域。

逐元素索引限定在输出归约轴范围内。描述符支持标量至 16 维、非负 stride。越界索引通过设备执行错误报告。空 `index` 或任何未命中的位置保留原 `self` 值。

内核对 FP16 和 BF16 使用 FP32 累加。固定顺序路径支持 FP64、复数和整数。整数均值遵循 PyTorch 2.10 的行为，分子和命中计数均按输出类型回绕，回绕为 0 的分母按 1 处理，最后作向下舍入的整数除法。布尔求和按逻辑或执行。普通模式在输入较大时按索引并行累加并维护命中计数。使用全局工作区时，每个输出元素需要 8 字节，包括 FP32 累加值和 UINT32 计数。适用的二维归约将计数和累加保留在每核 UB 中，由该核完成最终写回。

二维 FP32 列求和可沿输入行切分，每个分片使用 `4 × 输出元素数` 字节的全局工作区保存局部和，最多使用 16 个分片。每个向量核的 UB 存放至多 `8 × 归约轴输出长度` 个 FP32 局部和。大规模 FP32 求和可使用输出本身累加，工作区查询返回 0。使用 UB 的内核按当前张量形状在启动时配置容量。

通过 `aclSparseScatterReduceGetWorkspaceSize` 查询大小并使用 `aclsparseSetWorkspace` 绑定工作区。工作区与张量存储必须保持到流执行完成。使用 `aclSparseScatterReduceSetDeterministic` 选择固定顺序路径。

## gather / zero 扩展接口

`aclSparseScatterGather` 与 `aclSparseScatterZero` 使用与 `sum`/`mean` 相同的 `aclsparseScatterReduceTensor` 描述符与流契约：提交至 handle 的流并异步执行，越界索引通过设备执行错误报告。两接口按顺序执行两层校验。第一层先做 handle 与流检查：handle 为 nullptr 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；handle 不是本库合法句柄或流为 nullptr 返回 `ACL_SPARSE_STATUS_NOT_INITIALIZED`。其余参数前置校验任一失败返回 `ACL_SPARSE_STATUS_INVALID_VALUE`：`self`/`index`/`output` 描述符非法（rank 越界、stride 为负或容量不足）、`dim` 越界、非空 `index` 不是 INT64 类型或其 rank 与 `self` 不一致；以下三项尺寸/边界检查仅在 `index` 非空时执行——非归约轴 `index` 尺寸超过 `self` 对应轴尺寸、归约轴 `self` 尺寸为 0、归约轴 `index` 尺寸达到 UINT32_MAX（`index` 为空时这组检查整体跳过，各接口的空 `index` 行为见下文）。通过前置校验后，第二层才校验元素类型、维数与总数：仅支持 FP32/FP16/BF16 元素类型与二维张量，且 `index` 元素总数超过 UINT32_MAX 时返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。两层次序不可颠倒：例如 `dim` 为 0 且 `index.shape` 为 `[2³²−1, 2]` 时，元素总数虽已超过 UINT32_MAX，但归约轴尺寸达到 UINT32_MAX，前置校验直接返回 `INVALID_VALUE`；元素类型不属于 FP32/FP16/BF16、张量不是二维、或元素总数超过 UINT32_MAX 时均返回 `NOT_SUPPORTED`。

`aclSparseScatterGather(handle, self, dim, index, output)` 按 `index` 逐元素沿 `dim` 轴从 `self` 选取源元素写入 `output`。进入两层校验之前，入口先做一项前置检查（早于 handle/流检查）：`output` 或 `index` 为 nullptr、或两者 rank 不同，返回 `ACL_SPARSE_STATUS_INVALID_VALUE`——该检查与 `index` 是否为空无关，`index` 为空时同样执行；`index` 非空时还须与 `output` 逐维同形，且 `index` 与 `output` 均不得与 `self` 共享存储，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`——形状一致与存储混叠均仅在 `index` 非空时才校验。`dim` 为 0 时 `output[r][c] = self[index[r][c]][c]`，`dim` 为 1 时 `output[r][c] = self[r][index[r][c]]`；索引取值以 `self` 在该轴的尺寸为界，越界触发设备执行错误。`index` 元素数为 0 时不启动内核、不写 `output` 并直接返回成功；此时跳过的是第二层的元素类型、维数、总数校验、逐维形状同形检查，以及第一层中针对 `index` 的检查项（INT64 类型、rank 与 `self` 一致、尺寸/边界检查）——描述符合法性、设备一致性、`output` 与 `self` 的元素类型一致、`dim` 合法性与入口 rank 前置检查仍照常执行。

`aclSparseScatterZero(handle, self, dim, index, output)` 将 `index` 命中的输出位置置零，未命中位置保留 `self` 的对应元素值；`output` 必须与 `self` rank 相同且逐维同形（第一层校验，`index` 为空时同样执行），否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。存储混叠方面，`output` 允许与 `self` 共享存储（原地置零），但要求 self 尺寸大于 1 的每个轴上两者步长一致，否则返回同一错误码；`index` 非空时 `output` 不得与 `index` 共享存储。与 `aclSparseScatterGather` 不同，`index` 元素数为 0 时本接口并不短路：置零内核仍提交至 handle 的流并异步执行，把 `output` 的每个位置写为 `self` 的对应元素值——没有命中位置时即得到 `self` 的完整副本，该写入遵循与 `sum`/`mean` 相同的异步流契约。`self` 元素数为 0 时在第一层校验全部通过后直接返回成功：不启动内核、不写 `output`，第二层的元素类型、维数、总数校验亦不执行；注意只要 `index` 非空，`self` 的任何零尺寸轴都会在第一层被拒绝（归约轴尺寸为 0，或非归约轴 `index` 尺寸超过 `self`，均返回 `INVALID_VALUE`），因此能走到该捷径的调用其 `index` 必为空——此时无论零尺寸轴是否为归约轴，都经该捷径返回成功。FP32 路径不需要额外工作区；FP16/BF16 路径要求句柄工作区提供每输出元素 4 字节的命中计数，须经 `aclsparseSetWorkspace` 预先绑定，工作区缺失或不足时返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。

## 构建和 Torch 注册

在与工具链配套的 CANN 环境中构建 Release。

```bash
cmake -S . -B build-scatter -DSOC_VERSION=ascend950 -DOP_LIST=scatter_reduce \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TORCH_SCATTER_REDUCE=ON
cmake --build build-scatter -j
```

导入 `torch_npu` 后使用 `torch.ops.load_library` 加载构建树中的 `torch_npu/libops_sparse_scatter_torch.so`。配套 op-plugin 通过已注册的 `ops_sparse::scatter_reduce_out` 调用设备库。使用原版 torch_npu 独立运行验收时，加上 `-DSCATTER_REDUCE_ATEN_REGISTRATION=ON` 启用独立验收用的 ATen 注册，包括 `copy_` 和 `clone` 优化。默认配置使用 TorchNPU 自带的 `copy_` 和 `clone`。

在支持的二维浮点形状上，一阶反向通过 Autograd 调用片上计数和梯度内核，并按请求分配 `grad_self`、`grad_src` 的输出。其他形状继续由 PyTorch 生成的 Autograd 实现处理。适配库通过框架队列向当前 NPU 流异步提交设备代码。

Torch 基础布局支持非连续步长。`FRACTAL_NZ` 支持连续张量及可通过末两轴转置恢复为连续张量的视图。私有布局的非零存储偏移切片及其他无法恢复连续布局的视图不受支持。私有格式写回要求输出覆盖完整底层张量。

使用仓库标准入口运行原生回归。

```bash
bash build.sh --ops=scatter_reduce --soc=ascend950 --run
```

原生 ATK 入口使用 `DECEMBER_NPU_ADAPTER=scatter_reduce_adapter`。将仓库的 `torch_npu/` 目录加入 `PYTHONPATH`，并将 `OPS_SPARSE_SCATTER_TORCH_LIBRARY` 指向适配库的绝对路径。
