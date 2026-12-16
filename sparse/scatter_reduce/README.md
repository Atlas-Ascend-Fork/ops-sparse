# ScatterReduce sum / mean（Ascend 950）

`aclSparseScatterReduce_sum` 和 `aclSparseScatterReduce_mean` 在 handle 的流上提交计算。张量描述符使用从首个逻辑元素开始的设备地址、shape、以元素计的 stride、dtype、设备编号和从该地址可访问的字节数。输出形状和 dtype 取自 `self`。原地调用传入与 `self` 相同的视图，独立输出使用不重叠的存储区域。

逐元素索引限定在输出归约轴范围内。描述符支持标量至 16 维、非负 stride。越界索引通过设备执行错误报告。空 `index` 或任何未命中的位置保留原 `self` 值。

内核对 FP16 和 BF16 使用 FP32 累加。固定顺序路径支持 FP64、复数和整数。整数均值遵循 PyTorch 2.10 的行为，分子和命中计数均按输出类型回绕，回绕为 0 的分母按 1 处理，最后作向下舍入的整数除法。布尔求和按逻辑或执行。普通模式在输入较大时按索引并行累加并维护命中计数。使用全局工作区时，每个输出元素需要 8 字节，包括 FP32 累加值和 UINT32 计数。适用的二维归约将计数和累加保留在每核 UB 中，由该核完成最终写回。

二维 FP32 列求和可沿输入行切分，每个分片使用 `4 × 输出元素数` 字节的全局工作区保存局部和，最多使用 16 个分片。每个向量核的 UB 存放至多 `8 × 归约轴输出长度` 个 FP32 局部和。大规模 FP32 求和可使用输出本身累加，工作区查询返回 0。使用 UB 的内核按当前张量形状在启动时配置容量。

通过 `aclSparseScatterReduceGetWorkspaceSize` 查询大小并使用 `aclsparseSetWorkspace` 绑定工作区。工作区与张量存储必须保持到流执行完成。使用 `aclSparseScatterReduceSetDeterministic` 选择固定顺序路径。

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
