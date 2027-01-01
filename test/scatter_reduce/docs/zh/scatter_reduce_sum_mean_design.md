# ScatterReduce sum / mean 设计方案（Ascend 950）

## 1. 背景与范围

本方案对应 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 算子开发任务，解决图神经网络邻居聚合、分组特征求和与均值等场景的设备执行问题。通过 PyTorch 原生 `scatter_reduce` 接通前向与一阶反向，覆盖逐元素索引和两种 `include_self`。

本次提交仅用于设计评审。950PR 已开通，组合候选已完成设备编译及部分功能、精度和训练验证；实现代码和原始结果在后续实现提交中交付。完整性能、HBM 与 950DT 验证尚未完成，不能把阶段性结果当作正式 ops-sparse 公共 ABI 或完整验收通过。

评审参考基线为 ops-sparse `cf568b67061cc9d323d3438be697500448d76159`。实施时需重新固定实际合入分支及配套的 CANN、PyTorch、torch_npu、op-plugin 版本。

范围分工如下：

| 仓库 | 本任务拟提交内容 |
|---|---|
| ops-sparse | 两个具名设备接口、五种归约共享的 ABI 约定、Host / Device 实现、原生接口测试及文档 |
| op-plugin | 既有 scatter_reduce 注册下的 sum / mean 分支、三入口适配、一阶反向依赖及跨模式回归 |
| ops-nn | 仅在确需新增通用融合算子时提交 ACLNN / Ascend C 实现，并注明版本依赖 |

五种模式共享接口约定指 `sum`、`mean`、`prod`、`amax`、`amin` 采用一致的描述符、状态码、流和工作区合同；本方案只实现 sum / mean 的计算，不代替其他模式的算法设计。其他模式保留目标分支已合入的实现与注册归属。

## 2. 语义与接口合同

### 2.1 逐元素归约

对 `index` 的每个有效坐标 p，令 q 除 `dim` 外的坐标与 p 相同，且 `q[dim] = index[p]`。令 `S(q)` 为映射到 q 的所有 p，`c(q) = |S(q)|`，`b = int(include_self)`。

```text
c(q) == 0:
    output[q] = self[q]
c(q) > 0:
    total = sum(src[p] for p in S(q))
    if include_self:
        total += self[q]
    sum:  output[q] = total
    mean: output[q] = total / (c(q) + b)
```

索引必须逐元素读取，不能用某一列的索引替代其他列。`include_self=False` 只排除命中位置的初值；未命中位置保留 `self`，包括其有符号零和非有限值。排除初值时不能使用 `self * 0`，以免 NaN / Inf 污染结果。

### 2.2 参数、布局与错误

- `self`、`src`、int64 `index` 位于同一 NPU，`self.dtype == src.dtype`。
- 常规非标量输入 rank 相同。各轴满足 `index.size(d) <= src.size(d)`；非归约轴还满足 `index.size(d) <= self.size(d)`。只归约 index 覆盖的 src 区域。
- 索引范围为 `[0, self.size(dim))`，负索引和越界索引按冻结契约报错；设备值校验不能通过逐次回拷到 CPU 实现。
- 正负 `dim`、合法标量、空 index、高维输入和 strided 非连续布局均按 PyTorch 2.10 参考分别冻结。空 index 不能被用来绕过参考要求的检查。
- 结果 shape / dtype / device 与 self 一致。输出支持合法非连续布局；重叠、别名、resize 和非法参数需按三入口分别核对。
- FP32、BF16 为必测类型；FP16、其他浮点和整数类型逐模式依据固定参考及设备能力补齐。复数、bool 等不能未经核对声明支持。
- 普通重复索引按任务精度要求验收；确定性模式分别核对确定性结果或规定的报错，不能因设备原子加可用而声明确定性。

### 2.3 Torch 三入口

| ATen 入口 | 返回值与主要要求 |
|---|---|
| `aten::scatter_reduce.two` | 新结果；支持任务范围内一阶反向 |
| `aten::scatter_reduce.two_out` | 返回传入的 out 对象；合法 resize / 非连续输出；启用梯度记录且输入请求梯度时按框架契约拒绝 |
| `aten::scatter_reduce_.two` | 更新并返回 self；遵循视图、叶张量、保存张量和版本计数约束 |

注册方案按实际目标提交区分：已有三入口 NPU 注册时，在 op-plugin 既有归属中接入 sum / mean 分支；没有专用注册时，随验收工程交付显式可加载的 C++ 三入口注册，并在加载前检查，拒绝替换已有 `aten / PrivateUse1` kernel。两种方案互斥，不通过全局 Python 覆盖原生算子，也不把较新 op-plugin 补丁直接套用到旧分支。

实机固定环境为 PyTorch 2.10.0、torch_npu 2.10.0.post6（`38e483ee79ec8a3286517808740a811c0f0ae66c`）、op-plugin `eaf6b55812a1998a4a40e485e3b2861a40e9c2f6`。该版本没有三个 ScatterReduce 专用 PrivateUse1 kernel，采用上述独立 C++ 注册；公共分发所有权及跨模式正式集成仍待共同评审。

## 3. ops-sparse 公共接口设计

### 3.1 复用现有基础设施

参考基线的公共类型为 `aclsparseHandle_t`、`aclsparseStatus_t`，提供 `aclsparseCreate`、`aclsparseDestroy`、`aclsparseSetStream`、`aclsparseGetStream`、`aclsparseSetWorkspace`、`aclsparseGetWorkspace`。新增接口复用这些类型和函数。

已有 `aclsparseScatter` 是稀疏向量覆盖写入，不能作为逐元素 scatter-reduce 的同义接口。已审查头文件中的专用向量 / 矩阵描述符也不能直接表达本任务全部 ND / stride 需求。

handle 的私有布局、签名和 stream generation 不对外形成 ABI；Torch 桥接不得将自建 handle 强转为 `aclsparseHandle_t`。默认工作区当前初始为 4 MiB，按需扩容；用户工作区不能被静默替换。新增计算需遵循实际目标版本的工作区和并发合同。

### 3.2 设备入口与 ND 描述符提案

保留任务规定的逻辑参数顺序和两个独立导出：

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

建议使用公共不透明 ND 描述符，创建时复制元数据并借用调用方的设备存储。以下为待统一的字段合同，不是已发布 C 类型：

| 内容 | 建议约定 |
|---|---|
| 数据地址与范围 | 设备存储基址、存储字节数、逻辑起点偏移；可检查 stride 寻址范围和溢出 |
| shape / stride | int64 元素单位，显式 rank；复制元数据，不持有调用方临时数组地址 |
| dtype / device | 复用公共数据类型，明确设备序号；创建与执行阶段都做一致性检查 |
| 可写性 | 输入只读、output 可写；明确原地精确别名与非法部分重叠规则 |
| 生命周期 | 描述符销毁不释放调用方存储；输入、输出、工作区在对应 stream 完成前保持有效 |
| 版本演进 | 确认公共命名、版本查询和扩展方式；五种模式共用一个定义 |

描述符只表达设备数据与元信息，不暴露 `at::Tensor` 或 C++ STL 类型。正式设备 C 接口无需调用方构造 libtorch 对象。

工作区建议提供只依赖元数据的大小查询，返回含对齐要求的安全上界，并通过现有 handle 工作区执行；具体查询函数名、是否需要计划对象以及动态 scratch 的归属由共同评审确定。容量不足在任务下发前返回明确错误，不能在计算中绕开上界另行分配而不计入内存。

### 3.3 错误与异步行为

建议分类使用现有状态枚举，而非发布第二套数值相同但语义不同的错误码：

| 情况 | 目标状态 |
|---|---|
| 成功提交 | `ACL_SPARSE_STATUS_SUCCESS` |
| 空 handle | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 参数、元数据或寻址范围非法 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 不支持的类型、布局或功能 | `ACL_SPARSE_STATUS_NOT_SUPPORTED` |
| 分配失败 | `ACL_SPARSE_STATUS_ALLOC_FAILED` |
| 用户资源不足 | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`，具体沿用工作区 API 合同 |
| 设备执行失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED`，保留原始 runtime 诊断 |

`NOT_INITIALIZED`、`ARCH_MISMATCH`、`INTERNAL_ERROR` 等沿用目标库原义，不以异常字符串猜测分类。成功提交不代表设备已完成；异步错误通过既有 runtime / stream 同步路径报告。设备索引越界的报告时机与机制须在设备实现评审时明确。

### 3.4 库依赖与落地边界

当前离线组合原型依赖 ATen，导出的候选符号用于验证算法和桥接，尚未满足上述公共 ABI。不得将其直接当作无框架依赖的 ops-sparse 基础库交付。

优先方案是在 ops-sparse 中提供基于 CANN 设备能力的计算入口，Torch 适配层负责张量和公共描述符转换。仓内已有可选 `BUILD_TORCH_ADAPTER` / `ops_sparse_torch` 目标，可作为构建归属参考；不使基础 `ops_sparse` 库因原型实现而强制依赖 libtorch / torch_npu。若评审允许组合路径暂置可选 Torch 目标，需明确其阶段性定位，随后补齐正式设备入口，避免两个库重复导出相同符号。

## 4. 前向计算方案

先验证设备组合基线，再按性能与分配证据决定是否融合；组合路径的依赖和临时空间同样属于正式接口成本。

### 4.1 sum

`include_self=True`：复制或提升 self 为累加缓冲，对 index 覆盖的 src 执行逐元素 scatter-add，再转换到目标 dtype。不需要计数或除法。

`include_self=False`：零初始化累加缓冲，scatter-add 聚合 src；单独生成命中掩码，用其选择聚合值或原 self。离线原型采用 int32 命中标记，重复索引写相同的 1。该做法仅在设备提供具有明确重复写语义的 scatter 实现时使用，不能把普通并发写作为无数据竞争保证；否则采用原子置位或其他受支持的命中构建方式。

### 4.2 mean

1. 在累加缓冲中按逐元素索引归约 src，同时独立统计每个输出位置的命中数。
2. 命中位置根据 include_self 加入 self，并使用 `count + int(include_self)` 作分母。
3. 未命中位置直接选择原 self，避免空组除零；排除初值时也不读取其值参与数值计算。
4. 写回目标 dtype 和合法 output 布局。

FP16 / BF16 使用 FP32 或精度等效累加，FP32 使用 FP32 累加，FP64 若支持则使用对应精度。计数建议以 int64 表达，避免低精度浮点计数损失；累加和除法精度需根据正式误差测试核对。

整数 mean 以固定 PyTorch 2.10 CPU 的行为为参考：和与分母须处理目标整数位宽的包装，除法使用相应向下取整行为。独立 Golden 需使用整数运算而非先转 float64；例如大 int64 无法普遍由 float64 精确表示。极端计数包装、分母异常及除法边界应单独冻结，不能将更高精度数学均值默认为接口结果。

此处 floor 是 `torch.scatter_reduce` 的接口行为，并非 C++ `/` 默认语义。PyTorch 2.10.0 CPU 实测：int8 / int16 / int32 / int64、`self=[-1]`、`src=[-3,-4]`、`index=[0,0]` 时，不含 self 的 mean 为 -4，含 self 的 mean 为 -3；合计 8 个组合。int8 的 129 个 2 在不含 self 时，和 258 包装为 2，计数 129 包装为 -127，结果为 -1。实现整数除法时必须显式处理 floor、位宽包装及除法边界，不能直接写 C++ 整数 `/`。这些是 CPU 参考证据；NPU 的合法 dtype 及实现仍需单独验证。

### 4.3 stride、别名与空输入

设备端地址由完整 ND 坐标和 stride 计算，并检查元数据乘加溢出。若必须转换为连续布局，转换时间和内存计入接口成本。合法非连续 output 按其 stride 写回。

函数式入口和 out 入口分配 / 调整由 Torch 适配负责；原生接口不隐式 resize 调用方描述符。原地实现先完成所需读取再提交覆盖写入，遵循框架保存张量和版本计数；同一物理存储的部分重叠按冻结合同处理。空 index 返回恒等结果，但仍保持各入口的对象身份、错误检查和反向行为。

### 4.4 Ascend C 分块与同步提案

组合基线由所调用 CANN 算子维护各自 tiling。本节单列拟开发的融合设备路径，不能用组合调用的描述冒充自有 kernel 的 tiling 或空间上界。

首先实现无跨核重复写冲突的输出归属路径，作为高重复和确定性场景的候选：

1. Host 获取当前设备的可用 AIV 核数 C 和目标 SDK 报告的 UB 容量 U，不固定核数或假定所有 950 SKU 的 UB 相同。O=0 时走合法空输出路径；否则 `blockDim=min(C,ceil(O/R))`，R 为一个输出 tile 的元素数。
2. 输出 tile t 的逻辑线性范围为 `[t*R,min((t+1)*R,O))`，由 `t % blockDim` 号核独占；核内维护该 tile 的和、补偿量及需要的 int64 计数／命中状态。所有 tile 均可由元数据计算，最后一个 tile 用有效长度屏蔽尾部。
3. 每个输出 tile 按固定 p 顺序扫描 index/src，以 P 个元素为一批，使用完整 shape/stride 解码 q，仅将属于本 tile 的元素归约到该核私有状态。src 和 index 超过 UB 时只增加扫描批次，不增加每核常驻数组；self 只加载本输出 tile。相同 q 的更新必须由唯一执行单元按明确定义的次序完成，不能让多个线程同时更新补偿量。SIMT 的线程／子组分工与向量化实现需在目标 SDK 编译后确认。
4. 有限值采用第 4.5 节的局部补偿，特殊值单独维护 NaN、正／负 Inf 状态；完成全部扫描后才加入命中的 self 并执行 mean 除法，未命中直接保留 self。每个 q 只有一个写回者，因此此路径不需要跨核浮点原子加。
5. 普通非别名输出可直接按 stride 写回。若 output 与 self 合法精确别名且会影响其他 tile 后续读取，则单独结果缓冲先写完，再以第二次 kernel 提交复制。若 src/index 与输出存在契约允许的共享存储，必须额外证明读取完成后再覆盖；未完成证明的组合不得擅自允许。

每核 UB 按实际 InitBuffer 分配逐项向上对齐求和。令 `A(x)=ceil(x/alignment)*alignment`，B 为队列深度（候选 2，必要时回退 1），bs 为 src 元素字节数，bo 为输出元素字节数，a 为累加元素字节数（FP32 为 4），H 为平台保留量、TPipe／算子固定临时区和 ND 元数据占用。保守需求为：

```text
U_req(R,P) = H
           + B * (A(8P) + A(bs*P))       # index/src 输入队列
           + A(8P) + A(a*P) + A(P)      # 映射坐标、转换、有效标记
           + 2*A(a*R)                   # 和与补偿
           + A(8R)                      # 计数/命中；sum 含 self 可省
           + A(bo*R)                    # 输出 tile
           + U_extra(R,P)               # 特殊值标记和 SDK 原语要求的 scratch
U_req(R,P) <= U
```

`U_extra` 必须从实际实现的全部 buffer 和原语查询结果列出，不能以零代替未知值。Host 以整数溢出检查后的对齐运算选择合法 R、P；没有最小合法 tile 时在下发前返回不支持／资源不足。不能直接沿用其他算子的 190 KiB 常量作为本算子的 UB 上界。

流水顺序为 `AllocTensor -> CopyIn -> EnQue`，计算阶段 `DeQue -> 映射/归约 -> FreeTensor`，输出阶段使用相应 VECOUT 队列。双缓冲只用于已确认支持的 MTE2 与计算重叠；消费者必须完成前一个批次对相同 q 的状态更新后再推进次序。具体跨流水事件按目标 SDK 的 TQue/TPipe 合同落实，不用普通内存写推断可见性。不同核之间没有全局屏障假设；初始化、归约、后处理需要分开的 kernel 时，按同一 stream 顺序提交，跨 stream 通过显式事件依赖。

该候选要对每个输出 tile 重扫 I，最坏输入读取量为 `ceil(O/R)*I`，只能作为正确性／高重复降误差候选，不能预先承诺达到全部性能门槛。若该代价过高，另评估按 index 分段产生局部结果、再固定树归并的路径；其额外中间结果必须纳入空间查询，不能以无序 FP32 原子加直接替代精度策略。

### 4.5 大重复分组的误差控制

FP32 累加是最低精度配置，不代表任意命中数均满足容差。顺序和的舍入误差与 `gamma_n * sum(abs(x))` 有关，抵消场景的条件数 `sum(abs(x))/abs(sum(x))` 可很大；mean 除以计数不能自动消除该相对误差。因此路由不能仅以 dtype 或设备支持 AtomicAdd 为通过依据。

输出归属候选为每个有限值组维护 FP32 和 s 及补偿 c，按固定输入顺序执行补偿求和；如采用分段路径，段内补偿、段间固定树归并，并明确树形深度及残余项处理。NaN / Inf 分类优先于补偿公式，避免对无穷执行 `Inf-Inf` 后污染本来有定义的同号结果。整数路径使用前述位宽合同，不套用浮点补偿。

不假设 950 支持高效 FP64、补偿后必然达标或全部误差可只由命中数界定。若有限值误差仍超限，评估已确认设备能力的更高精度／展开累加方案，并同时验证性能；方案不可用时应暴露未完成项，不能修改容差或静默回退 CPU。

专项输入包含 `c=1/2/127/128/129/255/256/257/65537` 及验收最大合法命中数；同组大数与小数交错、正负抵消、反序输入、均匀／长尾、每列独立索引、初值主导和小均值。两种归约、两种 include_self、FP32/BF16 分别与同量化输入的 FP64 独立 Golden 比较，报告元素匹配率、最大有限误差和 ULP，而不只比较两个 FP32 实现。重复运行记录差异；确定性模式还需逐位重复或满足冻结的报错合同。补偿／分段路径与组合基线使用同文件输入比较 kernel 数、时间及临时分配，开销纳入接口计时和 HBM。

## 5. 一阶反向与设备路由

任务梯度范围为 `src.shape == index.shape` 且固定 PyTorch 允许求导的浮点输入。令上游梯度为 g，对有限值：

```text
grad_self[q]:
    c(q) == 0: g[q]
    c(q) > 0 and not include_self: 0
    c(q) > 0 and include_self:
        sum:  g[q]
        mean: g[q] / (c(q) + 1)

grad_src[p]:
    sum:  g[q]
    mean: g[q] / (c(q) + int(include_self))
```

index 不求导。仅 self、仅 src 和联合求导分别验证；特殊值传播依照固定框架实现单列测试，不以有限值公式推断全部 NaN / Inf 情况。

复用框架既有 Autograd 的前提是其实际调用的 scatter-add、计数、gather、掩码和除法全部在 NPU 执行。逐项检查分发表、完整 profiler 以及主机 / 设备传输；缺失依赖补设备实现或专用反向。不得通过 Python 自定义反向替代原生 Torch 验收。

设备接口使用 handle 的 stream；Torch 适配将当前设备、当前流与 handle 对齐。计算过程避免 `.cpu()`、`.item()` 和隐式主机回退。输出位于 NPU 并不单独证明计算在 NPU 完成。临时缓冲须遵循异步 stream 生命周期，覆盖非默认流、两流并发、重复创建释放和跨设备拒绝。

## 6. 性能与内存方案

### 6.1 组合路径成本

令 `O = self.numel()`、`I = index.numel()`。FP32 / BF16 mean 组合路径中，仅 FP32 累加和 int64 计数就需约 `4O + 8O` 字节；还需计入源转换、掩码、分母、输出转换、算子 scratch 及反向临时量。sum 排除 self 的 int32 命中数组约为 `4O` 字节；包含 self 时无需该数组。

这些是部分张量估算，不是工作区上界。后续查询公式需按各阶段存活区间、对齐和物理别名求峰值，并包含所有库内分配。若完整输出计数数组不满足约束，评估按输出分块或融合归约；分块对输入的额外扫描也必须计入性能，不能预先保证达标。

输出归属候选将和、补偿与计数保存在每核 UB，不在 HBM 分配全尺寸计数。其前向工作区提案为 `W_forward=align(W_metadata + W_error + W_alias + W_runtime)`：其中 `W_alias=0` 或合法别名保护所需的 `align(O*bo)`；描述符准备时能直接传值的元数据不计重复存储，必须落 HBM 的元数据、错误记录和 runtime scratch 逐项计入。上述量未从真实实现取得前，查询不能返回已验证上界。

若实现分段路径，令 K 为并存段数，每段需要 O 个输出的和、补偿与计数，则额外 HBM 项至少为 `K*(2*align(a*O)+align(8*O))`；采用输出块可将 O 替换为块长 R，但要把重复扫描、每块错误状态和调度成本计入。K、R 必须同时满足 workspace 合同和实际平台资源，不能仅凭性能选定。各阶段互斥时取临时量峰值，异步重叠时对同时存活缓冲求和；框架分配器外的库 scratch 也包括在内。反向另列 gather、计数复用／重算及梯度输出生命周期，不用前向公式代替反向内存证据。

UB 与 L2 是不同资源。`U_req <= U` 只证明设计 tile 能放入每核 UB；`W <= L2` 仅是工作区路线的容量条件。两者均不能单独证明 HBM 分配上限、片上驻留或实测性能。若别名副本或 runtime scratch 超出工作区路线限制，改用任务允许的真实峰值对标路线或继续改实现，不提前声明满足 112 MiB。

### 6.2 验收口径

- 冻结的 203 条用例使用两端相同输入文件和属性，核对 SHA256，前向与适用反向分测。
- 每例预热至少 10 次，正式采样至少 30 次；一次调用关联的全部 kernel 先求和，再取样本中位数，要求 `GPU kernel / NPU kernel >= 0.3`。Event 数据单列参考，同时报告 Host 耗时和前后向合计。
- 临时空间初始化、计数、转换和接口内部同步计入调用。原地输入恢复及反向图准备按任务规定置于对应计时区间之外。
- 输入准备完成时建立内存基线；按物理存储去重，覆盖框架、ACLNN / runtime 和框架外分配。额外峰值须满足 `NPU <= max(16 MiB, 1.5 * GPU)`。
- 输入输出物理存储总量严格超过 500 MiB 时，另选任务规定的峰值对标路线或工作区路线并提交原始证据。
- 工作区路线需满足 `workspace <= min(117440512, actual_L2_bytes)`，并证明要求的片上使用范围。用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询原始字节数；缓冲大小小于 L2 不等于缓冲实际驻留片上。

融合优化仅在组合基线实测后开展，比较两方案前后向 kernel 数、耗时和临时分配变化。当前不承诺尚未测量的倍率或 HBM 峰值。

## 7. 验证与交付计划

| 阶段 | 主要内容 | 完成依据 |
|---|---|---|
| 接口评审 | 关联需求，确认五模式共享 ND / handle / stream / workspace / 错误码及目录和注册归属 | 评审结论及实际目标提交 |
| 设备基线 | Linux / CANN / torch_npu 构建、依赖探测、三入口与两种 include_self、非默认流 | 实际编译日志、分发表、前后向 profiler |
| 精度与合同 | 原生与 Torch 各 200 固定 + 800 现场随机，独立高精度 Golden，特殊值、异常、别名和梯度 | 同版本官方 ATK case / task 原始记录及输入指纹 |
| 性能与内存 | 203 条逐阶段测量、完整分配追踪、资源回收、大规模专项 | 原始样本、调用关联及分配生命周期证据 |
| 模型与兼容 | FP32 / BF16 AMP 各模式 80 步训练，核对前向、输入 / 参数梯度和更新；回归其他已合入模式 | 设备训练日志与跨模式回归 |
| 提交 | 分仓实现 / 测试 / 文档、版本依赖及任务规定的自验表格和日志 | 可复现提交、构建命令与真实结果 |

950PR 承担正式验收，同时确认 950DT 正常运行。记录设备、驱动、固件、CANN、编译器、PyTorch、torch_npu、op-plugin、ATK 及算子库版本；验收启动时选择最新已发布 ATK wheel，同版本生成和运行。环境变更后重做设备路由与功能核验。

截至 2026-12-09，950PR 组合候选已通过原生三入口 24 组前向、Torch 三入口 24 组前向及适用反向、两条 stream 共 80 次调用、FP32/BF16 两模式各 80 步训练。官方 ATK 26.11.11 原生固定 200 与随机 800、Torch 固定 200 已通过，Torch 随机及性能采集继续执行。float64 mean 反向依赖的 MaskedFill dtype 缺口以匹配源码的设备 Where 路径修复，独立诊断 200/200 通过；其版本和补丁需在实现 PR 明列。

上述是候选实现的阶段性结果，不证明公共 ABI 已获批、203 条性能或完整 HBM 达标。任务附件已提供 GPU 性能 CSV，先与相同冻结输入的 NPU 结果对照；需要补采完整 GPU 分配追踪时再取得资源。当前没有 GPU 和 950DT 入口，对应未执行项保留，不降低任务阈值。实现 PR 将提供可复现代码、版本、输入哈希及原始报告。

## 8. 本次请求评审的问题

1. 需求是否已有对应 Issue / SIG 结论；算子目录是否统一为 `sparse/scatter_reduce/`，各模式是否共用一套 Host 基础设施？
2. 公共 ND 描述符是否已有在途方案？请确认命名、元数据所有权、存储范围、版本扩展及原地别名合同。
3. 工作区是否采用“大小查询 + 现有 handle 工作区”，是否需要计划对象；同一 handle 的并发流使用如何限制？
4. 两个具名导出应落在哪个库目标？如何确保正式基础库不强制依赖 libtorch，并避免适配库重复导出？
5. 五模式公共分发由哪个已合入实现维护？请确认 op-plugin / torch_npu 对应分支和三入口适配位置。
6. 设备整数支持、确定性模式、索引越界的异步报告和反向缺失依赖如何共同冻结？

接口问题确认后再冻结公共头与跨仓调用，设备性能问题留待真实采样决定，避免依赖未经确认的 ABI 或硬件假设。

## 9. 参考

- [ops-sparse 贡献指南](../../../../CONTRIBUTING.md)
- [ops-sparse 公共头文件](../../../../include/cann_ops_sparse.h)
- [ops-sparse Torch adapter 构建](../../../../torch_npu/CMakeLists.txt)
- [PyTorch 2.10 scatter_reduce_](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)
- [PyTorch 2.10 原生接口定义](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/native_functions.yaml)
- [PyTorch 2.10 Autograd 定义](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml)
- [PyTorch 2.10 手动反向实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)
- [op-plugin](https://gitcode.com/Ascend/op-plugin)
- [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [官方 ATK](https://gitcode.com/AscendTest/ATK)
- [任务详情](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625?menu=tasks)
