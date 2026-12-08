# SpMV算子

## 算子概述

SpMV（Sparse Matrix - Dense Vector Multiplication）算子实现稀疏矩阵与稠密向量的乘法运算。核心运算为 y = alpha * op(A) * x + beta * y，其中 A 为 CSR 格式稀疏矩阵，x 和 y 为稠密向量。

数学表达式：

```
y = alpha * op(A) * x + beta * y
```

其中 op(A) 为稀疏矩阵 A 的操作（转置/非转置），x 为输入稠密向量，y 为输入/输出稠密向量。

仓库包含两套实现：arch22（Atlas A2系列产品、Atlas A3系列产品，DAV_2201）与 arch35（Ascend 950PR&950DT系列产品），共享同一套 aclsparse 接口。

包含以下接口（三阶段调用流程，语义对标 cuSPARSE SpMV）：

| 接口名 | 功能简述 |
|--------|---------|
| aclsparseSpMVGetBufferSize | 查询执行所需 workspace 字节数 |
| aclsparseSpMVPreprocess | 可选预处理：arch22 对 CUBE 算法执行一次最长行探测（rowPtr D2H + 流同步）并缓存到矩阵描述符，其余算法仅参数校验；arch35 对转置路径构建可复用的确定性 CSR-to-CSC 索引 |
| aclsparseSpMV | 执行稀疏矩阵-稠密向量乘法 y = alpha * op(A) * x + beta * y |
| aclsparseCsrSetStrides / GetStrides | 设置/获取 CSR rowOffsets、colInd、values 的元素步长（arch22/arch35） |
| aclsparseDnVecSetStride / GetStride | 设置/获取稠密向量的元素步长（arch22/arch35） |

## 算子执行接口

### aclsparseSpMVGetBufferSize

#### 函数原型

```cpp
aclsparseStatus_t aclsparseSpMVGetBufferSize(aclsparseHandle_t handle, aclsparseOperation_t opA, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnVecDescr_t vecX, const void *beta, aclsparseDnVecDescr_t vecY, aclDataType computeType, aclsparseSpMVAlg_t alg, size_t *bufferSize)
```

#### 功能说明

- 精确返回执行所需 workspace 字节数：
  - **arch22：连续、非转置的向量路径一般返回 0**，非连续布局可能需要打包和散写的 workspace；
  - **arch22：转置（opA=TRANSPOSE）且为 FP32 计算（输出 FP32/FP16/BF16）时，累加区基础大小为 `groups * roundUp(cols, 8) * 2 * sizeof(float)`**：该路径在 workspace 中以 double-single（hi/lo 双平面）确定性累加、末尾与 beta*y0 双字结合后单次舍入写回（16bit 输出经 Cast 最近舍入（平局取偶，RNE）转换，舍入中点按双字低位修正），保证消减场景精度与跨核确定性；
  - **arch22：转置且计算和输出均为 COMPLEX64 时，累加区基础大小为 `groups * roundUp(2*cols, 8) * 2 * sizeof(float)`**（交错 float2，同理）；
  - 上述转置公式中，rows > 0 时 `groups = min(AIV 核数, rows)`，rows = 0 且输出非空时 groups 为 AIV 核数；输出长度为 0 时查询返回 0。非连续布局还会增加打包区域和对齐空间，必须使用查询返回的总字节数；
  - **arch35（Ascend 950PR&950DT系列产品）：始终返回非零大小**，包含 192 字节头部和 base 归一化行偏移；转置路径还包含稳定 CSR-to-CSC 元数据（列偏移、行索引和原 CSR value 下标）与累加区，各区域按 64 字节对齐。调用方负责按返回字节数分配 Device 内存，不能硬编码旧大小。
  - **arch22：`ACL_SPARSE_SPMV_CSR_ALG_CUBE` 返回分段求和所需的 workspace 大小**（gather 乘积区 + 块内推测扫描结果区）；`nnz == 0` 时回退到向量路径，workspace 以查询结果为准。
- 只做空指针与参数校验（arch35 仅检查描述符元数据，允许 CSR 或 x/y 数据指针尚未绑定），不产生 Host<->Device 数据同步。

### aclsparseSpMVPreprocess

#### 函数原型

```cpp
aclsparseStatus_t aclsparseSpMVPreprocess(aclsparseHandle_t handle, aclsparseOperation_t opA, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnVecDescr_t vecX, const void *beta, aclsparseDnVecDescr_t vecY, aclDataType computeType, aclsparseSpMVAlg_t alg, void *externalBuffer)
```

#### 功能说明

- 可选调用；arch22 为参数校验 + workspace 生命周期管理（bufferSize 为 0 时 externalBuffer 可传 nullptr；非 0 必须非空），CUBE 算法额外执行最长行探测并缓存（见接口表）；
- 对同一 sparsity pattern 多次执行 SpMV 时，描述符、workspace 与预处理结果可复用；pattern 改变后须重新查询与预处理。
- arch35（Ascend 950PR&950DT系列产品）：在 workspace 中生成 base 归一化 row pointer，并将 matA 的 pattern、属性和 workspace 记录为 active plan，后续 `aclsparseSpMV` 可复用；转置路径在调用 stream 上异步构建稳定的按列索引——每列内严格保留原 CSR 的行序和元素序，后续每个输出元素按固定顺序累加，避免浮点 atomic add 引入非确定性。预处理只读取 rowOffsets（rows > 0 时必须绑定）及描述符元数据，并要求 workspace 已分配；values、colInd 和 x/y 可在预处理完成后再绑定，执行阶段仍会完整检查数据指针。后续更新指针可能使缓存 plan 失效，但可直接执行 SpMV（执行时回退读取原始 CSR），无需再次预处理；但原地修改 CSR 结构（rowOffsets 或 colInd 的内容发生变化，即使指针地址不变）后必须重新调用 Preprocess——Host 不读取设备端索引内容，无法自动发现这种变化，否则可能复用旧的归一化行偏移；仅原地更新 values/x/y 不要求重新预处理。预处理与执行均将 Device 任务入队到 handle 的 stream，不同步回读 CSR；同一 stream 上的异步 H2D 可以直接排在调用前，调用方负责在读取结果或复用/释放相关内存前同步，并保证所有异步操作期间内存有效。

### aclsparseSpMV

#### 产品支持情况

- Ascend 950PR&950DT系列产品：支持（arch35 / DAV_3510，能力矩阵见文末「Ascend 950PR&950DT系列产品能力和调用约定」）
- Atlas A3系列产品：支持（arch22 / DAV_2201）
- Atlas A2系列产品：支持（arch22 / DAV_2201）

#### 函数原型

```cpp
aclsparseStatus_t aclsparseSpMV(aclsparseHandle_t handle, aclsparseOperation_t opA, const void *alpha, aclsparseConstSpMatDescr_t matA, aclsparseConstDnVecDescr_t vecX, const void *beta, aclsparseDnVecDescr_t vecY, aclDataType computeType, aclsparseSpMVAlg_t alg, void *externalBuffer)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclsparseHandle_t | ops-sparse 库上下文句柄，须先调用 `aclsparseSetStream` 绑定 stream，Host 内存 |
| opA | 输入 | aclsparseOperation_t | 稀疏矩阵 A 的操作类型：arch22 支持 `ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE`，不支持共轭转置；arch35 另支持 `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE`，Host 内存 |
| alpha | 输入 | const void* | 标量 alpha 指针，类型须与 computeType 匹配（complex64 时按交错 float2 传实/虚部）。arch22 和 arch35 均由 `aclsparseSetPointerMode` 指定 Host 或 Device 内存 |
| matA | 输入 | aclsparseConstSpMatDescr_t | 稀疏矩阵 A 的描述符，仅支持 CSR 格式；arch22 索引 I32、base 0/1，Host 内存 |
| vecX | 输入 | aclsparseConstDnVecDescr_t | 输入稠密向量 x 的描述符，Host 内存 |
| beta | 输入 | const void* | 标量 beta 指针，类型须与 computeType 匹配。pointer mode 同 alpha；beta=0 时不读取 y 的原始值 |
| vecY | 输入/输出 | aclsparseDnVecDescr_t | 输入/输出稠密向量 y 的描述符，原地更新，Host 内存 |
| computeType | 输入 | aclDataType | 计算精度类型：arch22 支持 `ACL_INT32` / `ACL_FLOAT` / `ACL_COMPLEX64`；arch35 支持 `ACL_FLOAT` / `ACL_INT32` / `ACL_COMPLEX64` |
| alg | 输入 | aclsparseSpMVAlg_t | 算法类型，随产品不同：arch22（Atlas A2系列产品、Atlas A3系列产品）支持 `ACL_SPARSE_SPMV_ALG_DEFAULT` / `ACL_SPARSE_SPMV_CSR_ALG1` / `ACL_SPARSE_SPMV_CSR_ALG2`（向量单元实现）与 `ACL_SPARSE_SPMV_CSR_ALG_CUBE`（cube 段求和实现）；arch35（Ascend 950PR&950DT系列产品）支持 `ACL_SPARSE_SPMV_ALG_DEFAULT` / `ACL_SPARSE_SPMV_CSR_ALG1` / `ACL_SPARSE_SPMV_CSR_ALG2` |
| externalBuffer | 输入 | void* | Device workspace，按 GetBufferSize 返回值分配；返回 0 时可传 nullptr。arch22 非退化的连续 CUBE 路径，以及非退化的 FP32 计算（输出 FP32/FP16/BF16）或 COMPLEX64 计算并输出 COMPLEX64 的转置路径，均需要 workspace。需要时应按查询值提供外部 Device buffer，或使用容量充足的 handle workspace；未提供外部缓冲区且 handle workspace 容量不足时会报错。空矩阵或非连续布局回退时按实际查询结果处理。arch35 始终需要非空、64 字节对齐的 buffer |

#### 约束说明（arch22：Atlas A2系列产品、Atlas A3系列产品）

- handle 不可为 nullptr，且须先调用 `aclsparseSetStream` 设置 stream；计算任务提交到调用方 stream 异步运行，Device pointer mode 在提交计算前有下述同步
- matA、vecX、vecY 不可为 nullptr；alpha、beta 不可为 nullptr
- 仅就 arch22 的标量读取而言，Device pointer mode 在提交计算前先同步 handle 的 stream，再同步将 alpha 和 beta 拷回 Host，这一步会阻塞调用线程；Host pointer mode 直接读取标量。
- matA 仅支持 CSR 格式（`ACL_SPARSE_FORMAT_CSR`）；CSC/COO 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`
- matA 的行偏移和列索引类型必须均为 `ACL_SPARSE_INDEX_32I`；`ACL_SPARSE_INDEX_64I` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`
- 索引基址支持 `ACL_SPARSE_INDEX_BASE_ZERO` 和 `ACL_SPARSE_INDEX_BASE_ONE`
- `ACL_SPARSE_SPMV_CSR_ALG_CUBE`（cube 段求和）额外约束：opA 须为 `ACL_SPARSE_OP_NON_TRANSPOSE`，索引基址须为 `ACL_SPARSE_INDEX_BASE_ZERO`，computeType 与 vecY 值类型均为 `ACL_FLOAT`，matA / vecX 值类型为 `ACL_FLOAT` 或 `ACL_FLOAT16`（fp16 输入时 cube 以 fp32 累加、输出 fp32）；最长行须不超过 UB 容量上界。由于归约顺序不同，其结果与默认算法可能存在浮点误差差异；退化输入（空矩阵等）自动回退到向量版实现
- 支持动态 M/K/nnz、空行、长尾行（单行非零元数不受 UB 容量限制，行内分块循环处理）、nnz=0/1 等边界输入
- **重复坐标与有序性约束**：同一行内允许出现重复列坐标，重复项按数学语义累加（与 cuSPARSE 一致）；列索引不要求有序、不要求唯一
- 输入 A/X 只读，Y 原地更新；标量读取遵循上述 pointer mode 同步约定
- 维度匹配：
  - 非转置模式：vecX 大小 >= A.cols，vecY 大小 >= A.rows
  - 转置模式：vecX 大小 >= A.rows，vecY 大小 >= A.cols
- vecX 的值类型须与 matA 的值类型一致
- CSR 和 X/Y 支持正的元素步长，详见下文「Atlas A2系列产品、Atlas A3系列产品：CSR 与向量元素步长」
- 未声明的格式/类型组合返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`

#### 约束说明（arch35：Ascend 950PR&950DT系列产品）

- handle 不可为 nullptr，且须先调用 `aclsparseSetStream` 设置 stream
- matA、vecX、vecY 不可为 nullptr
- matA 仅支持 CSR 格式（`ACL_SPARSE_FORMAT_CSR`）
- Ascend 950PR&950DT系列产品路径支持正的元素 stride：CSR 行偏移、列索引、值以及 x/y 分别使用描述符中的 stride，输出间隙不被修改
- matA 的行偏移和列索引类型必须均为 `ACL_SPARSE_INDEX_32I`，且两者类型相同

以下为 Ascend 950PR&950DT系列产品约束；Atlas A2系列产品、Atlas A3系列产品差异见后文。

- 由于 Kernel 按有符号 `int32_t` 读取 CSR 索引，`M`、`K` 不超过 `INT32_MAX`；`nnz` 不超过
  `INT32_MAX`（base 0）或 `INT32_MAX - 1`（base 1），避免 row offset/column 存储溢出
- matA 的索引基址支持 `ACL_SPARSE_INDEX_BASE_ZERO` 或 `ACL_SPARSE_INDEX_BASE_ONE`
- opA 支持 `ACL_SPARSE_OP_NON_TRANSPOSE`、`ACL_SPARSE_OP_TRANSPOSE` 和
  `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE`；复数值在共轭转置时逐 entry 取共轭，实数值与普通转置相同
- alg 支持 `ACL_SPARSE_SPMV_ALG_DEFAULT`、`ACL_SPARSE_SPMV_CSR_ALG1`、`ACL_SPARSE_SPMV_CSR_ALG2`
- computeType 支持 `ACL_INT32`、`ACL_FLOAT` 或 `ACL_COMPLEX64`
- vecX 的值类型须与 matA 的值类型一致
- 维度匹配：
  - 非转置模式：vecX 大小必须等于 A.cols，vecY 大小必须等于 A.rows
  - 转置模式：vecX 大小必须等于 A.rows，vecY 大小必须等于 A.cols
- 支持 M=0、N=0 和 NNZ=0；输出长度为 0 时成功返回，NNZ=0 时结果为 `beta * y`
- M=0 或 N=0 时必须同时满足 NNZ=0，否则查询、预处理和执行均返回 `INVALID_VALUE`。
- `aclsparseCreateCsr` 和 `aclsparseCreateDnVec` 创建的描述符默认元素步长为 1；通过
  `aclsparseCsrSetStrides` 和 `aclsparseDnVecSetStride` 可原生描述正步长非连续 Tensor
- CSR rowOffsets、colInd、values 以及 vecX、vecY 的 stride 均按元素计数且必须大于 0；vecY 按其 stride 原位读写，间隙元素不会被覆盖
- Atlas A2系列产品、Atlas A3系列产品的非连续布局按下文的打包和散写路径执行
- 调用方负责保证 CSR 内容合法：rowOffsets 必须从 base 开始、以 NNZ+base 结束且单调非降，colInd 必须全部位于
  `[base, cols+base)`。SpMV 和 Preprocess 不同步回读 Device 数据，也不承诺返回内容校验错误
- INT8→INT32 路径对完整的 `alpha * dot(A, x) + beta * y` 做最终 INT32 饱和，保留正负项抵消；
  使用乘法前范围检查和平移后的饱和边界，避免中间 INT64 乘加溢出。连续、stride 和转置路径语义一致。

#### 支持的类型组合

arch22（Atlas A2系列产品、Atlas A3系列产品）：

| matA/vecX 值类型 | vecY 类型 | computeType | 说明 |
|---|---|---|---|
| ACL_INT8 | ACL_INT32 | ACL_INT32 | 逐元素精确匹配语义 |
| ACL_INT8 | ACL_FLOAT | ACL_FLOAT | |
| ACL_FLOAT16 | ACL_FLOAT | ACL_FLOAT | |
| ACL_BF16 | ACL_FLOAT | ACL_FLOAT | |
| ACL_FLOAT16 | ACL_FLOAT16 | ACL_FLOAT | FP32 计算，末尾一次性舍入 |
| ACL_BF16 | ACL_BF16 | ACL_FLOAT | FP32 计算，末尾一次性舍入 |
| ACL_FLOAT | ACL_FLOAT | ACL_FLOAT | |
| ACL_COMPLEX64 | ACL_COMPLEX64 | ACL_COMPLEX64 | 复数标量 alpha/beta 按交错 float2 传入 |
| ACL_FLOAT | ACL_COMPLEX64 | ACL_COMPLEX64 | 实向量/矩阵提升为复数计算 |
| ACL_INT32 | ACL_INT32 | ACL_INT32 | 仓内既有组合，保留 |
| ACL_INT32 | ACL_FLOAT | ACL_FLOAT | 仓内既有组合，保留 |

arch35（Ascend 950PR&950DT系列产品）支持的值类型组合：

- matA=ACL_FLOAT, vecX=ACL_FLOAT, vecY=ACL_FLOAT, computeType=ACL_FLOAT
- matA=ACL_FLOAT16, vecX=ACL_FLOAT16, vecY=ACL_FLOAT 或 ACL_FLOAT16, computeType=ACL_FLOAT
- matA=ACL_BF16, vecX=ACL_BF16, vecY=ACL_FLOAT 或 ACL_BF16, computeType=ACL_FLOAT
- matA=ACL_INT8, vecX=ACL_INT8, vecY=ACL_INT32, computeType=ACL_INT32
- matA=ACL_INT8, vecX=ACL_INT8, vecY=ACL_FLOAT, computeType=ACL_FLOAT
- matA=ACL_COMPLEX64, vecX=ACL_COMPLEX64, vecY=ACL_COMPLEX64, computeType=ACL_COMPLEX64
- matA=ACL_FLOAT, vecX=ACL_FLOAT, vecY=ACL_COMPLEX64, computeType=ACL_COMPLEX64

#### 返回值

| 返回值 | 说明 |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | 成功 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle 为空或未绑定 stream |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 描述符/标量/bufferSize 指针为空、向量长度不足、需要 workspace 时 externalBuffer 为空、arch35 当前阶段使用的数据指针未绑定等 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 格式非 CSR、索引类型非 I32、非法 opA/alg/indexBase、未声明的 dtype 组合 |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | arch35 转置且 NNZ>0 时 workspace 为空或不足 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | arch22 kernel 启动或 stream 同步失败 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | arch35 公共 GetAivCoreCount 返回 0；不使用固定核数兜底 |

#### 支持的稀疏格式

| 格式 | 支持 | 说明 |
|------|------|------|
| CSR | ✅ | 稀疏矩阵 A 支持 CSR 格式 |
| COO | ❌ | 不支持 |
| CSC | ❌ | 不支持 |

#### 调用示例

三阶段调用流程：

```cpp
size_t bufferSize = 0;
aclsparseSpMVGetBufferSize(handle, op, alpha, matA, vecX, beta, vecY, computeType, alg, &bufferSize);
void *workspace = nullptr;
if (bufferSize > 0) {
    aclrtMalloc(&workspace, bufferSize, ACL_MEM_MALLOC_NORMAL_ONLY);
}
aclsparseSpMVPreprocess(handle, op, alpha, matA, vecX, beta, vecY, computeType, alg, workspace);
aclsparseSpMV(handle, op, alpha, matA, vecX, beta, vecY, computeType, alg, workspace);
```

具体编译、三阶段调用和自测命令请参考 [SPMV 测试说明](../../test/spmv/README.md)；通用工程构建方式见
[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

非连续 Tensor 在创建普通描述符后设置元素步长，SpMV 三阶段接口保持不变。重新查询 workspace 后，再按对应架构的约定执行预处理和计算：

```cpp
aclsparseCsrSetStrides(matA, rowOffsetsStride, colIndStride, valuesStride);
aclsparseDnVecSetStride(vecX, xStride);
aclsparseDnVecSetStride(vecY, yStride);
```

未调用 stride 设置接口时，所有步长均为 1。arch22 的非连续向量路径会在每次执行时重新打包。
arch35 转置路径中，修改 CSR 指针或步长后，若要使用预处理结果，必须重新调用 `aclsparseSpMVPreprocess`；使用原地址原地修改 CSR 行偏移或列索引内容时也必须重新预处理。arch22 转置路径不缓存转置索引；连续 CUBE 的最长行缓存按下文约定处理。

## Python/ATen 接口

ops-sparse 同时交付 Python/torch 层适配（`sparse/spmv/torch_extension/`，基于仓内统一的 `cann_ops_sparse` torch_extension 框架）：

- 公开入口 `torch.mv(mat, vec)`，内部映射 `aten::mv` 的 `SparseCsrPrivateUse1` 分发键：仅覆盖 **NPU 上的 CSR 二维稀疏矩阵 × 一维稠密向量**，在 NPU 执行，**不做 CPU fallback**；不支持的组合（layout/dtype/shape/device 不符）显式抛错。
- ATen 路径固定按 `alpha=1`、`beta=0` 调用底层接口；其余 alpha/beta 组合请使用 aclsparse C++ 三阶段接口。
- INT8 输入输出 INT32，其余输出 dtype 与输入一致；int64 索引在 NPU 上自动转 int32。
- 适配层校验参数、dtype、shape、layout、stride 与 device，异常与 stream 异步语义与 PyTorch 对齐。

调用方传入的 workspace 由调用方持有。SpMV 在 stream 上异步提交对 workspace 的操作，
复用或释放同一块 buffer 前须保证前一次 SpMV 已完成。此规则不影响上文所述 arch22 Device 标量读取前的同步。

- Atlas A2系列产品、Atlas A3系列产品 `ACL_SPARSE_SPMV_ALG_DEFAULT`（向量版）：连续、非转置路径一般返回 0，
  `externalBuffer` 可传 `nullptr`。非连续布局和转置路径可能需要 workspace，应使用实际查询结果。
- Atlas A2系列产品、Atlas A3系列产品 `ACL_SPARSE_SPMV_CSR_ALG_CUBE`：返回分段求和所需的 workspace 大小（gather 乘积区 +
  块内推测扫描结果区）。调用方须按该大小申请显存，并作为 `aclsparseSpMV` 的
  `externalBuffer` 传入；未提供时回退到句柄上的 workspace（容量不足则报错）。
  `nnz == 0` 时回退到向量路径，workspace 以查询结果为准。

## Ascend 950PR&950DT系列产品能力和调用约定

arch35 实现位于 `sparse/spmv/arch35/`，目标架构为 `dav-3510`。所有声明组合均使用二维
CSR、I32 row pointer/column index、index base 0/1，并支持 `NON_TRANSPOSE`、`TRANSPOSE` 和
`CONJUGATE_TRANSPOSE`：

| A values / x | y | computeType |
|---|---|---|
| INT8 | INT32 | INT32 |
| INT8 | FP32 | FP32 |
| FP16 | FP32 | FP32 |
| BF16 | FP32 | FP32 |
| FP16 | FP16 | FP32（FP32 累加后转换） |
| BF16 | BF16 | FP32（FP32 累加后转换） |
| FP32 | FP32 | FP32 |
| complex64 | complex64 | complex64 |
| FP32 | complex64 | complex64（FP32 按实数嵌入） |

非转置时 `x.size == A.cols`、`y.size == A.rows`；转置/共轭转置时 `x.size == A.rows`、
`y.size == A.cols`。支持动态 shape、空行、`nnz=0/1`、不均匀长尾以及每行未排序/重复
column；重复坐标的贡献均计入，ALG2 按原始 entry 顺序累加。调用方应保证 `rowPtr` 单调且首尾值与 base/nnz 一致，
column 扣除 base 后位于 `[0, A.cols)`。Host 会校验可见的 descriptor 元数据；device CSR
结构错误的 status 回传仍需在 Ascend 950PR&950DT系列产品环境完成并通过专项目测，在该决策门关闭前不得将其宣称为
已支持的异步参数错误。

算法支持 `ACL_SPARSE_SPMV_ALG_DEFAULT`（映射 CSR ALG1）、`ACL_SPARSE_SPMV_CSR_ALG1`
和 `ACL_SPARSE_SPMV_CSR_ALG2`。ALG2 的转置路径使用一个 GM accumulator，按固定
row/entry 顺序单次遍历 `O(nnz + cols)` 完成确定性归约。ALG1/DEFAULT 对
`0 < rows <= kSpmvTransposeGatherRowsMax` 的矩阵先在设备侧检查每行 column 是否有序；有序时每个输出 column 由独占 warp
二分定位并归约，未排序时回退到原始 entry 顺序的无原子路径。较大矩阵采用逐行遍历和
workspace 原子累加。ALG1/DEFAULT 的浮点/复数结果不承诺 bit-wise 确定性。

路径阈值统一定义在 [spmv_tiling_data.h](arch35/spmv_tiling_data.h)，供 Host 启动逻辑与
Kernel 分派共用：`kSpmvTransposeGatherRowsMax` 当前为 4095（包含上界），零行或超过
该上界时 ALG1/DEFAULT 转置走原子路径；FP32 输入/输出/计算的非转置路径在
`rows <= kSpmvFloatSmallRowsMax` 时使用小矩阵实现，后者当前为 64（包含上界）。

`alpha`/`beta` 可按 `aclsparseSetPointerMode` 使用 Host 或 Device pointer；Device mode
下 Host 不解引用标量。`beta == 0` 时 kernel 不读取旧 `y`，`beta != 0` 时按
`alpha * op(A) * x + beta * y` 写回。workspace 必须是调用方分配的 Device 内存并满足
64 字节对齐；异步执行结束前不得释放或修改 workspace、descriptor、CSR、scalar、x 或 y。
接口不携带实际 workspace size，调用方必须使用 `GetBufferSize` 的结果，欠配空间不保证能
被接口可靠检测。

不支持 COO/CSC/SELL、I64、批量/广播、FP64/complex128 或未声明
dtype/computeType/algorithm；这些组合返回
`ACL_SPARSE_STATUS_NOT_SUPPORTED`（参数结构错误返回 `ACL_SPARSE_STATUS_INVALID_VALUE`）。

SpMV 的预处理记录使用独立的 `activeSpmvBuffer`。同一 descriptor/workspace 在
SpMV 与 SpMM/SDDMM 间复用时会使旧布局失效；CSR stride 或向量 stride 改变后不复用旧 plan。
预处理生成的行偏移始终连续，其他输入及输出仍按各自物理 stride 访问。workspace 头部为
192 字节，调用方应重新调用 `GetBufferSize` 查询，不能硬编码旧大小。

## Python/ATen 适配要求

Python 入口为 `torch.mv(mat, vec)`，内部映射 `aten::mv` 的 NPU Dispatcher，仅接受二维
CSR sparse matrix 和一维 dense vector。桥接层必须完成 device/layout/shape/stride/dtype/
index/alias 校验、SpMat/DnVec descriptor 和 NPU output Tensor 构造，固定以 `alpha=1`、
`beta=0` 调用底层标准 SpMV；不允许 CPU fallback。目标版本为 PyTorch 2.7+ 和
torch_npu 26.0+，异步 stream、allocator、异常和输出 dtype 语义需与目标版本一致。

桥接目标是可选构建的 `ops_sparse_torch`（见根目录 `BUILD_TORCH_ADAPTER`），并注册：

- `torch.ops.ops_sparse.spmv(mat, vec)`，以及 `aten::mv` 的
  `SparseCsrPrivateUse1` 路径，用于真实 CSR `torch.mv` 调用；不覆盖通用
  `PrivateUse1` 稠密 `mv` 注册，避免干扰 torch_npu 既有 dense 实现；
- `torch.ops.ops_sparse_test.spmv_npu(row_ptr, col_ind, values, x, y, alpha, beta, trans, base)`，
  供任务包 ATK、性能和内存脚本使用。该入口原地更新 `y` 并返回同一 Tensor。

构建示例（需先加载 CANN、PyTorch 和 torch_npu 环境）：

```bash
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TORCH_ADAPTER=ON
cmake --build build --target ops_sparse ops_sparse_torch -j
OPS_SPARSE_TORCH_LIBRARY=build/torch_npu/libops_sparse_torch.so \
  python3 torch_npu/test_spmv_npu.py
```

桥接使用当前 NPU stream，并调用 `NPUCachingAllocator::recordStream` 保证临时 workspace
在异步 Kernel 完成前不会被缓存分配器复用；未安装 torch_npu、设备不是 NPU 或 dispatcher
未命中时直接报错，不提供 CPU reference fallback。

## Ascend 950PR&950DT系列产品测试和验收

arch35 C++ GTest/CSV 测试放在 `test/spmv/arch35/`，通过
`ops_sparse_add_gtest_tests(spmv ${OPS_SPARSE} EIGEN)` 接入。现有测试包含三阶段调用、workspace
复用、stride、base、转置、延迟绑定、INT8→INT32 正负溢出以及 FP16 舍入等场景。
现有仓库内 GTest 不能视为完整的九组 dtype 覆盖：BF16、输入只读/alias 断言和
ALG2 逐比特确定性尚缺少对应回归用例。算子能力矩阵不等同于测试覆盖矩阵。专项
`SpMV950/test_cases/` 还必须执行 200 条 ATK 精度用例、固定 P-01/P-02/P-03 GPU/NPU 性能
用例及内存对比；报告预热至少 10 次、采样至少 30 次，记录 median/P90、workspace、
峰值内存和 NPU Dispatch/Profiler 证据。无 CANN/NPU 环境时只可做静态检查，不能宣称验收通过。

### Atlas A2系列产品、Atlas A3系列产品：CSR 与向量元素步长

arch22 支持 `aclsparseCsrSetStrides` 的 rowOffsets/colInd/values 步长及
`aclsparseDnVecSetStride` 的 X/Y 步长，单位均为对应类型的元素；步长必须为正。
该路径保留上述全部类型组合、base 0/1、N/T 及 DEFAULT/CSR_ALG1/CSR_ALG2。

五个步长全为 1 时沿用原计算 kernel、原 workspace 大小和原 launch 序列。
非连续数组在每次 `aclsparseSpMV` 调用时按原生字节打包到连续 workspace，
复用同一数值 kernel；仅当 Y 非连续时增加一次精确元素 scatter。
因此该路径有额外搬运 kernel 开销，性能采集应统计公开 API 的完整 kernel 序列。
搬运不做低精度转换；FP16/BF16 的累加、beta 补偿和最终 RNE 仍由原数值 kernel 完成。
Y 的 gap、前后 guard 字节不会被写入；beta=0 时不打包或读取原 Y。
scatter 按真实 Y 地址的物理 64 字节缓存行划分核间所有权，不遍历步长中的物理空洞；
非自然元素对齐的 Y 使用单核保底。DMA stride 字段不能表达的超大字节间隔采用逐元素搬运，
保持 64 位地址偏移，避免截断。

非连续布局的 `ACL_SPARSE_SPMV_CSR_ALG_CUBE` 在保留原有 N、base 0、FP32 compute/output、
FP32/FP16 input 约束之后回退到向量实现，和空输入等不可用 CUBE 布局的回退语义一致。
该回退不探测、缓存或复用 CUBE 最长行元数据；连续 CUBE 的原路径与限制不变。

非连续 workspace 同时容纳所需连续数组、原转置 double-single 区域及首地址最多 63 字节的
对齐余量，所有区域按 64 字节对齐。必须按本次 `GetBufferSize` 返回值分配；
此路径允许 `externalBuffer` 为任意字节偏移地址，无须调用方先对齐。
外部指针参数没有容量字段，实际分配大小由调用方保证；使用 handle workspace 时会检查容量，
不足返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。跨度、指针加法和 workspace 布局溢出返回
`ACL_SPARSE_STATUS_INVALID_VALUE`。只使用 external/handle workspace，不创建额外的临时设备分配。

arch22 的普通向量路径及非连续 CUBE 回退的 `Preprocess` 只校验元数据，不缓存设备内容。
同地址更新 rowOffsets、colInd、values、X 或 Y 内容后，下一次执行会重新打包，
不需要因内容变化重新预处理。改变维度、类型或步长后应重新查询 workspace 大小。
各搬运和计算 kernel 使用 handle 当前 stream；调用方应保证输入、workspace 在异步任务完成前有效，
并负责跨 stream 的依赖。Host scalar 向量路径不额外同步或回读设备数据；Device scalar 模式沿用
既有标量读取/同步约定。对连续 CUBE 而言，原地改变 CSR 行结构仍须按既有约定重新预处理。

验证入口：`SPARSE_TEST_STRIDES_ONLY=1 ./spmv_test` 运行新增步长回归；不设置该变量时继续运行
原完整 SpMV 测试。步长回归覆盖 11 种类型组合、N/T、base 0/1、五步长单独及混合、
ALG1/ALG2、beta=0 的 NaN Y、guard/gap、Y 非自然对齐、workspace 字节偏移 1/63、
同址更新全部五数组、CUBE 回退、宽转置及长度 1 的 `INT64_MAX` 步长。
其中 Host 布局检查覆盖跨度/地址/对齐加法溢出，设备回归还检查 handle workspace 容量不足的错误码。

输出非空时，arch22 的连续和非连续路径均要求 rows/cols 可由 `uint32_t` 表示，
且 `nnz + indexBase <= INT32_MAX`，以便数值 tiling 和 I32 CSR 行偏移可表示输入。
超出表示范围时，query/preprocess/execute 一致返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
输出为空时 query 返回 0，执行直接 no-op，不构建打包 plan，
也不施加上述新增范围限制；nnz=0 但 Y 非空仍执行 `beta * Y`。
