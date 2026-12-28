# 稀疏算子接口（aclsparse）

## 使用说明

为方便调用稀疏算子，提供一套基于 C 的 API（以 aclsparse 为前缀），主要用于稀疏矩阵运算场景。

调用稀疏算子API时，需引用依赖的头文件和库文件。

- 依赖的头文件：`cann_ops_sparse.h`
- 依赖的库文件：稀疏算子库文件

## 接口列表

接口按用途分为两类：

- **通用 API**：handle / stream / 版本，以及稠密向量、稀疏向量、稀疏矩阵、稠密矩阵等描述符的创建、查询与销毁。
- **算子 API**：稀疏计算、格式转换/排序、三对角求解，以及 SpMVOp / SpMMOp 等算子专用接口。

平台级算子覆盖总表见仓库根目录 [README · 算子支持情况](../../README.md#算子支持情况)。

### 通用 API

| 接口名 | 说明 |
|--------|------|
| [aclsparseCreate](#aclsparsecreate) | 创建稀疏矩阵处理器 |
| [aclsparseDestroy](#aclsparsedestroy) | 销毁稀疏矩阵处理器 |
| [aclsparseSetStream](#aclsparsesetstream) | 设置处理器使用的 stream |
| [aclsparseGetStream](#aclsparsegetstream) | 获取处理器当前的 stream |
| [aclsparseGetVersion](#aclsparsegetversion) | 获取版本号 |
| [aclsparseCreateDnVec](#aclsparsecreatednvec) | 创建稠密向量 |
| [aclsparseDestroyDnVec](#aclsparsedestroydnvec) | 销毁稠密向量描述符 |
| [aclsparseDnVecGet](#aclsparsednvecget) | 获取稠密向量描述符的全部字段 |
| [aclsparseDnVecGetValues](#aclsparsednvecgetvalues) | 获取稠密向量描述符的 values 指针 |
| [aclsparseDnVecSetValues](#aclsparsednvecsetvalues) | 设置稠密向量描述符的 values 指针 |
| [aclsparseCreateSpVec](#aclsparsecreatespvec) | 创建稀疏向量 |
| [aclsparseDestroySpVec](#aclsparsedestroyspvec) | 销毁稀疏向量描述符 |
| [aclsparseSpVecGet](#aclsparsespvecget) | 获取稀疏向量描述符的全部字段 |
| [aclsparseSpVecGetIndexBase](#aclsparsespvecgetindexbase) | 获取稀疏向量的索引基值 |
| [aclsparseSpVecGetValues](#aclsparsespvecgetvalues) | 获取稀疏向量描述符的 values 指针 |
| [aclsparseSpVecSetValues](#aclsparsespvecsetvalues) | 设置稀疏向量描述符的 values 指针 |
| [aclsparseCreateCsr](#aclsparsecreatecsr) | 创建CSR格式稀疏矩阵 |
| [aclsparseCsrSetStridedBatch](#aclsparsecsrsetstridedbatch) | 设置CSR描述符的batch数与batch步长 |
| [aclsparseCsrGet](#aclsparsecsrget) | 获取CSR稀疏矩阵描述符的全部字段 |
| [aclsparseConstCsrGet](#aclsparseconstcsrget) | 获取只读(const)CSR稀疏矩阵描述符的全部字段 |
| [aclsparseCreateBsr](#aclsparsecreatebsr) | 创建BSR格式稀疏矩阵 |
| [aclsparseCreateConstBsr](#aclsparsecreateconstbsr) | 创建只读(const) BSR格式稀疏矩阵 |
| [aclsparseBsrSetStridedBatch](#aclsparsebsrsetstridedbatch) | 设置BSR描述符的strided-batch属性 |
| [aclsparseCreateCsc](#aclsparsecreatecsc) | 创建CSC格式稀疏矩阵 |
| [aclsparseCreateConstCsc](#aclsparsecreateconstcsc) | 创建只读(const)CSC格式稀疏矩阵 |
| [aclsparseCscGet](#aclsparsecscget) | 获取CSC稀疏矩阵描述符的全部字段 |
| [aclsparseConstCscGet](#aclsparseconstcscget) | 获取只读(const)CSC稀疏矩阵描述符的全部字段 |
| [aclsparseCreateCoo](#aclsparsecreatecoo) | 创建COO格式稀疏矩阵 |
| [aclsparseCreateConstCoo](#aclsparsecreateconstcoo) | 创建只读(const)COO格式稀疏矩阵 |
| [aclsparseCooGet](#aclsparsecooget) | 获取COO稀疏矩阵描述符的全部字段 |
| [aclsparseConstCooGet](#aclsparseconstcooget) | 获取只读(const)COO稀疏矩阵描述符的全部字段 |
| [aclsparseCooSetStridedBatch](#aclsparsecoosetstridedbatch) | 设置COO描述符的batch数与batch步长 |
| [aclsparseCreateBlockedEll](#aclsparsecreateblockedell) | 创建Blocked-ELL格式稀疏矩阵 |
| [aclsparseBlockedEllGet](#aclsparseblockedellget) | 获取Blocked-ELL稀疏矩阵描述符的全部字段 |
| [aclsparseConstBlockedEllGet](#aclsparseconstblockedellget) | 获取只读(const)Blocked-ELL稀疏矩阵描述符的全部字段 |
| [aclsparseDestroySpMat](#aclsparsedestroyspmat) | 销毁稀疏矩阵对象 |
| [aclsparseSpMatGetFormat](#aclsparsespmatgetformat) | 获取稀疏矩阵的存储格式 |
| [aclsparseSpMatGetIndexBase](#aclsparsespmatgetindexbase) | 获取稀疏矩阵描述符的索引基值 |
| [aclsparseSpMatGetValues](#aclsparsespmatgetvalues) | 获取稀疏矩阵描述符的 values 指针 |
| [aclsparseSpMatSetValues](#aclsparsespmatsetvalues) | 设置稀疏矩阵描述符的 values 指针 |
| [aclsparseSpMatGetSize](#aclsparsespmatgetsize) | 获取稀疏矩阵的逻辑行列数及非零计数 |
| [aclsparseSpMatGetStridedBatch](#aclsparsespmatgetstridedbatch) | 获取稀疏矩阵描述符的batch数 |
| [aclsparseCreateDnMat](#aclsparsecreatednmat) | 创建稠密矩阵 |
| [aclsparseDestroyDnMat](#aclsparsedestroydnmat) | 销毁稠密矩阵描述符 |
| [aclsparseDnMatGet](#aclsparsednmatget) | 获取稠密矩阵描述符的全部字段 |
| [aclsparseDnMatGetValues](#aclsparsednmatgetvalues) | 获取稠密矩阵描述符的 values 指针 |
| [aclsparseDnMatSetValues](#aclsparsednmatsetvalues) | 设置稠密矩阵描述符的 values 指针 |
| [aclsparseDnMatGetStridedBatch](#aclsparsednmatgetstridedbatch) | 获取稠密矩阵的strided-batch属性 |
| [aclsparseDnMatSetStridedBatch](#aclsparsednmatsetstridedbatch) | 设置稠密矩阵的strided-batch属性 |
| [aclsparseSetPointerMode](../../include/cann_ops_sparse.h) | 设置 alpha/beta 标量指针的 Host/Device 模式 |
| [aclsparseGetPointerMode](../../include/cann_ops_sparse.h) | 获取 alpha/beta 标量指针的 Host/Device 模式 |
| [aclsparseSetWorkspace](../../include/cann_ops_sparse.h) | 设置 handle 复用的用户 workspace |
| [aclsparseGetWorkspace](../../include/cann_ops_sparse.h) | 获取 handle 当前生效的 workspace 及大小 |
| [aclsparseCreateConstDnVec](../../include/cann_ops_sparse.h) | 创建只读(const)稠密向量描述符 |
| [aclsparseConstDnVecGet](../../include/cann_ops_sparse.h) | 获取只读(const)稠密向量描述符的全部字段 |
| [aclsparseConstDnVecGetValues](../../include/cann_ops_sparse.h) | 获取只读(const)稠密向量描述符的 values 指针 |
| [aclsparseDnVecSetStride](../../include/cann_ops_sparse.h) | 设置稠密向量描述符的元素 stride |
| [aclsparseDnVecGetStride](../../include/cann_ops_sparse.h) | 获取稠密向量描述符的元素 stride |
| [aclsparseCreateConstSpVec](../../include/cann_ops_sparse.h) | 创建只读(const)稀疏向量描述符 |
| [aclsparseConstSpVecGet](../../include/cann_ops_sparse.h) | 获取只读(const)稀疏向量描述符的全部字段 |
| [aclsparseConstSpVecGetValues](../../include/cann_ops_sparse.h) | 获取只读(const)稀疏向量描述符的 values 指针 |
| [aclsparseCreateConstCsr](../../include/cann_ops_sparse.h) | 创建只读(const)CSR格式稀疏矩阵 |
| [aclsparseCsrSetPointers](../../include/cann_ops_sparse.h) | 绑定/更新 CSR 描述符的行偏移、列索引与值指针 |
| [aclsparseCsrSetStrides](../../include/cann_ops_sparse.h) | 设置 CSR 描述符的三数组元素 stride |
| [aclsparseCsrGetStrides](../../include/cann_ops_sparse.h) | 获取 CSR 描述符的三数组元素 stride |
| [aclsparseCscSetPointers](../../include/cann_ops_sparse.h) | 绑定/更新 CSC 描述符的列偏移、行索引与值指针 |
| [aclsparseCooSetPointers](../../include/cann_ops_sparse.h) | 绑定/更新 COO 描述符的行索引、列索引与值指针 |
| [aclsparseConstSpMatGetValues](../../include/cann_ops_sparse.h) | 获取只读(const)稀疏矩阵描述符的 values 指针 |
| [aclsparseCreateSlicedEll](../../include/cann_ops_sparse.h) | 创建 Sliced-ELL 格式稀疏矩阵 |
| [aclsparseCreateConstSlicedEll](../../include/cann_ops_sparse.h) | 创建只读(const)Sliced-ELL 格式稀疏矩阵 |
| [aclsparseCreateConstDnMat](../../include/cann_ops_sparse.h) | 创建只读(const)稠密矩阵描述符 |
| [aclsparseConstDnMatGet](../../include/cann_ops_sparse.h) | 获取只读(const)稠密矩阵描述符的全部字段 |
| [aclsparseConstDnMatGetValues](../../include/cann_ops_sparse.h) | 获取只读(const)稠密矩阵描述符的 values 指针 |
| [aclsparseCreateMatDescr](../../include/cann_ops_sparse.h) | 创建 Legacy MatDescr（旧版矩阵属性描述符） |
| [aclsparseDestroyMatDescr](../../include/cann_ops_sparse.h) | 销毁 Legacy MatDescr |
| [aclsparseSetMatType](../../include/cann_ops_sparse.h) | 设置 Legacy MatDescr 的矩阵类型 |
| [aclsparseGetMatType](../../include/cann_ops_sparse.h) | 获取 Legacy MatDescr 的矩阵类型 |
| [aclsparseSetMatFillMode](../../include/cann_ops_sparse.h) | 设置 Legacy MatDescr 的 fill mode |
| [aclsparseGetMatFillMode](../../include/cann_ops_sparse.h) | 获取 Legacy MatDescr 的 fill mode |
| [aclsparseSetMatDiagType](../../include/cann_ops_sparse.h) | 设置 Legacy MatDescr 的 diag type |
| [aclsparseGetMatDiagType](../../include/cann_ops_sparse.h) | 获取 Legacy MatDescr 的 diag type |
| [aclsparseSetMatIndexBase](../../include/cann_ops_sparse.h) | 设置 Legacy MatDescr 的索引基址 |
| [aclsparseGetMatIndexBase](../../include/cann_ops_sparse.h) | 获取 Legacy MatDescr 的索引基址 |
| [aclsparseSpMatGetAttribute](../../include/cann_ops_sparse.h) | 获取稀疏矩阵描述符的 fill mode / diag type 属性 |
| [aclsparseSpMatSetAttribute](../../include/cann_ops_sparse.h) | 设置稀疏矩阵描述符的 fill mode / diag type 属性 |

### 算子 API

| 接口名 | 说明 |
|--------|------|
| [aclsparseGather](#aclsparsegather) | 从稠密向量中按稀疏索引收集元素 |
| [aclsparseSpMVGetBufferSize](#aclsparsespmvgetbuffersize) | 获取SpMV缓冲区大小 |
| [aclsparseSpMVPreprocess](#aclsparsespmvpreprocess) | SpMV预处理 |
| [aclsparseSpMV](#aclsparsespmv) | 稀疏矩阵向量乘法 |
| [aclsparseSpMMGetBufferSize](#aclsparsespmmgetbuffersize) | 获取SpMM缓冲区大小 |
| [aclsparseSpMMPreprocess](#aclsparsespmmpreprocess) | SpMM预处理 |
| [aclsparseSpMM](#aclsparsespmm) | 稀疏矩阵-稠密矩阵乘法 |
| [aclsparseSpSV_createDescr](../../sparse/spsv/README.md#aclsparsespsv_createdescr) | 创建SpSV描述符 |
| [aclsparseSpSV_destroyDescr](../../sparse/spsv/README.md#aclsparsespsv_destroydescr) | 销毁SpSV描述符 |
| [aclsparseSpSV_bufferSize](../../sparse/spsv/README.md#aclsparsespsv_buffersize) | 查询SpSV设备工作区大小 |
| [aclsparseSpSV_analysis](../../sparse/spsv/README.md#aclsparsespsv_analysis) | SpSV稀疏矩阵预处理 |
| [aclsparseSpSV_solve](../../sparse/spsv/README.md#aclsparsespsv_solve) | 求解稀疏三角线性系统 |
| [aclsparseSpSV_updateMatrix](../../sparse/spsv/README.md#aclsparsespsv_updatematrix) | 更新SpSV矩阵数值 |
| [aclsparseSDDMMBufferSize](#aclsparsesddmmbuffersize) | 获取SDDMM工作区大小 |
| [aclsparseSDDMMPreprocess](#aclsparsesddmmpreprocess) | SDDMM稀疏pattern校验与预处理 |
| [aclsparseSDDMM](#aclsparsesddmm) | 采样稠密-稠密矩阵乘法 |
| [aclsparseSpMVOp_bufferSize](#aclsparsespmvop_buffersize) | 获取 SpMVOp workspace 大小 |
| [aclsparseSpMVOp_createDescr](#aclsparsespmvop_createdescr) | 创建 SpMVOp 描述符并执行预处理 |
| [aclsparseSpMVOp_destroyDescr](#aclsparsespmvop_destroydescr) | 销毁 SpMVOp 描述符 |
| [aclsparseSpMVOp_createPlan](#aclsparsespmvop_createplan) | 创建 SpMVOp 执行计划 |
| [aclsparseSpMVOp_destroyPlan](#aclsparsespmvop_destroyplan) | 销毁 SpMVOp 执行计划 |
| [aclsparseSpMVOp_setGlobalUserData](#aclsparsespmvop_setglobaluserdata) | 设置 SpMVOp epilogue 用户数据（NPU 侧为 no-op） |
| [aclsparseSpMVOp](#aclsparsespmvop) | 执行稀疏矩阵-向量乘法 |
| [aclsparseSpMMOp_bufferSize](#aclsparsespmmop_buffersize) | 获取 workspace 大小 |
| [aclsparseSpMMOp_createDescr](#aclsparsespmmop_createdescr) | 创建描述符并执行预处理 |
| [aclsparseSpMMOp_destroyDescr](#aclsparsespmmop_destroydescr) | 销毁描述符 |
| [aclsparseSpMMOp_createPlan](#aclsparsespmmop_createplan) | 创建执行计划 |
| [aclsparseSpMMOp_destroyPlan](#aclsparsespmmop_destroyplan) | 销毁执行计划 |
| [aclsparseSpMMOp_setGlobalUserData](#aclsparsespmmop_setglobaluserdata) | 设置 epilogue 用户数据（NPU 侧为 no-op） |
| [aclsparseSpMMOp](#aclsparsespmmop) | 稀疏矩阵-稠密矩阵乘法（descriptor/plan 生命周期模式） |
| [aclsparseSgtsv2](#aclsparsesgtsv2) | 三对角线性方程组带选主元求解（FP32，Multiple RHS） |
| [aclsparseSgtsv2_bufferSizeExt](#aclsparsesgtsv2_buffersizeext) | 查询 aclsparseSgtsv2 所需工作区大小 |
| [aclsparseCgtsv2](#aclsparsecgtsv2) | 复数三对角线性方程组带部分选主元求解（complex64，Multiple RHS） |
| [aclsparseCgtsv2_bufferSizeExt](#aclsparsecgtsv2_buffersizeext) | 查询 aclsparseCgtsv2 所需工作区大小 |
| [aclsparseXcscsort_bufferSizeExt](#aclsparsexcscsort_buffersizeext) | 获取CSC排序缓冲区大小 |
| [aclsparseXcscsort](#aclsparsexcscsort) | CSC格式按列稳定排序 |
| [aclsparseXcoo2csr](../../sparse/coo2csr/README.md#aclsparsexcoo2csr) | 将 COO 行索引转换为 CSR 行指针 |
| [aclsparseSpGEAM_createDescr](../../sparse/spgeam/README.md) | 创建 Ascend 950 CSR 稀疏加法的三阶段描述符 |
| [aclsparseSpGEAM_destroyDescr](../../sparse/spgeam/README.md) | 销毁 SpGEAM 描述符 |
| [aclsparseSpGEAM_bufferSize](../../sparse/spgeam/README.md) | 查询 SpGEAM 工作区字节数 |
| [aclsparseSpGEAM_nnz](../../sparse/spgeam/README.md) | 写入 C 的 CSR 行偏移并更新 nnz |
| [aclsparseSpGEAM](../../sparse/spgeam/README.md) | 归并排序列索引并计算带权稀疏和 |
| [aclSparseScatterReduce_prod](../../sparse/scatter_reduce_prod/README.md) | Ascend 950 按索引归约乘积前向接口（支持 9 种 dtype 及 0D–8D 非连续张量） |
| [aclSparseScatterReduce_prod_bufferSize](../../sparse/scatter_reduce_prod/README.md) | 查询 aclSparseScatterReduce_prod 前向工作区字节数 |
| [aclSparseScatterReduce_prod_withWorkspace](../../sparse/scatter_reduce_prod/README.md) | 显式外部工作区的按索引归约乘积前向接口 |
| [aclSparseScatterReduce_prod_backward_bufferSize](../../sparse/scatter_reduce_prod/README.md) | 查询按索引归约乘积一阶反向工作区字节数 |
| [aclSparseScatterReduce_prod_backward](../../sparse/scatter_reduce_prod/README.md) | 无除法前缀×后缀按索引归约乘积一阶反向接口 |
| [aclsparseSpGEMMCreateDescr](../../sparse/spgemm/README.md) | 创建跨阶段复用的 SpGEMM 描述符 |
| [aclsparseSpGEMMWorkEstimation](../../sparse/spgemm/README.md#aclsparsespgemmworkestimation) | 查询/执行 SpGEMM 工作量统计（逐行及总中间乘积数） |
| [aclsparseSpGEMMGetNumProducts](../../sparse/spgemm/README.md#aclsparsespgemmgetnumproducts) | 查询 WorkEstimation 得到的中间乘积总数 |
| [aclsparseSpGEMMEstimateMemory](../../sparse/spgemm/README.md#aclsparsespgemmestimatememory) | 查询 ALG2/ALG3 内存规划及 Compute workspace 大小 |
| [aclsparseSpGEMMCompute](../../sparse/spgemm/README.md#aclsparsespgemmcompute) | 查询/执行 SpGEMM 结构与数值计算并更新 nnz(C) |
| [aclsparseSpGEMMCopy](../../sparse/spgemm/README.md#aclsparsespgemmcopy) | 将 SpGEMM 结果列索引与值写入调用方 C 指针 |
| [aclsparseSpGEMMDestroyDescr](../../sparse/spgemm/README.md) | 销毁 SpGEMM Host 描述符（不释放调用方 workspace） |
| [aclsparseSpGEMMSetCInValid](../../sparse/spgemm/README.md) | 兼容旧版 C 输入有效标记调用 |
| [aclsparseSpGEMMGetBufferSize](../../sparse/spgemm/README.md) | 查询旧三阶段兼容接口的共用 workspace 大小 |
| [aclsparseSpGEMMPreprocess](../../sparse/spgemm/README.md) | 执行旧三阶段兼容接口的结构预处理 |
| [aclsparseSpGEMM](../../sparse/spgemm/README.md) | 执行旧三阶段兼容接口的数值计算（未命中缓存时自动预处理） |
| [aclsparseSpSMCreateDescr](../../sparse/spsm/README.md#aclsparsespsmcreatedescr) | 创建 SpSM 描述符 |
| [aclsparseSpSMDestroyDescr](../../sparse/spsm/README.md#aclsparsespsmdestroydescr) | 销毁 SpSM 描述符 |
| [aclsparseSpSMBufferSize](../../sparse/spsm/README.md#aclsparsespsmbuffersize) | 查询 SpSM 设备工作区大小 |
| [aclsparseSpSMAnalysis](../../sparse/spsm/README.md#aclsparsespsmanalysis) | SpSM 稀疏三角矩阵预处理 |
| [aclsparseSpSM](../../sparse/spsm/README.md#aclsparsespsm) | 求解稀疏三角线性方程组（多右端项） |
| [aclsparseSpSMUpdateMatrix](../../sparse/spsm/README.md#aclsparsespsmupdatematrix) | 更新 SpSM 矩阵数值（结构不变） |
| [aclsparseSgtsv2Nopivot](../../sparse/gtsv2_nopivot/README.md#aclsparsesgtsv2nopivot) | 无选主元（Thomas 消元）三对角求解，FP32，要求良态输入 |
| [aclsparseSgtsv2Nopivot_bufferSizeExt](../../sparse/gtsv2_nopivot/README.md#aclsparsesgtsv2nopivot_buffersizeext) | 查询 aclsparseSgtsv2Nopivot 所需工作区大小 |
| [aclsparseSgtsv2StridedBatch](../../sparse/gtsv2_strided_batch/README.md#aclsparsesgtsv2stridedbatch) | 按 stride 分批的三对角求解，FP32，多右端项 |
| [aclsparseSgtsv2StridedBatch_bufferSizeExt](../../sparse/gtsv2_strided_batch/README.md#aclsparsesgtsv2stridedbatch_buffersizeext) | 查询 aclsparseSgtsv2StridedBatch 所需工作区大小 |
| [aclsparseSgtsvInterleavedBatch](../../sparse/gtsv_interleaved_batch/README.md#aclsparsesgtsvinterleavedbatch) | 交错布局（interleaved）批处理三对角求解，FP32 |
| [aclsparseSgtsvInterleavedBatch_bufferSizeExt](../../sparse/gtsv_interleaved_batch/README.md#aclsparsesgtsvinterleavedbatch_buffersizeext) | 查询 aclsparseSgtsvInterleavedBatch 所需工作区大小 |
| [aclsparseSgpsvInterleavedBatch](../../sparse/gpsv_interleaved_batch/README.md#aclsparsesgpsvinterleavedbatch) | 交错布局批处理五对角（pentadiagonal）求解，FP32 |
| [aclsparseSgpsvInterleavedBatch_bufferSizeExt](../../sparse/gpsv_interleaved_batch/README.md#aclsparsesgpsvinterleavedbatch_buffersizeext) | 查询 aclsparseSgpsvInterleavedBatch 所需工作区大小 |
| [aclsparseCgpsvInterleavedBatch](../../sparse/cgpsv_interleaved_batch/README.md#aclsparsecgpsvinterleavedbatch) | 交错布局批处理复数五对角求解，complex64，QR（Givens 旋转） |
| [aclsparseCgpsvInterleavedBatch_bufferSizeExt](../../sparse/cgpsv_interleaved_batch/README.md#aclsparsecgpsvinterleavedbatch_buffersizeext) | 查询 aclsparseCgpsvInterleavedBatch 所需工作区大小 |
| [aclsparseScsrgeam2](../../sparse/csrgeam2/README.md#aclsparsescsrgeam2) | 两稀疏矩阵加权求和 C=alpha*A+beta*B（CSR，FP32） |
| [aclsparseScsrgeam2_bufferSizeExt](../../sparse/csrgeam2/README.md#aclsparsescsrgeam2_buffersizeext) | 查询 aclsparseScsrgeam2 所需工作区大小 |
| [aclsparseCcsrgeam2](../../sparse/csrgeam2/README.md#aclsparseccsrgeam2) | 两稀疏矩阵加权求和 C=alpha*A+beta*B（CSR，complex64） |
| [aclsparseCcsrgeam2_bufferSizeExt](../../sparse/csrgeam2/README.md#aclsparseccsrgeam2_buffersizeext) | 查询 aclsparseCcsrgeam2 所需工作区大小 |
| [aclsparseXcsrgeam2Nnz](../../sparse/csrgeam2/README.md#aclsparsexcsrgeam2nnz) | 计算 csrgeam2 输出 nnz 并写回 csrRowPtrC/nnzTotal |
| [aclsparseScsr2gebsr](../../sparse/csr2gebsr/README.md#aclsparsescsr2gebsr) | CSR 转 GEBSR（FP32） |
| [aclsparseScsr2gebsr_bufferSize](../../sparse/csr2gebsr/README.md#aclsparsescsr2gebsr_buffersize) | 查询 aclsparseScsr2gebsr 所需工作区大小 |
| [aclsparseXcsr2gebsrNnz](../../sparse/csr2gebsr/README.md#aclsparsexcsr2gebsrnnz) | 计算 csr2gebsr 输出块级 nnz 并写回 bsrRowPtrC/nnzTotal |
| [aclsparseHcsr2gebsr](../../sparse/csr2gebsr/README.md) | CSR 转 GEBSR（FP16） |
| [aclsparseHcsr2gebsr_bufferSize](../../sparse/csr2gebsr/README.md) | 查询 aclsparseHcsr2gebsr 所需工作区大小 |
| [aclsparseIcsr2gebsr](../../sparse/csr2gebsr/README.md) | CSR 转 GEBSR（INT32） |
| [aclsparseIcsr2gebsr_bufferSize](../../sparse/csr2gebsr/README.md) | 查询 aclsparseIcsr2gebsr 所需工作区大小 |
| [aclsparseBhcsr2gebsr](../../sparse/csr2gebsr/README.md) | CSR 转 GEBSR（BF16） |
| [aclsparseBhcsr2gebsr_bufferSize](../../sparse/csr2gebsr/README.md) | 查询 aclsparseBhcsr2gebsr 所需工作区大小 |
| [aclsparseGebsr2gebsc](../../sparse/gebsr2gebsc/README.md#aclsparsegebsr2gebsc) | GEBSR 转 GEBSC（块级转置重排） |
| [aclsparseGebsr2gebsc_bufferSize](../../sparse/gebsr2gebsc/README.md#aclsparsegebsr2gebsc_buffersize) | 查询 aclsparseGebsr2gebsc 所需工作区大小 |
| [aclsparseCsr2cscEx2](../../sparse/csr2csc_ex2/README.md#aclsparsecsr2cscex2) | CSR 转 CSC（type-generic：INT8/FP16/BF16/FP32） |
| [aclsparseCsr2cscEx2_bufferSize](../../sparse/csr2csc_ex2/README.md#aclsparsecsr2cscex2_buffersize) | 查询 aclsparseCsr2cscEx2 所需工作区大小 |
| [aclsparseDenseToSparseGetBufferSize](../../sparse/densetosparse/README.md) | 查询 DenseToSparse Analysis/Convert 所需 workspace 大小 |
| [aclsparseDenseToSparseAnalysis](../../sparse/densetosparse/README.md) | DenseToSparse 结构分析（统计非零并写 offsets） |
| [aclsparseDenseToSparseConvert](../../sparse/densetosparse/README.md) | DenseToSparse 执行转换（写 indices/values） |
| [aclsparseSparseToDense](../../sparse/sparse2dense/README.md) | 稀疏转稠密（CSR/COO → 稠密矩阵） |
| [aclsparseSparseToDense_bufferSize](../../sparse/sparse2dense/README.md) | 查询 aclsparseSparseToDense 所需工作区大小 |
| [aclsparseCreateCubeSpmmMat](../../sparse/cube_spmm/README.md#aclsparsecreatecubespmmmat) | 创建 CubeSpMM 专用稀疏矩阵描述符 |
| [aclsparseDestroyCubeSpmmMat](../../sparse/cube_spmm/README.md#aclsparsedestroycubespmmmat) | 销毁 CubeSpMM 稀疏矩阵描述符 |
| [aclsparseCubeSpmmPreprocess](../../sparse/cube_spmm/README.md) | CubeSpMM 预处理（结构分析与重排） |
| [aclsparseCubeSpmmGetBufferSize](../../sparse/cube_spmm/README.md#aclsparsecubespmmgetbuffersize) | 查询 CubeSpMM 所需工作区大小 |
| [aclsparseCubeSpmm](../../sparse/cube_spmm/README.md#aclsparsecubespmm) | 执行 CubeSpMM（Cube 加速稀疏-稠密矩阵乘） |
| [aclsparseCubeSpmmPadDenseMatrixB](../../sparse/cube_spmm/README.md#aclsparsecubespmmpaddensematrixb) | 按 CubeSpMM 布局要求补齐稠密 B 矩阵 |
| [aclsparseCubeSpmm1dCreatePlan](#aclsparsecubespmm1dcreateplan) | 从 Host vector-CSR 准备 CubeSpMM 1D 计划（仅 Atlas A2系列产品、Atlas A3系列产品，arch22） |
| [aclsparseCubeSpmm1dCreateCsrPlan](#aclsparsecubespmm1dcreatecsrplan) | 从 Host 标准 CSR 转换并准备 CubeSpMM 1D 计划（仅 Atlas A2系列产品、Atlas A3系列产品，arch22） |
| [aclsparseCubeSpmm1dGetPlanInfo](#aclsparsecubespmm1dgetplaninfo) | 查询 CubeSpMM 1D 的逻辑/补齐尺寸、配置和内存需求（仅 arch22） |
| [aclsparseCubeSpmm1dExecute](#aclsparsecubespmm1dexecute) | 异步计算 FP16 A/B、FP32 输出的 C=A×B，执行前清零 C（仅 arch22） |
| [aclsparseCubeSpmm1dDestroyPlan](#aclsparsecubespmm1ddestroyplan) | 释放 CubeSpMM 1D 计划及其持有的 A，不等待 stream（仅 arch22） |
| [aclsparseXcoosort_bufferSizeExt](../../sparse/coosort/README.md#aclsparsexcoosort_buffersizeext) | 查询 COO 排序所需工作区大小 |
| [aclsparseXcoosortByRow](../../sparse/coosort/README.md#aclsparsexcoosortbyrow) | COO 坐标按行稳定排序 |
| [aclsparseXcoosortByColumn](../../sparse/coosort/README.md#aclsparsexcoosortbycolumn) | COO 坐标按列稳定排序 |
| [aclsparseXcsrsort](../../sparse/csrsort/README.md#aclsparsexcsrsort) | CSR 按行内列索引稳定排序 |
| [aclsparseXcsrsort_bufferSizeExt](../../sparse/csrsort/README.md#aclsparsexcsrsort_buffersizeext) | 查询 CSR 排序所需工作区大小 |
| [aclsparseXcsr2coo](../../sparse/csr2coo/README.md#aclsparsexcsr2coo) | CSR 行指针展开为 COO 行索引 |
| [aclsparseSnnz](../../sparse/nnz/README.md#aclsparsesnnz) | 统计稠密矩阵每行/列及总非零元素个数（FP32） |
| [aclsparseGatherRaw](../../sparse/gather/README.md) | Gather 原始形式：按索引与基址收集元素（无描述符） |
| [aclsparseScatter](../../sparse/scatter/README.md#aclsparsescatter) | 按稀疏索引将向量散射写入稠密向量 |
| [aclsparseAxpyi](../../sparse/axpyi/README.md#aclsparseaxpyi) | 稀疏向量缩放后累加到稠密向量的指定索引位置 |
| [aclSparseScatterReduce_amax](../../sparse/scatter_reduce_amax_amin/README.md) | 按索引沿指定轴执行最大值散布归约（amax） |
| [aclSparseScatterReduce_amin](../../sparse/scatter_reduce_amax_amin/README.md) | 按索引沿指定轴执行最小值散布归约（amin） |
| [aclSparseScatterReduce_getWorkspaceSize](../../sparse/scatter_reduce_amax_amin/README.md) | 查询 ScatterReduce 前向所需工作区字节数 |
| [aclSparseScatterReduceBackward_getWorkspaceSize](../../sparse/scatter_reduce_amax_amin/README.md) | 查询 ScatterReduce 一阶反向所需工作区字节数 |
| [aclSparseScatterReduceBackward_amax](../../sparse/scatter_reduce_amax_amin/README.md) | ScatterReduce 最大值散布归约一阶反向 |
| [aclSparseScatterReduceBackward_amin](../../sparse/scatter_reduce_amax_amin/README.md) | ScatterReduce 最小值散布归约一阶反向 |
| [aclsparseSpvv](../../sparse/spvv/README.md#aclsparsespvv) | 稀疏向量点积（SpVV） |

## 接口详情

### aclsparseCreate

```c
aclsparseStatus_t aclsparseCreate(aclsparseHandle_t *handle);
```

**功能**：创建稀疏矩阵处理器。处理器的 stream 默认为 `nullptr`（默认 stream），如需指定请调用 `aclsparseSetStream`。

**参数说明**：

- `handle`（IN/OUT）：HOST，返回创建的稀疏矩阵处理器句柄。调用前 `*handle` 必须为 `nullptr`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseDestroy

```c
aclsparseStatus_t aclsparseDestroy(aclsparseHandle_t handle);
```

**功能**：销毁稀疏矩阵处理器。stream 由用户托管，此接口不会销毁 stream。

**参数说明**：

- `handle`（IN）：稀疏矩阵处理器句柄。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSetStream

```c
aclsparseStatus_t aclsparseSetStream(aclsparseHandle_t handle, aclrtStream stream);
```

**功能**：设置处理器后续算子执行所使用的 stream。

**参数说明**：

- `handle`（IN）：稀疏矩阵处理器句柄。
- `stream`（IN）：要绑定的 stream，`nullptr` 表示使用默认 stream。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseGetStream

```c
aclsparseStatus_t aclsparseGetStream(aclsparseHandle_t handle, aclrtStream *stream);
```

**功能**：获取处理器当前绑定的 stream。

**参数说明**：

- `handle`（IN）：稀疏矩阵处理器句柄。
- `stream`（OUT）：返回当前 stream。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseGetVersion

```c
aclsparseStatus_t aclsparseGetVersion(aclsparseHandle_t handle, int *version);
```

**功能**：获取 ops-sparse 版本号。版本号编码为 `MAJOR * 10000 + MINOR * 100 + PATCH`，如 `10000` 表示 1.0.0。

**参数说明**：

- `handle`（IN）：HOST，稀疏矩阵处理器句柄，可为 `nullptr`。
- `version`（OUT）：HOST，输出参数，接收版本号。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`version` 为空
- 其他值：失败

---

### aclsparseCreateDnVec

```c
aclsparseStatus_t aclsparseCreateDnVec(
    aclsparseDnVecDescr_t *dnVecDescr,
    int64_t size,
    void *values,
    aclDataType valueType
);
```

**功能**：创建一个稠密向量。

**参数说明**：

- `dnVecDescr`（OUT）：HOST，稠密向量描述符的输出指针，不可为空。
- `size`（IN）：HOST，向量大小，必须非负。
- `values`（IN）：DEVICE，向量数据指针。创建时可为 `nullptr`，便于先查询工作区大小。
- `valueType`（IN）：HOST，值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseDestroyDnVec

```c
aclsparseStatus_t aclsparseDestroyDnVec(aclsparseConstDnVecDescr_t dnVecDescr);
```

**功能**：销毁稠密向量描述符。传 `nullptr` 时无操作并返回 `ACL_SPARSE_STATUS_SUCCESS`（null 容忍契约，对齐 cuSPARSE）。

**参数说明**：

- `dnVecDescr`（IN）：HOST，要销毁的稠密向量描述符，可为 `nullptr`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseDnVecGet

```c
aclsparseStatus_t aclsparseDnVecGet(
    aclsparseDnVecDescr_t dnVecDescr,
    int64_t *size,
    void **values,
    aclDataType *valueType
);
```

**功能**：获取稠密向量描述符的全部字段。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `dnVecDescr`（IN）：HOST，稠密向量描述符。
- `size`（OUT）：HOST，向量的大小，可选。
- `values`（OUT）：DEVICE，向量的值指针。
- `valueType`（OUT）：HOST，值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnVecDescr` 为空指针

---

### aclsparseDnVecGetValues

```c
aclsparseStatus_t aclsparseDnVecGetValues(
    aclsparseDnVecDescr_t dnVecDescr,
    void **values
);
```

**功能**：获取稠密向量描述符的 values 指针。

**参数说明**：

- `dnVecDescr`（IN）：HOST，稠密向量描述符。
- `values`（OUT）：DEVICE，向量的值指针。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnVecDescr` 为空指针

---

### aclsparseDnVecSetValues

```c
aclsparseStatus_t aclsparseDnVecSetValues(
    aclsparseDnVecDescr_t dnVecDescr,
    void *values
);
```

**功能**：设置稠密向量描述符的 values 指针。

**参数说明**：

- `dnVecDescr`（IN）：HOST，稠密向量描述符。
- `values`（IN）：DEVICE，向量的值指针。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnVecDescr` 为空指针

---

### aclsparseCreateSpVec

```c
aclsparseStatus_t aclsparseCreateSpVec(
    aclsparseSpVecDescr_t *spVecDescr,
    int64_t size,
    int64_t nnz,
    void *indices,
    void *values,
    aclsparseIndexType_t idxType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个稀疏向量描述符。

**参数说明**：

- `spVecDescr`（IN/OUT）：HOST，稀疏向量描述符。
- `size`（IN）：HOST，稀疏向量的大小（元素总数）。
- `nnz`（IN）：HOST，稀疏向量的非零元素个数。
- `indices`（IN）：DEVICE，索引数组，长度为 `nnz`。
- `values`（IN）：DEVICE，值数组，长度为 `nnz`。
- `idxType`（IN）：HOST，`indices` 的数据类型。
- `idxBase`（IN）：HOST，`indices` 的索引基值。
- `valueType`（IN）：HOST，`values` 的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spVecDescr` 为空指针，或 `size < 0`，或 `nnz < 0`，或 `nnz > size`
- `ACL_SPARSE_STATUS_ALLOC_FAILED`：内存分配失败

---

### aclsparseDestroySpVec

```c
aclsparseStatus_t aclsparseDestroySpVec(aclsparseConstSpVecDescr_t spVecDescr);
```

**功能**：销毁稀疏向量描述符。接受 const 描述符，非 const 描述符同样支持。传 `nullptr` 时无操作并返回 `ACL_SPARSE_STATUS_SUCCESS`（null 容忍契约，对齐 cuSPARSE）。

**参数说明**：

- `spVecDescr`（IN）：HOST，要销毁的稀疏向量描述符，可为 `nullptr`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功

---

### aclsparseSpVecGet

```c
aclsparseStatus_t aclsparseSpVecGet(
    aclsparseSpVecDescr_t spVecDescr,
    int64_t *size,
    int64_t *nnz,
    void **indices,
    void **values,
    aclsparseIndexType_t *idxType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取稀疏向量描述符的全部字段。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spVecDescr`（IN）：HOST，稀疏向量描述符。
- `size`（OUT）：HOST，稀疏向量的大小。
- `nnz`（OUT）：HOST，非零元素个数。
- `indices`（OUT）：DEVICE，索引数组指针。
- `values`（OUT）：DEVICE，值数组指针。
- `idxType`（OUT）：HOST，索引数据类型。
- `idxBase`（OUT）：HOST，索引基值。
- `valueType`（OUT）：HOST，值数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spVecDescr` 为空指针

---

### aclsparseSpVecGetIndexBase

```c
aclsparseStatus_t aclsparseSpVecGetIndexBase(
    aclsparseConstSpVecDescr_t spVecDescr,
    aclsparseIndexBase_t *idxBase
);
```

**功能**：获取稀疏向量描述符的索引基值。接受 const 描述符，非 const 描述符同样支持。

**参数说明**：

- `spVecDescr`（IN）：HOST，稀疏向量描述符。
- `idxBase`（OUT）：HOST，索引基值；为空指针时不回写，仍返回成功。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spVecDescr` 为空指针或签名非法

---

### aclsparseSpVecGetValues

```c
aclsparseStatus_t aclsparseSpVecGetValues(
    aclsparseSpVecDescr_t spVecDescr,
    void **values
);
```

**功能**：获取稀疏向量描述符的 values 指针。

**参数说明**：

- `spVecDescr`（IN）：HOST，稀疏向量描述符。
- `values`（OUT）：DEVICE，值数组指针，长度为 `nnz`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spVecDescr` 为空指针

---

### aclsparseSpVecSetValues

```c
aclsparseStatus_t aclsparseSpVecSetValues(
    aclsparseSpVecDescr_t spVecDescr,
    void *values
);
```

**功能**：设置稀疏向量描述符的 values 指针。

**参数说明**：

- `spVecDescr`（IN）：HOST，稀疏向量描述符。
- `values`（IN）：DEVICE，值数组指针，长度为 `nnz`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spVecDescr` 为空指针

---

### aclsparseGather

```c
aclsparseStatus_t aclsparseGather(
    aclsparseHandle_t handle,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseSpVecDescr_t vecX);
```

**功能**：从稠密向量 Y 中按稀疏向量 X 的索引数组收集元素，满足 `X.values[i] = Y[X.indices[i] - idxBase]`（i = 0 .. nnz-1）。调用后 `X.values` 被覆写为从 Y 中收集到的值。不需要 workspace，不需要 preprocess 阶段，单步调用即可完成计算。

**产品支持情况**：

- Ascend 950PR&950DT系列产品（arch35）：支持
- Atlas A3系列产品（arch22）：支持
- Atlas A2系列产品（arch22）：支持

> 说明：arch22 与 arch35 支持的 dtype / 索引类型范围不同，详见 `sparse/gather/README.md`。

**参数说明**：

- `handle`（IN）：HOST，ops-sparse 库上下文句柄，携带 stream，须先调用 `aclsparseSetStream`。
- `vecY`（IN）：HOST，稠密向量 Y 的描述符（数据源），仅读取 values。
- `vecX`（IN/OUT）：HOST，稀疏向量 X 的描述符：读取 indices 和 idxBase，写入 values。

**约束说明**：

- handle 不可为 nullptr，否则返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`
- vecY、vecX 不可为 nullptr，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`
- vecX.valueType 与 vecY.valueType 必须一致
- 基数约束：arch35（Ascend 950PR&950DT系列产品）要求 `vecX.size == vecY.size` 且 `0 <= nnz <= size`；arch22（Atlas A2系列产品、Atlas A3系列产品）不做基数约束，合法性取决于逐索引落点（`nnz` 可大于 `vecY.size`）
- vecX.indices 中每个索引值 `X.indices[i] - idxBase` 必须在 `[0, vecY.size)` 范围内：arch22 在 Host 侧逐索引校验，越界显式返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；arch35 遵循异步错误协议，合法索引为调用方前置条件
- 支持索引乱序（indices 不需要排序）
- 支持 vecX.indices 中存在重复元素

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：handle 为空
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数非法（空指针等）
- 其他值：失败

---

### 只读(const)稀疏向量描述符构造接口

只读(const)构造接口：数据指针为 `const`，构造出的描述符是 `const` 变体，只能传给接收 `const` 形参的接口。销毁接口（`aclsparseDestroySpVec`）统一接收 `const` 变体，因此 const 与非 const 描述符都可销毁。

```c
aclsparseStatus_t aclsparseCreateConstSpVec(aclsparseConstSpVecDescr_t *spVecDescr, int64_t size,
    int64_t nnz, const void *indices, const void *values, aclsparseIndexType_t idxType,
    aclsparseIndexBase_t idxBase, aclDataType valueType);

aclsparseStatus_t aclsparseConstSpVecGet(aclsparseConstSpVecDescr_t spVecDescr, int64_t *size,
    int64_t *nnz, const void **indices, const void **values, aclsparseIndexType_t *idxType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);

aclsparseStatus_t aclsparseConstSpVecGetValues(aclsparseConstSpVecDescr_t spVecDescr,
    const void **values);
```

---

### aclsparseCreateCsr

```c
aclsparseStatus_t aclsparseCreateCsr(
    aclsparseSpMatDescr_t *spMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t nnz,
    void *csrRowOffsets,
    void *csrColInd,
    void *csrValues,
    aclsparseIndexType_t csrRowOffsetsType,
    aclsparseIndexType_t csrColIndType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个CSR（Compressed Sparse Row）格式的稀疏矩阵。

> **索引类型支持**：`aclsparseCreateCsr` 接受 `ACL_SPARSE_INDEX_32I` 与 `ACL_SPARSE_INDEX_64I`，且 `csrRowOffsetsType` 与 `csrColIndType` 相互独立（四种组合均接受），其他取值返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`（accessor 层与 cuSPARSE 一致）。注意：本仓 CSR 计算类接口（SpMV / SpMM 的 execute 路径）当前仅支持 32I 索引，混用计算接口时以计算接口的约束为准。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，稀疏矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `nnz`（IN）：HOST，矩阵的非零元素个数。
- `csrRowOffsets`（IN）：DEVICE，指向CSR格式行偏移量数组的指针。
- `csrColInd`（IN）：DEVICE，指向CSR格式列索引数组的指针。
- `csrValues`（IN）：DEVICE，指向CSR格式非零元素数组的指针。
- `csrRowOffsetsType`（IN）：HOST，行偏移量数组的数据类型（支持 `ACL_SPARSE_INDEX_32I` / `ACL_SPARSE_INDEX_64I`）。
- `csrColIndType`（IN）：HOST，列索引数组的数据类型（支持 `ACL_SPARSE_INDEX_32I` / `ACL_SPARSE_INDEX_64I`，独立于 `csrRowOffsetsType`）。
- `idxBase`（IN）：HOST，索引的基值（0或1）。
- `valueType`（IN）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseCsrSetStridedBatch

```c
aclsparseStatus_t aclsparseCsrSetStridedBatch(
    aclsparseSpMatDescr_t spMatDescr,
    int batchCount,
    int64_t offsetsBatchStride,
    int64_t columnsValuesBatchStride
);
```

**功能**：设置 CSR 稀疏矩阵描述符的批量（strided batch）属性，对标 cuSPARSE `cusparseCsrSetStridedBatch`。将批量矩阵个数与相邻 batch 间 CSR 数组的地址间隔写入描述符，使其可表达 batch 化稀疏矩阵。步长按元素个数计：`offsetsBatchStride` 作用于行偏移数组（长度 `rows + 1`），`columnsValuesBatchStride` 同时作用于列索引数组与值数组（长度均为 `nnz`，写入描述符的 `columnsBatchStride` 与 `valuesBatchStride` 两个字段）。两个步长取 0 均表示广播——所有 batch 共享对应数组（对齐 cuSPARSE 官方样例与本仓 `aclsparseBsrSetStridedBatch` / `aclsparseCooSetStridedBatch` 的 0=广播约定）。纯 host 操作，不启动 NPU kernel。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，CSR 稀疏矩阵描述符（须由 `aclsparseCreateCsr` 创建，其 `batchCount` / `offsetsBatchStride` / `columnsBatchStride` / `valuesBatchStride` 字段被写入）。
- `batchCount`（IN）：HOST，batch 数，范围为 1..65535。
- `offsetsBatchStride`（IN）：HOST，相邻 batch 行偏移数组的元素偏移；合法取值为 0（广播）或 >= rows + 1，负值非法。
- `columnsValuesBatchStride`（IN）：HOST，相邻 batch 列索引/值数组的元素偏移；合法取值为 0（广播）或 >= nnz，负值非法。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法（错误类型句柄）、`batchCount` 超出 [1, 65535]、任一步长非法（负值或 0 < 步长 < 对应数组长度）、地址范围 (batchCount-1)*步长+数组长度 溢出 int64，或 rows + 1 溢出 int64（rows = INT64_MAX，延迟绑定下可创建）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符不是 CSR 格式

**约束说明**：

- 新建描述符未调用本接口时，默认 `batchCount = 1`、两个步长为 0（未启用批量语义的单矩阵）
- 校验失败时不改写描述符的既有批量属性
- batch 元数据实际变化时失效描述符既有预处理缓存（sddmm 等），需重新执行对应 Preprocess
- **当前版本计算接口尚不消费批量属性**：SpMM/SpMV 等按单矩阵布局计算、GetBufferSize 不按 batch 膨胀；批量计算（如 cuSPARSE 的 `C_i = A_i · B_i` 批量 SpMM / SDDMM 模式）待消费算子交付

---

### aclsparseCreateBsr

```c
aclsparseStatus_t aclsparseCreateBsr(
    aclsparseSpMatDescr_t *spMatDescr,
    int64_t blockRows, int64_t blockCols, int64_t blockNnz,
    int64_t rowBlockSize, int64_t colBlockSize,
    void *bsrRowOffsets, void *bsrColInd, void *bsrValues,
    aclsparseIndexType_t bsrRowOffsetsType,
    aclsparseIndexType_t bsrColIndType,
    aclsparseIndexBase_t idxBase, aclDataType valueType,
    aclsparseOrder_t order);
```

**功能**：创建 BSR（Block Sparse Row）稀疏矩阵描述符。逻辑标量形状为 `blockRows*rowBlockSize` × `blockCols*colBlockSize`，`blockNnz` 是非零块数，`order` 描述每个块内的 ROW/COL 存储顺序。

**约束**：当前支持 I32 偏移与列索引、base 0/1，且仅支持方块大小 2/4/8/16/32/64/128。描述符借用 Device 数组指针，不接管其生命周期。

**参数说明**：

- `spMatDescr`（OUT）：HOST，返回创建的可写 BSR 描述符。
- `blockRows`（IN）：HOST，BSR 块行数，必须为非负数。
- `blockCols`（IN）：HOST，BSR 块列数，必须为非负数。
- `blockNnz`（IN）：HOST，每个 batch 的非零块数，必须为非负数。
- `rowBlockSize`（IN）：HOST，块的行数，支持 2/4/8/16/32/64/128。
- `colBlockSize`（IN）：HOST，块的列数，必须与 `rowBlockSize` 相等。
- `bsrRowOffsets`（IN）：DEVICE，块行偏移数组，长度为 `blockRows+1`，即使 `blockRows=0` 也不可为空。
- `bsrColInd`（IN）：DEVICE，块列索引数组，长度为 `blockNnz`；`blockNnz=0` 时允许为空。
- `bsrValues`（IN）：DEVICE，块值数组，长度为 `blockNnz*rowBlockSize*colBlockSize`；`blockNnz=0` 时允许为空。
- `bsrRowOffsetsType`（IN）：HOST，块行偏移类型，当前仅支持 `ACL_SPARSE_INDEX_32I`。
- `bsrColIndType`（IN）：HOST，块列索引类型，当前仅支持 `ACL_SPARSE_INDEX_32I`。
- `idxBase`（IN）：HOST，索引基值，支持 `ACL_SPARSE_INDEX_BASE_ZERO` 和 `ACL_SPARSE_INDEX_BASE_ONE`。
- `valueType`（IN）：HOST，块值类型，支持 `ACL_FLOAT16`、`ACL_BF16`、`ACL_FLOAT` 和 `ACL_COMPLEX64`。
- `order`（IN）：HOST，块内存储顺序，支持 `ACL_SPARSE_ORDER_ROW` 和 `ACL_SPARSE_ORDER_COL`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：创建成功。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数、地址范围或矩阵几何非法。
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：块大小、索引类型、数据类型或实现范围不支持。
- `ACL_SPARSE_STATUS_ALLOC_FAILED`：描述符内存分配失败。

---

### aclsparseCreateConstBsr

```c
aclsparseStatus_t aclsparseCreateConstBsr(
    aclsparseConstSpMatDescr_t *spMatDescr,
    int64_t blockRows, int64_t blockCols, int64_t blockNnz,
    int64_t rowBlockSize, int64_t colBlockSize,
    const void *bsrRowOffsets, const void *bsrColInd,
    const void *bsrValues,
    aclsparseIndexType_t bsrRowOffsetsType,
    aclsparseIndexType_t bsrColIndType,
    aclsparseIndexBase_t idxBase, aclDataType valueType,
    aclsparseOrder_t order);
```

**功能**：`aclsparseCreateBsr` 的只读变体；几何、索引、数据类型与指针生命周期约束相同。

**参数说明**：

- `spMatDescr`（OUT）：HOST，返回创建的只读 BSR 描述符。
- `blockRows`（IN）：HOST，BSR 块行数，必须为非负数。
- `blockCols`（IN）：HOST，BSR 块列数，必须为非负数。
- `blockNnz`（IN）：HOST，每个 batch 的非零块数，必须为非负数。
- `rowBlockSize`（IN）：HOST，块的行数，支持 2/4/8/16/32/64/128。
- `colBlockSize`（IN）：HOST，块的列数，必须与 `rowBlockSize` 相等。
- `bsrRowOffsets`（IN）：DEVICE，只读块行偏移数组，长度为 `blockRows+1`，即使 `blockRows=0` 也不可为空。
- `bsrColInd`（IN）：DEVICE，只读块列索引数组，长度为 `blockNnz`；`blockNnz=0` 时允许为空。
- `bsrValues`（IN）：DEVICE，只读块值数组，长度为 `blockNnz*rowBlockSize*colBlockSize`；`blockNnz=0` 时允许为空。
- `bsrRowOffsetsType`（IN）：HOST，块行偏移类型，当前仅支持 `ACL_SPARSE_INDEX_32I`。
- `bsrColIndType`（IN）：HOST，块列索引类型，当前仅支持 `ACL_SPARSE_INDEX_32I`。
- `idxBase`（IN）：HOST，索引基值，支持 `ACL_SPARSE_INDEX_BASE_ZERO` 和 `ACL_SPARSE_INDEX_BASE_ONE`。
- `valueType`（IN）：HOST，块值类型，支持 `ACL_FLOAT16`、`ACL_BF16`、`ACL_FLOAT` 和 `ACL_COMPLEX64`。
- `order`（IN）：HOST，块内存储顺序，支持 `ACL_SPARSE_ORDER_ROW` 和 `ACL_SPARSE_ORDER_COL`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：创建成功。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数、地址范围或矩阵几何非法。
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：块大小、索引类型、数据类型或实现范围不支持。
- `ACL_SPARSE_STATUS_ALLOC_FAILED`：描述符内存分配失败。

---

### aclsparseBsrSetStridedBatch

```c
aclsparseStatus_t aclsparseBsrSetStridedBatch(
    aclsparseSpMatDescr_t spMatDescr, int batchCount,
    int64_t offsetsBatchStride, int64_t columnsBatchStride,
    int64_t valuesBatchStride);
```

**功能**：设置 BSR 的 strided-batch 属性。所有 stride 以对应数组的元素数为单位；`offsetsBatchStride`/`columnsBatchStride` 为 0 表示 batch 间广播稀疏结构。`batchCount` 范围为 1..65535；大于 1 时 values 不允许广播，`valuesBatchStride` 必须覆盖一个 batch 的全部块值。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，要更新的可写 BSR 描述符。
- `batchCount`（IN）：HOST，batch 数，范围为 1..65535。
- `offsetsBatchStride`（IN）：HOST，相邻 batch 行偏移数组起点的元素间隔；0 表示广播，否则至少为 `blockRows+1`。
- `columnsBatchStride`（IN）：HOST，相邻 batch 列索引数组起点的元素间隔；0 表示广播，否则至少为 `blockNnz`。
- `valuesBatchStride`（IN）：HOST，相邻 batch 块值数组起点的元素间隔；多个非空 batch 时不可为 0，且至少覆盖一个 batch 的全部块值。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：设置成功。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：描述符、batch、stride 或数组地址范围非法。

---

### aclsparseCsrGet

```c
aclsparseStatus_t aclsparseCsrGet(
    aclsparseSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    void **csrRowOffsets,
    void **csrColInd,
    void **csrValues,
    aclsparseIndexType_t *csrRowOffsetsType,
    aclsparseIndexType_t *csrColIndType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取 CSR 稀疏矩阵描述符的全部字段。读回的设备指针与 `aclsparseCreateCsr` 传入的指针逐字一致（accessor 不拷贝、不移动设备数据）。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，CSR 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `csrRowOffsets`（OUT）：DEVICE，行偏移数组指针，长度为 `rows + 1`。
- `csrColInd`（OUT）：DEVICE，列索引数组指针，长度为 `nnz`。
- `csrValues`（OUT）：DEVICE，非零元素值数组指针，长度为 `nnz`。
- `csrRowOffsetsType`（OUT）：HOST，行偏移数组的数据类型。
- `csrColIndType`（OUT）：HOST，列索引数组的数据类型（与 `csrRowOffsetsType` 相互独立，四种 32I/64I 组合均可读回）。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或非稀疏矩阵描述符句柄（误传其他类型描述符，如稠密向量/稠密矩阵描述符）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 CSR 格式
- 其他值：失败

---

### aclsparseConstCsrGet

```c
aclsparseStatus_t aclsparseConstCsrGet(
    aclsparseConstSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    const void **csrRowOffsets,
    const void **csrColInd,
    const void **csrValues,
    aclsparseIndexType_t *csrRowOffsetsType,
    aclsparseIndexType_t *csrColIndType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取只读(const)CSR 稀疏矩阵描述符的全部字段，是 `aclsparseCsrGet` 的 const 变体：描述符为 `aclsparseConstSpMatDescr_t`，读回的设备指针为 `const void**`。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，只读(const)CSR 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `csrRowOffsets`（OUT）：DEVICE，行偏移数组指针，长度为 `rows + 1`。
- `csrColInd`（OUT）：DEVICE，列索引数组指针，长度为 `nnz`。
- `csrValues`（OUT）：DEVICE，非零元素值数组指针，长度为 `nnz`。
- `csrRowOffsetsType`（OUT）：HOST，行偏移数组的数据类型。
- `csrColIndType`（OUT）：HOST，列索引数组的数据类型（与 `csrRowOffsetsType` 相互独立，四种 32I/64I 组合均可读回）。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或非稀疏矩阵描述符句柄（误传其他类型描述符，如稠密向量/稠密矩阵描述符）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 CSR 格式
- 其他值：失败

---

### aclsparseCreateCsc

> **支持状态**：该接口可创建 CSC 稀疏矩阵描述符。当前版本 SpMV / SpMM 仅支持 CSR 稀疏矩阵，CSC 描述符不能用于这两个计算接口。

```c
aclsparseStatus_t aclsparseCreateCsc(
    aclsparseSpMatDescr_t *spMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t nnz,
    void *cscColOffsets,
    void *cscRowInd,
    void *cscValues,
    aclsparseIndexType_t cscColOffsetsType,
    aclsparseIndexType_t cscRowIndType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个CSC（Compressed Sparse Column）格式的稀疏矩阵。创建的描述符可供 DenseToSparse 等支持 CSC 格式的接口使用，也可通过 `aclsparseCscGet` / `aclsparseConstCscGet` 读回全部字段。注意：SpMV 当前仅支持 CSR 格式，传入 CSC 描述符将返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；SpMM 当前仅支持 CSR 格式，传入 CSC 描述符将返回 `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`。

> **索引类型支持**：`cscColOffsetsType` 与 `cscRowIndType` 为**两个独立的索引类型**，各自支持 `ACL_SPARSE_INDEX_32I` 与 `ACL_SPARSE_INDEX_64I`（四种组合均接受）。`cscColOffsets` / `cscRowInd` / `cscValues` 允许为 nullptr（延迟绑定语义），可在使用前通过 `aclsparseCscSetPointers` 重新绑定。

> **指针要求**：`cscColOffsets` / `cscRowInd` / `cscValues` 传入非空时，须分别与 `cscColOffsetsType` / `cscRowIndType` / `valueType` 所指定数据类型的大小对齐（如 `ACL_SPARSE_INDEX_32I`、`ACL_FLOAT` 为 4 字节对齐，`ACL_SPARSE_INDEX_64I` 为 8 字节对齐，`ACL_FLOAT16` 为 2 字节对齐）。该要求面向后续消费该描述符的计算接口；描述符访问器类接口（`aclsparseCscGet` / `aclsparseConstCscGet`）仅存取指针本身，不解引用设备数据。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，稀疏矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `nnz`（IN）：HOST，矩阵的非零元素个数。
- `cscColOffsets`（IN）：DEVICE，指向列偏移数组的指针，长度为 `cols + 1`。
- `cscRowInd`（IN）：DEVICE，指向行索引数组的指针，长度为 `nnz`。
- `cscValues`（IN）：DEVICE，指向非零元素值数组的指针，长度为 `nnz`。
- `cscColOffsetsType`（IN）：HOST，列偏移数组的数据类型。
- `cscRowIndType`（IN）：HOST，行索引数组的数据类型。
- `idxBase`（IN）：HOST，索引的基础值。
- `valueType`（IN）：HOST，非零元素值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或 `rows` / `cols` / `nnz` 为负，或索引类型非法
- `ACL_SPARSE_STATUS_ALLOC_FAILED`：描述符内存分配失败
- 其他值：失败

---

### aclsparseCreateConstCsc

```c
aclsparseStatus_t aclsparseCreateConstCsc(
    aclsparseConstSpMatDescr_t *spMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t nnz,
    const void *cscColOffsets,
    const void *cscRowInd,
    const void *cscValues,
    aclsparseIndexType_t cscColOffsetsType,
    aclsparseIndexType_t cscRowIndType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个只读(const)CSC 格式的稀疏矩阵，是 `aclsparseCreateCsc` 的 const 变体：数据指针为 `const`，构造出的描述符为 `aclsparseConstSpMatDescr_t`，只能传给接收 const 形参的接口（如 `aclsparseConstCscGet`）。索引类型支持同 `aclsparseCreateCsc`。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，只读(const)稀疏矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `nnz`（IN）：HOST，矩阵的非零元素个数。
- `cscColOffsets`（IN）：DEVICE，指向列偏移数组的指针，长度为 `cols + 1`。
- `cscRowInd`（IN）：DEVICE，指向行索引数组的指针，长度为 `nnz`。
- `cscValues`（IN）：DEVICE，指向非零元素值数组的指针，长度为 `nnz`。
- `cscColOffsetsType`（IN）：HOST，列偏移数组的数据类型。
- `cscRowIndType`（IN）：HOST，行索引数组的数据类型。
- `idxBase`（IN）：HOST，索引的基础值。
- `valueType`（IN）：HOST，非零元素值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或 `rows` / `cols` / `nnz` 为负，或索引类型非法
- `ACL_SPARSE_STATUS_ALLOC_FAILED`：描述符内存分配失败
- 其他值：失败

---

### aclsparseCscGet

```c
aclsparseStatus_t aclsparseCscGet(
    aclsparseSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    void **cscColOffsets,
    void **cscRowInd,
    void **cscValues,
    aclsparseIndexType_t *cscColOffsetsType,
    aclsparseIndexType_t *cscRowIndType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取 CSC 稀疏矩阵描述符的全部字段。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，CSC 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `cscColOffsets`（OUT）：DEVICE，列偏移数组指针，长度为 `cols + 1`。
- `cscRowInd`（OUT）：DEVICE，行索引数组指针，长度为 `nnz`。
- `cscValues`（OUT）：DEVICE，非零元素值数组指针，长度为 `nnz`。
- `cscColOffsetsType`（OUT）：HOST，列偏移数组的数据类型。
- `cscRowIndType`（OUT）：HOST，行索引数组的数据类型。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或非稀疏矩阵描述符句柄（误传其他类型描述符，如稠密向量/稠密矩阵描述符）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 CSC 格式
- 其他值：失败

---

### aclsparseConstCscGet

```c
aclsparseStatus_t aclsparseConstCscGet(
    aclsparseConstSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    const void **cscColOffsets,
    const void **cscRowInd,
    const void **cscValues,
    aclsparseIndexType_t *cscColOffsetsType,
    aclsparseIndexType_t *cscRowIndType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取只读(const)CSC 稀疏矩阵描述符的全部字段，是 `aclsparseCscGet` 的 const 变体：描述符为 `aclsparseConstSpMatDescr_t`，读回的设备指针为 `const void**`。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，只读(const)CSC 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `cscColOffsets`（OUT）：DEVICE，列偏移数组指针，长度为 `cols + 1`。
- `cscRowInd`（OUT）：DEVICE，行索引数组指针，长度为 `nnz`。
- `cscValues`（OUT）：DEVICE，非零元素值数组指针，长度为 `nnz`。
- `cscColOffsetsType`（OUT）：HOST，列偏移数组的数据类型。
- `cscRowIndType`（OUT）：HOST，行索引数组的数据类型。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素值的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或非稀疏矩阵描述符句柄（误传其他类型描述符，如稠密向量/稠密矩阵描述符）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 CSC 格式
- 其他值：失败

---

### aclsparseCreateCoo

```c
aclsparseStatus_t aclsparseCreateCoo(
    aclsparseSpMatDescr_t *spMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t nnz,
    void *cooRowInd,
    void *cooColInd,
    void *cooValues,
    aclsparseIndexType_t cooIdxType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个 COO（Coordinate）格式的稀疏矩阵。

> **索引类型支持**：COO 描述符支持 `ACL_SPARSE_INDEX_32I` 与 `ACL_SPARSE_INDEX_64I`，cooIdxType 同时约束行/列索引。CooGet 为纯 host 访问器，不涉及 NPU 计算，故两种索引类型均接受（与 cuSPARSE cusparseCreateCoo 一致）。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，稀疏矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `nnz`（IN）：HOST，矩阵的非零元素个数。
- `cooRowInd`（IN）：DEVICE，行索引数组，长度为 `nnz`。
- `cooColInd`（IN）：DEVICE，列索引数组，长度为 `nnz`。
- `cooValues`（IN）：DEVICE，非零元素值数组，长度为 `nnz`。
- `cooIdxType`（IN）：HOST，行/列索引的数据类型。
- `idxBase`（IN）：HOST，索引的基值。
- `valueType`（IN）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或 `rows` / `cols` / `nnz` 为负
- 其他值：失败

---

### aclsparseCreateConstCoo

```c
aclsparseStatus_t aclsparseCreateConstCoo(
    aclsparseConstSpMatDescr_t *spMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t nnz,
    const void *cooRowInd,
    const void *cooColInd,
    const void *cooValues,
    aclsparseIndexType_t cooIdxType,
    aclsparseIndexBase_t idxBase,
    aclDataType valueType
);
```

**功能**：创建一个只读(const)COO 格式的稀疏矩阵，是 `aclsparseCreateCoo` 的 const 变体：数据指针为 `const`，构造出的描述符为 `aclsparseConstSpMatDescr_t`，只能传给接收 const 形参的接口。索引类型支持同 `aclsparseCreateCoo`。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，只读(const)稀疏矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `nnz`（IN）：HOST，矩阵的非零元素个数。
- `cooRowInd`（IN）：DEVICE，行索引数组，长度为 `nnz`。
- `cooColInd`（IN）：DEVICE，列索引数组，长度为 `nnz`。
- `cooValues`（IN）：DEVICE，非零元素值数组，长度为 `nnz`。
- `cooIdxType`（IN）：HOST，行/列索引的数据类型。
- `idxBase`（IN）：HOST，索引的基值。
- `valueType`（IN）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针，或 `rows` / `cols` / `nnz` 为负
- 其他值：失败

---

### aclsparseCooGet

```c
aclsparseStatus_t aclsparseCooGet(
    aclsparseSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    void **cooRowInd,
    void **cooColInd,
    void **cooValues,
    aclsparseIndexType_t *cooIdxType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取 COO 稀疏矩阵描述符的全部字段。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，COO 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `cooRowInd`（OUT）：DEVICE，行索引数组指针。
- `cooColInd`（OUT）：DEVICE，列索引数组指针。
- `cooValues`（OUT）：DEVICE，非零元素值数组指针。
- `cooIdxType`（OUT）：HOST，行/列索引的数据类型。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 COO 格式
- 其他值：失败

---

### aclsparseConstCooGet

```c
aclsparseStatus_t aclsparseConstCooGet(
    aclsparseConstSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz,
    const void **cooRowInd,
    const void **cooColInd,
    const void **cooValues,
    aclsparseIndexType_t *cooIdxType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取只读(const)COO 稀疏矩阵描述符的全部字段，是 `aclsparseCooGet` 的 const 变体：描述符为 `aclsparseConstSpMatDescr_t`，读回的设备指针为 `const void**`。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，只读(const)COO 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `nnz`（OUT）：HOST，矩阵的非零元素个数。
- `cooRowInd`（OUT）：DEVICE，行索引数组指针。
- `cooColInd`（OUT）：DEVICE，列索引数组指针。
- `cooValues`（OUT）：DEVICE，非零元素值数组指针。
- `cooIdxType`（OUT）：HOST，行/列索引的数据类型。
- `idxBase`（OUT）：HOST，索引的基值。
- `valueType`（OUT）：HOST，非零元素的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 COO 格式
- 其他值：失败

---

### aclsparseCooSetStridedBatch

```c
aclsparseStatus_t aclsparseCooSetStridedBatch(
    aclsparseSpMatDescr_t spMatDescr,
    int batchCount,
    int64_t batchStride
);
```

**功能**：设置 COO 稀疏矩阵描述符的 batch 数与 batch 步长（对标 cuSPARSE `cusparseCooSetStridedBatch`），使单个 COO 描述符可表达 batch 化稀疏矩阵。`batchStride` 为相邻两个 batch 的 `cooRowInd` / `cooColInd` / `cooValues` 起始地址间的**元素偏移**（非字节偏移）；`batchStride = 0` 表示广播——所有 batch 共享同一组 row/col/values 数组（同一稀疏模式广播到全部 batch，数组长度仍为 `nnz`，对齐 cuSPARSE 官方样例与本仓 BSR 的 0=广播约定）；其余合法取值必须满足 `batchStride >= nnz`，每个数组至少覆盖 `(batchCount - 1) * batchStride + nnz` 个元素，第 `i` 个 batch 的数组起始偏移为 `batchStride * i`。纯 host 描述符操作，不启动 NPU kernel；可对同一描述符多次调用，后值覆盖前值。

**参数说明**：

- `spMatDescr`（IN/OUT）：HOST，COO 稀疏矩阵描述符（由 `aclsparseCreateCoo` 创建，batchCount / batchStride 字段被写入）。
- `batchCount`（IN）：HOST，batch 数，范围为 `1..65535`。
- `batchStride`（IN）：HOST，相邻 batch 间元素偏移；合法取值为 `0`（广播）或 `>= nnz`，负值非法；正值时地址范围 `(batchCount-1)*batchStride+nnz` 不得溢出 int64。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法、`batchCount` 超出 `[1, 65535]`、`batchStride` 非法（负值或 `0 < batchStride < nnz`）或地址范围溢出 int64
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 COO 格式
- 其他值：失败

**说明**：batch 元数据实际变化时失效描述符既有预处理缓存（sddmm 等）。

---

### aclsparseCreateBlockedEll

```c
aclsparseStatus_t aclsparseCreateBlockedEll(
    aclsparseSpMatDescr_t *descr,
    int64_t rows,
    int64_t cols,
    int64_t ellBlockSize,
    int64_t ellCols,
    void *ellColInd,
    void *ellValue,
    aclsparseIndexType_t indexType,
    aclsparseIndexBase_t indexBase,
    aclDataType valueType
);
```

**功能**：创建一个 Blocked-ELL（Blocked Ellpack）格式的稀疏矩阵描述符（对标 cuSPARSE `cusparseCreateBlockedEll`），将维度、块大小、列块索引与值数组的设备指针连同索引类型、索引基、值类型一并存入描述符。该接口为纯 host 操作，不启动 NPU kernel，不涉及 stream 同步；实现位于公共层，架构无关，随稀疏算子库在全平台构建（BELL 描述符可作为 DenseToSparse 的 BELL 输入，见 densetosparse 算子；`aclsparseBlockedEllGet` / `aclsparseConstBlockedEllGet` 访问器仅 arch35 提供）。

> **数据排布**：`ellColInd` 按块网格行主序排列（`task = 块行号 * ceil(ellCols/ellBlockSize) + 槽号`），长度为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize)`，取值范围 `[idxBase, ceil(cols/ellBlockSize)-1+idxBase]`，空槽用 `-1` 表示；`ellValue` 按 task 连续存放（与 `ellColInd` 的槽一一对应），每个 task 为一个连续的 `ellBlockSize × ellBlockSize` 块，**块内列主序**（`valuePos = task * ellBlockSize^2 + innerCol * ellBlockSize + innerRow`），总容量为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) * ellBlockSize^2`（尾块补零）。注意：aclsparse 的 `ellValue` 物理排布与 cuSPARSE（按 `rows × ellCols` 跨步行主序、块内行主序）不同，从 cuSPARSE 迁移时需按上述公式重排。
>
> **索引类型支持**：`indexType` 支持 `ACL_SPARSE_INDEX_32I` 与 `ACL_SPARSE_INDEX_64I`（accessor 层无 NPU 计算，与 cuSPARSE 一致）。

**参数说明**：

- `descr`（IN/OUT）：HOST，Blocked-ELL 稀疏矩阵描述符（输出句柄），调用前无需初始化。
- `rows`（IN）：HOST，矩阵的行数。
- `cols`（IN）：HOST，矩阵的列数。
- `ellBlockSize`（IN）：HOST，ELL 块大小（正方形块边长）。
- `ellCols`（IN）：HOST，Blocked-ELL 格式的实际列数（`ellValue` 的列数）。
- `ellColInd`（IN）：DEVICE，列块索引数组，长度为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize)`。
- `ellValue`（IN）：DEVICE，非零元素值数组，按块网格行主序连续存放 `ellBlockSize × ellBlockSize` 块（块内列主序），总容量为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) * ellBlockSize^2`。
- `indexType`（IN）：HOST，`ellColInd` 的数据类型。
- `indexBase`（IN）：HOST，索引的基值。
- `valueType`（IN）：HOST，`ellValue` 的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`descr` 为空指针；或 `rows` / `cols` / `ellCols` 为负、`ellBlockSize <= 0`；或 `indexType` / `indexBase` 取值非法；或 `ellCols` 的块槽数超过 `ceil(cols/ellBlockSize)`；或补齐后块网格容量溢出 int64；或容量 > 0 时 `ellColInd` / `ellValue` 为空指针
- 其他值：失败

---

### aclsparseBlockedEllGet

```c
aclsparseStatus_t aclsparseBlockedEllGet(
    aclsparseSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *ellBlockSize,
    int64_t *ellCols,
    void **ellColInd,
    void **ellValue,
    aclsparseIndexType_t *ellIdxType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取 Blocked-ELL 稀疏矩阵描述符的全部字段（对标 cuSPARSE `cusparseBlockedEllGet`）。输出参数允许为 `nullptr`，此时仅返回请求的字段；读回的设备指针为描述符**当前绑定**的指针（初始即 `aclsparseCreateBlockedEll` 传入的值；经 `aclsparseSpMatSetValues` 重绑定 values 后读回新指针）。

**参数说明**：

- `spMatDescr`（IN）：HOST，Blocked-ELL 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `ellBlockSize`（OUT）：HOST，ELL 块大小。
- `ellCols`（OUT）：HOST，Blocked-ELL 格式的实际列数（`ellValue` 的列数）。
- `ellColInd`（OUT）：DEVICE，列块索引数组指针，长度为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize)`。
- `ellValue`（OUT）：DEVICE，非零元素值数组指针，按块网格行主序连续存放 `ellBlockSize × ellBlockSize` 块（块内列主序），总容量为 `ceil(rows/ellBlockSize) * ceil(ellCols/ellBlockSize) * ellBlockSize^2`。
- `ellIdxType`（OUT）：HOST，`ellColInd` 的数据类型。
- `idxBase`（OUT）：HOST，`ellColInd` 的索引基值。
- `valueType`（OUT）：HOST，`ellValue` 的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法（错误类型句柄）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 Blocked-ELL 格式
- 其他值：失败

---

### aclsparseConstBlockedEllGet

```c
aclsparseStatus_t aclsparseConstBlockedEllGet(
    aclsparseConstSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *ellBlockSize,
    int64_t *ellCols,
    const void **ellColInd,
    const void **ellValue,
    aclsparseIndexType_t *ellIdxType,
    aclsparseIndexBase_t *idxBase,
    aclDataType *valueType
);
```

**功能**：获取只读(const)Blocked-ELL 稀疏矩阵描述符的全部字段，是 `aclsparseBlockedEllGet` 的 const 变体（对标 cuSPARSE `cusparseConstBlockedEllGet`）：描述符为 `aclsparseConstSpMatDescr_t`，读回的设备指针为 `const void**`。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，只读(const)Blocked-ELL 稀疏矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `ellBlockSize`（OUT）：HOST，ELL 块大小。
- `ellCols`（OUT）：HOST，Blocked-ELL 格式的实际列数（`ellValue` 的列数）。
- `ellColInd`（OUT）：DEVICE，列块索引数组指针。
- `ellValue`（OUT）：DEVICE，非零元素值数组指针。
- `ellIdxType`（OUT）：HOST，`ellColInd` 的数据类型。
- `idxBase`（OUT）：HOST，`ellColInd` 的索引基值。
- `valueType`（OUT）：HOST，`ellValue` 的数据类型。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法（错误类型句柄）
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：描述符非 Blocked-ELL 格式
- 其他值：失败

---

### aclsparseDestroySpMat

```c
aclsparseStatus_t aclsparseDestroySpMat(aclsparseConstSpMatDescr_t spMatDescr);
```

**功能**：销毁稀疏矩阵对象。传 `nullptr` 时无操作并返回 `ACL_SPARSE_STATUS_SUCCESS`（null 容忍契约，对齐 cuSPARSE）。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符，可为 `nullptr`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMatGetFormat

```c
aclsparseStatus_t aclsparseSpMatGetFormat(
    aclsparseConstSpMatDescr_t spMatDescr,
    aclsparseFormat_t *format
);
```

**功能**：获取稀疏矩阵描述符的存储格式。接受 const 描述符，非 const 描述符同样支持。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `format`（OUT）：HOST，存储格式；为空指针时不回写，仍返回成功。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法

---

### aclsparseSpMatGetIndexBase

```c
aclsparseStatus_t aclsparseSpMatGetIndexBase(
    aclsparseConstSpMatDescr_t spMatDescr,
    aclsparseIndexBase_t *idxBase
);
```

**功能**：获取稀疏矩阵描述符的索引基值（`ACL_SPARSE_INDEX_BASE_ZERO` / `ACL_SPARSE_INDEX_BASE_ONE`），即描述符创建时传入的 `idxBase`。对标 cuSPARSE `cusparseSpMatGetIndexBase`。接受 const 描述符，非 const 描述符同样支持。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `idxBase`（OUT）：HOST，索引基值；为空指针时不回写，仍返回成功。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法

---

### aclsparseSpMatGetValues

```c
aclsparseStatus_t aclsparseSpMatGetValues(
    aclsparseSpMatDescr_t spMatDescr,
    void **values
);
```

**功能**：获取稀疏矩阵描述符的 values 指针。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `values`（OUT）：DEVICE，值数组指针，长度为 `nnz`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针

---

### aclsparseSpMatSetValues

```c
aclsparseStatus_t aclsparseSpMatSetValues(
    aclsparseSpMatDescr_t spMatDescr,
    void *values
);
```

**功能**：设置稀疏矩阵描述符的 values 指针。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `values`（IN）：DEVICE，值数组指针，长度为 `nnz`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针

---

### aclsparseSpMatGetSize

```c
aclsparseStatus_t aclsparseSpMatGetSize(
    aclsparseConstSpMatDescr_t spMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *nnz
);
```

**功能**：获取稀疏矩阵的逻辑行列数及非零计数。BSR 的行列数为展开后的标量维度。接受 const 描述符，非 const 描述符同样支持。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `rows`（OUT）：HOST，稀疏矩阵的行数。
- `cols`（OUT）：HOST，稀疏矩阵的列数。
- `nnz`（OUT）：HOST，非零计数。对于 BSR，该值表示非零块数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针

---

### aclsparseSpMatGetStridedBatch

```c
aclsparseStatus_t aclsparseSpMatGetStridedBatch(
    aclsparseConstSpMatDescr_t spMatDescr,
    int *batchCount
);
```

**功能**：获取稀疏矩阵描述符的 batch 数（对标 cuSPARSE `cusparseSpMatGetStridedBatch`）。适用于任意格式（COO/CSR/CSC 等）的稀疏矩阵描述符；接受 const 描述符，非 const 描述符同样支持。未调用过 `aclsparseCooSetStridedBatch` / `aclsparseBsrSetStridedBatch` / `aclsparseCsrSetStridedBatch` 的新建描述符返回 `1`（未 batch 化）。纯 host 描述符操作，不启动 NPU kernel。

**参数说明**：

- `spMatDescr`（IN）：HOST，稀疏矩阵描述符。
- `batchCount`（OUT）：HOST，batch 数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`spMatDescr` 为空指针或签名非法（错型/损坏句柄）、`batchCount` 为空指针
- 其他值：失败

---

### 只读(const)描述符构造接口

只读(const)构造接口：数据指针为 `const`，构造出的描述符是 `const` 变体，只能传给接收 `const` 形参的接口。`aclsparseCreateConstCsc` 可创建只读 CSC 描述符，作为 SparseToDense 的 CSC 输入。销毁接口（`aclsparseDestroyDnVec` / `aclsparseDestroySpMat` / `aclsparseDestroyDnMat` / `aclsparseDestroySpVec`）统一接收 `const` 变体，因此 const 与非 const 描述符都可销毁。

```c
aclsparseStatus_t aclsparseCreateConstDnVec(aclsparseConstDnVecDescr_t *dnVecDescr, int64_t size,
    const void *values, aclDataType valueType);

aclsparseStatus_t aclsparseCreateConstCsr(aclsparseConstSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    const void *csrRowOffsets, const void *csrColInd, const void *csrValues, aclsparseIndexType_t csrRowOffsetsType,
    aclsparseIndexType_t csrColIndType, aclsparseIndexBase_t idxBase, aclDataType valueType);

aclsparseStatus_t aclsparseConstCsrGet(aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *nnz, const void **csrRowOffsets, const void **csrColInd, const void **csrValues,
    aclsparseIndexType_t *csrRowOffsetsType, aclsparseIndexType_t *csrColIndType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);

aclsparseStatus_t aclsparseCreateConstCsc(aclsparseConstSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    const void *cscColOffsets, const void *cscRowInd, const void *cscValues, aclsparseIndexType_t cscColOffsetsType,
    aclsparseIndexType_t cscRowIndType, aclsparseIndexBase_t idxBase, aclDataType valueType);

aclsparseStatus_t aclsparseCreateConstDnMat(aclsparseConstDnMatDescr_t *dnMatDescr,
    int64_t rows, int64_t cols, int64_t ld, const void *values,
    aclDataType valueType, aclsparseOrder_t order);

aclsparseStatus_t aclsparseConstSpMatGetValues(aclsparseConstSpMatDescr_t spMatDescr,
    const void **values);

aclsparseStatus_t aclsparseCreateConstCoo(aclsparseConstSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
    const void *cooRowInd, const void *cooColInd, const void *cooValues, aclsparseIndexType_t cooIdxType,
    aclsparseIndexBase_t idxBase, aclDataType valueType);

aclsparseStatus_t aclsparseConstCooGet(aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *nnz, const void **cooRowInd, const void **cooColInd, const void **cooValues,
    aclsparseIndexType_t *cooIdxType, aclsparseIndexBase_t *idxBase, aclDataType *valueType);

aclsparseStatus_t aclsparseConstCscGet(aclsparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
    int64_t *nnz, const void **cscColOffsets, const void **cscRowInd, const void **cscValues,
    aclsparseIndexType_t *cscColOffsetsType, aclsparseIndexType_t *cscRowIndType,
    aclsparseIndexBase_t *idxBase, aclDataType *valueType);
```

> **支持状态**：`aclsparseCreateConstCsc` 可创建只读 CSC 描述符。当前版本 SpMV / SpMM 仅支持 CSR 稀疏矩阵，CSC 描述符不能用于这两个计算接口。

---

### aclsparseSpMVGetBufferSize

```c
aclsparseStatus_t aclsparseSpMVGetBufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    const void *beta,
    aclsparseDnVecDescr_t vecY,
    aclDataType computeType,
    aclsparseSpMVAlg_t alg,
    size_t *bufferSize
);
```

**功能**：获取稀疏矩阵与向量相乘（SpMV）操作所需的缓冲区大小。

**参数说明**：

- `handle`（IN）：HOST，稀疏计算句柄。
- `opA`（IN）：HOST，稀疏操作类型。
- `alpha`（IN）：HOST/DEVICE，标量alpha参数。
- `matA`（IN）：HOST，稀疏矩阵描述符。
- `vecX`（IN）：HOST，输入向量x的描述符。
- `beta`（IN）：HOST/DEVICE，标量beta参数。
- `vecY`（IN）：HOST，输出向量y的描述符。
- `computeType`（IN）：HOST，计算的数据类型。
- `alg`（IN）：HOST，SpMV算法类型。
- `bufferSize`（OUT）：HOST，所需的缓冲区大小。

**说明**：`ACL_SPARSE_SPMV_ALG_DEFAULT`（向量版）的所有中间量都在 UB 内，返回 0。
`ACL_SPARSE_SPMV_CSR_ALG_CUBE` 返回分段求和所需的 workspace 大小，调用方须按该大小
申请显存并作为 `aclsparseSpMV` 的 `externalBuffer` 传入。空矩阵（`nnz == 0`）会回退到
向量版实现，同样返回 0。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVPreprocess

```c
aclsparseStatus_t aclsparseSpMVPreprocess(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    const void *beta,
    aclsparseDnVecDescr_t vecY,
    aclDataType computeType,
    aclsparseSpMVAlg_t alg,
    void *externalBuffer
);
```

**功能**：对稀疏矩阵进行预处理，以便在后续的 SpMV 计算中复用工作缓冲区、加速计算。

**参数说明**：

- `handle`（IN）：HOST，稀疏计算句柄。
- `opA`（IN）：HOST，稀疏矩阵操作类型。
- `alpha`（IN）：HOST/DEVICE，标量 alpha 参数。
- `matA`（IN）：HOST，稀疏矩阵描述符。
- `vecX`（IN）：HOST，输入向量 x 的描述符。
- `beta`（IN）：HOST/DEVICE，标量 beta 参数。
- `vecY`（IN）：HOST，输出向量 y 的描述符。
- `computeType`（IN）：HOST，计算的数据类型。
- `alg`（IN）：HOST，SpMV 算法类型。
- `externalBuffer`（IN）：DEVICE，工作缓冲区（需先通过 `aclsparseSpMVGetBufferSize` 分配）。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMV

```c
aclsparseStatus_t aclsparseSpMV(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    const void *beta,
    aclsparseDnVecDescr_t vecY,
    aclDataType computeType,
    aclsparseSpMVAlg_t alg,
    void *externalBuffer
);
```

**功能**：稀疏矩阵向量乘法（SpMV）。稀疏矩阵 `matA` 须为 **CSR** 格式（CSC / COO 等格式将返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）。

**参数说明**：

- `handle`（IN）：HOST，稀疏矩阵处理器句柄。
- `opA`（IN）：HOST，稀疏矩阵操作符。
- `alpha`（IN）：HOST/DEVICE，标量alpha。
- `matA`（IN）：HOST，稀疏矩阵描述符。
- `vecX`（IN）：HOST，密集向量x描述符。
- `beta`（IN）：HOST/DEVICE，标量beta。
- `vecY`（IN/OUT）：HOST，密集向量y描述符。
- `computeType`（IN）：HOST，计算类型。
- `alg`（IN）：HOST，稀疏矩阵向量乘法算法。
- `externalBuffer`（IN）：DEVICE，工作缓冲区指针。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseCreateDnMat

```c
aclsparseStatus_t aclsparseCreateDnMat(
    aclsparseDnMatDescr_t *dnMatDescr,
    int64_t rows,
    int64_t cols,
    int64_t ld,
    void *values,
    aclDataType valueType,
    aclsparseOrder_t order
);
```

**功能**：创建稠密矩阵描述符，用于描述 SpMM 中的 B / C 稠密矩阵。

**参数说明**：

- `dnMatDescr`（IN/OUT）：HOST，输出的稠密矩阵描述符。
- `rows`（IN）：HOST，矩阵的行数，允许为 0，不允许为负数。
- `cols`（IN）：HOST，矩阵的列数，允许为 0，不允许为负数。
- `ld`（IN）：HOST，leading dimension。行主序时需 `>= cols`；列主序时需 `>= rows`。必须大于 0，该约束同样适用于零维矩阵。
- `values`（IN）：DEVICE，矩阵数据指针；rows、cols 均大于 0 时必须非空，任一为 0 时允许为空。
- `valueType`（IN）：HOST，元素数据类型。作为 B 矩阵时支持 `ACL_FLOAT` / `ACL_FLOAT16` / `ACL_INT8`；作为 C 矩阵时支持 `ACL_FLOAT` / `ACL_FLOAT16` / `ACL_INT32`（`ACL_INT32` 仅在 int8 计算路径中作为 C 矩阵类型使用）。
- `order`（IN）：HOST，布局：`ACL_SPARSE_ORDER_ROW`（行主序）/ `ACL_SPARSE_ORDER_COL`（列主序）。

**说明**：rows/cols 为 0 的零维稠密矩阵描述符可正常创建；arch35 的 aclsparseSDDMM 在 m/n 为 0 且 pattern 为空时成功返回，k 为 0 时执行 beta 缩放；arch22 的 aclsparseSDDMM 对零维输入返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。其他计算类 API 的零维语义见对应算子文档。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseDestroyDnMat

```c
aclsparseStatus_t aclsparseDestroyDnMat(aclsparseConstDnMatDescr_t dnMatDescr);
```

**功能**：销毁稠密矩阵描述符。传 `nullptr` 时无操作并返回 `ACL_SPARSE_STATUS_SUCCESS`（null 容忍契约，对齐 cuSPARSE）。

**参数说明**：

- `dnMatDescr`（IN）：HOST，要销毁的稠密矩阵描述符，可为 `nullptr`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseDnMatGet

```c
aclsparseStatus_t aclsparseDnMatGet(
    aclsparseDnMatDescr_t dnMatDescr,
    int64_t *rows,
    int64_t *cols,
    int64_t *ld,
    void **values,
    aclDataType *valueType,
    aclsparseOrder_t *order
);
```

**功能**：获取稠密矩阵描述符的全部字段。输出参数允许为 `nullptr`，此时仅返回请求的字段。

**参数说明**：

- `dnMatDescr`（IN）：HOST，稠密矩阵描述符。
- `rows`（OUT）：HOST，矩阵的行数。
- `cols`（OUT）：HOST，矩阵的列数。
- `ld`（OUT）：HOST，leading dimension。
- `values`（OUT）：DEVICE，矩阵数据指针。
- `valueType`（OUT）：HOST，元素数据类型。
- `order`（OUT）：HOST，内存布局。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnMatDescr` 为空指针

---

### aclsparseDnMatGetValues

```c
aclsparseStatus_t aclsparseDnMatGetValues(
    aclsparseDnMatDescr_t dnMatDescr,
    void **values
);
```

**功能**：获取稠密矩阵描述符的 values 指针。

**参数说明**：

- `dnMatDescr`（IN）：HOST，稠密矩阵描述符。
- `values`（OUT）：DEVICE，矩阵数据指针。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnMatDescr` 为空指针

---

### aclsparseDnMatSetValues

```c
aclsparseStatus_t aclsparseDnMatSetValues(
    aclsparseDnMatDescr_t dnMatDescr,
    void *values
);
```

**功能**：设置稠密矩阵描述符的 values 指针。

**参数说明**：

- `dnMatDescr`（IN）：HOST，稠密矩阵描述符。
- `values`（IN）：DEVICE，矩阵数据指针。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_INVALID_VALUE`：`dnMatDescr` 为空指针

---

### aclsparseDnMatGetStridedBatch

```c
aclsparseStatus_t aclsparseDnMatGetStridedBatch(
    aclsparseConstDnMatDescr_t dnMatDescr,
    int *batchCount, int64_t *batchStride);
```

**功能**：获取稠密矩阵描述符的 batch 数和 batch 起始间隔。`batchStride` 以矩阵元素数为单位；新建描述符默认为 `batchCount=1` 和 `batchStride=0`。

**参数说明**：

- `dnMatDescr`（IN）：HOST，要查询的稠密矩阵描述符。
- `batchCount`（OUT）：HOST，返回 batch 数。
- `batchStride`（OUT）：HOST，返回相邻 batch 起点的元素间隔。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：查询成功。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：描述符或输出指针为空或无效。

---

### aclsparseDnMatSetStridedBatch

```c
aclsparseStatus_t aclsparseDnMatSetStridedBatch(
    aclsparseDnMatDescr_t dnMatDescr,
    int batchCount, int64_t batchStride);
```

**功能**：设置稠密矩阵的 strided-batch 属性。`batchCount` 范围为 1..65535；大于 1 且矩阵非空时，ROW 布局要求 `batchStride >= (rows-1)*ld+cols`，COL 布局要求 `batchStride >= (cols-1)*ld+rows`。单 batch 允许非负 stride，新建描述符默认为 0。任一维度为零时，最小步长为零。具体算子可能要求步长包含末尾填充。

**参数说明**：

- `dnMatDescr`（IN/OUT）：HOST，要更新的可写稠密矩阵描述符。
- `batchCount`（IN）：HOST，batch 数，范围为 1..65535。
- `batchStride`（IN）：HOST，相邻 batch 起点的元素间隔；单 batch 时允许任意非负值。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：设置成功。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：描述符、batch、stride、布局或数组地址范围非法。

---

### aclsparseSpMMGetBufferSize

```c
aclsparseStatus_t aclsparseSpMMGetBufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    const void *beta,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMAlg_t alg,
    size_t *size
);
```

**功能**：获取稀疏矩阵-稠密矩阵乘法（SpMM）操作所需的 workspace 缓冲区大小。

**参数说明**：

- `handle`（IN）：HOST，稀疏计算句柄。
- `opA`（IN）：HOST，稀疏矩阵 A 的操作类型，支持非转置、转置和共轭转置；CSR_ALG3 仅支持非转置。
- `opB`（IN）：HOST，稠密矩阵 B 的操作类型，支持非转置、转置及合法算法组合下的共轭转置。
- `alpha`（IN）：HOST/DEVICE，标量 alpha 参数。
- `matA`（IN）：HOST，CSR 稀疏矩阵 A 的描述符。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符。
- `beta`（IN）：HOST/DEVICE，标量 beta 参数。
- `matC`（IN）：HOST，输入/输出稠密矩阵 C 的描述符。
- `computeType`（IN）：HOST，计算的数据类型。
- `alg`（IN）：HOST，SpMM 算法类型。
- `size`（OUT）：HOST，所需的 workspace 缓冲区大小（字节）。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMPreprocess

```c
aclsparseStatus_t aclsparseSpMMPreprocess(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    const void *beta,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMAlg_t alg,
    void *buffer
);
```

**功能**：对 CSR 稀疏矩阵进行预处理（行重排与分桶），以便在后续的 SpMM 计算中使用。

**参数说明**：

- `handle`（IN）：HOST，稀疏计算句柄。
- `opA`（IN）：HOST，稀疏矩阵 A 的操作类型。
- `opB`（IN）：HOST，稠密矩阵 B 的操作类型。
- `alpha`（IN）：HOST/DEVICE，标量 alpha 参数。
- `matA`（IN）：HOST，CSR 稀疏矩阵 A 的描述符。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符。
- `beta`（IN）：HOST/DEVICE，标量 beta 参数。
- `matC`（IN）：HOST，输入/输出稠密矩阵 C 的描述符。
- `computeType`（IN）：HOST，计算的数据类型。
- `alg`（IN）：HOST，SpMM 算法类型。
- `buffer`（IN）：DEVICE，用于存储预处理结果的 workspace 缓冲区。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMM

```c
aclsparseStatus_t aclsparseSpMM(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    const void *alpha,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    const void *beta,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMAlg_t alg,
    void *buffer
);
```

**功能**：稀疏矩阵-稠密矩阵乘法（SpMM），计算 `C = alpha * op(A) * op(B) + beta * C`。稀疏矩阵 A 须为 **CSR** 格式（CSC / COO 等格式传入 `matA` 将返回 `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`）。零维输入：arch35 上 matA.rows / matA.cols / matC.cols（即 m/k/n）任一为 0 时返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；**Atlas A2系列产品、Atlas A3系列产品（arch22）不同**——M/K/N 均允许为 0，零长度输出直接返回 `ACL_SPARSE_STATUS_SUCCESS`（K=0 时结果遵循 `C = beta * C`），三个入口（GetBufferSize / Preprocess / SpMM）行为一致，详见 `sparse/spmm/README.md`。

**参数说明**：

- `handle`（IN）：HOST，稀疏矩阵处理器句柄。
- `opA`（IN）：HOST，稀疏矩阵 A 的操作类型，支持非转置、转置和共轭转置；CSR_ALG3 仅支持非转置。
- `opB`（IN）：HOST，稠密矩阵 B 的操作类型。
- `alpha`（IN）：HOST/DEVICE，标量 alpha。
- `matA`（IN）：HOST，CSR 稀疏矩阵 A 的描述符。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符。
- `beta`（IN）：HOST/DEVICE，标量 beta。
- `matC`（IN/OUT）：HOST，输入/输出稠密矩阵 C 的描述符。
- `computeType`（IN）：HOST，计算类型。
- `alg`（IN）：HOST，SpMM 算法类型。
- `buffer`（IN）：DEVICE，工作缓冲区指针（需先调用 `aclsparseSpMMGetBufferSize` 分配，建议先调用 `aclsparseSpMMPreprocess` 预处理）。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseCubeSpmm1dCreatePlan

```c
aclsparseStatus_t aclsparseCubeSpmm1dCreatePlan(
    aclsparseHandle_t handle, int32_t m, int32_t n, int32_t k,
    const int32_t *hostOffsets, size_t offsetCount,
    const int32_t *hostColumns, const uint16_t *hostValues, size_t vectors,
    const aclsparseCubeSpmm1dOptions *options, aclsparseCubeSpmm1dPlan_t *plan);
```

**功能**：从 Host 上 d=16 的 vector-CSR 数组创建可复用计划，复制并上传 A。
`m` 必须为 16 的倍数；行块指针长度为 `m/16+1`，每块列索引严格递增，
数值为 `16*vectors` 个有限 FP16 位模式。`plan` 为 Host 输出参数，调用前 `*plan` 必须为空。

**产品支持**：Atlas A2系列产品、Atlas A3系列产品，`arch22`。仅在 Ascend910B3 上完成板测；
Ascend 950PR&950DT系列产品（`arch35`）及其他无对应实现的构建不编译或导出本接口族。
以下四个接口采用相同产品边界。

`options == NULL` 使用自适应选择；非空时须正确设置 `structSize`、`tilingKey`、
`reserved` 和 `workspaceLimitBytes`。准备阶段可分配和上传设备数据，A 变化后需重新准备。
完整的参数、选项、限制与返回值见
[算子接口说明](../../sparse/cube_spmm_1d/README.md#aclsparsecubespmm1dcreateplan)。

---

### aclsparseCubeSpmm1dCreateCsrPlan

```c
aclsparseStatus_t aclsparseCubeSpmm1dCreateCsrPlan(
    aclsparseHandle_t handle, int32_t m, int32_t n, int32_t k,
    const int64_t *hostOffsets, size_t offsetCount,
    const int64_t *hostColumns, const uint16_t *hostValues, size_t nnz,
    const aclsparseCubeSpmm1dOptions *options, aclsparseCubeSpmm1dPlan_t *plan);
```

**功能**：从 Host 标准 CSR 转换并准备同一 CubeSpMM 1D 计划。索引从 0 开始，
行指针为 `int64_t[m+1]`，列索引为 `int64_t[nnz]`，数值为有限 FP16 位模式。
支持无序列、重复项、显式零和空行，将 M 补齐到 16 的倍数。

重复项按输入顺序以 FP64 求和后以 RNE 重新量化为 FP16，再去零并转换为 vector-CSR；
重新量化可能与逐项 CSR 乘加产生不同舍入结果，不能视为对所有重复项的无损转换。
输入数组在准备期间被复制；A 固定，更新 A 需重新创建计划。参数及返回值见
[CSR 接口说明](../../sparse/cube_spmm_1d/README.md#aclsparsecubespmm1dcreatecsrplan)。

---

### aclsparseCubeSpmm1dGetPlanInfo

```c
aclsparseStatus_t aclsparseCubeSpmm1dGetPlanInfo(
    aclsparseCubeSpmm1dPlan_t plan, aclsparseCubeSpmm1dPlanInfo *info);
```

**功能**：将有效计划的信息写入非空 Host `info`，包括逻辑 M/N/K、`paddedM`、
`paddedN`、配置 key、设备/核数、vector 数和 B/C/workspace/A 的设备字节数。
调用者必须按查询结果分配缓冲区，不以逻辑尺寸代替物理容量。字段及返回值见
[计划查询说明](../../sparse/cube_spmm_1d/README.md#aclsparsecubespmm1dgetplaninfo)。

---

### aclsparseCubeSpmm1dExecute

```c
aclsparseStatus_t aclsparseCubeSpmm1dExecute(
    aclsparseHandle_t handle, aclsparseCubeSpmm1dPlan_t plan,
    const void *b, size_t bBytes, void *c, size_t cBytes,
    void *workspace, size_t workspaceBytes);
```

**功能**：在 handle 的 stream 上先清零物理 C，再异步提交 `C=A×B`；
只支持有限 FP16 A/B、FP32 C，不提供转置、alpha/beta 缩放或 batch 语义。

- B 为 Device 行主序 `[K,paddedN]`，尾列补零；C 为 Device 列主序 `[paddedM,paddedN]`。
- B/C/workspace 均须非空、32 字节对齐，位于准备时的设备/上下文且互不重叠；容量按字节传入。
- 执行不进行设备分配或张量 H2D/D2H。调用者须同步 stream 检查异步错误，并保证计划和所有缓冲区在工作完成前存活。

精确的容量、布局和生命周期约束及返回值见
[执行接口说明](../../sparse/cube_spmm_1d/README.md#aclsparsecubespmm1dexecute)。

---

### aclsparseCubeSpmm1dDestroyPlan

```c
aclsparseStatus_t aclsparseCubeSpmm1dDestroyPlan(aclsparseCubeSpmm1dPlan_t plan);
```

**功能**：释放计划和它持有的设备 A，不释放调用者的 B/C/workspace，也不等待 stream。
调用者必须先完成所有使用该计划的执行，并在创建计划的上下文中销毁。
空计划返回 `ACL_SPARSE_STATUS_SUCCESS`。详细约束与返回值见
[计划销毁说明](../../sparse/cube_spmm_1d/README.md#aclsparsecubespmm1ddestroyplan)。

---

### aclsparseSDDMMBufferSize

```c
aclsparseStatus_t aclsparseSDDMMBufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opX, aclsparseOperation_t opY,
    const void *alpha, aclsparseConstDnMatDescr_t matX,
    aclsparseConstDnMatDescr_t matY, const void *beta,
    aclsparseSpMatDescr_t matC, aclDataType computeType,
    aclsparseSDDMMAlg_t alg, size_t *size);
```

**功能**：校验 SDDMM 调用元数据，并返回预处理和执行所需的 Device workspace 字节数。返回值可为 0；非零 workspace 须按 64 字节对齐分配。

**参数说明**：

- `handle`（IN）：HOST，稀疏算子句柄。
- `opX`（IN）：HOST，X 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `opY`（IN）：HOST，Y 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `alpha`（IN）：HOST/DEVICE，`computeType` 类型的乘积系数；位置由 handle pointer mode 决定。
- `matX`（IN）：HOST，只读稠密矩阵 X 描述符。
- `matY`（IN）：HOST，只读稠密矩阵 Y 描述符。
- `beta`（IN）：HOST/DEVICE，`computeType` 类型的 C 旧值系数；位置由 handle pointer mode 决定。
- `matC`（IN）：HOST，可写 CSR/BSR 稀疏矩阵 C 描述符；本接口不修改其数据。
- `computeType`（IN）：HOST，累加以及 `alpha`/`beta` 的数据类型；实数路径为 `ACL_FLOAT`，复数路径为 `ACL_COMPLEX64`。
- `alg`（IN）：HOST，算法类型，当前仅支持 `ACL_SPARSE_SDDMM_ALG_DEFAULT`。
- `size`（OUT）：HOST，返回 Preprocess 和 Execute 所需的 Device workspace 字节数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：查询成功。
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：`handle` 为空。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：描述符、维度、指针、batch 或布局非法。
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：`matC` 不是 CSR 或 BSR。
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：操作、算法、索引或数据类型组合不支持。

---

### aclsparseSDDMMPreprocess

```c
aclsparseStatus_t aclsparseSDDMMPreprocess(
    aclsparseHandle_t handle,
    aclsparseOperation_t opX, aclsparseOperation_t opY,
    const void *alpha, aclsparseConstDnMatDescr_t matX,
    aclsparseConstDnMatDescr_t matY, const void *beta,
    aclsparseSpMatDescr_t matC, aclDataType computeType,
    aclsparseSDDMMAlg_t alg, void *buffer);
```

**功能**：在 `handle` 绑定的 stream 上校验 CSR/BSR pattern，并将 prepared state 绑定到 `matC`、本次形状/布局/数据类型参数和 `buffer`。该阶段只读 X、Y 以及 C 的稀疏结构，不修改 C values。

`Preprocess` 可显式调用；若直接调用 `aclsparseSDDMM` 且 prepared key 不匹配，执行接口会自动完成同等预处理。调用方在原地改变 offsets/indices 内容后，必须重新调用本接口。

**参数说明**：

- `handle`（IN）：HOST，稀疏算子句柄；pattern 校验提交到其绑定的 stream。
- `opX`（IN）：HOST，X 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `opY`（IN）：HOST，Y 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `alpha`（IN）：HOST/DEVICE，`computeType` 类型的乘积系数；位置由 handle pointer mode 决定。
- `matX`（IN）：HOST，只读稠密矩阵 X 描述符；本阶段不读取 X values。
- `matY`（IN）：HOST，只读稠密矩阵 Y 描述符；本阶段不读取 Y values。
- `beta`（IN）：HOST/DEVICE，`computeType` 类型的 C 旧值系数；位置由 handle pointer mode 决定。
- `matC`（IN/OUT）：HOST/DEVICE，可写 CSR/BSR 稀疏矩阵 C 描述符；读取稀疏 pattern，更新描述符内 prepared state，不修改 C values。
- `computeType`（IN）：HOST，累加以及 `alpha`/`beta` 的数据类型；实数路径为 `ACL_FLOAT`，复数路径为 `ACL_COMPLEX64`。
- `alg`（IN）：HOST，算法类型，当前仅支持 `ACL_SPARSE_SDDMM_ALG_DEFAULT`。
- `buffer`（IN/OUT）：DEVICE，`aclsparseSDDMMBufferSize` 返回的 workspace；非零时须 64 字节对齐且生命周期覆盖后续 Execute，所需大小为 0 时允许为空。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：预处理成功。
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：`handle` 为空。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数、稀疏 pattern 或 workspace 对齐非法。
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：`matC` 不是 CSR 或 BSR。
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：操作、算法、索引或数据类型组合不支持。
- `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`：缺少所需 workspace。
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`：pattern 校验的 Runtime 操作失败。

---

### aclsparseSDDMM

```c
aclsparseStatus_t aclsparseSDDMM(
    aclsparseHandle_t handle,
    aclsparseOperation_t opX, aclsparseOperation_t opY,
    const void *alpha, aclsparseConstDnMatDescr_t matX,
    aclsparseConstDnMatDescr_t matY, const void *beta,
    aclsparseSpMatDescr_t matC, aclDataType computeType,
    aclsparseSDDMMAlg_t alg, void *buffer);
```

**功能**：仅在 `matC` 的已存储位置计算
`C = (alpha * op(X) * op(Y) + beta * C) ⊙ spy(C)`，原地更新 C values。设 C 的逻辑形状为 m×n：

- `opX=NON_TRANSPOSE` 时 X 为 m×k，`opX=TRANSPOSE` 时 X 为 k×m。
- `opY=NON_TRANSPOSE` 时 Y 为 k×n，`opY=TRANSPOSE` 时 Y 为 n×k。
- `alpha==0` 时不读取乘积项，`beta==0` 时不读取 C 旧值，因此被零系数抑制的 NaN/Inf 不传播。

**支持范围**：CSR/BSR，I32 索引，base 0/1，ROW/COL 稠密布局，`ACL_SPARSE_SDDMM_ALG_DEFAULT`。数据类型组合包括 FP32→FP32、FP16→FP16/FP32、COMPLEX64→COMPLEX64；BF16 输入在 CSR 支持 FP32 输出，在 BSR 支持 BF16/FP32 输出。实数路径使用 FP32 compute，复数路径使用 COMPLEX64 compute。BSR 支持 1..65535 batch，X/Y 的 batch 数必须为 1（广播）或与 C 相同；CSR 当前为单 batch。

**指针与并发**：`alpha`/`beta` 的位置由 handle pointer mode 决定。X、Y 与 C pattern 只读，C values 与 workspace 可写。同一 `matC` 的多 stream 调用必须串行；并发调用必须使用不同的 `matC` 描述符和互不重叠的 workspace。不同 stream 还必须使用独立 handle，并遵守各自 stream 的数据生命周期。

**参数说明**：

- `handle`（IN）：HOST，稀疏算子句柄；计算提交到其绑定的 stream。
- `opX`（IN）：HOST，X 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `opY`（IN）：HOST，Y 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` 和 `ACL_SPARSE_OP_TRANSPOSE`。
- `alpha`（IN）：HOST/DEVICE，`computeType` 类型的乘积系数；位置由 handle pointer mode 决定。
- `matX`（IN）：HOST/DEVICE，只读稠密矩阵 X 描述符及数据。
- `matY`（IN）：HOST/DEVICE，只读稠密矩阵 Y 描述符及数据。
- `beta`（IN）：HOST/DEVICE，`computeType` 类型的 C 旧值系数；位置由 handle pointer mode 决定。
- `matC`（IN/OUT）：HOST/DEVICE，可写 CSR/BSR 稀疏矩阵 C 描述符；pattern 只读，values 原地更新。
- `computeType`（IN）：HOST，累加以及 `alpha`/`beta` 的数据类型；实数路径为 `ACL_FLOAT`，复数路径为 `ACL_COMPLEX64`。
- `alg`（IN）：HOST，算法类型，当前仅支持 `ACL_SPARSE_SDDMM_ALG_DEFAULT`。
- `buffer`（IN/OUT）：DEVICE，与当前参数匹配的 workspace；非零时须 64 字节对齐。prepared state 不匹配时，本接口会自动执行等价 Preprocess。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：提交成功。
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：`handle` 为空。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数、稀疏 pattern 或 workspace 非法。
- `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`：`matC` 不是 CSR 或 BSR。
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：操作、算法、索引或数据类型组合不支持。
- `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`：设备核心或 workspace 资源不足。
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`：自动 pattern 校验的 Runtime 操作失败。

---

### aclsparseSpMVOp_bufferSize

```c
aclsparseStatus_t aclsparseSpMVOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    size_t *bufferSize);
```

**功能**：获取 SpMVOp 所需 workspace 大小（字节数）。ALG1 / DEFAULT 返回 0；ALG2 返回重排表、临时重排表、scratch、临时 scratch 和 bin_edge 表的总大小（包含 64 字节对齐开销）。

SpMVOp 系列接口遵循 descriptor/plan 生命周期模式，调用顺序为：`aclsparseSpMVOp_bufferSize` → `aclsparseSpMVOp_createDescr` → `aclsparseSpMVOp_createPlan` → [可选 `aclsparseSpMVOp_setGlobalUserData`] → `aclsparseSpMVOp` → `aclsparseSpMVOp_destroyPlan` → `aclsparseSpMVOp_destroyDescr`。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `opA`（IN）：HOST，矩阵 A 的操作类型，仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE`。
- `matA`（IN）：HOST，CSR 稀疏矩阵描述符。
- `vecX`（IN）：HOST，输入稠密向量描述符。
- `vecY`（IN）：HOST，额外加法输入稠密向量描述符。
- `vecZ`（IN/OUT）：HOST，输出稠密向量描述符。
- `computeType`（IN）：HOST，计算类型，仅支持 `ACL_FLOAT`。
- `alg`（IN）：HOST，SpMVOp 算法类型。
- `bufferSize`（OUT）：HOST，返回所需 workspace 字节数。

**约束说明**：`matA` 必须为 CSR 格式，已传入的 X/Y/Z 描述符必须与 A 使用同型 FP32、FP16 或 BF16 存储且 stride 为 1；X/Y/Z 描述符允许省略，数据指针允许延迟绑定。准备阶段只检查向量元数据。计算类型及 alpha/beta 仍为 FP32。列索引类型必须为 int32，行偏移类型可为 int32 或 int64。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp_createDescr

```c
aclsparseStatus_t aclsparseSpMVOp_createDescr(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t *descr,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    void *buffer);
```

**功能**：创建 SpMVOp 内部描述符并执行预处理。ALG2 在 handle 关联的 stream 上异步预处理：arch22 保留恒等行映射，按 `nnz + 行数` 前缀划分连续原始行区间；arch35 继续按行长降序排序并按 nnz 划分负载。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `descr`（OUT）：HOST，返回 SpMVOp 描述符。
- `opA`（IN）：HOST，矩阵 A 的操作类型，仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE`。
- `matA`（IN）：HOST，CSR 稀疏矩阵描述符。
- `vecX`（IN）：HOST，输入稠密向量描述符。
- `vecY`（IN）：HOST，额外加法输入稠密向量描述符。
- `vecZ`（IN/OUT）：HOST，输出稠密向量描述符。
- `computeType`（IN）：HOST，计算类型，仅支持 `ACL_FLOAT`。
- `alg`（IN）：HOST，SpMVOp 算法类型。
- `buffer`（IN）：DEVICE，workspace 缓冲区，由调用者先经 `aclsparseSpMVOp_bufferSize` 查询大小并分配。

**约束说明**：ALG2 时 `buffer` 不可为 NULL，且其大小不得小于 `aclsparseSpMVOp_bufferSize` 返回值；`buffer` 必须在 descr 销毁前保持有效。X/Y/Z 描述符可省略；已传入者须与 A 同型且 stride 为 1，校验在分配/启动预处理前完成。ALG2 执行须与此处预处理使用同一 stream，或由调用方通过 event wait/同步预处理 stream 显式建立跨流依赖。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp_destroyDescr

```c
aclsparseStatus_t aclsparseSpMVOp_destroyDescr(aclsparseSpMVOpDescr_t descr);
```

**功能**：销毁 SpMVOp 描述符并释放其管理的 host 资源。`descr` 为 nullptr 时直接返回 SUCCESS。必须先销毁执行计划，再销毁描述符。

**参数说明**：`descr`（IN）：HOST，要销毁的 SpMVOp 描述符。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp_createPlan

```c
aclsparseStatus_t aclsparseSpMVOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t descr,
    aclsparseSpMVOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize);
```

**功能**：基于 descr 创建执行计划。NPU 侧使用 identity epilogue，`epilogueLTOBuffer` 必须为 NULL，`epilogueLTOBufferSize` 必须为 0，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `descr`（IN）：HOST，来自 `aclsparseSpMVOp_createDescr` 的描述符。
- `plan`（OUT）：HOST，返回执行计划。
- `epilogueLTOBuffer`（IN）：HOST，epilogue LTO-IR 缓冲区，NPU 侧必须为 NULL。
- `epilogueLTOBufferSize`（IN）：HOST，epilogue LTO-IR 大小，NPU 侧必须为 0。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp_destroyPlan

```c
aclsparseStatus_t aclsparseSpMVOp_destroyPlan(aclsparseSpMVOpPlan_t plan);
```

**功能**：销毁 SpMVOp 执行计划。`plan` 为 nullptr 时直接返回 SUCCESS；必须先于 `aclsparseSpMVOp_destroyDescr` 调用。

**参数说明**：`plan`（IN）：HOST，要销毁的 SpMVOp 执行计划。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp_setGlobalUserData

```c
aclsparseStatus_t aclsparseSpMVOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize);
```

**功能**：设置 epilogue 模块中的全局用户数据。NPU 侧使用 identity epilogue，本接口为 no-op，直接返回 SUCCESS。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `plan`（IN）：HOST，SpMVOp 执行计划。
- `epilogueDataName`（IN）：HOST，epilogue 数据变量名。
- `epilogueData`（IN）：HOST，epilogue 数据指针。
- `epilogueDataSize`（IN）：HOST，数据字节数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMVOp

```c
aclsparseStatus_t aclsparseSpMVOp(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ);
```

**功能**：执行稀疏矩阵向量乘法 `Z = alpha * A * X + beta * Y`。调用异步入队到 handle 关联的 stream；ALG1 和 ALG2 均提供 bit-wise 可重复结果。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `plan`（IN）：HOST，SpMVOp 执行计划。
- `alpha`（IN）：HOST/DEVICE，FP32 标量，指针模式由 `aclsparseSetPointerMode` 决定。
- `beta`（IN）：HOST/DEVICE，FP32 标量，指针模式由 `aclsparseSetPointerMode` 决定。
- `vecX`（IN）：HOST，输入稠密向量描述符。
- `vecY`（IN）：HOST，额外加法输入稠密向量描述符。
- `vecZ`（IN/OUT）：HOST，输出稠密向量描述符，可与 vecY 共享 device values 实现 in-place。

**约束说明**：仅支持 CSR 格式；`colIndType` 必须为 int32，`rowOffsetsType` 可为 int32 或 int64；A/X/Y/Z 同型存储支持 FP32、FP16 和 BF16，alpha/beta 为 FP32。低精度数据加载后使用 FP32 运算，identity epilogue 后转换为 Z 的存储类型。ALG2 执行直接读取 createDescr 异步生成的 workspace；须与预处理使用同一 stream，跨流时由调用方显式 event wait 或同步预处理 stream，库不自动建立跨流依赖。arch22 与 arch35 的型号验证范围见[算子说明](../../sparse/spmv_op/README.md)。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_bufferSize

```c
aclsparseStatus_t aclsparseSpMMOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMOpAlg_t alg,
    size_t *bufferSize);
```

**功能**：获取 SpMMOp 所需 workspace 大小（字节数）。ALG1 / DEFAULT 返回 0（无需 workspace）；ALG2 返回 reorder 表 + bin_edge 表（含对齐开销）的总大小。

SpMMOp 系列 7 个接口遵循 descriptor/plan 生命周期模式，调用顺序必须为：`aclsparseSpMMOp_bufferSize` → `aclsparseSpMMOp_createDescr` → `aclsparseSpMMOp_createPlan` → [可选 `aclsparseSpMMOp_setGlobalUserData`] → `aclsparseSpMMOp`（可重复执行）→ `aclsparseSpMMOp_destroyPlan` → `aclsparseSpMMOp_destroyDescr`。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `opA`（IN）：HOST，稀疏矩阵 A 的操作类型，仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE`。
- `opB`（IN）：HOST，稠密矩阵 B 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE`。
- `matA`（IN）：HOST，CSR 稀疏矩阵 A 的描述符。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符（不可为 NULL）。
- `matC`（IN）：HOST，稠密矩阵 C 的描述符（不可为 NULL；签名为非 const 的 `aclsparseDnMatDescr_t`，与执行阶段的 in-place 语义一致）。
- `computeType`（IN）：HOST，计算类型，仅支持 `ACL_FLOAT`。
- `alg`（IN）：HOST，SpMMOp 算法类型。
- `bufferSize`（OUT）：HOST，返回所需 workspace 字节数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_createDescr

```c
aclsparseStatus_t aclsparseSpMMOp_createDescr(
    aclsparseHandle_t handle,
    aclsparseSpMMOpDescr_t *descr,
    aclsparseOperation_t opA,
    aclsparseOperation_t opB,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC,
    aclDataType computeType,
    aclsparseSpMMOpAlg_t alg,
    void *buffer);
```

**功能**：创建 SpMMOp 内部描述符并执行预处理，绑定 matA / opB / alg。matA 的 CSR 指针以弱引用存入 descr（CSR pattern 固定用于 plan 生命周期）；opB 在此阶段绑定，plan 生命周期内固定。ALG2 在此阶段**同步**执行 host 侧预处理（D2H 读取 rowOffsets → `std::stable_sort` 排序 → 计算 bin_edge 负载均衡切分 → H2D 写入 workspace）；DEFAULT 归一化为 ALG1。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `descr`（OUT）：HOST，输出的 SpMMOp 描述符。
- `opA`（IN）：HOST，稀疏矩阵 A 的操作类型，仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE`。
- `opB`（IN）：HOST，稠密矩阵 B 的操作类型，支持 `ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE`。
- `matA`（IN）：HOST，CSR 稀疏矩阵 A 的描述符。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符（可为 NULL）。
- `matC`（IN）：HOST，稠密矩阵 C 的描述符（可为 NULL）。
- `computeType`（IN）：HOST，计算类型，仅支持 `ACL_FLOAT`。
- `alg`（IN）：HOST，SpMMOp 算法类型。
- `buffer`（IN）：DEVICE，workspace 缓冲区，由调用者先经 `aclsparseSpMMOp_bufferSize` 查询大小并分配（ALG2 必需）。

**约束说明**：

- ALG2 时 `buffer` 不可为 NULL 且大小不小于 `aclsparseSpMMOp_bufferSize` 返回值；`buffer` 须在 descr 销毁前保持有效。
- ALG1 允许在不重建 descr/plan 的情况下原地更新 csrValues 指向的数据；ALG2 下原地修改 csrValues 为不受支持的未定义行为（调用方责任，无运行时检测）；修改 CSR 结构（rowOffsets / colInd）会使 reorder / bin_edge 失效。
- CSR 内容契约（colInd 值域 ∈ [indexBase, indexBase+k)、rowOffsets 单调不减、rowOffsets[0] 与 rowOffsets[m] 与 nnz 一致）由调用方保证，库不做运行时校验。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_destroyDescr

```c
aclsparseStatus_t aclsparseSpMMOp_destroyDescr(aclsparseSpMMOpDescr_t descr);
```

**功能**：销毁 SpMMOp 描述符并释放其管理的 host 资源。幂等语义：`descr` 为 nullptr 时直接返回 SUCCESS。必须先调用 `aclsparseSpMMOp_destroyPlan` 销毁执行计划，再调用本接口销毁描述符。

**参数说明**：

- `descr`（IN）：HOST，要销毁的 SpMMOp 描述符。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_createPlan

```c
aclsparseStatus_t aclsparseSpMMOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMMOpDescr_t descr,
    aclsparseSpMMOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize);
```

**功能**：基于 descr 创建执行计划。NPU 侧 epilogue 固定为 identity（不附加任何 elementwise 操作），`epilogueLTOBuffer` 必须为 NULL、`epilogueLTOBufferSize` 必须为 0，否则返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `descr`（IN）：HOST，来自 `aclsparseSpMMOp_createDescr` 的描述符（非 const，对标 cuSPARSE 语义，createPlan 可修改 descr）。
- `plan`（OUT）：HOST，输出的执行计划。
- `epilogueLTOBuffer`（IN）：HOST，epilogue LTO-IR 缓冲区，NPU 侧必须为 NULL。
- `epilogueLTOBufferSize`（IN）：HOST，epilogue LTO-IR 大小（字节），NPU 侧必须为 0。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_destroyPlan

```c
aclsparseStatus_t aclsparseSpMMOp_destroyPlan(aclsparseSpMMOpPlan_t plan);
```

**功能**：销毁 SpMMOp 执行计划。幂等语义：`plan` 为 nullptr 时直接返回 SUCCESS。必须先于 `aclsparseSpMMOp_destroyDescr` 调用，否则 plan 内部弱引用的 descr 成为悬垂指针。

**参数说明**：

- `plan`（IN）：HOST，要销毁的执行计划。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp_setGlobalUserData

```c
aclsparseStatus_t aclsparseSpMMOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMMOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize);
```

**功能**：将 epilogue 模块中 `__constant__` 变量设置为指定数据（对标 cuSPARSE）。NPU 侧使用 identity epilogue，无需辅助数据，本接口为 no-op：仅校验参数一致性（`epilogueData` 与 `epilogueDataSize` 须同时有效或同时无效）后直接返回 SUCCESS。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `plan`（IN）：HOST，执行计划。
- `epilogueDataName`（IN）：HOST，epilogue 数据变量名。
- `epilogueData`（IN）：HOST，epilogue 数据指针。
- `epilogueDataSize`（IN）：HOST，数据字节数。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSpMMOp

```c
aclsparseStatus_t aclsparseSpMMOp(
    aclsparseHandle_t handle,
    aclsparseSpMMOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnMatDescr_t matB,
    aclsparseDnMatDescr_t matC);
```

**功能**：执行稀疏矩阵-稠密矩阵乘法：`C = alpha * op(A) * op(B) + beta * C`，其中 A 为 CSR(m×k) 稀疏矩阵，B 为稠密矩阵，C 为稠密矩阵（in-place：读入 `beta * C` 并写出结果）。**异步执行**：kernel 入队到 handle 关联的 stream 后函数立即返回，同步由调用方通过 stream 负责。`matB` / `matC` 在 execute 阶段传入，可跨多次 execute 更换（n / ldb / ldc / order 可变），但 m / k / opB 必须与 descr 绑定值一致。

**参数说明**：

- `handle`（IN）：HOST，aclsparse 句柄。
- `plan`（IN）：HOST，执行计划。
- `alpha`（IN）：HOST/DEVICE，标量 alpha（FP32；指针模式由 `aclsparseSetPointerMode` 决定）。
- `beta`（IN）：HOST/DEVICE，标量 beta（FP32；指针模式由 `aclsparseSetPointerMode` 决定）。
- `matB`（IN）：HOST，输入稠密矩阵 B 的描述符。
- `matC`（IN/OUT）：HOST，输入/输出稠密矩阵 C 的描述符（in-place）。

**约束说明**：

- `opA` 仅支持 `ACL_SPARSE_OP_NON_TRANSPOSE`；`opB` 支持 `ACL_SPARSE_OP_NON_TRANSPOSE` / `ACL_SPARSE_OP_TRANSPOSE`。
- dtype 支持 FP32 / FP16，matA / matB / matC 的 valueType 必须一致；累加固定 FP32（FP16 输出时饱和截断到 ±65504，避免 Inf/NaN）；computeType 固定 `ACL_FLOAT`。
- matB / matC 独立支持 `ACL_SPARSE_ORDER_ROW` / `ACL_SPARSE_ORDER_COL` 主序。
- ALG1 / ALG2 均保证 bit-wise 可重复结果。
- 维度与 stride 上限：m / k / n 及 matB.ld / matC.ld 超过 INT32_MAX 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；stride 上限按 dtype 约束——FP32 为 UINT32_MAX / 4、FP16 为 UINT32_MAX / 2（ld 以元素计），超限返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseSgtsv2

```cpp
aclsparseStatus_t aclsparseSgtsv2(
    aclsparseHandle_t handle,
    int m, int n,
    const float *dl, const float *d, const float *du,
    float *B, int ldb, void *pBuffer);
```

**功能**：求解三对角线性方程组 **A · X = B**（FP32，支持多个右端项 Multiple RHS），其中 **A** 为 m × m 三对角矩阵，由下对角线 `dl`、主对角线 `d`、上对角线 `du` 表示；**B** 为 m × n 的稠密右端矩阵（column-major），解 **X** 原地覆盖 **B**。

采用**带部分选主元（partial pivoting）的 Thomas 算法**。前向消元逐行比较 `|d'[i-1]|` 与 `|dl[i]|` 选主元，必要时交换行并产生 du'/du2' 两类 fill-in；后向回代使用含 fill-in 的修改后系数求解。arch22 各 RHS 复用公共矩阵因子；扩展指数路径按初始解的后向误差检查分解方式，必要时切换行均衡或原始尺度并重新分解。对强对角占优且归一化 RHS 范围受限的有限系统，使用 40 次固定向量 Jacobi 迭代快路，其他输入保留直接求解，非强对角占优的有限系统增加两次补偿残差修正。精度标准及公开 FP32 ABI 不变，详细数值门禁与 UB 布局见算子 README。其 workspace 为 `align_up(align_up(17*m,128)+85*m,128)` 字节且与 n 无关，n=0 时为 0。85 字节/行的 scratch 包含五组扩展数值数组（80 字节/行）、原始 RHS（4 字节/行）和独立 pivot（1 字节/行）。例如 `m=3,n=1` 时返回 384 B；因子区的 128 字节对齐边界两侧，`m=7` 和 `m=8` 分别返回 768 B 和 1024 B。**调用方必须以当前 `bufferSizeExt` 查询值分配 workspace，不得按历史公式硬编码容量。**arch35 保持每 RHS 3 组 FP32 workspace 的既有实现。

**产品支持情况**：

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：支持（arch22 / DAV_2201）
- Atlas A2系列产品：支持（arch22 / DAV_2201）

**参数说明**：

- `handle`（IN）：HOST，ops-sparse 库上下文句柄，携带 stream。
- `m`（IN）：HOST，线性系统大小（行数 = 列数），需 ≥ 3（n > 0 时校验；n=0 时跳过校验）。
- `n`（IN）：HOST，右端项列数，需 ≥ 0；n=0 时提前返回 SUCCESS 不计算。
- `dl`（IN）：DEVICE，下对角线数组 [m]，`dl[0]` 必须在调用前置 0。
- `d`（IN）：DEVICE，主对角线数组 [m]。
- `du`（IN）：DEVICE，上对角线数组 [m]，`du[m-1]` 必须在调用前置 0。
- `B`（IN/OUT）：DEVICE，右端项 b（输入）/ 解 X（输出），大小为 ldb × n（column-major）。计算完成后原地覆盖为解矩阵 X。
- `ldb`（IN）：HOST，B 的 leading dimension，需 ≥ max(1, m)。
- `pBuffer`（IN）：DEVICE，工作区 buffer，地址必须 128 字节对齐。当 n > 0 时必须为有效指针，大小不少于 `aclsparseSgtsv2_bufferSizeExt` 返回的字节数。

**约束说明**：

- m ≥ 3（n > 0 时校验；n=0 时跳过校验）
- n ≥ 0（n = 0 时提前返回 SUCCESS 不计算）
- ldb ≥ max(1, m)
- 当 n > 0 时，dl、d、du、B 均不可为 nullptr
- 当 n > 0 时，pBuffer 不可为 nullptr，且地址必须是 128 字节的整数倍
- pBuffer 大小必须 ≥ `aclsparseSgtsv2_bufferSizeExt` 返回值
- `dl[0]` 必须在调用前置 0
- `du[m-1]` 必须在调用前置 0
- 带部分选主元的 Thomas 算法对一般非奇异地对角系统数值稳定。算子不对奇异矩阵做任何保护：若前向消元或后向回代过程中任一主元为零或接近零，IEEE-754 除零将在输出中产生 Inf/NaN。**调用方必须保证输入的三对角矩阵良态，否则该 RHS 列的精度不可预期**

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：handle 为空
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数非法（m/n/ldb 越界、空指针、pBuffer 未对齐等）
- 其他值：失败

---

### aclsparseSgtsv2_bufferSizeExt

```cpp
aclsparseStatus_t aclsparseSgtsv2_bufferSizeExt(
    aclsparseHandle_t handle,
    int m, int n,
    const float *dl, const float *d, const float *du,
    const float *B, int ldb,
    size_t *pBufferSizeInBytes);
```

**功能**：查询 `aclsparseSgtsv2` 所需工作区大小（字节）。返回值已包含 128 字节对齐。

**产品支持情况**：

- Ascend 950PR&950DT系列产品：支持
- Atlas A3系列产品：支持（arch22 / DAV_2201）
- Atlas A2系列产品：支持（arch22 / DAV_2201）

**参数说明**：

- `handle`（IN）：HOST，ops-sparse 库上下文句柄。
- `m`（IN）：HOST，线性系统大小（行数 = 列数），需 ≥ 3（n > 0 时校验；n=0 时跳过校验）。
- `n`（IN）：HOST，右端项列数，需 ≥ 0；n=0 时返回 0。
- `dl`（IN）：DEVICE，下对角线数组 [m]，`dl[0]` 必须为 0。
- `d`（IN）：DEVICE，主对角线数组 [m]。
- `du`（IN）：DEVICE，上对角线数组 [m]，`du[m-1]` 必须为 0。
- `B`（IN）：DEVICE，右端项矩阵 [ldb × n]（column-major）；查询接口不使用其值，可为 nullptr。
- `ldb`（IN）：HOST，B 的 leading dimension，需 ≥ max(1, m)。
- `pBufferSizeInBytes`（OUT）：HOST，输出 `aclsparseSgtsv2` 所需工作区大小（字节），不可为 nullptr。

**约束说明**：

- m ≥ 3（n > 0 时校验；n=0 时跳过校验）
- n ≥ 0（n = 0 时返回 0，无需工作区）
- ldb ≥ max(1, m)
- dl、d、du、pBufferSizeInBytes 均不可为 nullptr
- B 可为 nullptr（查询接口不使用 B 的值）
- 返回的工作区大小已包含 128 字节对齐

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：handle 为空
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数非法（m/n/ldb 越界、空指针等）
- 其他值：失败

---

### aclsparseCgtsv2

```cpp
aclsparseStatus_t aclsparseCgtsv2(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t* dl, const aclsparseComplex_t* d,
    const aclsparseComplex_t* du, aclsparseComplex_t* B,
    int ldb, void* pBuffer);
```

**功能**：求解复数三对角线性方程组 **A · X = B**，支持多个右端项。A 由只读的下对角线 `dl`、主对角线 `d` 和上对角线 `du` 表示，采用相邻部分选主元。解 X 原地写回 B，每列第 m 行之后的 padding 保持不变。

复数类型为 `aclsparseComplex_t`（`aclsparseComplex` 的别名），由两个连续的 FP32 字段 `x`、`y` 组成，大小为 8 字节。B 按列主序存储，元素 `(i, j)` 位于 `B[i + j * ldb]`。

**产品支持情况**：

- Ascend 950PR&950DT系列产品：支持（arch35 / DAV_3510）
- Atlas A2系列产品：支持（arch22 / DAV_2201）
- Atlas A3系列产品：支持（arch22 / DAV_2201）

**参数说明**：

- `handle`（IN）：HOST，有效的 ops-sparse 句柄，计算提交到句柄绑定的 stream。
- `m`（IN）：HOST，三对角矩阵行数和列数，需 ≥ 3；n=0 时仍校验。
- `n`（IN）：HOST，右端项列数，需 ≥ 0。
- `dl`（IN）：DEVICE，complex64 下对角线数组 [m]，调用方需设置 `dl[0] = 0`。
- `d`（IN）：DEVICE，complex64 主对角线数组 [m]。
- `du`（IN）：DEVICE，complex64 上对角线数组 [m]，调用方需设置 `du[m-1] = 0`。
- `B`（IN/OUT）：DEVICE，列主序右端项及解矩阵 [ldb × n]；每列前 m 个元素被解覆盖。
- `ldb`（IN）：HOST，B 的 leading dimension，以复数元素计，需 ≥ m；n=0 时仍校验。
- `pBuffer`（IN）：DEVICE，128 字节对齐的调用方工作区，容量不少于 `aclsparseCgtsv2_bufferSizeExt` 的查询结果。

**约束说明**：

- n > 0 时，`dl`、`d`、`du`、`B` 和 `pBuffer` 均不可为 nullptr。
- 合法的 n=0 调用不启动 kernel，允许数据指针和工作区指针为 nullptr；句柄和整数维度仍需有效。
- 调用方负责提供足够的设备存储，并保持输入、输出和工作区有效直到 stream 执行完成；并发调用使用独立的可写工作区。
- 该接口异步执行。返回 SUCCESS 表示 Host 参数校验及提交成功，调用方仍需在 stream 同步时检查异步错误。奇异或非有限输入的输出不能作为普通有限值精度通过的依据。
- 工作区大小以当前查询接口返回值为准，不应硬编码容量。详细接口约定见 [Cgtsv2 算子说明](../../sparse/cgtsv2/README.md)。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：Host 参数校验及提交成功；合法 n=0 调用直接返回。
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：handle 为空。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：维度、必需指针、地址跨度或工作区对齐非法。
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`：arch35 Probe、通用求解或 PCR 阶段下发失败。
- `ACL_SPARSE_STATUS_INTERNAL_ERROR`：平台资源不可用。
- 其他值：调用句柄或运行时接口失败。

---

### aclsparseCgtsv2_bufferSizeExt

```cpp
aclsparseStatus_t aclsparseCgtsv2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t* dl, const aclsparseComplex_t* d,
    const aclsparseComplex_t* du, const aclsparseComplex_t* B,
    int ldb, size_t* pBufferSizeInBytes);
```

**功能**：查询 `aclsparseCgtsv2` 所需的调用方工作区字节数。查询不读取设备数据、不修改 B，也不启动计算 kernel。arch22 非空 RHS 的工作区由 m 决定，与 RHS 列数 n 无关；arch35 使用 `128 + align_up(96*m*min(n,128),128)` 字节的有界槽位布局。合法 n=0 调用返回 0，容量均以当前查询值为准。

**产品支持情况**：

- Ascend 950PR&950DT系列产品：支持（arch35 / DAV_3510）
- Atlas A2系列产品：支持（arch22 / DAV_2201）
- Atlas A3系列产品：支持（arch22 / DAV_2201）

**参数说明**：

- `handle`（IN）：HOST，有效的 ops-sparse 句柄。
- `m`（IN）：HOST，三对角矩阵行数和列数，需 ≥ 3；n=0 时仍校验。
- `n`（IN）：HOST，右端项列数，需 ≥ 0。
- `dl`、`d`、`du`（IN）：DEVICE，长度为 m 的只读 complex64 系数数组，布局与求解接口一致。
- `B`（IN）：DEVICE，列主序右端项矩阵 [ldb × n]；n > 0 时必须为非空指针。
- `ldb`（IN）：HOST，B 的 leading dimension，需 ≥ m；n=0 时仍校验。
- `pBufferSizeInBytes`（OUT）：HOST，工作区字节数输出指针，不可为 nullptr。

**约束说明**：

- n > 0 时，`dl`、`d`、`du` 和 `B` 均不可为 nullptr；整数运算或地址跨度溢出返回 INVALID_VALUE。
- n=0 时允许数据指针为 nullptr，但句柄、维度及输出指针仍需有效。
- 返回的非零工作区大小包含 128 字节对齐，调用方应按查询值分配，并将 128 字节对齐的设备地址传给求解接口。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：查询成功。
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：handle 为空。
- `ACL_SPARSE_STATUS_INVALID_VALUE`：维度、必需指针或地址跨度非法。
- 其他值：调用句柄接口失败。

---

### aclsparseXcscsort_bufferSizeExt

```c
aclsparseStatus_t aclsparseXcscsort_bufferSizeExt(
    aclsparseHandle_t handle,
    int m,
    int n,
    int nnz,
    const int *cscColPtr,
    const int *cscRowInd,
    size_t *pBufferSizeInBytes
);
```

**功能**：查询CSC格式按列稳定排序（`aclsparseXcscsort`）所需的workspace缓冲区大小。仅做参数校验与字节数计算，不启动kernel、不引入Device同步。

**参数说明**：

- `handle`（IN）：HOST，aclsparse句柄。
- `m`（IN）：HOST，矩阵行数。
- `n`（IN）：HOST，矩阵列数。
- `nnz`（IN）：HOST，非零元素个数。
- `cscColPtr`（IN）：DEVICE，CSC列偏移数组，长度为`n + 1`。
- `cscRowInd`（IN）：DEVICE，CSC行索引数组，长度为`nnz`；`nnz == 0`时可为`nullptr`。
- `pBufferSizeInBytes`（OUT）：HOST，返回所需的workspace字节数。`nnz == 0`时置为0；否则为`2 * nnz * sizeof(int32_t)`。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

### aclsparseXcscsort

```c
aclsparseStatus_t aclsparseXcscsort(
    aclsparseHandle_t handle,
    int m,
    int n,
    int nnz,
    const aclsparseMatDescr_t descrA,
    const int *cscColPtr,
    int *cscRowInd,
    int *P,
    void *pBuffer
);
```

**功能**：对CSC格式稀疏矩阵每列的行索引执行原地稳定升序排序（单键排序），并使用相同排列重排`P`。`cscColPtr`不修改；`P`既是输入（调用方须预设为`0, 1, ..., nnz - 1`）又是输出（记录最终排列，满足`sortedVal[i] = origVal(P[i])`）。`pBuffer`须128字节对齐。接口异步执行，读取结果前须同步handle绑定的stream。

**参数说明**：

- `handle`（IN）：HOST，aclsparse句柄。
- `m`（IN）：HOST，矩阵行数。
- `n`（IN）：HOST，矩阵列数。
- `nnz`（IN）：HOST，非零元素个数。
- `descrA`（IN）：HOST，Legacy矩阵描述符，提供`indexBase`；其他属性不参与排序，矩阵类型隐式视为`GENERAL`。
- `cscColPtr`（IN）：DEVICE，CSC列偏移数组，长度为`n + 1`，排序期间不修改。
- `cscRowInd`（IN/OUT）：DEVICE，行索引数组，长度为`nnz`；输出时每列内部稳定升序。
- `P`（IN/OUT）：DEVICE，排列数组，长度为`nnz`；调用方须先初始化为`0, 1, ..., nnz - 1`，排序后`sortedVal[i] = origVal(P[i])`。
- `pBuffer`（IN）：DEVICE，由`aclsparseXcscsort_bufferSizeExt`查询大小并由调用方分配的workspace，地址须128字节对齐。

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- 其他值：失败

---

## 枚举说明

### aclsparseOperation_t

稀疏操作类型枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_OP_NON_TRANSPOSE` | 非转置操作 |
| `ACL_SPARSE_OP_TRANSPOSE` | 转置操作 |
| `ACL_SPARSE_OP_CONJUGATE_TRANSPOSE` | 共轭转置操作 |

### aclsparseMatrixType_t

矩阵类型枚举（Legacy MatDescr 属性；当前算子仅支持 GENERAL）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_MATRIX_TYPE_GENERAL` | 一般矩阵（= 0） |
| `ACL_SPARSE_MATRIX_TYPE_SYMMETRIC` | 对称矩阵 |
| `ACL_SPARSE_MATRIX_TYPE_HERMITIAN` | Hermitian 矩阵 |
| `ACL_SPARSE_MATRIX_TYPE_TRIANGULAR` | 三角矩阵 |

---

### aclsparseDiagType_t

三角对角类型枚举（SpMat 属性）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_DIAG_TYPE_NON_UNIT` | 非单位对角（= 0） |
| `ACL_SPARSE_DIAG_TYPE_UNIT` | 单位对角 |

---

### aclsparseFillMode_t

三角填充模式枚举（SpMat 属性）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_FILL_MODE_LOWER` | 下三角填充（= 0） |
| `ACL_SPARSE_FILL_MODE_UPPER` | 上三角填充 |

---

### aclsparseDirection_t

存储方向枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_DIRECTION_ROW` | 按行方向（= 0） |
| `ACL_SPARSE_DIRECTION_COLUMN` | 按列方向 |

---

### aclsparseAction_t

转换操作枚举（CSR→CSC、GEBSR→GEBSC 等格式转换接口）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_ACTION_SYMBOLIC` | 仅计算输出结构（colPtr/rowInd）（= 0） |
| `ACL_SPARSE_ACTION_NUMERIC` | 计算结构并拷贝数值 |

---

### aclsparsePointerMode_t

标量指针模式枚举（alpha/beta 的 Host/Device 位置）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_POINTER_MODE_HOST` | 标量在 Host 内存（= 0，默认） |
| `ACL_SPARSE_POINTER_MODE_DEVICE` | 标量在 Device 内存 |

---

### aclsparseSpMVOpAlg_t

SpMVOp 算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPMVOP_ALG_DEFAULT` | 路由到 ALG1（= 0，无 workspace） |
| `ACL_SPARSE_SPMVOP_ALG1` | host 侧静态行切分，无 workspace，支持原地更新 |
| `ACL_SPARSE_SPMVOP_ALG2` | 异步 device 预处理；arch22 恒等行映射和 nnz+行数连续分核，arch35 行长降序排序和 nnz 分核；需 workspace |

---

### aclsparseSpGEMMAlg_t

SpGEMM 算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPGEMM_ALG_DEFAULT` | 确定性全量候选路径（= 0） |
| `ACL_SPARSE_SPGEMM_ALG1` | 与 DEFAULT 同路径（兼容占位） |
| `ACL_SPARSE_SPGEMM_ALG2` | 多阶段内存规划路径 |
| `ACL_SPARSE_SPGEMM_ALG3` | 多阶段内存规划路径 |

---

### aclsparseSpSVAlg_t

SpSV 算法枚举（当前仅默认值）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPSV_ALG_DEFAULT` | 默认算法（= 0） |

---

### aclsparseSpSMAlg_t

SpSM 算法枚举（当前仅默认值）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPSM_ALG_DEFAULT` | 默认算法（= 0） |

---

### aclsparseSpSVUpdate_t

SpSV 值更新模式枚举（updateMatrix 接口）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPSV_UPDATE_GENERAL` | 一般更新（= 0） |
| `ACL_SPARSE_SPSV_UPDATE_DIAGONAL` | 对角更新 |

---

### aclsparseSpSMUpdate_t

SpSM 值更新模式枚举（updateMatrix 接口）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPSM_UPDATE_GENERAL` | 一般更新（= 0） |
| `ACL_SPARSE_SPSM_UPDATE_DIAGONAL` | 对角更新（= 1） |

---

### aclsparseSDDMMAlg_t

SDDMM 算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SDDMM_ALG_DEFAULT` | 默认算法（= 0） |

---

### aclsparseDenseToSparseAlg_t

DenseToSparse 算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_DENSETOSPARSE_ALG_DEFAULT` | 默认算法（= 0） |

---

### aclsparseSparseToDenseAlg_t

SparseToDense 算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPARSETODENSE_ALG_DEFAULT` | 默认算法（= 0） |

---

### aclsparseCsr2CscAlg_t

CSR→CSC（Csr2cscEx2）算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_CSR2CSC_ALG_DEFAULT` | 默认算法（= 0） |
| `ACL_SPARSE_CSR2CSC_ALG1` | ALG1 |

---

### aclsparseSpMatAttribute_t

SpMat 属性枚举（Get/SetAttribute 接口）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPMAT_FILL_MODE` | 三角填充模式（aclsparseFillMode_t） |
| `ACL_SPARSE_SPMAT_DIAG_TYPE` | 三角对角类型（aclsparseDiagType_t） |

---

### aclsparseStatus_t

返回状态枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_STATUS_SUCCESS` | 操作成功完成 |
| `ACL_SPARSE_STATUS_NOT_INITIALIZED` | aclSPARSE库未初始化 |
| `ACL_SPARSE_STATUS_ALLOC_FAILED` | 资源分配失败 |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 无效的参数值 |
| `ACL_SPARSE_STATUS_ARCH_MISMATCH` | 设备架构不匹配 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | NPU程序执行失败 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | 内部aclSPARSE操作失败 |
| `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` | 不支持的矩阵类型 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 当前不支持该操作或数据类型组合 |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | 资源不足 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle 为空 |

### aclsparseSpMVAlg_t

SpMV算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPMV_ALG_DEFAULT` | 默认算法 |
| `ACL_SPARSE_SPMV_COO_ALG1` | COO格式默认算法 |
| `ACL_SPARSE_SPMV_COO_ALG2` | COO格式确定性算法 |
| `ACL_SPARSE_SPMV_CSR_ALG1` | CSR/CSC格式默认算法 |
| `ACL_SPARSE_SPMV_CSR_ALG2` | CSR/CSC格式确定性算法 |
| `ACL_SPARSE_SPMV_SELL_ALG1` | SELL格式默认算法 |
| `ACL_SPARSE_SPMV_CSR_ALG_CUBE` | CSR格式 cube（矩阵单元）段求和算法，仅支持非转置计算，matA/vecX 为 fp32 或 fp16，vecY 为 fp32 |

### aclsparseSpMMAlg_t

SpMM算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPMM_ALG_DEFAULT` | 默认 CSR 算法；arch22 按布局自动选择快路径或通用路径 |
| `ACL_SPARSE_SPMM_CSR_ALG1` | CSR 布局感知通用算法，优先用于列主序稠密矩阵 |
| `ACL_SPARSE_SPMM_CSR_FP32_HIGH_PRECISION_ALG` | fp32 高精度算法；fp32 累加使用 Kahan 补偿求和；仅对 fp32 生效 |
| `ACL_SPARSE_SPMM_CSR_ALG2` | CSR 行主序算法；arch22 在紧凑行主序 N/N 时选择快路径，其他合法布局回退通用路径 |
| `ACL_SPARSE_SPMM_CSR_ALG3` | 固定原始 CSR 行序的确定性算法；`opA` 仅支持非转置，`opB` 不支持共轭转置 |

### aclsparseSpMMOpAlg_t

SpMMOp算法枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_SPMMOP_ALG_DEFAULT` | 默认算法，归一化为 ALG1，无 workspace |
| `ACL_SPARSE_SPMMOP_ALG1` | 确定性算法；host 侧静态均匀行切分，无 workspace，支持不重建 descr/plan 原地更新 CSR 值数组 |
| `ACL_SPARSE_SPMMOP_ALG2` | 确定性算法；host 侧 merge sort（`std::stable_sort`）+ bin_edge 按每行 nnz 负载均衡切分，需要 workspace，不支持原地更新 CSR 值 |
| `ACL_SPARSE_SPMMOP_ALG1_HIGH_PRECISION` | FP32 Kahan 补偿求和高精度算法；仅 FP32 dtype 生效（FP16 静默忽略，退化为 ALG1 行为）；workspace 语义同 ALG1（无 workspace） |

### aclsparseOrder_t

稠密矩阵布局枚举（SpMM 中 B / C 使用）：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_ORDER_ROW` | 行主序 |
| `ACL_SPARSE_ORDER_COL` | 列主序 |

### aclsparseIndexType_t

索引类型枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_INDEX_32I` | 32位有符号整数 [0, 2^31 - 1]；**当前 SpMV / SpMM 已实现** |
| `ACL_SPARSE_INDEX_64I` | 64位有符号整数 [0, 2^63 - 1]；`aclsparseCreateCsr` 可创建，但 SpMV/SpMM 等计算路径当前仅支持 `ACL_SPARSE_INDEX_32I` |

### aclsparseIndexBase_t

索引基值枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_INDEX_BASE_ZERO` | 索引从0开始（C语言兼容） |
| `ACL_SPARSE_INDEX_BASE_ONE` | 索引从1开始（Fortran兼容） |

### aclsparseFormat_t

稀疏矩阵格式枚举：

| 枚举值 | 说明 |
|--------|------|
| `ACL_SPARSE_FORMAT_COO` | COO（Coordinate）格式 |
| `ACL_SPARSE_FORMAT_CSR` | CSR（Compressed Sparse Row）格式 |
| `ACL_SPARSE_FORMAT_CSC` | CSC（Compressed Sparse Column）格式 |
| `ACL_SPARSE_FORMAT_BLOCKED_ELL` | Blocked-ELL格式 |
| `ACL_SPARSE_FORMAT_SLICED_ELL` | Sliced-ELL格式 |
| `ACL_SPARSE_FORMAT_BSR` | BSR（Block Sparse Row）格式 |

---

## 推荐调用流程

### 单阶段接口（以 SpMM 为例）

1. 调用 `aclsparseCreate` 创建句柄，并通过 `aclsparseSetStream` 绑定 stream。
2. 使用 `aclsparseCreateCsr` 创建 CSR 稀疏矩阵 A，使用 `aclsparseCreateDnMat` 创建稠密矩阵 B、C。
3. 调用 `aclsparseSpMMGetBufferSize` 获取 workspace 大小并分配设备内存。
4. 调用 `aclsparseSpMMPreprocess` 对稀疏矩阵进行预处理（同一 sparsity pattern 可复用 workspace）。
5. 调用 `aclsparseSpMM` 执行稀疏矩阵-稠密矩阵乘法。
6. 依次销毁矩阵描述符与句柄，释放 workspace 与 ACL 资源。

### 多阶段描述符接口（SpSV / SpSM 为例，显式生命周期）

多阶段求解接口（`aclsparseSpSV_*` / `aclsparseSpSM_*`）与 SpGEMM 多阶段接口
（`WorkEstimation → EstimateMemory → Compute → Copy`）使用显式描述符托管阶段状态，
调用顺序有硬性前置约束（跳序返回 `ACL_SPARSE_STATUS_INVALID_VALUE`）：

1. `aclsparseCreate` + `aclsparseSetStream` 创建并绑定句柄；`aclsparseSpSV_createDescr` /
   `aclsparseSpSMCreateDescr` 创建求解描述符。
2. 创建 CSR 稀疏矩阵 A（`aclsparseCreateCsr`）与稠密向量 X / Y（`aclsparseCreateDnVec`）。
3. `aclsparseSpSV_bufferSize` / `aclsparseSpSMBufferSize` 查询 workspace 大小并分配。
4. `aclsparseSpSV_analysis` / `aclsparseSpSMAnalysis` 预处理（在此绑定 A 的 CSR pattern；
   同一 pattern 的多次 solve 可复用分析结果）。
5. `aclsparseSpSV_solve` / `aclsparseSpSM` 执行求解（X/Y 只读/写描述符，同 stream 异步）。
6. 数值变化但结构不变时经 `aclsparseSpSV_updateMatrix` / `aclsparseSpSMUpdateMatrix`
   更新值，无需重新 analysis；读取结果前同步 stream。
7. 依次销毁求解描述符、矩阵描述符与句柄。

SpGEMM 多阶段（`aclsparseSpGEMMWorkEstimation` → `aclsparseSpGEMMEstimateMemory` →
`aclsparseSpGEMMCompute` → `aclsparseSpGEMMCopy`）同理：描述符跨阶段持有状态，
结构变化后必须重新执行 WorkEstimation；旧三阶段入口（`aclsparseSpGEMM`）未命中
缓存时会自动执行一次完整预处理。

---

## 最小示例（伪代码）

```c
aclsparseHandle_t handle = nullptr;
aclsparseCreate(&handle);
aclsparseSetStream(handle, stream);

// C = alpha * A * B + beta * C：A 为 rows × cols，B 为 cols × colsOut，C 为 rows × colsOut
aclsparseSpMatDescr_t matA;
aclsparseCreateCsr(&matA, rows, cols, nnz,
    dA_csrOffsets, dA_columns, dA_values,
    ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I,
    ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);

aclsparseDnMatDescr_t matB, matC;
aclsparseCreateDnMat(&matB, cols, colsOut, colsOut, dB, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
aclsparseCreateDnMat(&matC, rows, colsOut, colsOut, dC, ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

size_t bufferSize = 0;
float alpha = 1.0f, beta = 0.0f;
aclsparseSpMMGetBufferSize(handle,
    ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
    &alpha, matA, matB, &beta, matC,
    ACL_FLOAT, ACL_SPARSE_SPMM_ALG_DEFAULT, &bufferSize);

void *dBuffer = nullptr;
aclrtMalloc(&dBuffer, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclsparseSpMMPreprocess(handle,
    ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
    &alpha, matA, matB, &beta, matC,
    ACL_FLOAT, ACL_SPARSE_SPMM_ALG_DEFAULT, dBuffer);
aclsparseSpMM(handle,
    ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_NON_TRANSPOSE,
    &alpha, matA, matB, &beta, matC,
    ACL_FLOAT, ACL_SPARSE_SPMM_ALG_DEFAULT, dBuffer);

aclsparseDestroyDnMat(matB);
aclsparseDestroyDnMat(matC);
aclsparseDestroySpMat(matA);
aclsparseDestroy(handle);
aclrtFree(dBuffer);
```

---

### aclsparseAxpyi

```c
aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t handle, const void *alpha,
                                 aclsparseConstSpVecDescr_t vecX, aclsparseDnVecDescr_t vecY,
                                 aclsparseIndexBase_t idxBase);
```

**功能**：把稀疏向量 `X` 按 `alpha` 缩放后累加到稠密向量 `Y` 的对应位置，`Y[X.indices[i] - idxBase] += alpha * X.values[i]`（i = 0 .. nnz-1）。`idxBase = ONE` 时内部减 1。不需要 workspace，不需要预处理阶段。

**产品支持情况**：

- Ascend 950PR&950DT系列产品（arch35）：支持
- Atlas A3系列产品（arch22）：支持
- Atlas A2系列产品（arch22）：支持

**参数说明**：

- `handle`（IN）：HOST，ops-sparse 库上下文句柄，携带 stream，须先调用 `aclsparseSetStream`。
- `alpha`（IN）：HOST，标量乘子指针，元素类型与 `vecX.valueType` 一致（混合 FP32 累加路径为 FP32）。
- `vecX`（IN）：HOST(descr)/DEVICE(data)，稀疏向量描述符，读取 `indices` / `values` / `nnz`。
- `vecY`（IN/OUT）：HOST(descr)/DEVICE(data)，稠密向量描述符，`values` 被原地累加。
- `idxBase`（IN）：HOST，索引基址，须与 `vecX.idxBase` 一致。

**约束说明**：

- `handle`、`alpha`、`vecX`、`vecY` 不可为空（`handle` 为空返回 `HANDLE_IS_NULLPTR`，其余返回 `INVALID_VALUE`）；`vecX`、`vecY` 须带有合法的 SpVec / DnVec 描述符签名（错型或损坏的描述符返回 `INVALID_VALUE`）
- 值类型为 `FP32` / `FP16` / `BF16`，索引类型为 `I32` / `I64`；标准路径要求 `vecX.valueType == vecY.valueType`，混合路径允许 `vecX` 为 2 字节而 `vecY` 为 `FP32`
- `0 <= vecX.nnz <= vecX.size <= vecY.nums`，`vecY.stride == 1`，`idxBase` 与 `vecX.idxBase` 一致
- `vecX.indices[i] - idxBase` 须落在 `[0, vecY.nums)` 且两两互异，越界或重复为未定义行为
- `nnz = 0` 或 `alpha = 0` 时直接成功返回，不启动 kernel，`Y` 逐位不变（`X.values` 含 NaN/Inf 时同样不传播 NaN，属与严格 IEEE 逐元素语义的已声明差异）
- `alpha` 仅支持 Host 指针模式，`handle` 须已通过 `aclsparseSetStream` 绑定非空 stream
- 异步执行，结果读取前需同步 stream

**返回值**：

- `ACL_SPARSE_STATUS_SUCCESS`：成功
- `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`：`handle` 为空
- `ACL_SPARSE_STATUS_INVALID_VALUE`：参数非法（空指针、描述符签名非法/错型描述符、维度/基址不一致、`size` 超界等）
- `ACL_SPARSE_STATUS_NOT_SUPPORTED`：值类型/索引类型不支持，`valueType` 组合非法，`vecY.stride != 1` 或 `handle` 处于 DEVICE 指针模式
- `ACL_SPARSE_STATUS_INTERNAL_ERROR`：设备查询失败（`GetAivCoreCount()` 返回 0）
- `ACL_SPARSE_STATUS_EXECUTION_FAILED`：kernel 下发失败

---

## 备注

- 接口能力与属性支持范围以当前实现版本为准，详细限制请参考各算子目录下的README文档（如`test/spmv/README.md`、`test/spmm/README.md`）及头文件内注释。
- 若文档描述与头文件声明不一致，请**以头文件声明与实际实现行为为准**。
