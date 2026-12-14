/**
 * ----------------------------------------------------------------------------------------------------------
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ----------------------------------------------------------------------------------------------------------
 */

/*!
 * \file aclsparse_descr_internal.h
 * \brief ops-sparse 描述符内部结构体（稀疏矩阵 / 稠密向量 / 稠密矩阵）。
 *
 * 这些结构体仅在库实现内部可见，对外只前向声明为不透明的 struct，
 * 对外句柄类型 aclsparseSpMatDescr_t / aclsparseDnVecDescr_t / aclsparseDnMatDescr_t
 * 即为指向这些 struct 的指针（含 const 变体）。
 * 与 aclsparseContext 保持一致：用默认成员初始化 + new/delete 管理生命周期，
 * 避免把内部布局暴露到对外头文件、也避免 malloc 后字段未初始化的隐患。
 */

#ifndef ACLSPARSE_DESCR_INTERNAL_H
#define ACLSPARSE_DESCR_INTERNAL_H

#include <cstdint>
#include <cstddef>
#include <limits>
#include <memory>
#include <acl/acl.h>
#include "cann_ops_sparse.h"

// Installed CANN headers may only expose ACL_SPARSE_SPGEMM_ALG_DEFAULT as an
// enum enumerator (not a macro). #ifndef is required because #defined(enum)
// is always false.
#ifndef ACL_SPARSE_SPGEMM_DEFAULT
#define ACL_SPARSE_SPGEMM_DEFAULT ACL_SPARSE_SPGEMM_ALG_DEFAULT
#endif

// strided-batch 描述符的 batchCount 上界（全格式共享不变量：
// CooSetStridedBatch / CsrSetStridedBatch / BsrSetStridedBatch /
// DnMatSetStridedBatch / SpMatGetStridedBatch 校验同源）。
// 此前 aclsparse_descr.cpp 与 coo/csr_set_strided_batch 两算子 host
// 三处独立定义同一常量，收敛为本头文件单点定义。
constexpr int kMaxStridedBatchCount = 65535;

// strided-batch 跨度受检算术（溢出安全）。原为 aclsparse_descr.cpp 与
// coo/csr_set_strided_batch 两算子 host 的三处逐字副本（算子侧注释
// "若后续 common 统一导出可届时删除副本"），收敛为本头文件单点定义。
inline bool CheckedNonnegativeMul(int64_t lhs, int64_t rhs, int64_t *result)
{
    if (result == nullptr || lhs < 0 || rhs < 0) {
        return false;
    }
    if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

inline bool CheckedNonnegativeAdd(int64_t lhs, int64_t rhs, int64_t *result)
{
    if (result == nullptr || lhs < 0 || rhs < 0 ||
        rhs > std::numeric_limits<int64_t>::max() - lhs) {
        return false;
    }
    *result = lhs + rhs;
    return true;
}

inline bool CheckedStridedExtent(int batchCount, int64_t stride, int64_t span, int64_t *extent)
{
    if (batchCount < 1 || stride < 0 || span < 0 || extent == nullptr) {
        return false;
    }
    int64_t lastBatchOffset = 0;
    if (!CheckedNonnegativeMul(static_cast<int64_t>(batchCount - 1), stride, &lastBatchOffset)) {
        return false;
    }
    return CheckedNonnegativeAdd(lastBatchOffset, span, extent);
}

// 描述符签名常量，用于在 Destroy/Get/Set/Execute 前识别不透明句柄的描述符类型，
// 并拒绝错误类型的句柄。
enum DescrSignature : uint32_t {
    kSpMatSignature = 0x53504D54,
    kDnVecSignature = 0xD0D2D4D6,
    kSpVecSignature = 0x51705663,
    kDnMatSignature = 0xD0D2D4D8,
    kSpGemmSignature = 0x5350474D,  // ASCII "SPGM"，表示 SpGEMM 描述符类型。
    kTensorSignature = 0x544E5352,  // ASCII "TNSR"，表示统一 ND Strided 张量描述符类型。
};

constexpr int32_t kAclSparseTensorMaxDims = 8;

enum class AclsparseSpGemmState : uint32_t {
    CREATED = 0,
    WORK_SIZE_QUERIED,
    WORK_ESTIMATED,
    MEMORY_ESTIMATED,
    COMPUTE_SIZE_QUERIED,
    COMPUTED,
    COPIED
};

// Multi-stage SpGEMM descriptor. Device buffers remain caller-owned; the
// descriptor only keeps weak references needed to enforce stage order and to
// let Copy consume the exact intermediate data produced by Compute.
struct aclsparseSpGEMMDescr {
    uint32_t signature = 0;
    AclsparseSpGemmState state = AclsparseSpGemmState::CREATED;
    aclsparseSpGEMMAlg_t alg = ACL_SPARSE_SPGEMM_DEFAULT;
    aclDataType computeType = ACL_FLOAT;
    const aclsparseSpMatDescr *matA = nullptr;
    const aclsparseSpMatDescr *matB = nullptr;
    aclsparseSpMatDescr *matC = nullptr;
    uint64_t m = 0;
    uint64_t k = 0;
    uint64_t n = 0;
    uint64_t nnzA = 0;
    uint64_t nnzB = 0;
    int64_t numProducts = 0;
    int64_t nnzC = 0;
    int32_t regularDegree = 0;
    bool copyRequired = true;
    bool forceGenericPath = false;
    int32_t cInDataValid = 0;
    size_t requiredBuffer1 = 0;
    size_t requiredBuffer2 = 0;
    void *externalBuffer1 = nullptr;
    void *externalBuffer2 = nullptr;
    float chunkFraction = 1.0F;
};

// Exact Host-observable inputs that determine an SDDMM preprocessing result.
// Callers compare this key field-by-field before taking a prepared fast path.
struct SddmmPreparedKey {
    uint64_t structureGeneration = 0;
    aclsparseFormat_t format{};
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t nnz = 0;
    const void *offsets = nullptr;
    const void *columns = nullptr;
    aclsparseIndexBase_t indexBase{};
    aclsparseIndexType_t offsetsType{};
    aclsparseIndexType_t columnsType{};
    aclDataType valueTypeC{};
    int64_t blockRows = 0;
    int64_t blockCols = 0;
    int64_t blockNnz = 0;
    int64_t rowBlockSize = 1;
    int64_t colBlockSize = 1;
    aclsparseOrder_t blockOrder = ACL_SPARSE_ORDER_ROW;
    int32_t batchCountC = 1;
    int64_t offsetsBatchStride = 0;
    int64_t columnsBatchStride = 0;
    int64_t valuesBatchStride = 0;

    int64_t rowsX = 0;
    int64_t colsX = 0;
    int64_t ldX = 0;
    aclsparseOrder_t orderX = ACL_SPARSE_ORDER_ROW;
    aclDataType valueTypeX{};
    int32_t batchCountX = 1;
    int64_t batchStrideX = 0;
    aclsparseOperation_t opX = ACL_SPARSE_OP_NON_TRANSPOSE;

    int64_t rowsY = 0;
    int64_t colsY = 0;
    int64_t ldY = 0;
    aclsparseOrder_t orderY = ACL_SPARSE_ORDER_ROW;
    aclDataType valueTypeY{};
    int32_t batchCountY = 1;
    int64_t batchStrideY = 0;
    aclsparseOperation_t opY = ACL_SPARSE_OP_NON_TRANSPOSE;

    aclDataType computeType{};
    aclsparseSDDMMAlg_t algorithm = ACL_SPARSE_SDDMM_ALG_DEFAULT;
    const void *workspace = nullptr;
    size_t workspaceBytes = 0;
};

// SDDMM preprocessing metadata is descriptor-local so independently created
// sparse matrices never share mutable process-global cache state. workspace is
// borrowed from the caller and is never allocated or freed by this state.
struct SddmmPreparedState {
    SddmmPreparedKey key{};
    const void *workspace = nullptr;
    size_t workspaceBytes = 0;
    uint64_t patternGenerationSnapshot = 0;
    uint64_t preprocessEpoch = 0;
    uint32_t path = 0;
    // Device-validated pattern properties.  These flags are valid only for
    // the exact prepared key and structure-generation snapshot above.
    uint32_t patternFlags = 0;
    int32_t patternLogicalFirstColumn = -1;
    bool prepared = false;
};

// Capacity is fixed by BufferSize, independently of the pattern subsequently
// validated by Preprocess. In-place index changes must never grow a caller's
// allocation. The key excludes pattern addresses/generation and workspace.
struct SddmmWorkspacePlan {
    SddmmPreparedKey key{};
    size_t workspaceBytes = 0;
    bool queried = false;
};

// Usually released before BufferSize returns. A failed synchronization cannot
// prove that the device stopped writing, so retain this small allocation for
// a later drain attempt instead of freeing live storage. If draining still
// fails during destruction, leave it allocated rather than free live storage.
struct SddmmQueryScratch {
    void *buffer = nullptr;
    aclrtStream stream = nullptr;
    bool pending = false;

    bool Release()
    {
        if (buffer == nullptr) {
            return true;
        }
        if (pending && aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            return false;
        }
        pending = false;
        if (aclrtFree(buffer) != ACL_SUCCESS) {
            return false;
        }
        buffer = nullptr;
        stream = nullptr;
        return true;
    }

    ~SddmmQueryScratch() { (void)Release(); }
    SddmmQueryScratch() = default;
    SddmmQueryScratch(const SddmmQueryScratch &) = delete;
    SddmmQueryScratch &operator=(const SddmmQueryScratch &) = delete;
};

// 稀疏矩阵描述符内部结构（CSR / CSC / COO / BSR / BELL / SLICED_ELL 共用）。
struct aclsparseSpMatDescr {
    uint32_t signature = kSpMatSignature;
    // Non-SpMV preprocess cache (SpMM/SDDMM workspace layout).
    const void *activeBuffer = nullptr;
    // Monotonic host-side identity used to distinguish descriptor address reuse
    // when a device workspace is shared by multiple CSR descriptors.
    uint64_t spmmWorkspaceOwnerId = 0;
    bool spmmCubeEligible = false;
    int32_t spmmCubeRows = 0;
    int32_t spmmCubeGroupCount = 0;
    int32_t spmmDegree2FallbackCount = 0;
    int32_t spmmComplexFallbackCount = 0;
    bool spmmIdentityReorder = false;
    int32_t spmmUniformDegree = -1;
    // SpMV uses a separate layout and must never populate activeBuffer.
    const void *activeSpmvBuffer = nullptr;
    // Parameters captured by the most recent SpMV preprocess. Keeping
    // these fields beside activeSpmvBuffer prevents a workspace from being reused
    // after the CSR pattern or static execution attributes have changed.
    const void *activeRowOffsets = nullptr;
    const void *activeColIndices = nullptr;
    const void *activeValues = nullptr;
    int64_t activeRowOffsetsStride = 1;
    int64_t activeColIndStride = 1;
    int64_t activeValuesStride = 1;
    int64_t activeXStride = 1;
    int64_t activeYStride = 1;
    uint64_t activeRows = 0;
    uint64_t activeCols = 0;
    uint64_t activeNnz = 0;
    aclsparseIndexBase_t activeBase = ACL_SPARSE_INDEX_BASE_ZERO;
    aclDataType activeValueType = ACL_FLOAT;
    aclDataType activeXType = ACL_FLOAT;
    aclDataType activeYType = ACL_FLOAT;
    aclDataType activeComputeType = ACL_FLOAT;
    aclsparseOperation_t activeOp = ACL_SPARSE_OP_NON_TRANSPOSE;
    int32_t activeAlg = -1;
    // Preprocess metadata is produced asynchronously on the handle stream.
    // It must not be reused after a stream switch without re-preprocessing.
    const void *activeStream = nullptr;
    uint64_t activeStreamEpoch = 0;
    // SpMV cube 算法的最长行探测缓存：由 aclsparseSpMVPreprocess 写入，
    // aclsparseSpMV 直接复用以免每次调用 D2H+同步；ptrs 重绑定或行数变化时失效。
    uint32_t spmvCubeMaxRowLength = 0;
    bool spmvCubeMaxRowLengthValid = false;
    // DenseToSparse discovers nnz/offsets before callers allocate its output
    // payload. Rebinding indices/values must not discard that analysis, while
    // generic SpMM/SDDMM and SpMV preprocess caches still require invalidation.
    const void *activeDenseToSparseBuffer = nullptr;
    bool denseToSparseAnalysisReady = false;
    int32_t cInDataValid = 0;
    // 旧三阶段 SpGEMM 接口复用新多阶段实现时保存的内部描述符及 workspace。
    // 生命周期随 matC 结束，避免旧接口额外暴露描述符管理要求。
    std::unique_ptr<aclsparseSpGEMMDescr> legacySpGemmDescr;
    const void *legacySpGemmBuffer = nullptr;
    aclsparseFormat_t format{};
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t nnz = 0;
    void *ptrs = nullptr;
    void *idxs = nullptr;
    void *values = nullptr;
    int64_t ptrStride = 1;
    int64_t idxStride = 1;
    int64_t valueStride = 1;
    aclsparseIndexBase_t baseType{};
    aclsparseIndexType_t ptrType{};
    aclsparseIndexType_t IdxType{};
    aclDataType valueType{};
    aclsparseFillMode_t fillMode = ACL_SPARSE_FILL_MODE_LOWER;
    aclsparseDiagType_t diagType = ACL_SPARSE_DIAG_TYPE_NON_UNIT;
    uint64_t sliceNnz = 0;
    int64_t numSlices = 0;
    void *rowInds = nullptr;
    void *colInds = nullptr;
    uint64_t ellBlockSize = 0;
    uint64_t ellCols = 0;
    void *ellColInd = nullptr;

    // BSR geometry. rows/cols remain the logical scalar matrix shape, while
    // nnz and blockNnz both count stored blocks for ACL_SPARSE_FORMAT_BSR.
    int64_t blockRows = 0;
    int64_t blockCols = 0;
    int64_t blockNnz = 0;
    int64_t rowBlockSize = 1;
    int64_t colBlockSize = 1;
    int64_t bsrValuesCount = 0;
    aclsparseOrder_t bsrOrder = ACL_SPARSE_ORDER_ROW;

    // Sparse strided-batch defaults preserve the historical single-matrix
    // behavior. Strides are element counts, not byte counts.
    int32_t batchCount = 1;
    int64_t offsetsBatchStride = 0;
    int64_t columnsBatchStride = 0;
    int64_t valuesBatchStride = 0;
    // COO strided batch 步长（对标 cuSPARSE cusparseCooSetStridedBatch）。
    // batchCount 为全格式共享字段（紧邻上方，由 aclsparseBsrSetStridedBatch /
    // aclsparseCooSetStridedBatch / aclsparseCsrSetStridedBatch 共同写入，由
    // aclsparseSpMatGetStridedBatch 统一读回）。batchStride 为 COO 单 stride 语义：0 表示广播（batchCount>1
    // 时所有 batch 共享同一组 row/col/values 数组，长度 nnz）；正值 >= nnz 且
    // (batchCount-1)*batchStride+nnz 不溢出 int64；负值非法，由
    // aclsparseCooSetStridedBatch 校验拒绝。默认 0 配合默认 batchCount=1
    // 表示未 batch 化（广播与未 batch 化的区分依据是 batchCount 是否为 1）。
    int64_t batchStride = 0;

    uint64_t structureGeneration = 1;
    SddmmPreparedState sddmmPrepared{};
    SddmmWorkspacePlan sddmmWorkspacePlan{};
    SddmmQueryScratch sddmmQueryScratch{};

    // arch22 owns its prepared metadata separately from arch35. Public BSR
    // creation initializes both geometry views; user arrays stay caller-owned.
    std::shared_ptr<void> sddmmState;
    uint64_t blockSize = 1;
    aclsparseOrder_t blockOrder = ACL_SPARSE_ORDER_ROW;
};

inline void AclsparseInvalidateSddmmPreparedState(aclsparseSpMatDescr *descr)
{
    if (descr == nullptr) {
        return;
    }
    descr->sddmmPrepared.workspace = nullptr;
    descr->sddmmPrepared.workspaceBytes = 0;
    descr->sddmmPrepared.key = {};
    descr->sddmmPrepared.patternGenerationSnapshot = 0;
    descr->sddmmPrepared.path = 0;
    descr->sddmmPrepared.patternFlags = 0;
    descr->sddmmPrepared.patternLogicalFirstColumn = -1;
    descr->sddmmPrepared.prepared = false;
}

inline void AclsparseMarkSpMatStructureChanged(aclsparseSpMatDescr *descr)
{
    if (descr == nullptr) {
        return;
    }
    ++descr->structureGeneration;
    // Generation zero is reserved as "no snapshot" in prepared state.
    if (descr->structureGeneration == 0) {
        descr->structureGeneration = 1;
    }
    // Existing sparse operators also cache preprocess data through borrowed
    // pointers; a structure mutation must not let them reuse stale data.
    descr->activeBuffer = nullptr;
    descr->activeSpmvBuffer = nullptr;
    // arch22 revalidates its own key and retains the preceding stream event
    // until Preprocess has enqueued any required cross-stream dependency.
    AclsparseInvalidateSddmmPreparedState(descr);
}

inline aclsparseStatus_t ValidateSpMatCreateParams(
    const void *descrPtr, int64_t rows, int64_t cols, int64_t nnz)
{
    if (descrPtr == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (rows < 0 || cols < 0 || nnz < 0) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// 稀疏矩阵 valueType 白名单。CSR/COO/CSC/SLICED_ELL 等 Create 接口共享同一集合：
// 未在 CANN 稀疏算子中实现的类型（以及越界的 aclDataType 枚举值）一律拒绝，
// 避免将非法枚举写进描述符后由下游 kernel 按未知类型解释。
inline bool IsValidSparseValueType(aclDataType valueType)
{
    switch (valueType) {
        case ACL_FLOAT:
        case ACL_FLOAT16:
        case ACL_DOUBLE:
        case ACL_INT8:
        case ACL_INT16:
        case ACL_INT32:
        case ACL_INT64:
        case ACL_UINT8:
        case ACL_UINT16:
        case ACL_UINT32:
        case ACL_UINT64:
        case ACL_BF16:
        case ACL_FLOAT8_E4M3FN:
        case ACL_FLOAT8_E5M2:
        case ACL_FLOAT4_E2M1:
        case ACL_COMPLEX64:
        case ACL_COMPLEX128:
            return true;
        default:
            return false;
    }
}

// 稀疏索引基址仅允许 0/1（cuSPARSE 语义）。越界枚举此前会被原样存入描述符，
// 下游 kernel 可能据此推导出错误的索引偏移。
inline bool IsValidSparseIndexBase(aclsparseIndexBase_t idxBase)
{
    return idxBase == ACL_SPARSE_INDEX_BASE_ZERO || idxBase == ACL_SPARSE_INDEX_BASE_ONE;
}

// 校验 CSR 稀疏矩阵索引类型（严格模式）：当前仅支持 32 位且 ptr/col 类型一致。
// 供 spmm、spmv/arch22 等仅支持 I32 索引的算子在 execute 路径使用。
inline aclsparseStatus_t AclsparseValidateSupportedCsrIndexTypes(aclsparseIndexType_t ptrType,
                                                                 aclsparseIndexType_t idxType)
{
    if (ptrType != idxType) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (ptrType == ACL_SPARSE_INDEX_32I) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

// 校验 CSR 稀疏矩阵索引类型（扩展模式）：
// ptrType / idxType 可分别使用 I32 或 I64，允许四种组合，拒绝其余类型。
// 供 aclsparseCreateCsr / aclsparseCreateConstCsr 使用。
inline aclsparseStatus_t AclsparseValidateSupportedCsrIndexTypesExtended(aclsparseIndexType_t ptrType,
                                                                         aclsparseIndexType_t idxType)
{
    // ptrType 仅允许 I32 / I64
    if (ptrType != ACL_SPARSE_INDEX_32I && ptrType != ACL_SPARSE_INDEX_64I) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    // idxType 仅允许 I32 / I64
    if (idxType != ACL_SPARSE_INDEX_32I && idxType != ACL_SPARSE_INDEX_64I) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// 稠密向量描述符内部结构（SpMV 的 x / y）。
struct aclsparseDnVecDescr {
    uint32_t signature = 0;
    uint64_t nums = 0;
    void *values = nullptr;
    int64_t stride = 1;
    aclDataType valueType{};
};

// 稀疏向量描述符内部结构。
struct aclsparseSpVecDescr {
    uint32_t signature = 0;
    uint64_t size = 0;
    uint64_t nnz = 0;
    void *indices = nullptr;
    void *values = nullptr;
    aclsparseIndexType_t idxType{};
    aclsparseIndexBase_t idxBase{};
    aclDataType valueType{};
};

inline bool AreSpvvDescriptorsValid(aclsparseConstSpVecDescr_t x, aclsparseConstDnVecDescr_t y)
{
    return x != nullptr && y != nullptr && x->signature == kSpVecSignature && y->signature == kDnVecSignature;
}

// 稠密矩阵描述符内部结构（SpMM 的 B / C）。
struct aclsparseDnMatDescr {
    uint32_t signature = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t ld = 0;
    aclsparseOrder_t order{};
    void *values = nullptr;
    aclDataType valueType{};
    int32_t batchCount = 1;
    int64_t batchStride = 0;
};

// SpMM 支持的 dtype 组合四元组（matA / matB / matC / computeType）。
// 支持的组合由各架构的表决定；dtype 匹配逻辑可独立复用。
struct AclsparseSpmmDtypeCombo {
    aclDataType matA;
    aclDataType matB;
    aclDataType matC;
    aclDataType computeType;
};

// SpMM dtype 组合匹配（表驱动）：matA/matB/matC/computeType 四元组与 combos
// 表中任一组合全等即命中。供公共或架构特定校验复用。
inline bool AclsparseMatchSpmmDtypeCombo(
    const aclsparseSpMatDescr *matA, const aclsparseDnMatDescr *matB,
    const aclsparseDnMatDescr *matC, aclDataType computeType,
    const AclsparseSpmmDtypeCombo *combos, size_t comboCount)
{
    for (size_t i = 0; i < comboCount; ++i) {
        if (matA->valueType == combos[i].matA && matB->valueType == combos[i].matB &&
            matC->valueType == combos[i].matC && computeType == combos[i].computeType) {
            return true;
        }
    }
    return false;
}

// SpMM 入参公共校验，适用于下述 base-zero 和 opB 限制：
// 非空 + opA/opB 操作类型 + CSR 格式 + 索引类型（严格 I32）+ base-zero +
// dtype 组合（表驱动）+ 维度匹配 + 零维守卫。
// allowOpBTranspose：true 允许 N/T，false 仅允许 N。
// 各架构差异化检查（alg 集合、紧凑布局、INT32_MAX 上限等）由调用方在本函数
// 返回 SUCCESS 后自行补充。
inline aclsparseStatus_t AclsparseValidateSpmmCommon(
    const aclsparseSpMatDescr *matA, const aclsparseDnMatDescr *matB,
    const aclsparseDnMatDescr *matC, aclsparseOperation_t opA,
    aclsparseOperation_t opB, aclDataType computeType, bool allowOpBTranspose,
    const AclsparseSpmmDtypeCombo *combos, size_t comboCount)
{
    if (matA == nullptr || matB == nullptr || matC == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    // SpMM 仅支持 opA = NON_TRANSPOSE
    if (opA != ACL_SPARSE_OP_NON_TRANSPOSE) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (opB != ACL_SPARSE_OP_NON_TRANSPOSE &&
        (!allowOpBTranspose || opB != ACL_SPARSE_OP_TRANSPOSE)) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (matA->format != ACL_SPARSE_FORMAT_CSR) {
        return ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    }
    aclsparseStatus_t idxSt = AclsparseValidateSupportedCsrIndexTypes(matA->ptrType, matA->IdxType);
    if (idxSt != ACL_SPARSE_STATUS_SUCCESS) {
        return idxSt;
    }
    if (matA->baseType != ACL_SPARSE_INDEX_BASE_ZERO) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    // dtype 组合校验（表驱动，匹配逻辑见 AclsparseMatchSpmmDtypeCombo）
    if (!AclsparseMatchSpmmDtypeCombo(matA, matB, matC, computeType, combos, comboCount)) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    // 维度匹配 + 零维守卫：维度匹配对 0==0 放行，随后由零维守卫拒绝 m/k/n
    // 任一为 0 的输入（0 维矩阵支持性由算子层声明，spmm 不支持）。
    if (matA->cols != static_cast<uint64_t>(matB->rows)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (matA->rows != static_cast<uint64_t>(matC->rows) || matB->cols != matC->cols) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (matA->rows == 0 || matA->cols == 0 || matC->cols == 0) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// Cube SpMM 稀疏矩阵描述符内部结构（Cube-BCSR 专用）。
// 不保存 COO 原始输入；COO 数组在 aclsparseCubeSpmmPreprocess 调用时直接传入。
struct aclsparseCubeSpmmMatDescr {
    // 记录当前与该 Cube-BCSR 描述符绑定的 workspace buffer，用于多次 SpMM 复用。
    const void *activeBuffer = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    int64_t blockM = 16;
    int64_t blockK = 16;
    int32_t numCores = 0;
    void *rwPtr = nullptr;     // device, int64, 预处理输出
    void *colRef = nullptr;    // device, int32, 预处理输出
    void *vals = nullptr;      // device, float16, 预处理输出
    void *coreInfo = nullptr;  // device, int32, 预处理输出
    aclsparseIndexBase_t baseType{};
    aclsparseIndexType_t ptrType{};
    aclsparseIndexType_t IdxType{};
    aclDataType valueType{};
    // Shared windows or an unowned empty tail require initialization before compute.
    bool needsSafeOutputInit = false;
};

// Legacy 矩阵描述符内部结构（Format Conversion / nnz 等 Legacy API 使用）。
struct aclsparseMatDescr {
    aclsparseMatrixType_t type = ACL_SPARSE_MATRIX_TYPE_GENERAL;
    aclsparseIndexBase_t indexBase = ACL_SPARSE_INDEX_BASE_ZERO;
    aclsparseDiagType_t diagType = ACL_SPARSE_DIAG_TYPE_NON_UNIT;
    aclsparseFillMode_t fillMode = ACL_SPARSE_FILL_MODE_LOWER;
};

// SpMVOp 描述符内部结构（Generic API aclsparseSpMVOp 使用）。
// 持有 matA 的 weak reference（指针不持有所有权，由用户管理生命周期）。
// ALG1 允许仅更新 csrValues 而不重建 descr/plan。
struct aclsparseSpMVOpDescr {
    aclsparseFormat_t format{ACL_SPARSE_FORMAT_CSR};
    uint64_t m = 0;
    uint64_t n = 0;
    uint64_t nnz = 0;
    aclsparseIndexBase_t indexBase{ACL_SPARSE_INDEX_BASE_ZERO};
    aclsparseIndexType_t rowOffsetType{ACL_SPARSE_INDEX_32I};
    aclsparseIndexType_t colIndType{ACL_SPARSE_INDEX_32I};
    aclDataType valueType{ACL_FLOAT};
    // CSR device pointers（不持有所有权）
    void *csrRowOffsets = nullptr;
    void *csrColInd = nullptr;
    void *csrValues = nullptr;
    // 算法
    aclsparseSpMVOpAlg_t alg{ACL_SPARSE_SPMVOP_ALG_DEFAULT};
    // ALG2 预处理关联的 user-provided buffer（用于 reorder/bin_edge）
    void *userBuffer = nullptr;
    // ALG2: preprocess kernel 使用的 block 数（execute 时复用，避免重新计算导致不一致）
    // ALG1/DEFAULT: 未使用（execute 时独立计算 useBlocks）
    uint32_t alg2NumBlocks = 0;
};

// SpMMOp 描述符内部结构（Generic API aclsparseSpMMOp 使用）。
// 持有 matA 的 weak reference（指针不持有所有权，由用户管理生命周期）。
// matA 在 createDescr 阶段绑定（CSR pattern 固定用于 plan 生命周期）；
// matB/matC 在 execute 阶段传入（可跨多次 execute 更换，n/ldb/ldc/order 可变）。
// ALG1 允许仅更新 csrValues 而不重建 descr/plan。
struct aclsparseSpMMOpDescr {
    aclsparseFormat_t format{ACL_SPARSE_FORMAT_CSR};
    uint64_t m = 0;              // CSR 行数（固定，createDescr 绑定）
    uint64_t k = 0;              // CSR 列数 = 收缩维度（固定，用于 execute 维度校验）
    uint64_t nnz = 0;
    aclsparseIndexBase_t indexBase{ACL_SPARSE_INDEX_BASE_ZERO};  // ZERO 或 ONE
    aclsparseIndexType_t rowOffsetType{ACL_SPARSE_INDEX_32I};     // I32 或 I64（ptrType）
    aclDataType valueType{ACL_FLOAT};  // FP32 或 FP16（A/B/C 一致）
    aclsparseOperation_t opB{ACL_SPARSE_OP_NON_TRANSPOSE};  // createDescr 绑定，plan 生命周期固定
    // CSR device pointers（weak reference，不持有所有权）
    void *csrRowOffsets = nullptr;  // int32_t* 或 int64_t*（由 rowOffsetType 决定）
    void *csrColInd = nullptr;      // int32_t*（IdxType 固定 I32）
    void *csrValues = nullptr;      // float* 或 __fp16*
    // 算法
    aclsparseSpMMOpAlg_t alg{ACL_SPARSE_SPMMOP_ALG_DEFAULT};
    // ALG2 预处理关联的 user-provided buffer（用于 reorder/bin_edge/scratch/tmpScratch）
    void *userBuffer = nullptr;
    // ALG2: preprocess kernel 使用的 block 数（execute 时复用，避免重新计算不一致）
    // ALG1/DEFAULT: 未使用（execute 时独立计算 useBlocks）
    uint32_t alg2NumBlocks = 0;
};

// 统一 ND Strided 张量描述符内部结构（供 ScatterReduce 系列算子共用）。
struct aclsparseTensorDescr {
    uint32_t signature = 0;
    int32_t ndim = 0;
    int64_t shape[kAclSparseTensorMaxDims]{};
    int64_t strides[kAclSparseTensorMaxDims]{};
    int64_t numel = 1;
    aclDataType dataType{ACL_FLOAT};
    int32_t deviceId = 0;
    void *data = nullptr;
};

#endif // ACLSPARSE_DESCR_INTERNAL_H
