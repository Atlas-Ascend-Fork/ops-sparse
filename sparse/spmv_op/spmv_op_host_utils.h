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
#pragma once

/*!
 * \file spmv_op_host_utils.h
 * \brief spmv_op Host shared validation, tiling and kernel launch helpers.
 *
 * Included only by the selected architecture Host implementation.
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_descr_internal.h"
#include "aclsparse_host_utils.h"
#include "spmv_op.h"
#include "spmv_op_tiling_data.h"
// Host 侧不引入 kernel_operator.h，此处提供 GM_ADDR 的 host 编译回退定义。
// NPU 侧由 toolkit (kernel_utils_macros.h) 自动定义为 __gm__ uint8_t*。
#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif
#include "spmv_op_kernel.h"

// Tag 常量，用于 dlog 的模块标识
static constexpr const char *kTag = "aclsparseSpMVOp";

namespace {

// Internal plan struct (opaque to external code; public type is void*)
// 生命周期约束：plan 必须先于 descr 销毁，即用户调用顺序必须为：
//   createDescr → createPlan → execute... → destroyPlan → destroyDescr
// 若违反此顺序（先 destroyDescr），plan->descr 将成为悬垂指针，行为未定义。
struct SpmvOpPlanData {
    aclsparseSpMVOpDescr *descr{nullptr};  // weak ref，descr 必须存活至 plan 销毁
    aclsparseSpMVOpAlg_t alg{ACL_SPARSE_SPMVOP_ALG_DEFAULT};
};

// ===========================================================================
// 公共参数校验辅助函数
// ===========================================================================

// 校验 matA 描述符：非空、CSR 格式、FP32/FP16/BF16 值类型、rowOffsetType∈{I32,I64}、colIndType==I32
static aclsparseStatus_t SpmvOpValidateSpMat(
    const char *api, aclsparseConstSpMatDescr_t matA)
{
    if (matA == nullptr) {
        OP_LOGE(api, "matA is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    auto *inner = SpmvOpToMatInner(matA);
    if (inner->format != ACL_SPARSE_FORMAT_CSR) {
        OP_LOGE(api, "unsupported format %d (CSR required)",
                static_cast<int>(inner->format));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (inner->valueType != ACL_FLOAT && inner->valueType != ACL_FLOAT16 &&
        inner->valueType != ACL_BF16) {
        OP_LOGE(api, "unsupported valueType %d (FP32/FP16/BF16 required)",
                static_cast<int>(inner->valueType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (inner->IdxType != ACL_SPARSE_INDEX_32I) {
        // SpMVOp: rowOffsetType 可为 I32/I64，colIndType (IdxType) 必须为 I32
        OP_LOGE(api, "unsupported colIndType (IdxType) %d (I32 required)",
                static_cast<int>(inner->IdxType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (inner->ptrType != ACL_SPARSE_INDEX_32I &&
        inner->ptrType != ACL_SPARSE_INDEX_64I) {
        OP_LOGE(api, "unsupported rowOffsetType %d (I32/I64 only)",
                static_cast<int>(inner->ptrType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (inner->ptrStride != 1 || inner->idxStride != 1 || inner->valueStride != 1) {
        OP_LOGE(api, "SpMVOp requires unit CSR element strides");
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t SpmvOpValidateVectorStrides(
    aclsparseConstDnVecDescr_t x, aclsparseConstDnVecDescr_t y, aclsparseDnVecDescr_t z)
{
    if ((x != nullptr && SpmvOpToVecInner(x)->stride != 1) ||
        (y != nullptr && SpmvOpToVecInner(y)->stride != 1) ||
        (z != nullptr && SpmvOpToVecInner(z)->stride != 1)) {
        OP_LOGE(kTag, "SpMVOp requires unit X/Y/Z element strides");
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// Validate only metadata for optional preparation-time descriptors. Delayed-bound
// values and omitted descriptors remain legal until execution needs their data.
static aclsparseStatus_t SpmvOpValidateVectorDescriptors(aclDataType storageType,
    aclsparseConstDnVecDescr_t x, aclsparseConstDnVecDescr_t y, aclsparseDnVecDescr_t z)
{
    const auto st = SpmvOpValidateVectorStrides(x, y, z);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    if ((x != nullptr && SpmvOpToVecInner(x)->valueType != storageType) ||
        (y != nullptr && SpmvOpToVecInner(y)->valueType != storageType) ||
        (z != nullptr && SpmvOpToVecInner(z)->valueType != storageType)) {
        OP_LOGE(kTag, "provided X/Y/Z valueType must match matrix storage type");
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// 校验 opA 和 computeType（适用于 bufferSize/createDescr）
static aclsparseStatus_t SpmvOpValidateCommon(
    const char *api, aclsparseOperation_t opA, aclDataType computeType)
{
    if (opA != ACL_SPARSE_OP_NON_TRANSPOSE) {
        OP_LOGE(api, "unsupported opA %d (NON_TRANSPOSE only)",
                static_cast<int>(opA));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (computeType != ACL_FLOAT) {
        OP_LOGE(api, "unsupported computeType %d (ACL_FLOAT only)",
                static_cast<int>(computeType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// 校验 alg 取值
static aclsparseStatus_t SpmvOpValidateAlg(const char *api, aclsparseSpMVOpAlg_t alg)
{
    if (alg != ACL_SPARSE_SPMVOP_ALG_DEFAULT &&
        alg != ACL_SPARSE_SPMVOP_ALG1 &&
        alg != ACL_SPARSE_SPMVOP_ALG2) {
        OP_LOGE(api, "invalid alg %d", static_cast<int>(alg));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}




// ===========================================================================
// bufferSize 参数校验
// ===========================================================================

static aclsparseStatus_t ValidateSpMVOpBufferParams(
    aclsparseOperation_t opA, aclsparseConstSpMatDescr_t matA,
    aclDataType computeType, aclsparseSpMVOpAlg_t alg, size_t *bufferSize)
{
    aclsparseStatus_t st = SpmvOpValidateCommon(kTag, opA, computeType);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = SpmvOpValidateSpMat(kTag, matA);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = SpmvOpValidateAlg(kTag, alg);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    if (bufferSize == nullptr) {
        OP_LOGE(kTag, "bufferSize is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// createDescr 参数校验
// ===========================================================================

static aclsparseStatus_t ValidateSpMVOpCreateDescrParams(
    aclsparseSpMVOpDescr_t *descr, aclsparseConstSpMatDescr_t matA,
    aclsparseSpMVOpAlg_t alg, void *buffer)
{
    if (descr == nullptr) {
        OP_LOGE(kTag, "descr output is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t st = SpmvOpValidateSpMat(kTag, matA);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = SpmvOpValidateAlg(kTag, alg);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    // ALG2: buffer 必须非空（createDescr 预处理写入 reorder/bin_edge）
    // ALG1: buffer 可为 NULL
    if (alg == ACL_SPARSE_SPMVOP_ALG2) {
        if (buffer == nullptr) {
            OP_LOGE(kTag, "buffer is nullptr (ALG2 requires buffer)");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// createPlan 参数校验
// ===========================================================================

static aclsparseStatus_t ValidateSpMVOpCreatePlanParams(
    aclsparseSpMVOpDescr_t descr, aclsparseSpMVOpPlan_t *plan,
    const void *epilogueLTOBuffer, size_t epilogueLTOBufferSize)
{
    if (descr == nullptr) {
        OP_LOGE(kTag, "descr is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (plan == nullptr) {
        OP_LOGE(kTag, "plan output is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // NPU 侧不支持 LTO-IR：若传入非 NULL 则返回 NOT_SUPPORTED
    if (epilogueLTOBuffer != nullptr || epilogueLTOBufferSize > 0) {
        OP_LOGE(kTag, "epilogue LTO not supported on NPU (buffer=%p, size=%zu)",
                epilogueLTOBuffer, epilogueLTOBufferSize);
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// execute 参数校验
// ===========================================================================

static aclsparseStatus_t ValidateExecuteBasicParams(
    const SpmvOpPlanData *plan, const void *alpha, const void *beta,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ)
{
    if (plan == nullptr) {
        OP_LOGE(kTag, "plan is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (plan->descr == nullptr) {
        OP_LOGE(kTag, "plan->descr is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr) {
        OP_LOGE(kTag, "alpha is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (beta == nullptr) {
        OP_LOGE(kTag, "beta is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (vecX == nullptr || vecY == nullptr || vecZ == nullptr) {
        OP_LOGE(kTag, "vecX/Y/Z is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateExecuteVectors(
    aclsparseHandle_t handle,
    const aclsparseSpMVOpDescr *matInner,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ, const void *beta)
{
    const auto vectorSt = SpmvOpValidateVectorDescriptors(matInner->valueType, vecX, vecY, vecZ);
    if (vectorSt != ACL_SPARSE_STATUS_SUCCESS) { return vectorSt; }
    auto *vecXInner = SpmvOpToVecInner(vecX);
    auto *vecYInner = SpmvOpToVecInner(vecY);
    auto *vecZInner = SpmvOpToVecInner(vecZ);
    const int64_t mInt = static_cast<int64_t>(matInner->m);
    const int64_t nInt = static_cast<int64_t>(matInner->n);
    if (nInt > 0 && vecXInner->values == nullptr) {
        OP_LOGE(kTag, "vecX.values is nullptr (n=%ld > 0)", nInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    auto *h = SpmvOpToInternalHandle(handle);
    bool skipYCheck = false;
    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST && beta != nullptr) {
        skipYCheck = (*reinterpret_cast<const float *>(beta) == 0.0f);
    } else if (h->pointerMode == ACL_SPARSE_POINTER_MODE_DEVICE) {
        // DEVICE mode 无法在 host 侧读取 beta 值，kernel 内部有 beta==0 短路保护，
        // 故跳过 Y 的 values 非空校验（信任用户，文档约定 beta==0 时 Y 可为 null）
        skipYCheck = true;
    }
    if (!skipYCheck && mInt > 0 && vecYInner->values == nullptr) {
        OP_LOGE(kTag, "vecY.values is nullptr (m=%ld > 0, beta != 0)", mInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (mInt > 0 && vecZInner->values == nullptr) {
        OP_LOGE(kTag, "vecZ.values is nullptr (m=%ld > 0)", mInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (vecXInner->nums != static_cast<uint64_t>(nInt)) {
        OP_LOGE(kTag, "vecX.size=%zu != n=%ld", static_cast<size_t>(vecXInner->nums), nInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (vecYInner->nums != static_cast<uint64_t>(mInt)) {
        OP_LOGE(kTag, "vecY.size=%zu != m=%ld", static_cast<size_t>(vecYInner->nums), mInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (vecZInner->nums != static_cast<uint64_t>(mInt)) {
        OP_LOGE(kTag, "vecZ.size=%zu != m=%ld", static_cast<size_t>(vecZInner->nums), mInt);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateSpMVOpExecuteParams(
    aclsparseHandle_t handle,
    const SpmvOpPlanData *plan, const void *alpha, const void *beta,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ)
{
    aclsparseStatus_t st = ValidateExecuteBasicParams(plan, alpha, beta, vecX, vecY, vecZ);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    const auto *descr = plan->descr;
    if (descr->m > 0 && descr->nnz > 0 &&
        (descr->csrRowOffsets == nullptr || descr->csrColInd == nullptr || descr->csrValues == nullptr)) {
        OP_LOGE(kTag, "SpMVOp execution requires bound CSR offsets, indices and values");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ValidateExecuteVectors(handle, plan->descr, vecX, vecY, vecZ, beta);
}

// ===========================================================================
// execute kernel launch
// ===========================================================================

static aclsparseStatus_t ComputeSpmvOpBlockSplits(
    int32_t m, uint32_t &useBlocks, uint32_t &rowsPerBlock)
{
    if (m <= 0) {
        useBlocks = 0;
        rowsPerBlock = 0;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t aivCoreNum = GetAivCoreCount();
    CHECK_RET(aivCoreNum > 0,
              OP_LOGE(kTag, "GetAivCoreCount returned 0");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);
    useBlocks = std::min(aivCoreNum,
        CeilDiv<uint32_t>(static_cast<uint32_t>(m), kSpmvOpMaxThreadsPerBlock));
    if (useBlocks == 0) {
        useBlocks = 1;
    }
    rowsPerBlock = CeilDiv<uint32_t>(static_cast<uint32_t>(m), useBlocks);
    if (rowsPerBlock == 0) {
        rowsPerBlock = 1;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static int32_t SpmvOpStorageType(aclDataType type)
{
    if (type == ACL_FLOAT16) { return SPMV_OP_STORAGE_FP16; }
    if (type == ACL_BF16) { return SPMV_OP_STORAGE_BF16; }
    return SPMV_OP_STORAGE_FP32;  // Validated by SpmvOpValidateSpMat.
}

static SpmvOpTilingData BuildSpmvOpTiling(
    const aclsparseSpMVOpDescr *descr,
    const aclsparseContext *h,
    const void *alpha, const void *beta,
    uint32_t rowsPerBlock)
{
    SpmvOpTilingData tiling{};
    tiling.storageType = SpmvOpStorageType(descr->valueType);
    tiling.m = static_cast<int32_t>(descr->m);
    tiling.n = static_cast<int64_t>(descr->n);
    tiling.indexBase = static_cast<int32_t>(descr->indexBase);
    tiling.rowOffsetType = (descr->rowOffsetType == ACL_SPARSE_INDEX_32I)
        ? SPMV_OP_IDX_RT_I32 : SPMV_OP_IDX_RT_I64;
    tiling.algType = (descr->alg == ACL_SPARSE_SPMVOP_ALG2)
        ? SPMV_OP_ALG_TYPE_2 : SPMV_OP_ALG_TYPE_1;
    // HOST mode: alpha/beta 是 host 指针，直接解引用，值通过 tiling 传给 kernel
    // DEVICE mode: alpha/beta 是 device 指针，kernel 直接从 device 内存读取，无需 D2H 中转
    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        tiling.alpha = (alpha != nullptr) ? *reinterpret_cast<const float *>(alpha) : 0.0f;
        tiling.beta  = (beta  != nullptr) ? *reinterpret_cast<const float *>(beta)  : 0.0f;
        tiling.alphaPtr = 0ULL;
        tiling.betaPtr  = 0ULL;
    } else {
        tiling.alphaPtr = reinterpret_cast<uint64_t>(alpha);
        tiling.betaPtr  = reinterpret_cast<uint64_t>(beta);
    }
    tiling.rowsPerBlock = rowsPerBlock;
    // reorder / bin_edge 地址通过 kernel __gm__ 参数直接传入，不放入 tiling
    return tiling;
}

// ===========================================================================
// nnz=0 快捷路径：Z = beta * Y（NPU async kernel）
// ===========================================================================

static aclsparseStatus_t LaunchSpMVOpBetaYKernel(
    aclsparseHandle_t handle, const SpmvOpPlanData *plan,
    const void *alpha, const void *beta,
    aclsparseConstDnVecDescr_t vecY, aclsparseDnVecDescr_t vecZ)
{
    auto *h = SpmvOpToInternalHandle(handle);
    aclrtStream stream = h->stream;
    const auto *descr = plan->descr;
    if (descr->m > static_cast<uint64_t>(INT32_MAX)) {
        OP_LOGE(kTag, "BetaY: m=%llu exceeds INT32_MAX, not supported",
                static_cast<unsigned long long>(descr->m));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    const int32_t m = static_cast<int32_t>(descr->m);

    uint32_t useBlocks = 0;
    uint32_t rowsPerBlock = 0;
    aclsparseStatus_t splitSt = ComputeSpmvOpBlockSplits(m, useBlocks, rowsPerBlock);
    CHECK_RET(splitSt == ACL_SPARSE_STATUS_SUCCESS, return splitSt);

    // 构造 tiling（仅 beta/m/rowsPerBlock 有效）
    SpmvOpTilingData tiling{};
    tiling.storageType = SpmvOpStorageType(descr->valueType);
    tiling.m = m;
    tiling.rowsPerBlock = rowsPerBlock;
    // HOST mode: beta 是 host 指针，直接解引用
    // DEVICE mode: beta 是 device 指针，kernel 从 GM 读，无需同步
    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        tiling.beta = (beta != nullptr) ? *reinterpret_cast<const float *>(beta) : 0.0f;
        tiling.alpha = (alpha != nullptr) ? *reinterpret_cast<const float *>(alpha) : 0.0f;
        tiling.alphaPtr = 0ULL;
        tiling.betaPtr = 0ULL;
    } else {
        tiling.alphaPtr = reinterpret_cast<uint64_t>(alpha);
        tiling.betaPtr = reinterpret_cast<uint64_t>(beta);
    }

    auto *yInner = SpmvOpToVecInner(vecY);
    auto *zInner = SpmvOpToVecInner(vecZ);

    // clear-then-launch-then-peek（issue #357 分族）：Peek 只读不清除，
    // 下发前 aclrtGetLastError 清除陈旧线程级错误，只归因本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    spmv_op_beta_y_kernel_do(
        reinterpret_cast<GM_ADDR>(yInner->values),
        reinterpret_cast<GM_ADDR>(zInner->values),
        tiling, useBlocks, stream);

    OP_LOGI(kTag, "beta_y kernel launched: m=%d, numBlocks=%u", m, useBlocks);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseSpMVOp", "kernel enqueue failed: %d", static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// 主 kernel launch: Z = alpha * A * X + beta * Y（nnz > 0 时调用）
// ===========================================================================

static aclsparseStatus_t LaunchSpMVOpNnzKernel(
    aclsparseHandle_t handle, const SpmvOpPlanData *plan,
    const void *alpha, const void *beta,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    int32_t m, uint64_t nnz)
{
    auto *h = SpmvOpToInternalHandle(handle);
    const auto *descr = plan->descr;
    uint32_t useBlocks = 0, rowsPerBlock = 0;
    const bool isAlg2 = (descr->alg == ACL_SPARSE_SPMVOP_ALG2);
    if (isAlg2) {
        if (descr->alg2NumBlocks == 0) {
            OP_LOGE(kTag, "ALG2: alg2NumBlocks not set in descr");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        useBlocks = descr->alg2NumBlocks;
        rowsPerBlock = (m + useBlocks - 1) / useBlocks;
        if (rowsPerBlock == 0u) { rowsPerBlock = 1u; }
    } else {
        aclsparseStatus_t splitSt = ComputeSpmvOpBlockSplits(m, useBlocks, rowsPerBlock);
        CHECK_RET(splitSt == ACL_SPARSE_STATUS_SUCCESS, return splitSt);
    }
    SpmvOpTilingData tiling = BuildSpmvOpTiling(descr, h, alpha, beta, rowsPerBlock);
    auto *xInner = SpmvOpToVecInner(vecX);
    auto *yInner = SpmvOpToVecInner(vecY);
    auto *zInner = SpmvOpToVecInner(vecZ);
    auto *gmRowOffsets = reinterpret_cast<GM_ADDR>(descr->csrRowOffsets);
    auto *gmColInd = reinterpret_cast<GM_ADDR>(descr->csrColInd);
    auto *gmValues = reinterpret_cast<GM_ADDR>(descr->csrValues);
    GM_ADDR gmReorder = nullptr;
    GM_ADDR gmBinEdge = nullptr;
    if (tiling.algType == SPMV_OP_ALG_TYPE_2 && descr->userBuffer != nullptr) {
        auto *wsBase = static_cast<uint8_t *>(descr->userBuffer);
        SpmvOpWorkspaceLayout layout{};
        layout.Compute(m, useBlocks);
        gmReorder = reinterpret_cast<GM_ADDR>(wsBase + layout.reorderOffset);
        gmBinEdge = reinterpret_cast<GM_ADDR>(wsBase + layout.binEdgeOffset);
    }
    // clear-then-launch-then-peek（issue #357 分族）：Peek 只读不清除，
    // 下发前 aclrtGetLastError 清除陈旧线程级错误，只归因本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    spmv_op_kernel_do(
        gmRowOffsets, gmColInd, gmValues,
        reinterpret_cast<GM_ADDR>(xInner->values),
        reinterpret_cast<GM_ADDR>(yInner->values),
        reinterpret_cast<GM_ADDR>(zInner->values),
        gmReorder, gmBinEdge, tiling, useBlocks, h->stream);
    OP_LOGI(kTag, "spmv_op kernel launched: m=%d, nnz=%llu, numBlocks=%u, alg=%d, rowOffType=%s",
            m, static_cast<unsigned long long>(nnz), useBlocks,
            static_cast<int>(tiling.algType),
            (tiling.rowOffsetType == SPMV_OP_IDX_RT_I32) ? "i32" : "i64");
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseSpMVOp", "kernel enqueue failed: %d", static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t LaunchSpMVOpKernel(
    aclsparseHandle_t handle, const SpmvOpPlanData *plan,
    const void *alpha, const void *beta,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ)
{
    const auto *descr = plan->descr;
    if (descr->m > static_cast<uint64_t>(INT32_MAX)) {
        OP_LOGE(kTag, "m=%llu exceeds INT32_MAX, not supported",
                static_cast<unsigned long long>(descr->m));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    const int32_t m = static_cast<int32_t>(descr->m);
    if (m == 0) {
        OP_LOGD(kTag, "m=0, skip kernel launch");
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (descr->nnz == 0) {
        return LaunchSpMVOpBetaYKernel(handle, plan, alpha, beta, vecY, vecZ);
    }
    return LaunchSpMVOpNnzKernel(handle, plan, alpha, beta, vecX, vecY, vecZ, m, descr->nnz);
}

}  // namespace
