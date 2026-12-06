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

// Public API definitions shared by the selected architecture Host entry point.
#include "spmv_op_host_utils.h"

// ===========================================================================
// Public APIs
// ===========================================================================
extern "C" {

// F1: bufferSize
aclsparseStatus_t aclsparseSpMVOp_bufferSize(
    aclsparseHandle_t handle,
    aclsparseOperation_t opA,
    aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ,
    aclDataType computeType,
    aclsparseSpMVOpAlg_t alg,
    size_t *bufferSize)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "bufferSize: handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    aclsparseStatus_t st = ValidateSpMVOpBufferParams(
        opA, matA, computeType, alg, bufferSize);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    auto *matInner = SpmvOpToMatInner(matA);
    st = SpmvOpValidateVectorDescriptors(matInner->valueType, vecX, vecY, vecZ);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    // m > INT32_MAX 时截断，提前返回 NOT_SUPPORTED（避免 silent truncation）
    if (matInner->rows > static_cast<uint64_t>(INT32_MAX)) {
        OP_LOGE(kTag, "bufferSize: m=%llu exceeds INT32_MAX, not supported",
                static_cast<unsigned long long>(matInner->rows));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    const int32_t m = static_cast<int32_t>(matInner->rows);

    if (alg == ACL_SPARSE_SPMVOP_ALG2) {
        // ALG2 需要 workspace：先估算 numBlocks 以计算 bin_edge 大小
        uint32_t useBlocks = 0;
        uint32_t rowsPerBlock = 0;
        aclsparseStatus_t splitSt = ComputeSpmvOpBlockSplits(m, useBlocks, rowsPerBlock);
        if (splitSt != ACL_SPARSE_STATUS_SUCCESS) { return splitSt; }
        SpmvOpWorkspaceLayout layout{};
        layout.Compute(m, useBlocks);
        *bufferSize = layout.totalBytes;
    } else {
        // ALG1 / DEFAULT: 无 workspace
        *bufferSize = 0;
    }

    OP_LOGD(kTag, "bufferSize: m=%d, alg=%d, bufferSize=%zu", m, static_cast<int>(alg), *bufferSize);
    return ACL_SPARSE_STATUS_SUCCESS;
}

// ALG2 预处理：异步 launch device-side preprocess kernel
// arch22 写恒等行映射并按 nnz+行数划连续区间；arch35 按行长降序排序后按 nnz 分核。
// 预处理 kernel 与后续 SpMVOp 应共用同一 stream，stream
// 的 FIFO 语义保证预处理先于计算完成；跨流时由调用方显式建立依赖。
// newDescr 为借用指针，生命周期和失败路径清理由调用方统一管理。
static aclsparseStatus_t CreateDescrPreprocessAlg2(
    aclsparseHandle_t handle, aclsparseSpMVOpDescr *newDescr, void *buffer)
{
    // CSR creation permits delayed binding. Only offsets are read by preprocessing;
    // indices/values become required when a nonempty matrix is executed.
    if (newDescr->m > 0 && newDescr->csrRowOffsets == nullptr) {
        OP_LOGE(kTag, "ALG2 preprocessing requires bound CSR row offsets");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    auto *hCtx = SpmvOpToInternalHandle(handle);
    int32_t mInt = static_cast<int32_t>(newDescr->m);
    uint32_t useBlocks = 0, rpb = 0;
    aclsparseStatus_t splitSt = ComputeSpmvOpBlockSplits(mInt, useBlocks, rpb);
    if (splitSt != ACL_SPARSE_STATUS_SUCCESS) {
        return splitSt;
    }
    newDescr->alg2NumBlocks = useBlocks;
    SpmvOpWorkspaceLayout layout{};
    layout.Compute(mInt, useBlocks);
    auto *wsBase = static_cast<uint8_t *>(buffer);
    // clear-then-launch-then-peek（issue #357 分族）：Peek 只读不清除，
    // 下发前 aclrtGetLastError 清除陈旧线程级错误，只归因本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    spmv_op_preprocess_kernel_do(
        reinterpret_cast<GM_ADDR>(newDescr->csrRowOffsets),
        reinterpret_cast<GM_ADDR>(wsBase + layout.reorderOffset),
        reinterpret_cast<GM_ADDR>(wsBase + layout.tmpReorderOffset),
        reinterpret_cast<GM_ADDR>(wsBase + layout.scratchOffset),
        reinterpret_cast<GM_ADDR>(wsBase + layout.tmpScratchOffset),
        reinterpret_cast<GM_ADDR>(wsBase + layout.binEdgeOffset),
        mInt, useBlocks,
        (newDescr->rowOffsetType == ACL_SPARSE_INDEX_32I)
            ? SPMV_OP_IDX_RT_I32 : SPMV_OP_IDX_RT_I64,
        hCtx->stream);
    OP_LOGI(kTag, "createDescr ALG2: preprocess kernel launched async");
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseSpMVOp", "kernel enqueue failed: %d", static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// 从 SpMatDescr 初始化 SpMVOpDescr 的所有字段（不含 alg/userBuffer/alg2NumBlocks）
static aclsparseStatus_t InitSpMVOpDescrFromSpMat(
    aclsparseSpMVOpDescr *newDescr, const aclsparseSpMatDescr *matInner)
{
    newDescr->format        = matInner->format;
    newDescr->m             = matInner->rows;
    newDescr->n             = matInner->cols;
    newDescr->nnz           = matInner->nnz;
    // 校验 indexBase 仅为 ZERO 或 ONE（异常枚举值会导致 kernel 索引偏移错误）
    if (matInner->baseType != ACL_SPARSE_INDEX_BASE_ZERO &&
        matInner->baseType != ACL_SPARSE_INDEX_BASE_ONE) {
        OP_LOGE(kTag, "createDescr: unsupported indexBase %d",
                static_cast<int>(matInner->baseType));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    newDescr->indexBase     = matInner->baseType;
    newDescr->rowOffsetType = matInner->ptrType;
    newDescr->colIndType    = matInner->IdxType;
    newDescr->valueType     = matInner->valueType;
    newDescr->csrRowOffsets = matInner->ptrs;
    newDescr->csrColInd     = matInner->idxs;
    newDescr->csrValues     = matInner->values;
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F2: createDescr
aclsparseStatus_t aclsparseSpMVOp_createDescr(
    aclsparseHandle_t handle, aclsparseSpMVOpDescr_t *descr, aclsparseOperation_t opA, aclsparseConstSpMatDescr_t matA,
    aclsparseConstDnVecDescr_t vecX, aclsparseConstDnVecDescr_t vecY, aclsparseDnVecDescr_t vecZ,
    aclDataType computeType, aclsparseSpMVOpAlg_t alg, void *buffer)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "createDescr: handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    aclsparseStatus_t st = ValidateSpMVOpCreateDescrParams(descr, matA, alg, buffer);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = SpmvOpValidateCommon(kTag, opA, computeType);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    auto *matInner = SpmvOpToMatInner(matA);
    st = SpmvOpValidateVectorDescriptors(matInner->valueType, vecX, vecY, vecZ);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    if (matInner->rows > static_cast<uint64_t>(INT32_MAX)) {
        OP_LOGE(kTag, "createDescr: m=%llu exceeds INT32_MAX, not supported",
                static_cast<unsigned long long>(matInner->rows));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    auto *rawDescr = new (std::nothrow) aclsparseSpMVOpDescr;
    if (rawDescr == nullptr) {
        OP_LOGE(kTag, "createDescr: alloc failed");
        return ACL_SPARSE_STATUS_ALLOC_FAILED;
    }
    std::unique_ptr<aclsparseSpMVOpDescr> newDescr(rawDescr);
    st = InitSpMVOpDescrFromSpMat(newDescr.get(), matInner);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    newDescr->alg = (alg == ACL_SPARSE_SPMVOP_ALG_DEFAULT) ? ACL_SPARSE_SPMVOP_ALG1 : alg;
    if (newDescr->alg == ACL_SPARSE_SPMVOP_ALG2 && buffer != nullptr) {
        st = CreateDescrPreprocessAlg2(handle, newDescr.get(), buffer);
        if (st != ACL_SPARSE_STATUS_SUCCESS) {
            return st;
        }
    }
    newDescr->userBuffer = (newDescr->alg == ACL_SPARSE_SPMVOP_ALG2) ? buffer : nullptr;
    OP_LOGI(kTag, "createDescr: m=%llu, nnz=%llu, alg=%d",
            static_cast<unsigned long long>(newDescr->m),
            static_cast<unsigned long long>(newDescr->nnz),
            static_cast<int>(newDescr->alg));
    *descr = reinterpret_cast<aclsparseSpMVOpDescr_t>(newDescr.release());
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F3: destroyDescr（幂等语义）
aclsparseStatus_t aclsparseSpMVOp_destroyDescr(aclsparseSpMVOpDescr_t descr)
{
    if (descr == nullptr) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    delete reinterpret_cast<aclsparseSpMVOpDescr *>(descr);
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F4: createPlan
aclsparseStatus_t aclsparseSpMVOp_createPlan(
    aclsparseHandle_t handle,
    aclsparseSpMVOpDescr_t descr,
    aclsparseSpMVOpPlan_t *plan,
    const void *epilogueLTOBuffer,
    size_t epilogueLTOBufferSize)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "createPlan: handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    aclsparseStatus_t st = ValidateSpMVOpCreatePlanParams(
        descr, plan, epilogueLTOBuffer, epilogueLTOBufferSize);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    auto *newPlan = new (std::nothrow) SpmvOpPlanData;
    if (newPlan == nullptr) {
        OP_LOGE(kTag, "createPlan: alloc failed");
        return ACL_SPARSE_STATUS_ALLOC_FAILED;
    }
    newPlan->descr = descr;
    newPlan->alg   = descr->alg;

    *plan = reinterpret_cast<aclsparseSpMVOpPlan_t>(newPlan);
    OP_LOGI(kTag, "createPlan: alg=%d", static_cast<int>(newPlan->alg));
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F5: destroyPlan（幂等语义）
aclsparseStatus_t aclsparseSpMVOp_destroyPlan(aclsparseSpMVOpPlan_t plan)
{
    if (plan == nullptr) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    delete reinterpret_cast<SpmvOpPlanData *>(plan);
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F6: setGlobalUserData（identity epilogue，no-op）
aclsparseStatus_t aclsparseSpMVOp_setGlobalUserData(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const char *epilogueDataName,
    void *epilogueData,
    size_t epilogueDataSize)
{
    // ---- nullptr guard: handle & plan must be valid ----
    if (handle == nullptr) {
        OP_LOGE(kTag, "setGlobalUserData: handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (plan == nullptr) {
        OP_LOGE(kTag, "setGlobalUserData: plan is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // 校验参数一致性：epilogueData 和 epilogueDataSize 必须同时有效或同时无效
    if ((epilogueData == nullptr) != (epilogueDataSize == 0)) {
        OP_LOGE(kTag, "setGlobalUserData: inconsistent params (data=%p, size=%zu)",
                epilogueData, epilogueDataSize);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // NPU 侧使用 identity epilogue，无需任何数据；直接返回 SUCCESS
    return ACL_SPARSE_STATUS_SUCCESS;
}

// F7: 主执行入口
aclsparseStatus_t aclsparseSpMVOp(
    aclsparseHandle_t handle,
    aclsparseSpMVOpPlan_t plan,
    const void *alpha,
    const void *beta,
    aclsparseConstDnVecDescr_t vecX,
    aclsparseConstDnVecDescr_t vecY,
    aclsparseDnVecDescr_t vecZ)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "execute: handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    // Cast opaque plan to internal struct
    auto *internalPlan = reinterpret_cast<SpmvOpPlanData *>(plan);
    aclsparseStatus_t st = ValidateSpMVOpExecuteParams(
        handle, internalPlan, alpha, beta, vecX, vecY, vecZ);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    return LaunchSpMVOpKernel(handle, internalPlan, alpha, beta, vecX, vecY, vecZ);
}

}  // extern "C"
