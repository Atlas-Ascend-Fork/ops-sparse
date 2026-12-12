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

#include "spvv_kernel.h"
#include "aclsparse_descr_internal.h"
#include "aclsparse_host_utils.h"
#include "aclsparse_handle_internal.h"

namespace {
constexpr uint64_t kMinNnzPerCore = 512;
constexpr uint64_t kMaxFusedResetNnz = 16384;
constexpr uint32_t kMaxFusedResetBlocks = 32;

bool HasInvalidSpvvValues(const aclsparseSpVecDescr &x, const aclsparseDnVecDescr &y)
{
    return x.size != y.nums || x.nnz > x.size || x.valueType != y.valueType ||
        (y.nums != 0 && y.values == nullptr) || (x.nnz != 0 && (x.indices == nullptr || x.values == nullptr));
}

aclsparseStatus_t ValidateSpvv(aclsparseOperation_t op, const aclsparseSpVecDescr &x,
    const aclsparseDnVecDescr &y, aclDataType computeType)
{
    if (HasInvalidSpvvValues(x, y)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const bool isComplex = x.valueType == ACL_COMPLEX64;
    const bool supportedOperation = op == ACL_SPARSE_OP_NON_TRANSPOSE ||
        (isComplex && op == ACL_SPARSE_OP_CONJUGATE_TRANSPOSE);
    if (!supportedOperation || computeType != (isComplex ? ACL_COMPLEX64 : ACL_FLOAT) || y.stride != 1 ||
        (!isComplex && x.valueType != ACL_FLOAT && x.valueType != ACL_FLOAT16 && x.valueType != ACL_BF16) ||
        (x.idxType != ACL_SPARSE_INDEX_32I && x.idxType != ACL_SPARSE_INDEX_64I) ||
        (x.idxBase != ACL_SPARSE_INDEX_BASE_ZERO && x.idxBase != ACL_SPARSE_INDEX_BASE_ONE)) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

struct SpvvDispatch {
    aclrtStream stream = nullptr;
    aclrtStream dispatchStream = nullptr;
    aclrtContext owner = nullptr;
    uint32_t blocks = 0;
    bool outsideCapture = false;
    bool fitsBatch = false;
    bool fusedZero = false;
    GM_ADDR partials = nullptr;
};

void InspectSpvvStream(SpvvDispatch &dispatch)
{
    const bool hasOwner = dispatch.blocks > 1 &&
        aclrtGetCurrentContext(&dispatch.owner) == ACL_SUCCESS && dispatch.owner != nullptr;
    dispatch.dispatchStream = dispatch.stream;
    const bool hasDispatchStream = hasOwner && (dispatch.dispatchStream != nullptr ||
        (aclrtCtxGetCurrentDefaultStream(&dispatch.dispatchStream) == ACL_SUCCESS &&
        dispatch.dispatchStream != nullptr));
    aclmdlRICaptureStatus capture;
    aclmdlRI model = nullptr;
    dispatch.outsideCapture = hasDispatchStream &&
        aclmdlRICaptureGetInfo(dispatch.dispatchStream, &capture, &model) == ACL_SUCCESS &&
        capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    uint32_t streamAivLimit = 0;
    uint32_t threadAivLimit = 0;
    dispatch.fitsBatch = dispatch.outsideCapture &&
        aclrtGetStreamResLimit(dispatch.dispatchStream, ACL_RT_DEV_RES_VECTOR_CORE, &streamAivLimit) == ACL_SUCCESS &&
        streamAivLimit >= dispatch.blocks &&
        aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &threadAivLimit) == ACL_SUCCESS &&
        threadAivLimit >= dispatch.blocks;
}

aclsparseStatus_t ConfigureSpvvDispatch(const aclsparseSpVecDescr &x, SpvvDispatch &dispatch)
{
    const uint32_t cores = x.nnz <= kSpvvSingleCoreLimit ? 1 : GetAivCoreCount();
    if (cores == 0) {
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    const uint64_t desiredBlocks = x.nnz == 0 ? 1 : 1 + (x.nnz - 1) / kMinNnzPerCore;
    dispatch.blocks = desiredBlocks < cores ? static_cast<uint32_t>(desiredBlocks) : cores;
    const bool fusionEligible = dispatch.blocks > 1 && dispatch.blocks <= kMaxFusedResetBlocks &&
        x.nnz <= kMaxFusedResetNnz && x.idxType == ACL_SPARSE_INDEX_32I &&
        (x.valueType == ACL_FLOAT || x.valueType == ACL_FLOAT16);
    InspectSpvvStream(dispatch);
    dispatch.fusedZero = fusionEligible && dispatch.fitsBatch;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t PrepareSpvvPartials(aclsparseContext &context, SpvvDispatch &dispatch)
{
    if (!dispatch.outsideCapture || dispatch.blocks > kSpvvMaxFusedBlocks || context.spvvUntracked ||
        context.spvvEpoch >= (UINT64_MAX >> kSpvvEpochShift) ||
        (context.spvvContext != nullptr && context.spvvContext != dispatch.owner)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (!context.spvvDone) {
        CHECK_ACL(aclrtCreateEventExWithFlag(&context.spvvDone, ACL_EVENT_SYNC));
        context.spvvContext = dispatch.owner;
    }
    if (!context.spvvPartials) {
        constexpr size_t bytes = kSpvvMaxFusedBlocks * (2 * kSpvvPairsPerBlock * sizeof(float) + sizeof(uint64_t)) +
            sizeof(uint64_t);
        CHECK_ACL(aclrtMalloc(&context.spvvPartials, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        context.spvvContext = dispatch.owner;
        if (aclrtMemset(context.spvvPartials, bytes, 0, bytes) != ACL_SUCCESS) {
            context.spvvUntracked = true;
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
    }
    if (context.spvvStream && context.spvvStream != dispatch.dispatchStream) {
        CHECK_ACL(aclrtStreamWaitEvent(dispatch.stream, context.spvvDone));
    }
    dispatch.partials = static_cast<GM_ADDR>(context.spvvPartials);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t RecordSpvvCompletion(aclsparseContext &context, const SpvvDispatch &dispatch)
{
    if (dispatch.partials == nullptr) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    context.spvvStream = dispatch.dispatchStream;
    context.spvvDefaultStream = dispatch.stream == nullptr;
    if (aclrtRecordEvent(context.spvvDone, dispatch.stream) != ACL_SUCCESS) {
        context.spvvUntracked = aclrtSynchronizeStream(dispatch.stream) != ACL_SUCCESS;
        if (!context.spvvUntracked) context.spvvStream = nullptr;
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t DispatchSpvv(aclsparseContext &context, aclsparseOperation_t op,
    const aclsparseSpVecDescr &x, const aclsparseDnVecDescr &y, void *result, const SpvvDispatch &dispatch)
{
    if (dispatch.blocks == 0) {
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    const uint64_t nnzPerCore = 1 + (x.nnz - 1) / dispatch.blocks;
    const SpvvArch35Tiling tiling{x.nnz, y.nums, nnzPerCore,
        x.idxBase == ACL_SPARSE_INDEX_BASE_ONE ? 1U : 0U,
        op == ACL_SPARSE_OP_CONJUGATE_TRANSPOSE ? 1U : 0U, dispatch.partials,
        dispatch.partials ? (++context.spvvEpoch << kSpvvEpochShift) : 0,
        dispatch.partials && dispatch.fitsBatch};
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    LaunchSpvvArch35(static_cast<GM_ADDR>(x.indices), static_cast<GM_ADDR>(x.values),
        static_cast<GM_ADDR>(y.values), static_cast<GM_ADDR>(result), tiling, dispatch.blocks,
        x.valueType, x.idxType, dispatch.stream, dispatch.fusedZero);
    const auto launch = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    const auto status = RecordSpvvCompletion(context, dispatch);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    return launch == ACL_SUCCESS ?
        ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

aclsparseStatus_t ExecuteSpvv(aclsparseHandle_t handle, aclsparseContext &context, aclsparseOperation_t op,
    const aclsparseSpVecDescr &x, const aclsparseDnVecDescr &y, void *result)
{
    SpvvDispatch dispatch;
    auto status = aclsparseGetStream(handle, &dispatch.stream);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    status = ConfigureSpvvDispatch(x, dispatch);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    status = PrepareSpvvPartials(context, dispatch);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    const size_t resultSize = x.valueType == ACL_COMPLEX64 ? sizeof(aclsparseComplex) : sizeof(float);
    if (x.nnz == 0 || (dispatch.blocks > 1 && !dispatch.fusedZero && !dispatch.partials)) {
        CHECK_ACL(aclrtMemsetAsync(result, resultSize, 0, resultSize, dispatch.stream));
    }
    if (x.nnz == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    return DispatchSpvv(context, op, x, y, result, dispatch);
}
} // namespace

aclsparseStatus_t aclsparseSpvv(aclsparseHandle_t handle, aclsparseOperation_t op,
    aclsparseConstSpVecDescr_t x, aclsparseConstDnVecDescr_t y, void *result, aclDataType computeType)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (!AreSpvvDescriptorsValid(x, y) || result == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const auto status = ValidateSpvv(op, *x, *y, computeType);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    auto &context = *static_cast<aclsparseContext *>(handle);
    if (context.signature != kAclSparseHandleSignature) return ACL_SPARSE_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(context.spvvMutex);
    if (context.spvvDestroying) return ACL_SPARSE_STATUS_INVALID_VALUE;
    return ExecuteSpvv(handle, context, op, *x, *y, result);
}
