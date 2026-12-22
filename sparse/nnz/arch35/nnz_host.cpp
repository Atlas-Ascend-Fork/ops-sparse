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

#include <algorithm>
#include <cstdint>
#include <limits>

#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_descr_internal.h"
#include "aclsparse_host_utils.h"
#include "nnz_tiling_data.h"
#include "nnz_kernel.h"

inline struct aclsparseContext *ToInternalHandle(aclsparseHandle_t handle)
{
    return reinterpret_cast<struct aclsparseContext *>(handle);
}

namespace {

static bool RangesOverlap(const void *p1, size_t len1, const void *p2, size_t len2)
{
    if (p1 == nullptr || p2 == nullptr || len1 == 0 || len2 == 0) {
        return false;
    }
    uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
    uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
    uintptr_t maxAddr = std::numeric_limits<uintptr_t>::max();
    uintptr_t a1 = (a0 > maxAddr - len1) ? maxAddr : (a0 + len1);
    uintptr_t b1 = (b0 > maxAddr - len2) ? maxAddr : (b0 + len2);
    return (a0 < b1) && (b0 < a1);
}

static aclsparseStatus_t ValidateNnzParams(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const float *A, int lda, int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    if (handle == nullptr) { return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR; }
    if (dirA != ACL_SPARSE_DIRECTION_ROW && dirA != ACL_SPARSE_DIRECTION_COLUMN) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m < 0 || n < 0) { return ACL_SPARSE_STATUS_INVALID_VALUE; }
    aclsparseStatus_t descrStatus = AclsparseValidateMatDescr("aclsparseSnnz", "descrA", descrA);
    if (descrStatus != ACL_SPARSE_STATUS_SUCCESS) { return descrStatus; }
    if (lda < std::max(1, m)) { return ACL_SPARSE_STATUS_INVALID_VALUE; }
    if (m > 0 && n > 0 && A == nullptr) { return ACL_SPARSE_STATUS_INVALID_VALUE; }
    int32_t totalUnits = (dirA == ACL_SPARSE_DIRECTION_ROW) ? m : n;
    if (totalUnits > 0 && nnzPerRowColumn == nullptr) { return ACL_SPARSE_STATUS_INVALID_VALUE; }
    if (nnzTotalDevHostPtr == nullptr) { return ACL_SPARSE_STATUS_INVALID_VALUE; }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t LaunchSnnzKernel(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const float *A, int lda,
    int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    auto *h = ToInternalHandle(handle);
    aclrtStream stream = h->stream;
    if (m == 0 || n == 0) {
        if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
            *nnzTotalDevHostPtr = 0;
        } else {
            aclError aclRet = aclrtMemsetAsync(nnzTotalDevHostPtr, sizeof(int32_t), 0, sizeof(int32_t), stream);
            CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
        }
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    WorkspaceLease lease;
    int *devTotalPtr = nnzTotalDevHostPtr;
    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        CHECK_RET(sizeof(int32_t) <= aclsparseGetEffectiveWorkspaceSize(h),
                  return ACL_SPARSE_STATUS_EXECUTION_FAILED);
        devTotalPtr = static_cast<int *>(lease.Get(h));
        CHECK_RET(devTotalPtr != nullptr, return lease.Finish(ACL_SPARSE_STATUS_EXECUTION_FAILED));
    }
    lease.MarkSubmitted();
    aclError aclRet = aclrtMemsetAsync(devTotalPtr, sizeof(int32_t), 0, sizeof(int32_t), stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);

    int32_t totalUnits = (dirA == ACL_SPARSE_DIRECTION_ROW) ? m : n;
    int32_t unitSize = (dirA == ACL_SPARSE_DIRECTION_ROW) ? n : m;
    NnzTilingData tiling{lda, (dirA == ACL_SPARSE_DIRECTION_ROW) ? 0 : 1, totalUnits, unitSize};
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) { return ACL_SPARSE_STATUS_EXECUTION_FAILED; }
    uint32_t unitsPerBlock = (dirA == ACL_SPARSE_DIRECTION_ROW) ? kNnzThreadsPerBlock : (kNnzThreadsPerBlock / 32u);
    uint32_t tiles = CeilDiv<uint32_t>(static_cast<uint32_t>(totalUnits), unitsPerBlock);
    uint32_t numBlocks = std::max<uint32_t>(1u, std::min(tiles, aivCoreNum));
    nnz_kernel_do(
        reinterpret_cast<GM_ADDR>(const_cast<float *>(A)),
        reinterpret_cast<GM_ADDR>(nnzPerRowColumn),
        reinterpret_cast<GM_ADDR>(devTotalPtr),
        tiling, numBlocks, stream);
    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        aclRet = aclrtMemcpyAsync(nnzTotalDevHostPtr, sizeof(int32_t), devTotalPtr, sizeof(int32_t),
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream);
        CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    }
    return lease.Finish();
}

static aclsparseStatus_t ValidateCnnzHandleAndDims(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA, int lda, uint64_t &physElemsOut)
{
    if (handle == nullptr) {
        OP_LOGE("aclsparseCnnz", "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    auto *h = ToInternalHandle(handle);
    if (h->signature != kAclSparseHandleSignature) {
        OP_LOGE("aclsparseCnnz", "invalid handle signature");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (h->pointerMode != ACL_SPARSE_POINTER_MODE_HOST &&
        h->pointerMode != ACL_SPARSE_POINTER_MODE_DEVICE) {
        OP_LOGE("aclsparseCnnz", "invalid pointerMode: %d", static_cast<int>(h->pointerMode));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (dirA != ACL_SPARSE_DIRECTION_ROW && dirA != ACL_SPARSE_DIRECTION_COLUMN) {
        OP_LOGE("aclsparseCnnz", "invalid dirA: %d", static_cast<int>(dirA));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m < 0 || n < 0 || lda < std::max(1, m)) {
        OP_LOGE("aclsparseCnnz", "invalid dims: m=%d n=%d lda=%d", m, n, lda);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t descrStatus = AclsparseValidateMatDescr("aclsparseCnnz", "descrA", descrA);
    if (descrStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return descrStatus;
    }
    int64_t logicalElems = static_cast<int64_t>(m) * static_cast<int64_t>(n);
    if (logicalElems > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        OP_LOGE("aclsparseCnnz", "m*n exceeds int32 max");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    physElemsOut = static_cast<uint64_t>(lda) * static_cast<uint64_t>(n);
    if (physElemsOut > std::numeric_limits<size_t>::max() / sizeof(aclsparseComplex64)) {
        OP_LOGE("aclsparseCnnz", "lda*n byte span overflow");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateCnnzPtrsAndMode(
    aclsparsePointerMode_t pointerMode, int m, int n, int32_t totalUnits,
    const aclsparseComplex64 *A, const int *nnzPerRowColumn, const int *nnzTotalDevHostPtr)
{
    if (m > 0 && n > 0 && A == nullptr) {
        OP_LOGE("aclsparseCnnz", "A is nullptr while m=%d n=%d", m, n);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (totalUnits > 0 && nnzPerRowColumn == nullptr) {
        OP_LOGE("aclsparseCnnz", "nnzPerRowColumn is nullptr while totalUnits=%d", totalUnits);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzTotalDevHostPtr == nullptr) {
        OP_LOGE("aclsparseCnnz", "nnzTotalDevHostPtr is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclrtPtrAttributes ptrAttr{};
    aclError attrRet = aclrtPointerGetAttributes(nnzTotalDevHostPtr, &ptrAttr);
    if (pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        if (attrRet == ACL_SUCCESS && ptrAttr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE) {
            OP_LOGE("aclsparseCnnz", "HOST pointer mode received device pointer for nnzTotalDevHostPtr");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (attrRet != ACL_SUCCESS ||
        (ptrAttr.location.type != ACL_MEM_LOCATION_TYPE_DEVICE &&
         ptrAttr.location.type != ACL_MEM_LOCATION_TYPE_MANAGED)) {
        OP_LOGE("aclsparseCnnz", "DEVICE pointer mode received non-device pointer for nnzTotalDevHostPtr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateCnnzOverlap(
    aclsparsePointerMode_t pointerMode, int m, int n, int32_t totalUnits,
    uint64_t physElems, const aclsparseComplex64 *A,
    const int *nnzPerRowColumn, const int *nnzTotalDevHostPtr)
{
    size_t aBytes = static_cast<size_t>(physElems) * sizeof(aclsparseComplex64);
    size_t outBytes = static_cast<size_t>(totalUnits) * sizeof(int32_t);
    bool nonEmpty = (m > 0 && n > 0);
    if (nonEmpty && totalUnits > 0 && RangesOverlap(A, aBytes, nnzPerRowColumn, outBytes)) {
        OP_LOGE("aclsparseCnnz", "A and nnzPerRowColumn overlap");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (pointerMode == ACL_SPARSE_POINTER_MODE_DEVICE) {
        if (nonEmpty && RangesOverlap(A, aBytes, nnzTotalDevHostPtr, sizeof(int32_t))) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (totalUnits > 0 && RangesOverlap(nnzPerRowColumn, outBytes, nnzTotalDevHostPtr, sizeof(int32_t))) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateCnnzParams(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64 *A, int lda, int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    uint64_t physElems = 0;
    aclsparseStatus_t st = ValidateCnnzHandleAndDims(handle, dirA, m, n, descrA, lda, physElems);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    auto *h = ToInternalHandle(handle);
    int32_t totalUnits = (dirA == ACL_SPARSE_DIRECTION_ROW) ? m : n;
    st = ValidateCnnzPtrsAndMode(h->pointerMode, m, n, totalUnits, A, nnzPerRowColumn, nnzTotalDevHostPtr);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ValidateCnnzOverlap(h->pointerMode, m, n, totalUnits, physElems, A, nnzPerRowColumn, nnzTotalDevHostPtr);
}

static aclsparseStatus_t LaunchEmptyCnnz(
    aclsparsePointerMode_t pointerMode, int32_t totalUnits,
    int *nnzPerRowColumn, int *nnzTotalDevHostPtr, aclrtStream stream)
{
    if (totalUnits > 0) {
        size_t outBytes = static_cast<size_t>(totalUnits) * sizeof(int32_t);
        aclError aclRet = aclrtMemsetAsync(nnzPerRowColumn, outBytes, 0, outBytes, stream);
        CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    }
    if (pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        if (totalUnits > 0) {
            aclError syncRet = aclrtSynchronizeStream(stream);
            CHECK_RET(syncRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
        }
        *nnzTotalDevHostPtr = 0;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    aclError aclRet = aclrtMemsetAsync(nnzTotalDevHostPtr, sizeof(int32_t), 0, sizeof(int32_t), stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    return ACL_SPARSE_STATUS_SUCCESS;
}

static void ResolveCnnzPlan(
    aclsparseDirection_t dirA, int m, int n, uint32_t aivCoreNum,
    size_t wsSize, bool useAtomicFallback, int32_t &modeOut, uint32_t &numBlocksOut)
{
    if (dirA == ACL_SPARSE_DIRECTION_ROW) {
        size_t neededSplitWs = 2816u + static_cast<size_t>(aivCoreNum) * static_cast<size_t>(m) * sizeof(int32_t);
        bool canSplit = !useAtomicFallback && m <= 4096 &&
                        static_cast<uint32_t>(m) < aivCoreNum * 32u && n >= 256 && wsSize >= neededSplitWs;
        modeOut = canSplit ? kCnnzModeRowSplit : kCnnzModeRowDirect;
        uint32_t tiles = canSplit
            ? CeilDiv<uint32_t>(static_cast<uint32_t>(n), 128u)
            : CeilDiv<uint32_t>(static_cast<uint32_t>(m), kCnnzThreadsPerBlock);
        numBlocksOut = std::max<uint32_t>(1u, std::min(aivCoreNum, tiles));
        return;
    }
    bool useColBlock = !useAtomicFallback && static_cast<uint32_t>(n) < aivCoreNum * 4u && m >= 256;
    modeOut = useColBlock ? kCnnzModeColBlock : kCnnzModeColWarp;
    uint32_t tiles = useColBlock
        ? static_cast<uint32_t>(n)
        : CeilDiv<uint32_t>(static_cast<uint32_t>(n), kCnnzMaxWarpsPerBlock);
    numBlocksOut = std::max<uint32_t>(1u, std::min(aivCoreNum, tiles));
}

static aclsparseStatus_t CopyBackCnnzHostTotal(
    int *nnzTotalDevHostPtr, const int *devTotalPtr, aclrtStream stream)
{
    aclError aclRet = aclrtMemcpyAsync(
        nnzTotalDevHostPtr, sizeof(int32_t), devTotalPtr, sizeof(int32_t),
        ACL_MEMCPY_DEVICE_TO_HOST, stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t LaunchCnnzKernel(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseComplex64 *A, int lda,
    int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    auto *h = ToInternalHandle(handle);
    aclrtStream stream = h->stream;
    int32_t totalUnits = (dirA == ACL_SPARSE_DIRECTION_ROW) ? m : n;
    if (m == 0 || n == 0) {
        return LaunchEmptyCnnz(h->pointerMode, totalUnits, nnzPerRowColumn, nnzTotalDevHostPtr, stream);
    }

    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    aivCoreNum = std::min(aivCoreNum, 64u);

    size_t wsSize = aclsparseGetEffectiveWorkspaceSize(h);
    CHECK_RET(h->pointerMode != ACL_SPARSE_POINTER_MODE_HOST || wsSize >= sizeof(int32_t),
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    WorkspaceLease lease;
    uint8_t *wsBase = wsSize >= 4096u || h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST
        ? static_cast<uint8_t *>(lease.Get(h)) : nullptr;
    CHECK_RET(wsBase != nullptr || (wsSize < 4096u && h->pointerMode != ACL_SPARSE_POINTER_MODE_HOST),
              return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    bool isHostPtr = (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST);
    int *devTotalPtr = nnzTotalDevHostPtr;
    if (isHostPtr) {
        CHECK_RET(wsBase != nullptr && wsSize >= sizeof(int32_t), return ACL_SPARSE_STATUS_EXECUTION_FAILED);
        devTotalPtr = reinterpret_cast<int *>(wsBase);
    }

    bool useAtomicFallback = !(wsBase != nullptr && wsSize >= 4096u);
    GM_ADDR kernelWs = useAtomicFallback ? nullptr : (wsBase + 256u);
    int32_t mode = kCnnzModeRowDirect;
    uint32_t numBlocks = 1;
    ResolveCnnzPlan(dirA, m, n, aivCoreNum, wsSize, useAtomicFallback, mode, numBlocks);

    if (useAtomicFallback) {
        lease.MarkSubmitted();
        aclError aclRet = aclrtMemsetAsync(devTotalPtr, sizeof(int32_t), 0, sizeof(int32_t), stream);
        CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    }

    lease.MarkSubmitted();
    CnnzTilingData tiling{m, n, lda, mode, static_cast<int32_t>(numBlocks), useAtomicFallback ? 1 : 0};
    cnnz_kernel_do(
        reinterpret_cast<GM_ADDR>(const_cast<aclsparseComplex64 *>(A)),
        reinterpret_cast<GM_ADDR>(nnzPerRowColumn), reinterpret_cast<GM_ADDR>(devTotalPtr),
        kernelWs, tiling, numBlocks, stream);

    if (isHostPtr) {
        const auto copied = CopyBackCnnzHostTotal(nnzTotalDevHostPtr, devTotalPtr, stream);
        if (copied == ACL_SPARSE_STATUS_SUCCESS) lease.MarkCompleted();
        return lease.Finish(copied);
    }
    return lease.Finish();
}

}  // namespace

extern "C" {

aclsparseStatus_t aclsparseSnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const float *A, int lda, int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    aclsparseStatus_t status = ValidateNnzParams(
        handle, dirA, m, n, descrA, A, lda, nnzPerRowColumn, nnzTotalDevHostPtr);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    return LaunchSnnzKernel(handle, dirA, m, n, A, lda, nnzPerRowColumn, nnzTotalDevHostPtr);
}

aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64 *A, int lda, int *nnzPerRowColumn, int *nnzTotalDevHostPtr)
{
    aclsparseStatus_t status = ValidateCnnzParams(
        handle, dirA, m, n, descrA, A, lda, nnzPerRowColumn, nnzTotalDevHostPtr);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    return LaunchCnnzKernel(handle, dirA, m, n, A, lda, nnzPerRowColumn, nnzTotalDevHostPtr);
}

}  // extern "C"
