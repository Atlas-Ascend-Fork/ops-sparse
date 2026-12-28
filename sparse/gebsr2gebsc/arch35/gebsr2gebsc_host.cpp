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

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "gebsr2gebsc_tiling_data.h"
#include "gebsr2gebsc_kernel.h"

namespace {

inline struct aclsparseContext *ToInternalHandle(aclsparseHandle_t handle)
{
    return reinterpret_cast<struct aclsparseContext *>(handle);
}

inline int32_t ToIndexBaseValue(aclsparseIndexBase_t idxBase)
{
    return (idxBase == ACL_SPARSE_INDEX_BASE_ONE) ? 1 : 0;
}

inline size_t AlignUp256(size_t v)
{
    return (v + 255u) & ~static_cast<size_t>(255u);
}

static uint32_t GetValSize(aclDataType valType)
{
    switch (valType) {
        case ACL_INT8:
            return sizeof(int8_t);
        case ACL_FLOAT16:
        case ACL_BF16:
            return sizeof(uint16_t);
        case ACL_FLOAT:
        case ACL_INT32:
            return sizeof(uint32_t);
        case ACL_COMPLEX64:
            return sizeof(aclsparseComplex64);
        default:
            return 0;
    }
}

static int32_t DetermineCopyMode(int32_t rA, int32_t cA, int32_t rC, int32_t cC)
{
    if (rC == rA && cC == cA) {
        return kGebsr2GebscBlockDirectCopy;
    }
    if (rC == cA && cC == rA) {
        return kGebsr2GebscBlockTranspose;
    }
    return -1;
}

static uint32_t ComputeNumBlocks(int32_t nnzb, int32_t nb, uint32_t aivCoreNum)
{
    if (aivCoreNum == 0) {
        aivCoreNum = 1;
    }
    aivCoreNum = std::min(aivCoreNum, kGebsr2GebscMaxCores);
    if (nnzb <= 0) {
        return 1;
    }
    uint32_t neededByNnzb = CeilDiv<uint32_t>(static_cast<uint32_t>(nnzb), 1024u);
    uint32_t neededByNb = CeilDiv<uint32_t>(static_cast<uint32_t>(std::max(1, nb)), 1024u);
    return std::max<uint32_t>(1u, std::min(aivCoreNum, std::max(neededByNnzb, neededByNb)));
}

static void ComputeRadixPlan(int32_t nb, int32_t &radixBits, int32_t &numPasses)
{
    radixBits = 8;
    if (nb <= 256) {
        numPasses = 1;
    } else if (nb <= 65536) {
        numPasses = 2;
    } else if (nb <= 16777216) {
        numPasses = 3;
    } else {
        numPasses = 4;
    }
}

static bool ComputeLayout(
    int32_t nnzb, uint32_t numBlocks,
    Gebsr2GebscFusedTilingData &tiling, size_t &totalBytesOut)
{
    if (nnzb <= 0) {
        totalBytesOut = 256u;
        return true;
    }
    uint64_t arrBytes64 = static_cast<uint64_t>(nnzb) * sizeof(int32_t);
    if (arrBytes64 > std::numeric_limits<size_t>::max() / 8u) {
        return false;
    }
    size_t arrAligned = AlignUp256(static_cast<size_t>(arrBytes64));
    size_t histBytes = AlignUp256(static_cast<size_t>(numBlocks) * kGebsr2GebscMaxRadixBins * sizeof(int32_t)) * 8u;
    size_t warpOffBytes = AlignUp256(static_cast<size_t>(numBlocks) * kGebsr2GebscWarpsPerBlock *
                                     kGebsr2GebscMaxRadixBins * sizeof(int32_t));

    size_t off = 0;
    tiling.offKeyA = static_cast<int64_t>(off); off += arrAligned;
    tiling.offKeyB = static_cast<int64_t>(off); off += arrAligned;
    tiling.offValA = static_cast<int64_t>(off); off += arrAligned;
    tiling.offValB = static_cast<int64_t>(off); off += arrAligned;
    tiling.offRowArr = static_cast<int64_t>(off); off += arrAligned;
    tiling.offBlockHist = static_cast<int64_t>(off); off += histBytes;
    tiling.offWarpOff = static_cast<int64_t>(off); off += warpOffBytes;

    totalBytesOut = off;
    return true;
}

static aclsparseStatus_t ValidateDimsAndOverflow(
    const char *apiName, aclsparseHandle_t handle,
    int mb, int nb, int nnzb, int rowBlockDim, int colBlockDim, uint32_t valSize)
{
    if (handle == nullptr) {
        OP_LOGE(apiName, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    auto *h = ToInternalHandle(handle);
    if (h->signature != kAclSparseHandleSignature) {
        OP_LOGE(apiName, "invalid handle signature");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (mb < 0 || nb < 0 || nnzb < 0 || rowBlockDim <= 0 || colBlockDim <= 0) {
        OP_LOGE(apiName, "invalid dims: mb=%d nb=%d nnzb=%d R=%d C=%d", mb, nb, nnzb, rowBlockDim, colBlockDim);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (static_cast<int64_t>(mb) + 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(nb) + 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        OP_LOGE(apiName, "mb+1 or nb+1 exceeds int32 max");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if ((mb == 0 || nb == 0) && nnzb > 0) {
        OP_LOGE(apiName, "nnzb=%d > 0 while mb=%d nb=%d", nnzb, mb, nb);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    int64_t blockElems = static_cast<int64_t>(rowBlockDim) * static_cast<int64_t>(colBlockDim);
    if (blockElems > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        OP_LOGE(apiName, "rowBlockDim * colBlockDim overflows int32");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    uint64_t totalValElems = static_cast<uint64_t>(nnzb) * static_cast<uint64_t>(blockElems);
    if (valSize > 0 && totalValElems > std::numeric_limits<size_t>::max() / valSize) {
        OP_LOGE(apiName, "nnzb * R * C * valSize overflows size_t");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ComputeBufferSizeCommon(
    const char *apiName, int nb, int nnzb, size_t *pBufferSizeInBytes)
{
    if (pBufferSizeInBytes == nullptr) {
        OP_LOGE(apiName, "pBufferSizeInBytes is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    uint32_t aivCoreNum = GetAivCoreCount();
    uint32_t numBlocks = ComputeNumBlocks(nnzb, nb, aivCoreNum);
    Gebsr2GebscFusedTilingData dummy{};
    size_t bytes = 0;
    if (!ComputeLayout(nnzb, numBlocks, dummy, bytes)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *pBufferSizeInBytes = bytes;
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateExecuteEnumsAndMode(
    const char *apiName, int rowBlockDimA, int colBlockDimA, int rowBlockDimC, int colBlockDimC,
    aclsparseAction_t copyValues, aclsparseIndexBase_t idxBase, aclsparseDirection_t dirA,
    int32_t &copyModeOut)
{
    if (rowBlockDimC <= 0 || colBlockDimC <= 0) {
        OP_LOGE(apiName, "invalid output block dims: rC=%d cC=%d", rowBlockDimC, colBlockDimC);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    copyModeOut = DetermineCopyMode(rowBlockDimA, colBlockDimA, rowBlockDimC, colBlockDimC);
    if (copyModeOut < 0) {
        OP_LOGE(apiName, "incompatible block dims (%dx%d -> %dx%d)",
                rowBlockDimA, colBlockDimA, rowBlockDimC, colBlockDimC);
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (copyValues != ACL_SPARSE_ACTION_SYMBOLIC && copyValues != ACL_SPARSE_ACTION_NUMERIC) {
        OP_LOGE(apiName, "invalid copyValues: %d", static_cast<int>(copyValues));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (idxBase != ACL_SPARSE_INDEX_BASE_ZERO && idxBase != ACL_SPARSE_INDEX_BASE_ONE) {
        OP_LOGE(apiName, "invalid idxBase: %d", static_cast<int>(idxBase));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (dirA != ACL_SPARSE_DIRECTION_ROW && dirA != ACL_SPARSE_DIRECTION_COLUMN) {
        OP_LOGE(apiName, "invalid dirA: %d", static_cast<int>(dirA));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateExecutePointers(
    const char *apiName, int nnzb, aclsparseAction_t copyValues,
    const void *bsrValA, const int *bsrRowPtrA, const int *bsrColIndA,
    const void *bscVal, const int *bscColPtr, const int *bscRowInd, const void *pBuffer)
{
    if (bsrRowPtrA == nullptr || bscColPtr == nullptr) {
        OP_LOGE(apiName, "bsrRowPtrA or bscColPtr is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzb <= 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (bsrColIndA == nullptr || bscRowInd == nullptr || pBuffer == nullptr) {
        OP_LOGE(apiName, "bsrColIndA, bscRowInd, or pBuffer is nullptr while nnzb=%d", nnzb);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (copyValues == ACL_SPARSE_ACTION_NUMERIC && (bsrValA == nullptr || bscVal == nullptr)) {
        OP_LOGE(apiName, "bsrValA or bscVal is nullptr in NUMERIC mode while nnzb=%d", nnzb);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static bool InitFusedTiling(
    int mb, int nb, int nnzb, int rowBlockDimA, int colBlockDimA,
    int rowBlockDimC, int colBlockDimC, int32_t copyMode,
    aclsparseAction_t copyValues, aclsparseIndexBase_t idxBase,
    aclsparseDirection_t dirA, uint32_t valSize, uint32_t numBlocks,
    Gebsr2GebscFusedTilingData &tiling)
{
    size_t requiredBytes = 0;
    if (!ComputeLayout(nnzb, numBlocks, tiling, requiredBytes)) {
        return false;
    }
    uint32_t totalWarps = numBlocks * kGebsr2GebscWarpsPerBlock;
    tiling.mb = mb;
    tiling.nb = nb;
    tiling.nnzb = nnzb;
    tiling.idxBase = ToIndexBaseValue(idxBase);
    tiling.copyValues = (copyValues == ACL_SPARSE_ACTION_NUMERIC) ? kGebsr2GebscNumeric : kGebsr2GebscSymbolic;
    tiling.valSize = static_cast<int32_t>(valSize);
    tiling.rowBlockDimA = rowBlockDimA;
    tiling.colBlockDimA = colBlockDimA;
    tiling.rowBlockDimC = rowBlockDimC;
    tiling.colBlockDimC = colBlockDimC;
    tiling.copyMode = copyMode;
    tiling.dirA = (dirA == ACL_SPARSE_DIRECTION_ROW) ? kGebsr2GebscDirRow : kGebsr2GebscDirColumn;
    ComputeRadixPlan(nb, tiling.radixBits, tiling.numPasses);
    tiling.numBlocks = static_cast<int32_t>(numBlocks);
    tiling.totalWarps = static_cast<int32_t>(totalWarps);
    tiling.warpChunk = static_cast<int32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(nnzb), totalWarps));
    return true;
}

static aclsparseStatus_t LaunchEmptyGebsr2Gebsc(
    int nb, aclsparseIndexBase_t idxBase, int *bscColPtr, uint32_t aivCoreNum, aclrtStream stream)
{
    uint32_t tiles = CeilDiv<uint32_t>(static_cast<uint32_t>(nb + 1), kGebsr2GebscThreadsPerBlock);
    uint32_t emptyBlocks = std::min(aivCoreNum, std::max<uint32_t>(1u, tiles));
    return AclsparseLaunchChecked("aclsparseGebsr2gebsc", stream, [&]() {
        gebsr2gebsc_empty_kernel_do(
            reinterpret_cast<GM_ADDR>(bscColPtr), nb, ToIndexBaseValue(idxBase), emptyBlocks, stream);
    });
}

static aclsparseStatus_t ExecuteCommon(
    const char *apiName, aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const void *bsrValA, const int *bsrRowPtrA, const int *bsrColIndA,
    int rowBlockDimA, int colBlockDimA, void *bscVal, int *bscColPtr, int *bscRowInd,
    int rowBlockDimC, int colBlockDimC, aclsparseAction_t copyValues,
    aclsparseIndexBase_t idxBase, aclsparseDirection_t dirA, uint32_t valSize, void *pBuffer)
{
    aclsparseStatus_t st = ValidateDimsAndOverflow(
        apiName, handle, mb, nb, nnzb, rowBlockDimA, colBlockDimA, valSize);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    int32_t copyMode = 0;
    st = ValidateExecuteEnumsAndMode(
        apiName, rowBlockDimA, colBlockDimA, rowBlockDimC, colBlockDimC,
        copyValues, idxBase, dirA, copyMode);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    st = ValidateExecutePointers(
        apiName, nnzb, copyValues, bsrValA, bsrRowPtrA, bsrColIndA,
        bscVal, bscColPtr, bscRowInd, pBuffer);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    auto *h = ToInternalHandle(handle);
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    if (nnzb == 0) {
        return LaunchEmptyGebsr2Gebsc(nb, idxBase, bscColPtr, aivCoreNum, h->stream);
    }

    uint32_t numBlocks = ComputeNumBlocks(nnzb, nb, aivCoreNum);
    Gebsr2GebscFusedTilingData tiling{};
    if (!InitFusedTiling(mb, nb, nnzb, rowBlockDimA, colBlockDimA, rowBlockDimC, colBlockDimC,
                         copyMode, copyValues, idxBase, dirA, valSize, numBlocks, tiling)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return AclsparseLaunchChecked(apiName, h->stream, [&]() {
        gebsr2gebsc_fused_kernel_do(
            reinterpret_cast<GM_ADDR>(const_cast<int *>(bsrRowPtrA)),
            reinterpret_cast<GM_ADDR>(const_cast<int *>(bsrColIndA)),
            reinterpret_cast<GM_ADDR>(const_cast<void *>(bsrValA)),
            reinterpret_cast<GM_ADDR>(bscColPtr), reinterpret_cast<GM_ADDR>(bscRowInd),
            reinterpret_cast<GM_ADDR>(bscVal), reinterpret_cast<GM_ADDR>(pBuffer),
            tiling, numBlocks, h->stream);
    });
}

}  // namespace

extern "C" {

// Generic API
aclsparseStatus_t aclsparseGebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const void *bsrValA, const int *bsrRowPtrA, const int *bsrColIndA,
    int rowBlockDimA, int colBlockDimA, aclsparseDirection_t dirA,
    aclDataType valType, size_t *pBufferSizeInBytes)
{
    (void)bsrValA; (void)bsrRowPtrA; (void)bsrColIndA;
    uint32_t valSize = GetValSize(valType);
    if (valSize == 0) {
        OP_LOGE("aclsparseGebsr2gebsc_bufferSize", "unsupported valType: %d", static_cast<int>(valType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (dirA != ACL_SPARSE_DIRECTION_ROW && dirA != ACL_SPARSE_DIRECTION_COLUMN) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t st = ValidateDimsAndOverflow(
        "aclsparseGebsr2gebsc_bufferSize", handle, mb, nb, nnzb, rowBlockDimA, colBlockDimA, valSize);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ComputeBufferSizeCommon("aclsparseGebsr2gebsc_bufferSize", nb, nnzb, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseGebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb, const void *bsrValA,
    const int *bsrRowPtrA, const int *bsrColIndA, int rowBlockDimA, int colBlockDimA,
    void *bscVal, int *bscColPtr, int *bscRowInd, int rowBlockDimC, int colBlockDimC,
    aclsparseAction_t copyValues, aclsparseIndexBase_t idxBase,
    aclsparseDirection_t dirA, aclDataType valType, void *pBuffer)
{
    uint32_t valSize = GetValSize(valType);
    if (valSize == 0) {
        OP_LOGE("aclsparseGebsr2gebsc", "unsupported valType: %d", static_cast<int>(valType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ExecuteCommon("aclsparseGebsr2gebsc", handle, mb, nb, nnzb,
                         bsrValA, bsrRowPtrA, bsrColIndA, rowBlockDimA, colBlockDimA,
                         bscVal, bscColPtr, bscRowInd, rowBlockDimC, colBlockDimC,
                         copyValues, idxBase, dirA, valSize, pBuffer);
}

// Complex64 API (output parameter order: bscVal, bscRowInd, bscColPtr)
aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64 *bsrVal, const int *bsrRowPtr, const int *bsrColInd,
    int rowBlockDim, int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)bsrVal; (void)bsrRowPtr; (void)bsrColInd;
    aclsparseStatus_t st = ValidateDimsAndOverflow(
        "aclsparseCgebsr2gebsc_bufferSize", handle, mb, nb, nnzb, rowBlockDim, colBlockDim,
        static_cast<uint32_t>(sizeof(aclsparseComplex64)));
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ComputeBufferSizeCommon("aclsparseCgebsr2gebsc_bufferSize", nb, nnzb, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64 *bsrVal, const int *bsrRowPtr, const int *bsrColInd,
    int rowBlockDim, int colBlockDim, aclsparseComplex64 *bscVal, int *bscRowInd, int *bscColPtr,
    aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx, void *pBuffer)
{
    return ExecuteCommon("aclsparseCgebsr2gebsc", handle, mb, nb, nnzb,
                         bsrVal, bsrRowPtr, bsrColInd, rowBlockDim, colBlockDim,
                         bscVal, bscColPtr, bscRowInd, rowBlockDim, colBlockDim,
                         copyValues, baseIdx, ACL_SPARSE_DIRECTION_ROW,
                         static_cast<uint32_t>(sizeof(aclsparseComplex64)), pBuffer);
}

}  // extern "C"
