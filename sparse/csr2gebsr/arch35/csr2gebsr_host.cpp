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
#include "aclsparse_host_utils.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_descr_internal.h"
#include "csr2gebsr.h"
#include "csr2gebsr_tiling_data.h"
#include "csr2gebsr_kernel.h"

namespace {

static inline int32_t ComputeColShift(int32_t colBlockDim)
{
    if (colBlockDim <= 0 || (colBlockDim & (colBlockDim - 1)) != 0) {
        return -1;
    }
    int32_t s = 0;
    int32_t v = colBlockDim;
    while (v > 1) {
        v >>= 1;
        s++;
    }
    return s;
}

static inline bool ComputeBlockDimsSafe(
    int m, int n, int rowBlockDim, int colBlockDim,
    int32_t &mbOut, int32_t &nbOut)
{
    constexpr int32_t dimLimit = std::numeric_limits<int32_t>::max() / 2;
    if (m < 0 || n < 0 || rowBlockDim <= 0 || colBlockDim <= 0 ||
        m > dimLimit || n > dimLimit || rowBlockDim > dimLimit || colBlockDim > dimLimit) {
        return false;
    }
    int64_t rbd = static_cast<int64_t>(rowBlockDim);
    int64_t cbd = static_cast<int64_t>(colBlockDim);
    if (rbd * cbd > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    if (static_cast<int64_t>(m) + 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    int64_t mb64 = (m == 0) ? 0 : ((static_cast<int64_t>(m) + rbd - 1) / rbd);
    int64_t nb64 = (n == 0) ? 0 : ((static_cast<int64_t>(n) + cbd - 1) / cbd);
    if (mb64 + 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        nb64 + 1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    mbOut = static_cast<int32_t>(mb64);
    nbOut = static_cast<int32_t>(nb64);
    return true;
}

static aclsparseStatus_t ValidateCommon(
    const char *apiName, aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n, const aclsparseMatDescr_t descrA,
    int rowBlockDim, int colBlockDim, int32_t &mb, int32_t &nb)
{
    if (handle == nullptr) {
        OP_LOGE(apiName, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    auto *h = Csr2gebsrToInternalHandle(handle);
    if (h->signature != kAclSparseHandleSignature) {
        OP_LOGE(apiName, "invalid handle signature");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (dir != ACL_SPARSE_DIRECTION_ROW && dir != ACL_SPARSE_DIRECTION_COLUMN) {
        OP_LOGE(apiName, "invalid dir: %d", static_cast<int>(dir));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!ComputeBlockDimsSafe(m, n, rowBlockDim, colBlockDim, mb, nb)) {
        OP_LOGE(apiName, "invalid dims or overflow: m=%d n=%d rb=%d cb=%d", m, n, rowBlockDim, colBlockDim);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return AclsparseValidateMatDescr(apiName, "descrA", descrA);
}

static aclsparseStatus_t GetCappedAivCores(uint32_t &aivCoreNumOut)
{
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    aivCoreNumOut = std::min(aivCoreNum, kCsr2gebsrMaxCores);
    return ACL_SPARSE_STATUS_SUCCESS;
}

static uint32_t GetFallbackCores(int32_t nb, uint32_t aivCoreNum)
{
    if (nb <= 0) {
        return 1;
    }
    size_t perCoreBytes = static_cast<size_t>(nb) * sizeof(int32_t);
    uint32_t cap = static_cast<uint32_t>(kCsr2gebsrMaxFallbackMarkerBytes / perCoreBytes);
    if (cap == 0) {
        cap = 1;
    }
    return std::max<uint32_t>(1u, std::min(aivCoreNum, cap));
}

static aclsparseStatus_t BufferSizeCommon(
    const char *apiName, aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n, const aclsparseMatDescr_t descrA, const int *csrRowPtrA,
    int rowBlockDim, int colBlockDim, size_t *pBufferSizeInBytes)
{
    int32_t mb = 0;
    int32_t nb = 0;
    aclsparseStatus_t st = ValidateCommon(apiName, handle, dir, m, n, descrA, rowBlockDim, colBlockDim, mb, nb);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (pBufferSizeInBytes == nullptr || (m > 0 && csrRowPtrA == nullptr)) {
        OP_LOGE(apiName, "pBufferSizeInBytes or required csrRowPtrA is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m == 0 || n == 0 || rowBlockDim <= kCsr2gebsrMaxMergeR) {
        *pBufferSizeInBytes = kCsr2gebsrSmallWsBytes;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) {
        aivCoreNum = 1;
    }
    aivCoreNum = std::min(aivCoreNum, kCsr2gebsrMaxCores);
    uint32_t cores = GetFallbackCores(nb, aivCoreNum);
    size_t markerBytes = static_cast<size_t>(cores) * static_cast<size_t>(nb) * sizeof(int32_t);
    if (markerBytes > std::numeric_limits<size_t>::max() - kCsr2gebsrSmallWsBytes) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *pBufferSizeInBytes = kCsr2gebsrSmallWsBytes + markerBytes;
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateConvertInputs(
    const char *apiName, aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n, const aclsparseMatDescr_t descrA, const int *csrRowPtrA,
    const aclsparseMatDescr_t descrC, const int *bsrRowPtrC,
    int rowBlockDim, int colBlockDim, int32_t &mb, int32_t &nb)
{
    aclsparseStatus_t st = ValidateCommon(apiName, handle, dir, m, n, descrA, rowBlockDim, colBlockDim, mb, nb);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    st = AclsparseValidateMatDescr(apiName, "descrC", descrC);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (csrRowPtrA == nullptr || bsrRowPtrC == nullptr) {
        OP_LOGE(apiName, "csrRowPtrA or bsrRowPtrC is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static void SelectConvertLaunch(
    int m, int32_t mb, int32_t nb, int rowBlockDim, int colBlockDim,
    uint32_t aivCoreNum, int32_t &pathMode, uint32_t &numBlocks)
{
    if (rowBlockDim == 1 && colBlockDim == 1) {
        pathMode = kCsr2gebsrPath1x1;
        numBlocks = std::min(aivCoreNum, std::max<uint32_t>(1u, CeilDiv<uint32_t>(static_cast<uint32_t>(m), 32u)));
        return;
    }
    if (rowBlockDim <= kCsr2gebsrMaxMergeR) {
        pathMode = kCsr2gebsrPathMerge;
        uint64_t estWork = static_cast<uint64_t>(mb) * static_cast<uint64_t>(rowBlockDim) *
                           static_cast<uint64_t>(colBlockDim);
        if (estWork >= 8192u) {
            numBlocks = aivCoreNum;
        } else {
            uint32_t denom = (rowBlockDim == 1) ? 32u : 4u;
            uint32_t tiles = CeilDiv<uint32_t>(static_cast<uint32_t>(mb), denom);
            numBlocks = std::min(aivCoreNum, std::max<uint32_t>(1u, tiles));
        }
        return;
    }
    pathMode = kCsr2gebsrPathFallback;
    numBlocks = std::max<uint32_t>(1u, std::min(GetFallbackCores(nb, aivCoreNum), static_cast<uint32_t>(mb)));
}

static aclsparseStatus_t ValidateEmptyCsr(
    const char *apiName, aclsparseHandle_t handle, const int *csrRowPtrA, int m, int32_t baseA)
{
    int32_t endpoints[2]{};
    auto stream = Csr2gebsrToInternalHandle(handle)->stream;
    aclError first = aclrtMemcpyAsync(endpoints, sizeof(int32_t), csrRowPtrA,
        sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclError last = aclrtMemcpyAsync(endpoints + 1, sizeof(int32_t), csrRowPtrA + m,
        sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclError sync = aclrtSynchronizeStream(stream);
    if (first != ACL_SUCCESS || last != ACL_SUCCESS || sync != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    if (endpoints[0] != baseA || endpoints[1] != baseA) {
        OP_LOGE(apiName, "null data pointer requires an empty CSR matrix");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ConvertCommon(
    const char *apiName, aclsparseHandle_t handle, aclsparseDirection_t dir,
    int m, int n, const aclsparseMatDescr_t descrA,
    const void *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseMatDescr_t descrC, void *bsrValC, int *bsrRowPtrC, int *bsrColIndC,
    int rowBlockDim, int colBlockDim, int32_t valSize, void *pBuffer)
{
    int32_t mb = 0;
    int32_t nb = 0;
    aclsparseStatus_t st = ValidateConvertInputs(
        apiName, handle, dir, m, n, descrA, csrRowPtrA, descrC, bsrRowPtrC, rowBlockDim, colBlockDim, mb, nb);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (m == 0 || n == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (pBuffer == nullptr) {
        OP_LOGE(apiName, "pBuffer is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (csrValA == nullptr || csrColIndA == nullptr || bsrValC == nullptr || bsrColIndC == nullptr) {
        return ValidateEmptyCsr(apiName, handle, csrRowPtrA, m, Csr2gebsrGetBase(descrA));
    }

    uint32_t aivCoreNum = 0;
    st = GetCappedAivCores(aivCoreNum);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    int32_t pathMode = kCsr2gebsrPathMerge;
    uint32_t numBlocks = 1;
    SelectConvertLaunch(m, mb, nb, rowBlockDim, colBlockDim, aivCoreNum, pathMode, numBlocks);

    Csr2gebsrConvertTilingData tiling{
        m, n, mb, nb, rowBlockDim, colBlockDim, ComputeColShift(colBlockDim),
        Csr2gebsrGetBase(descrA), Csr2gebsrGetBase(descrC),
        (dir == ACL_SPARSE_DIRECTION_ROW) ? 0 : 1, valSize, pathMode,
        static_cast<int32_t>(numBlocks), 0
    };
    auto *h = Csr2gebsrToInternalHandle(handle);
    return AclsparseLaunchChecked(apiName, h->stream, [&]() {
        csr2gebsr_convert_fast_kernel_do(
            reinterpret_cast<GM_ADDR>(const_cast<void *>(csrValA)),
            reinterpret_cast<GM_ADDR>(const_cast<int *>(csrRowPtrA)),
            reinterpret_cast<GM_ADDR>(const_cast<int *>(csrColIndA)),
            reinterpret_cast<GM_ADDR>(bsrRowPtrC), reinterpret_cast<GM_ADDR>(bsrColIndC),
            reinterpret_cast<GM_ADDR>(bsrValC), reinterpret_cast<GM_ADDR>(pBuffer),
            tiling, numBlocks, h->stream);
    });
}

static aclsparseStatus_t ValidateNnzPointerMode(
    aclsparsePointerMode_t pointerMode, const int *nnzTotalDevHostPtr)
{
    if (pointerMode != ACL_SPARSE_POINTER_MODE_HOST && pointerMode != ACL_SPARSE_POINTER_MODE_DEVICE) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzTotalDevHostPtr == nullptr) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    aclrtPtrAttributes ptrAttr{};
    bool ok = (aclrtPointerGetAttributes(nnzTotalDevHostPtr, &ptrAttr) == ACL_SUCCESS);
    if (pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        if (ok && ptrAttr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE) {
            OP_LOGE("aclsparseXcsr2gebsrNnz", "HOST pointer mode received device pointer");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    bool isDev = ok && (ptrAttr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE ||
                        ptrAttr.location.type == ACL_MEM_LOCATION_TYPE_MANAGED);
    if (!isDev) {
        OP_LOGE("aclsparseXcsr2gebsrNnz", "DEVICE pointer mode received non-device pointer");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static Csr2gebsrNnzTilingData BuildNnzTiling(
    int m, int n, int32_t mb, int32_t nb, int rowBlockDim, int colBlockDim,
    const aclsparseMatDescr_t descrA, const aclsparseMatDescr_t descrC,
    uint32_t aivCoreNum, uint32_t &numBlocksOut)
{
    int32_t pathMode = kCsr2gebsrPathMerge;
    int32_t blockRowsPerCore = mb;
    if (m == 0 || n == 0) {
        pathMode = kCsr2gebsrPathEmpty;
        uint32_t tiles = CeilDiv<uint32_t>(static_cast<uint32_t>(mb + 1), kCsr2gebsrThreadsPerBlock);
        numBlocksOut = std::min(aivCoreNum, std::max<uint32_t>(1u, tiles));
    } else if (rowBlockDim == 1 && colBlockDim == 1) {
        pathMode = kCsr2gebsrPath1x1;
        uint32_t tiles = CeilDiv<uint32_t>(static_cast<uint32_t>(m + 1), kCsr2gebsrThreadsPerBlock);
        numBlocksOut = std::min(aivCoreNum, std::max<uint32_t>(1u, tiles));
    } else if (rowBlockDim <= kCsr2gebsrMaxMergeR) {
        pathMode = kCsr2gebsrPathMerge;
        uint32_t byWork = CeilDiv<uint32_t>(static_cast<uint32_t>(m), 128u);
        uint32_t byRows = CeilDiv<uint32_t>(static_cast<uint32_t>(mb), (rowBlockDim == 1) ? 64u : 8u);
        numBlocksOut = std::min(aivCoreNum, std::max<uint32_t>(1u, std::min(byWork, byRows)));
        blockRowsPerCore = static_cast<int32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(mb), numBlocksOut));
    } else {
        pathMode = kCsr2gebsrPathFallback;
        numBlocksOut = std::max<uint32_t>(1u, std::min(GetFallbackCores(nb, aivCoreNum), static_cast<uint32_t>(mb)));
        blockRowsPerCore = static_cast<int32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(mb), numBlocksOut));
    }
    return Csr2gebsrNnzTilingData{
        m, n, mb, nb, rowBlockDim, colBlockDim, ComputeColShift(colBlockDim),
        Csr2gebsrGetBase(descrA), Csr2gebsrGetBase(descrC),
        pathMode, static_cast<int32_t>(numBlocksOut), blockRowsPerCore
    };
}

static aclsparseStatus_t CopyBackNnzHostTotal(
    int *nnzTotalDevHostPtr, const int *nnzbDevPtr, aclrtStream stream)
{
    aclError aclRet = aclrtMemcpyAsync(
        nnzTotalDevHostPtr, sizeof(int32_t), nnzbDevPtr, sizeof(int32_t),
        ACL_MEMCPY_DEVICE_TO_HOST, stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    return ACL_SPARSE_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

// Step 1: bufferSize
aclsparseStatus_t aclsparseScsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const float *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)csrValA; (void)csrColIndA;
    return BufferSizeCommon("aclsparseScsr2gebsr_bufferSize", handle, dir, m, n, descrA, csrRowPtrA,
                            rowBlockDim, colBlockDim, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseHcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const void *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)csrValA; (void)csrColIndA;
    return BufferSizeCommon("aclsparseHcsr2gebsr_bufferSize", handle, dir, m, n, descrA, csrRowPtrA,
                            rowBlockDim, colBlockDim, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseBhcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const void *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)csrValA; (void)csrColIndA;
    return BufferSizeCommon("aclsparseBhcsr2gebsr_bufferSize", handle, dir, m, n, descrA, csrRowPtrA,
                            rowBlockDim, colBlockDim, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseIcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)csrValA; (void)csrColIndA;
    return BufferSizeCommon("aclsparseIcsr2gebsr_bufferSize", handle, dir, m, n, descrA, csrRowPtrA,
                            rowBlockDim, colBlockDim, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64 *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, int rowBlockDim,
    int colBlockDim, size_t *pBufferSizeInBytes)
{
    (void)csrValA; (void)csrColIndA;
    return BufferSizeCommon("aclsparseCcsr2gebsr_bufferSize", handle, dir, m, n, descrA, csrRowPtrA,
                            rowBlockDim, colBlockDim, pBufferSizeInBytes);
}

// Step 2: Nnz
aclsparseStatus_t aclsparseXcsr2gebsrNnz(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseMatDescr_t descrC, int *bsrRowPtrC, int rowBlockDim,
    int colBlockDim, int *nnzTotalDevHostPtr, void *pBuffer)
{
    int32_t mb = 0;
    int32_t nb = 0;
    aclsparseStatus_t st = ValidateConvertInputs(
        "aclsparseXcsr2gebsrNnz", handle, dir, m, n, descrA, csrRowPtrA,
        descrC, bsrRowPtrC, rowBlockDim, colBlockDim, mb, nb);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (pBuffer == nullptr) {
        OP_LOGE("aclsparseXcsr2gebsrNnz", "pBuffer is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    auto *h = Csr2gebsrToInternalHandle(handle);
    st = ValidateNnzPointerMode(h->pointerMode, nnzTotalDevHostPtr);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    uint32_t aivCoreNum = 0;
    st = GetCappedAivCores(aivCoreNum);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    uint32_t numBlocks = 1;
    Csr2gebsrNnzTilingData tiling = BuildNnzTiling(
        m, n, mb, nb, rowBlockDim, colBlockDim, descrA, descrC, aivCoreNum, numBlocks);

    bool isHostPtr = (nnzTotalDevHostPtr != nullptr && h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST);
    int *nnzbDevPtr = (nnzTotalDevHostPtr == nullptr)
        ? nullptr
        : (isHostPtr ? static_cast<int *>(pBuffer) : nnzTotalDevHostPtr);

    st = AclsparseLaunchChecked("aclsparseXcsr2gebsrNnz", h->stream, [&]() {
        csr2gebsr_nnz_fused_kernel_do(
            reinterpret_cast<GM_ADDR>(const_cast<int *>(csrRowPtrA)),
            reinterpret_cast<GM_ADDR>(const_cast<int *>(csrColIndA)),
            reinterpret_cast<GM_ADDR>(bsrRowPtrC), reinterpret_cast<GM_ADDR>(nnzbDevPtr),
            reinterpret_cast<GM_ADDR>(pBuffer), tiling, numBlocks, h->stream);
    });
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    if (isHostPtr) {
        return CopyBackNnzHostTotal(nnzTotalDevHostPtr, nnzbDevPtr, h->stream);
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

// Step 3: Convert
aclsparseStatus_t aclsparseScsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const float *csrValA, const int *csrRowPtrA,
    const int *csrColIndA, const aclsparseMatDescr_t descrC, float *bsrValC,
    int *bsrRowPtrC, int *bsrColIndC, int rowBlockDim, int colBlockDim, void *pBuffer)
{
    return ConvertCommon("aclsparseScsr2gebsr", handle, dir, m, n, descrA,
                         csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC,
                         rowBlockDim, colBlockDim, static_cast<int32_t>(sizeof(float)), pBuffer);
}

aclsparseStatus_t aclsparseHcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const void *csrValA, const int *csrRowPtrA,
    const int *csrColIndA, const aclsparseMatDescr_t descrC, void *bsrValC,
    int *bsrRowPtrC, int *bsrColIndC, int rowBlockDim, int colBlockDim, void *pBuffer)
{
    return ConvertCommon("aclsparseHcsr2gebsr", handle, dir, m, n, descrA,
                         csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC,
                         rowBlockDim, colBlockDim, static_cast<int32_t>(sizeof(uint16_t)), pBuffer);
}

aclsparseStatus_t aclsparseBhcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const void *csrValA, const int *csrRowPtrA,
    const int *csrColIndA, const aclsparseMatDescr_t descrC, void *bsrValC,
    int *bsrRowPtrC, int *bsrColIndC, int rowBlockDim, int colBlockDim, void *pBuffer)
{
    return ConvertCommon("aclsparseBhcsr2gebsr", handle, dir, m, n, descrA,
                         csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC,
                         rowBlockDim, colBlockDim, static_cast<int32_t>(sizeof(uint16_t)), pBuffer);
}

aclsparseStatus_t aclsparseIcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int *csrValA, const int *csrRowPtrA,
    const int *csrColIndA, const aclsparseMatDescr_t descrC, int *bsrValC,
    int *bsrRowPtrC, int *bsrColIndC, int rowBlockDim, int colBlockDim, void *pBuffer)
{
    return ConvertCommon("aclsparseIcsr2gebsr", handle, dir, m, n, descrA,
                         csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC,
                         rowBlockDim, colBlockDim, static_cast<int32_t>(sizeof(int32_t)), pBuffer);
}

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64 *csrValA,
    const int *csrRowPtrA, const int *csrColIndA, const aclsparseMatDescr_t descrC,
    aclsparseComplex64 *bsrValC, int *bsrRowPtrC, int *bsrColIndC,
    int rowBlockDim, int colBlockDim, void *pBuffer)
{
    return ConvertCommon("aclsparseCcsr2gebsr", handle, dir, m, n, descrA,
                         csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC,
                         rowBlockDim, colBlockDim, static_cast<int32_t>(sizeof(aclsparseComplex64)), pBuffer);
}

}  // extern "C"
