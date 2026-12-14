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
 * \file cgpsv_interleaved_batch_host.cpp
 * \brief aclsparseCgpsvInterleavedBatch / bufferSizeExt Host-side implementation (SIMT, QR/Givens).
 *
 * QR/Givens rotation solver: workspace required for the five complex64 R diagonals.
 * ds/dl/d/du/dw are read-only (not modified). x holds RHS on entry, solution on exit.
 */

#include <algorithm>
#include <cstdint>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "cgpsv_interleaved_batch_kernel.h"

namespace {

constexpr uint32_t kWorkspaceAlignment = 128u;
constexpr int64_t kAlignElements = kWorkspaceAlignment / static_cast<int64_t>(sizeof(aclsparseComplex64));
// R factor: five complex64 diagonals per (row, batch).
constexpr int64_t kWorkspaceBytesPerElement = 5 * static_cast<int64_t>(sizeof(aclsparseComplex64));
// Workspace ceiling of one launch (104 MiB, below the 112 MiB workspace acceptance bound).
// A larger batchCount is solved by several sequential launches, so the R factor of a
// launch stays below the L2 size unless a single batch alone needs more. A larger
// ceiling keeps more batches, i.e. more threads, active per launch for long systems.
constexpr int64_t kMaxTileBytes = static_cast<int64_t>(104) << 20;

constexpr const char *kSolveTag = "aclsparseCgpsvInterleavedBatch";
constexpr const char *kQueryTag = "aclsparseCgpsvInterleavedBatch_bufferSizeExt";

aclsparseStatus_t ValidateCgpsvCoreParams(const char *tag, int algo, int m, int batchCount)
{
    if (algo != 0) {
        OP_LOGE(tag, "algo=%d is not supported, only algo=0 (QR/Givens) is implemented", algo);
        return (algo < 0 || algo > 2) ? ACL_SPARSE_STATUS_INVALID_VALUE : ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (m < 1) {
        OP_LOGE(tag, "invalid m=%d, expected m >= 1", m);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (batchCount < 1) {
        OP_LOGE(tag, "invalid batchCount=%d, expected >= 1", batchCount);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateCgpsvInterleavedBatchParams(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *ds, const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
    const aclsparseComplex64 *du, const aclsparseComplex64 *dw, const aclsparseComplex64 *x,
    int batchCount, void *pBuffer)
{
    if (handle == nullptr) {
        OP_LOGE(kSolveTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }

    aclsparseStatus_t st = ValidateCgpsvCoreParams(kSolveTag, algo, m, batchCount);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    if (ds == nullptr || dl == nullptr || d == nullptr ||
        du == nullptr || dw == nullptr || x == nullptr) {
        OP_LOGE(kSolveTag, "null pointer: ds=%p, dl=%p, d=%p, du=%p, dw=%p, x=%p",
                static_cast<const void *>(ds),
                static_cast<const void *>(dl),
                static_cast<const void *>(d),
                static_cast<const void *>(du),
                static_cast<const void *>(dw),
                static_cast<const void *>(x));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    if (m > 1) {
        if (pBuffer == nullptr) {
            OP_LOGE(kSolveTag, "pBuffer is nullptr but workspace is required for m=%d", m);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (reinterpret_cast<uintptr_t>(pBuffer) % kWorkspaceAlignment != 0) {
            OP_LOGE(kSolveTag, "pBuffer %p not %u-byte aligned", pBuffer, kWorkspaceAlignment);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// Workspace layout of one launch: five R bands, each holding wsStride complex64.
struct CgpsvWorkspacePlan {
    size_t bytes;            // 0 when m == 1
    int64_t wsStride;        // complex64 elements per R band
    int64_t batchesPerTile;  // batches solved by one launch
    int64_t numTiles;
};

aclsparseStatus_t ComputeWorkspacePlan(int m, int batchCount, CgpsvWorkspacePlan &plan)
{
    plan = CgpsvWorkspacePlan{0, 0, batchCount, 1};
    if (m <= 1) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }

    // One launch solves `batchesPerTile` batches. Each of its five R bands holds
    // m * batchesPerTile elements rounded up to a multiple of 16 (128 bytes), so the launch
    // stays within the ceiling exactly when m * batchesPerTile does not exceed the largest
    // multiple of 16 that fits in kMaxTileElements.
    constexpr int64_t kMaxTileElements = kMaxTileBytes / kWorkspaceBytesPerElement;
    constexpr int64_t kMaxUsedElements = kMaxTileElements / kAlignElements * kAlignElements;
    int64_t batchesPerTile = 1;
    if (m > 1) {
        batchesPerTile = std::min<int64_t>(std::max<int64_t>(kMaxUsedElements / m, 1), batchCount);
    }

    int64_t usedElements = 0;
    int64_t paddedElements = 0;
    int64_t tileBytes = 0;
    if (__builtin_mul_overflow(m, batchesPerTile, &usedElements) ||
        __builtin_add_overflow(usedElements, kAlignElements - 1, &paddedElements) ||
        __builtin_mul_overflow(paddedElements / kAlignElements, kAlignElements * kWorkspaceBytesPerElement,
                              &tileBytes) ||
        tileBytes < 0) {
        OP_LOGE("ComputeWorkspacePlan", "workspace size overflow for m=%d, batchCount=%d", m, batchCount);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    plan.bytes = static_cast<size_t>(tileBytes);
    plan.wsStride = paddedElements / kAlignElements * kAlignElements;

    plan.batchesPerTile = batchesPerTile;
    plan.numTiles = (static_cast<int64_t>(batchCount) + batchesPerTile - 1) / batchesPerTile;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t LaunchCgpsvInterleavedBatchKernel(
    aclsparseHandle_t handle, int m, int batchCount,
    aclsparseComplex64 *ds, aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *dw, aclsparseComplex64 *x,
    void *pBuffer, const CgpsvWorkspacePlan &plan, aclrtStream stream)
{
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0u) {
        OP_LOGE(kSolveTag, "GetAivCoreCount failed");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }

    OP_LOGI(kSolveTag, "launch: m=%d, batchCount=%d, tiles=%lld, wsBytes=%zu, aivCoreNum=%u",
            m, batchCount, static_cast<long long>(plan.numTiles), plan.bytes, aivCoreNum);

    // 下发前 aclrtGetLastError 清除，使 Peek 只归因本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    for (int64_t tile = 0; tile < plan.numTiles; ++tile) {
        const int64_t batchBase = tile * plan.batchesPerTile;
        const int32_t tileBatches = static_cast<int32_t>(std::min<int64_t>(plan.batchesPerTile, batchCount - batchBase));
        const uint32_t numBlocks = std::min(
            (static_cast<uint32_t>(tileBatches) + kCgpsvBatchPerBlock - 1u) / kCgpsvBatchPerBlock,
            aivCoreNum);
        CgpsvInterleavedBatchTilingData tiling{};
        tiling.m = m;
        tiling.batchCount = tileBatches;
        tiling.rowStride = batchCount;
        tiling.batchBase = static_cast<int32_t>(batchBase);
        tiling.wsStride = plan.wsStride;

        cgpsv_interleaved_batch_kernel_do(
            reinterpret_cast<GM_ADDR>(ds),
            reinterpret_cast<GM_ADDR>(dl),
            reinterpret_cast<GM_ADDR>(d),
            reinterpret_cast<GM_ADDR>(du),
            reinterpret_cast<GM_ADDR>(dw),
            reinterpret_cast<GM_ADDR>(x),
            reinterpret_cast<GM_ADDR>(pBuffer),
            tiling,
            numBlocks,
            stream);

        // 下发失败立即返回，不再继续下发后续分块；异步执行错误由调用方同步流后观察。
        const aclError enqueueStatus = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (enqueueStatus != ACL_SUCCESS) {
            OP_LOGE(kSolveTag, "kernel enqueue failed: %d", static_cast<int>(enqueueStatus));
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

} // namespace

extern "C" {

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo, int m,
    aclsparseComplex64 *ds, aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *dw, aclsparseComplex64 *x,
    int batchCount, void *pBuffer)
{
    aclsparseStatus_t st = ValidateCgpsvInterleavedBatchParams(
        handle, algo, m, ds, dl, d, du, dw, x, batchCount, pBuffer);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    aclrtStream stream = nullptr;
    st = aclsparseGetStream(handle, &stream);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    CgpsvWorkspacePlan plan{};
    st = ComputeWorkspacePlan(m, batchCount, plan);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    return LaunchCgpsvInterleavedBatchKernel(
        handle, m, batchCount, ds, dl, d, du, dw, x, pBuffer, plan, stream);
}

aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo, int m,
    const aclsparseComplex64 *ds, const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    const aclsparseComplex64 *dw, const aclsparseComplex64 *x,
    int batchCount, size_t *pBufferSizeInBytes)
{
    if (handle == nullptr) {
        OP_LOGE(kQueryTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    // The query never launches, but it still rejects a handle the library did not create.
    aclrtStream stream = nullptr;
    aclsparseStatus_t st = aclsparseGetStream(handle, &stream);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    if (pBufferSizeInBytes == nullptr) {
        OP_LOGE(kQueryTag, "pBufferSizeInBytes is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    st = ValidateCgpsvCoreParams(kQueryTag, algo, m, batchCount);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    CgpsvWorkspacePlan plan{};
    st = ComputeWorkspacePlan(m, batchCount, plan);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    *pBufferSizeInBytes = plan.bytes;

    return ACL_SPARSE_STATUS_SUCCESS;
}

} // extern "C"
