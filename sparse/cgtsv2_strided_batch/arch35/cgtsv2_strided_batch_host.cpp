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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "aclsparse_host_utils.h"
#include "cgtsv2_strided_batch_kernel.h"

namespace {
constexpr size_t WORKSPACE_ALIGNMENT = 128;
constexpr size_t MAX_UB_SCRATCH_BYTES = 128 * 1024;
constexpr size_t UB_RESERVE_BYTES = 64 * 1024;
constexpr size_t TARGET_WORKSPACE_BYTES = 16 * 1024 * 1024;
constexpr char OP_NAME[] = "aclsparseCgtsv2StridedBatch";
constexpr char WORKSPACE_QUERY_NAME[] = "aclsparseCgtsv2StridedBatch_bufferSizeExt";

static_assert(sizeof(aclsparseComplex64) == 8, "complex64 size");
static_assert(offsetof(aclsparseComplex64, real) == 0, "complex64 real offset");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "complex64 imaginary offset");

bool SpanIsRepresentable(const void* data, size_t bytes, size_t alignment)
{
    const auto start = reinterpret_cast<uintptr_t>(data);
    return data != nullptr && alignment != 0 && start % alignment == 0 &&
        bytes <= std::numeric_limits<uintptr_t>::max() - start;
}

bool Overlaps(const void* first, size_t firstBytes, const void* second, size_t secondBytes)
{
    const auto a = reinterpret_cast<uintptr_t>(first);
    const auto b = reinterpret_cast<uintptr_t>(second);
    return a < b + secondBytes && b < a + firstBytes;
}

bool TryBuildSegmentTiling(
    int m,
    int batchCount,
    uint32_t cores,
    uint64_t ubSize,
    Cgtsv2StridedBatchTilingData& tiling,
    size_t& workspaceBytes
)
{
    constexpr size_t kSegmentUbBytes = 2 * sizeof(aclsparseComplex64) *
        CGTSV2_SEGMENT_ROWS * CGTSV2_SEGMENT_THREADS;
    if (m <= CGTSV2_MEDIUM_ROWS || m > CGTSV2_LONG_ROWS || ubSize < kSegmentUbBytes + UB_RESERVE_BYTES) {
        return false;
    }
    const uint32_t segmentRows = static_cast<uint32_t>(batchCount) <= cores
        ? CGTSV2_SEGMENT_ROWS / 2
        : CGTSV2_SEGMENT_ROWS;
    const auto rows = static_cast<uint32_t>(m);
    const auto batches = static_cast<size_t>(batchCount);
    uint32_t segments = (rows + segmentRows - 1) / segmentRows;
    if (batches > cores) {
        // Fill otherwise idle lanes in the last wave with shorter segments.
        // Keep the same wave count and cap the reduced system at two
        // boundary rows per minimum-length segment.
        const size_t lanes = static_cast<size_t>(cores) * CGTSV2_SEGMENT_THREADS;
        const size_t waves = (batches * segments + lanes - 1) / lanes;
        constexpr auto kMinimumSegmentRows = CGTSV2_SEGMENT_ROWS / 2;
        const size_t maxSegments = (rows + kMinimumSegmentRows - 1) / kMinimumSegmentRows;
        segments = static_cast<uint32_t>(std::min(maxSegments, waves * lanes / batches));
    }
    const size_t tasks = batches * segments;
    const size_t plane = tasks * 2 * sizeof(aclsparseComplex64);
    const size_t alignedPlane = (plane + WORKSPACE_ALIGNMENT - 1) & ~(WORKSPACE_ALIGNMENT - 1);
    if (alignedPlane <= TARGET_WORKSPACE_BYTES / 4) {
        tiling.segments = segments;
        tiling.segmentBlocks = static_cast<uint32_t>(std::min<size_t>(cores, tasks));
        tiling.planeBytes = alignedPlane;
        workspaceBytes = 4 * alignedPlane;
        return true;
    }
    return false;
}

aclsparseStatus_t BuildTiling(
    int m,
    int batchCount,
    int batchStride,
    Cgtsv2StridedBatchTilingData& tiling,
    size_t& workspaceBytes
)
{
    const uint32_t cores = GetAivCoreCount();
    const uint64_t ubSize = GetUbSize();
    if (cores == 0 || ubSize == 0) {
        OP_LOGE(OP_NAME, "Failed to get AIV core count or UB size");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }

    const size_t scratchBytes = static_cast<size_t>(m) * CGTSV2_EQUATION_BYTES;
    const size_t alignedBytes = (scratchBytes + WORKSPACE_ALIGNMENT - 1) & ~(WORKSPACE_ALIGNMENT - 1);
    tiling = {};
    tiling.rows = m;
    tiling.batches = batchCount;
    tiling.stride = batchStride;
    tiling.blocks = std::min(cores, static_cast<uint32_t>(batchCount));
    workspaceBytes = 0;

    if (TryBuildSegmentTiling(m, batchCount, cores, ubSize, tiling, workspaceBytes)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const size_t staticRows = m <= CGTSV2_SHORT_ROWS ? CGTSV2_SHORT_ROWS
        : (m <= CGTSV2_MEDIUM_ROWS ? CGTSV2_MEDIUM_ROWS : CGTSV2_LONG_ROWS);
    const size_t staticBytes = staticRows * CGTSV2_EQUATION_BYTES;
    if (scratchBytes <= MAX_UB_SCRATCH_BYTES && ubSize >= staticBytes + UB_RESERVE_BYTES) {
        tiling.ubBytes = static_cast<uint32_t>(staticBytes);
        const size_t pairedUbBytes = 2 * staticBytes;
        const auto batches = static_cast<size_t>(batchCount);
        tiling.pairSystems = m <= CGTSV2_MEDIUM_ROWS &&
            batches > cores && batches <= 2 * static_cast<size_t>(cores) &&
            ubSize >= pairedUbBytes + UB_RESERVE_BYTES;
        constexpr size_t kFusedPairUbBytes =
            2 * (CGTSV2_MEDIUM_ROWS + CGTSV2_FUSED_BOUNDARY_ROWS) * CGTSV2_EQUATION_BYTES;
        tiling.fusedPairSystems = m > CGTSV2_SHORT_ROWS && tiling.pairSystems &&
            ubSize >= kFusedPairUbBytes + UB_RESERVE_BYTES;
        return ACL_SPARSE_STATUS_SUCCESS;
    }

    // A core owns one slot and reuses it for its successive batches.
    const uint32_t budgetSlots = static_cast<uint32_t>(TARGET_WORKSPACE_BYTES / alignedBytes);
    tiling.blocks = std::min(tiling.blocks, std::max(1U, budgetSlots));
    tiling.slotBytes = alignedBytes;
    if (alignedBytes > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) / tiling.blocks) {
        OP_LOGE(OP_NAME, "Workspace size overflows the address span");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    workspaceBytes = alignedBytes * tiling.blocks;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t Validate(
    const char* apiName,
    aclsparseHandle_t handle,
    int m,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    const aclsparseComplex64* x,
    int batchCount,
    int batchStride,
    aclrtStream& stream,
    size_t& dataBytes
)
{
    if (handle == nullptr) {
        OP_LOGE(apiName, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (m < 3 || batchCount <= 0 || batchStride < m) {
        OP_LOGE(apiName, "Invalid dimensions: m=%d, batchCount=%d, batchStride=%d", m, batchCount, batchStride);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const auto status = aclsparseGetStream(handle, &stream);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        const std::string reason = "Pass a valid ACLSparse handle created by aclsparseCreate. "
            "aclsparseGetStream returned status " + std::to_string(static_cast<int>(status));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, "handle", "invalid ACLSparse handle signature", reason.c_str());
        return status;
    }
    const uint64_t elements = static_cast<uint64_t>(batchCount - 1) * batchStride + m;
    constexpr auto maxElements = std::numeric_limits<ptrdiff_t>::max() / sizeof(aclsparseComplex64);
    if (elements > maxElements) {
        OP_LOGE(apiName, "Data span overflows: m=%d, batchCount=%d, batchStride=%d", m, batchCount, batchStride);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    dataBytes = static_cast<size_t>(elements) * sizeof(aclsparseComplex64);
    for (const auto* data : {dl, d, du, x}) {
        if (!SpanIsRepresentable(data, dataBytes, alignof(aclsparseComplex64))) {
            OP_LOGE(apiName, "Data pointers must be non-null, aligned and have representable spans");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    for (const auto* coefficient : {dl, d, du}) {
        if (Overlaps(coefficient, dataBytes, x, dataBytes)) {
            OP_LOGE(apiName, "x overlaps a read-only coefficient buffer");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}
} // namespace

extern "C" aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int m,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    const aclsparseComplex64* x,
    int batchCount,
    int batchStride,
    size_t* bufferSizeInBytes
)
{
    if (bufferSizeInBytes == nullptr) {
        OP_LOGE(WORKSPACE_QUERY_NAME, "bufferSizeInBytes is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    Cgtsv2StridedBatchTilingData tiling{};
    size_t dataBytes = 0;
    aclrtStream stream = nullptr;
    const auto status = Validate(
        WORKSPACE_QUERY_NAME, handle, m, dl, d, du, x, batchCount, batchStride, stream, dataBytes
    );
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    return BuildTiling(m, batchCount, batchStride, tiling, *bufferSizeInBytes);
}

extern "C" aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle,
    int m,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    aclsparseComplex64* x,
    int batchCount,
    int batchStride,
    void* workspace
)
{
    Cgtsv2StridedBatchTilingData tiling{};
    size_t dataBytes = 0;
    size_t workspaceBytes = 0;
    aclrtStream stream = nullptr;
    const auto status = Validate(OP_NAME, handle, m, dl, d, du, x, batchCount, batchStride, stream, dataBytes);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    const auto tilingStatus = BuildTiling(m, batchCount, batchStride, tiling, workspaceBytes);
    if (tilingStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return tilingStatus;
    }
    if (workspaceBytes != 0) {
        if (!SpanIsRepresentable(workspace, workspaceBytes, WORKSPACE_ALIGNMENT)) {
            OP_LOGE(OP_NAME, "Workspace must be non-null, aligned to 128 bytes and have a representable span");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        const aclsparseComplex64* const result = x;
        for (const auto* data : {dl, d, du, result}) {
            if (Overlaps(workspace, workspaceBytes, data, dataBytes)) {
                OP_LOGE(OP_NAME, "Workspace overlaps an input or output buffer");
                return ACL_SPARSE_STATUS_INVALID_VALUE;
            }
        }
    }
    return LaunchCgtsv2StridedBatch(dl, d, du, x, workspace, tiling, stream);
}
