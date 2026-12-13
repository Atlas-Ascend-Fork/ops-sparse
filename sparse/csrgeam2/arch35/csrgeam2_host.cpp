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
 * \file csrgeam2_host.cpp
 * \brief csrgeam2 Host 侧实现：Legacy API 入口（FP32 与 complex64）。
 *
 * 1. aclsparseScsrgeam2_bufferSizeExt / aclsparseCcsrgeam2_bufferSizeExt - 查询 workspace 大小
 * 2. aclsparseXcsrgeam2Nnz                                               - 计算 csrRowPtrC 和 nnzC
 * 3. aclsparseScsrgeam2 / aclsparseCcsrgeam2                             - 执行 C = αA + βB
 *
 * Nnz 阶段 Prefix Sum 采用 Device 方案：
 *   Kernel 1 (nnz 计数) → Kernel 2 (device prefix sum → rowPtrC + nnzC)，
 *   需要设备侧 CSR 校验或 I32 上界校验的路径在绑定 stream 上同步并返回状态码。
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_descr_internal.h"
#include "aclsparse_host_utils.h"
#include "csrgeam2.h"
#include "csrgeam2_tiling_data.h"
#include "csrgeam2_kernel.h"

namespace {

static_assert(sizeof(aclsparseComplex64) == 2 * sizeof(float));
static_assert(offsetof(aclsparseComplex64, real) == 0 && offsetof(aclsparseComplex64, imag) == sizeof(float));

// ===========================================================================
// 公共辅助函数
// ===========================================================================

static inline uint8_t *ToGm(const void *ptr)
{
    return static_cast<uint8_t *>(const_cast<void *>(ptr));
}

// The public GetPointerMode also validates the opaque handle signature.
static aclsparseStatus_t ValidateCsrgeam2Handle(aclsparseHandle_t handle)
{
    aclsparsePointerMode_t mode{};
    const auto status = aclsparseGetPointerMode(handle, &mode);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    return mode == ACL_SPARSE_POINTER_MODE_HOST || mode == ACL_SPARSE_POINTER_MODE_DEVICE ?
        ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_INVALID_VALUE;
}

struct Csrgeam2Region {
    const void *ptr;
    size_t bytes;
};

static bool Overlap(Csrgeam2Region a, Csrgeam2Region b)
{
    if (!a.ptr || !b.ptr || !a.bytes || !b.bytes) {
        return false;
    }
    const auto pa = reinterpret_cast<uintptr_t>(a.ptr);
    const auto pb = reinterpret_cast<uintptr_t>(b.ptr);
    return pa <= pb ? pb - pa < a.bytes : pa - pb < b.bytes;
}

static bool Aliased(std::initializer_list<Csrgeam2Region> writes, std::initializer_list<Csrgeam2Region> reads)
{
    for (auto dst = writes.begin(); dst != writes.end(); ++dst) {
        for (auto other = writes.begin(); other != dst; ++other) {
            if (Overlap(*dst, *other)) {
                return true;
            }
        }
        for (auto src : reads) {
            if (Overlap(*dst, src)) {
                return true;
            }
        }
    }
    return false;
}

// The minimum output prefix has already been checked against all read operands,
// workspace and the other output. Larger prefixes extend both outputs monotonically.
static uint32_t DisjointOutputLimit(uint32_t minimum, uint32_t upper, const void *valC, const void *colC,
    Csrgeam2Region workspace, std::initializer_list<Csrgeam2Region> inputs)
{
    static_assert(sizeof(size_t) >= sizeof(uint64_t), "CSR output sizes require 64-bit size_t");
    const auto overlaps = [&](uint32_t entries) {
        return Aliased({workspace, {valC, size_t(entries) * sizeof(aclsparseComplex64)},
                        {colC, size_t(entries) * sizeof(int32_t)}}, inputs);
    };
    if (!overlaps(upper)) {
        return upper;
    }
    while (minimum < upper) {
        const uint32_t mid = minimum + (upper - minimum + 1) / 2;
        if (overlaps(mid)) {
            upper = mid - 1;
        } else {
            minimum = mid;
        }
    }
    return minimum;
}

static bool SyncAndReadFlags(aclrtStream stream, const void *workspace, uint32_t *dst, uint32_t count)
{
    const size_t bytes = size_t(count) * sizeof(uint32_t);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS &&
           aclrtSynchronizeStream(stream) == ACL_SUCCESS &&
           aclrtMemcpy(dst, bytes, workspace, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

// SyncAll requires every participating vector core to be schedulable together.
// Query this call's stream limit (including resource partitions) and use batch
// scheduling on the dedicated MIX_AIV_1_0 entries. An unavailable grant falls back.
static uint32_t CheckedTileBlocks(aclrtStream stream, int m, int nnzA, int nnzB, uint32_t &itemsPerBlock)
{
    const int64_t oneTile = int64_t(m) * kCsrgeam2WarpSize;
    const bool twoEntries = m > 0 && m <= 4096 && nnzA == int64_t(m) * 2;
    if (nnzA != nnzB || (!twoEntries && (m < int32_t(kCsrgeam2WarpSize) ||
                                         (nnzA != oneTile && nnzA != 4 * oneTile)))) {
        return 0;
    }
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS) {
        return 0;
    }
    const uint32_t blocks = std::min({GetAivCoreCount(), CeilDiv(uint32_t(m), kCsrgeam2WarpSize),
                                      kCsrgeam2MaxValidationBlocks});
    if (!blocks || blocks > granted) {
        return 0;
    }
    const uint32_t span = CeilDiv(uint32_t(m), blocks);
    const uint32_t localLimit = twoEntries ? 128u : (nnzA == oneTile ? 496u : 2 * kCsrgeam2WideThreadsPerBlock);
    if (span > localLimit) {
        // Large four-tile rows store certificates by row index in the queried
        // (m+1)-word workspace. The first 2*blocks words stay reserved for status.
        if (nnzA != 4 * oneTile || m < 32768 || uint32_t(m) < 2 * blocks ||
            span > 8 * kCsrgeam2WideThreadsPerBlock) {
            return 0;
        }
    }
    itemsPerBlock = span;
    return blocks;
}

// The typed ABI exposes addresses but not logical tensor shapes or device ordinals.
// Attribute queries validate location without reading data or synchronizing the stream.
static aclsparseStatus_t ValidateDeviceLocations(std::initializer_list<const void *> pointers)
{
    int32_t device = -1;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }
    for (auto ptr : pointers) {
        if (!ptr) {
            continue;
        }
        if (reinterpret_cast<uintptr_t>(ptr) % alignof(int32_t) != 0) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        aclrtPtrAttributes attrs{};
        if (aclrtPointerGetAttributes(ptr, &attrs) != ACL_SUCCESS ||
            attrs.location.type != ACL_MEM_LOCATION_TYPE_DEVICE ||
            attrs.location.id != static_cast<uint32_t>(device)) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static bool WorkspaceTooSmall(const aclsparseContext *h, const void *ptr, size_t required)
{
    const auto base = reinterpret_cast<uintptr_t>(aclsparseGetEffectiveWorkspace(h));
    const auto requested = reinterpret_cast<uintptr_t>(ptr);
    const size_t capacity = aclsparseGetEffectiveWorkspaceSize(h);
    return base && requested >= base && requested - base < capacity && required > capacity - (requested - base);
}

static bool CountsFit(int m, int n, aclsparseMatDescr_t descrA, int nnzA,
                      aclsparseMatDescr_t descrB, int nnzB, aclsparseMatDescr_t descrC)
{
    const int64_t positions = static_cast<int64_t>(m) * n;
    const int largest = std::max(nnzA, nnzB);
    return largest <= positions && nnzA <= INT32_MAX - Csrgeam2GetBase(descrA) &&
           nnzB <= INT32_MAX - Csrgeam2GetBase(descrB) && largest <= INT32_MAX - Csrgeam2GetBase(descrC);
}

static bool CanCheckedSmall(aclrtStream stream, int m, int n, int nnzA, int nnzB)
{
    if (m <= 0 || n <= 0 || nnzA <= 0 || nnzB <= 0) {
        return false;
    }
    // Single-block AIV_ONLY wins for very small matrices (e.g. m <= 512, total <= 2048);
    // larger small-medium matrices (m <= 4096, total <= 16384) use parallel lean AIV_ONLY.
    if (m > 512 || int64_t(nnzA) + nnzB > 2048) {
        return false;
    }
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS || !granted) {
        return false;
    }
    return GetUbSize() >= kCcsrgeam2GeneralMinUbBytes;
}

static uint32_t CheckedSub8Blocks(aclrtStream stream, int m, int n, int nnzA, int nnzB,
    const aclsparseComplex64 *valA, const aclsparseComplex64 *valB, const aclsparseComplex64 *valC,
    uint32_t &itemsPerBlock)
{
    if (m <= 512 || m > 2048 || n <= 0 || n >= INT32_MAX || nnzA <= 0 || nnzB <= 0) {
        return 0;
    }
    if (nnzA % m != 0 || nnzB % m != 0) {
        return 0;
    }
    const int wA = nnzA / m;
    const int wB = nnzB / m;
    if (wA < 1 || wA > 8 || wB < 1 || wB > 4) {
        return 0;
    }
    const uintptr_t align8 = reinterpret_cast<uintptr_t>(valA) | reinterpret_cast<uintptr_t>(valB) |
                             reinterpret_cast<uintptr_t>(valC);
    if (align8 & 7u) {
        return 0;
    }
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS || !granted) {
        return 0;
    }
    const uint32_t maxBlocks = std::min({kCsrgeam2MaxValidationBlocks, granted, GetAivCoreCount()});
    const uint32_t needed = CeilDiv(static_cast<uint32_t>(m), 64u);
    if (!needed || needed > maxBlocks || needed * 16u > static_cast<uint32_t>(m) + 1u) {
        return 0;
    }
    itemsPerBlock = 64u;
    return needed;
}

static uint32_t CheckedW8Blocks(aclrtStream stream, int m, int n, int nnzA, int nnzB,
    const int *colA, const int *colB, const aclsparseComplex64 *valA, const aclsparseComplex64 *valB,
    const int *colC, const aclsparseComplex64 *valC, uint32_t &itemsPerBlock)
{
    if (m < 4096 || n <= 0 || n >= INT32_MAX || nnzA != nnzB || nnzA != int64_t(m) * 8 || m > INT32_MAX / 16) {
        return 0;
    }
    const uintptr_t align16 = reinterpret_cast<uintptr_t>(colA) | reinterpret_cast<uintptr_t>(colB) |
                              reinterpret_cast<uintptr_t>(valC);
    const uintptr_t align8 = reinterpret_cast<uintptr_t>(valA) | reinterpret_cast<uintptr_t>(valB) |
                             reinterpret_cast<uintptr_t>(colC);
    if ((align16 & 15u) || (align8 & 7u)) {
        return 0;
    }
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS || !granted) {
        return 0;
    }
    const uint32_t blocks = std::min({granted, GetAivCoreCount(), kCsrgeam2MaxValidationBlocks,
                                      static_cast<uint32_t>(m)});
    if (!blocks) {
        return 0;
    }
    itemsPerBlock = CeilDiv(static_cast<uint32_t>(m), blocks);
    return blocks;
}

static uint32_t CheckedGeneralBlocks(aclrtStream stream, int m, int n, int nnzA, int nnzB,
    const int *colA, const int *colB, const aclsparseComplex64 *valA, const aclsparseComplex64 *valB,
    const int *colC, const aclsparseComplex64 *valC, uint32_t &itemsPerBlock)
{
    if (m <= 0 || n <= 0 || nnzA <= 0 || nnzB <= 0) {
        return 0;
    }
    // Small-medium matrices (m <= 4096, total <= 16384) run faster via lean AIV_ONLY without SyncAll latency.
    if (m <= 4096 && int64_t(nnzA) + nnzB <= 16384) {
        return 0;
    }
    // Preserve the fast check_disjoint_pairs + write_disjoint_pairs path for empty_rows matrices.
    const uintptr_t colAlign = reinterpret_cast<uintptr_t>(colA) | reinterpret_cast<uintptr_t>(colB);
    const uintptr_t pairValues = reinterpret_cast<uintptr_t>(valA) | reinterpret_cast<uintptr_t>(valB) |
                                 reinterpret_cast<uintptr_t>(colC);
    if (Csrgeam2ProbePairWidth(m, nnzA, nnzB, colAlign) != 0 && !(pairValues & 7u) &&
        !(reinterpret_cast<uintptr_t>(valC) & 15u)) {
        return 0;
    }
    // Skip very wide single-row matrices whose single row exceeds the per-block UB staging cap.
    if (n > int32_t(kCcsrgeam2GeneralStageCap) && std::max(nnzA, nnzB) >= n &&
        int64_t(nnzA) + nnzB <= 2LL * m) {
        return 0;
    }
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS || !granted ||
        GetUbSize() < kCcsrgeam2GeneralMinUbBytes) {
        return 0;
    }
    const uint32_t blocks = std::min({granted, GetAivCoreCount(), kCsrgeam2MaxValidationBlocks,
                                      static_cast<uint32_t>(m)});
    if (!blocks || int64_t(nnzA) + nnzB > int64_t(blocks) * kCcsrgeam2GeneralStageCap) {
        return 0;
    }
    itemsPerBlock = CeilDiv(static_cast<uint32_t>(m), blocks);
    return blocks;
}

// The device barrier is only used by a batch of simultaneously schedulable AIV blocks.
static uint32_t CheckedSingleBlocks(aclrtStream stream, int m, uint32_t nnz)
{
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) != ACL_SUCCESS || !granted) {
        return 0;
    }
    return std::min({granted, GetAivCoreCount(), kCsrgeam2MaxValidationBlocks, static_cast<uint32_t>(m),
                     CeilDiv(nnz, kCsrgeam2MaxThreadsPerBlock)});
}

struct SingleLaunchArgs {
    const aclsparseContext *context;
    Ccsrgeam2SingleTilingData tiling;
    const int *rows;
    const int *emptyRows;
    const int *cols;
    const aclsparseComplex64 *values;
    int *outRows;
    int *outCols;
    aclsparseComplex64 *outValues;
    void *workspace;
    uint32_t blocks;
};

static aclsparseStatus_t LaunchSingleScaleW32(const SingleLaunchArgs &s, uint32_t scaleBlocks)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ccsrgeam2_scale_single_w32_kernel_do(ToGm(s.cols), ToGm(s.values), ToGm(s.outCols), ToGm(s.outValues),
                                         s.tiling, scaleBlocks, s.context->stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static bool TryLaunchSingleSmall(const SingleLaunchArgs &s, aclsparseStatus_t &status)
{
    const auto &t = s.tiling;
    if (t.m <= 0 || t.m > 4096 || t.n >= INT32_MAX || t.nnz <= 0 || t.nnz > 16384 || (t.nnz & 1)) {
        return false;
    }
    const uint32_t checkBlocks = std::min({s.blocks, CeilDiv(static_cast<uint32_t>(t.m), 512u), 8u});
    const uint32_t warpFlags = checkBlocks * 16u;
    if (!checkBlocks || warpFlags > static_cast<uint32_t>(t.m) + 1u) {
        return false;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ccsrgeam2_check_single_small_kernel_do(ToGm(s.rows), ToGm(s.emptyRows), ToGm(s.cols), ToGm(s.outRows),
                                           ToGm(s.workspace), t, checkBlocks, s.context->stream);
    std::array<uint32_t, 128> flags{};
    if (!SyncAndReadFlags(s.context->stream, s.workspace, flags.data(), warpFlags)) {
        status = ACL_SPARSE_STATUS_EXECUTION_FAILED;
        return true;
    }
    for (uint32_t i = 0; i < warpFlags; ++i) {
        if (flags[i] != 0u) {
            status = ACL_SPARSE_STATUS_INVALID_VALUE;
            return true;
        }
    }
    const uint32_t scaleBlocks = std::min(s.blocks, std::max(1u, CeilDiv(static_cast<uint32_t>(t.nnz >> 1), 512u)));
    status = LaunchSingleScaleW32(s, scaleBlocks);
    return true;
}

static bool TryLaunchSingleW32(const SingleLaunchArgs &s, uint32_t span, aclsparseStatus_t &status)
{
    const auto &t = s.tiling;
    if (t.m <= 0 || t.n >= INT32_MAX || t.nnz != int64_t(t.m) * kCsrgeam2WarpSize || span > 80u) {
        return false;
    }
    const uint32_t checkBlocks = std::min(s.blocks, 16u);
    const uint32_t warpFlags = checkBlocks * 8u;
    if (warpFlags > static_cast<uint32_t>(t.m) + 1u) {
        return false;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ccsrgeam2_check_single_w32_kernel_do(ToGm(s.rows), ToGm(s.emptyRows), ToGm(s.cols), ToGm(s.outRows),
                                         ToGm(s.workspace), t, checkBlocks, s.context->stream);
    std::array<uint32_t, 128> flags{};
    if (!SyncAndReadFlags(s.context->stream, s.workspace, flags.data(), warpFlags)) {
        status = ACL_SPARSE_STATUS_EXECUTION_FAILED;
        return true;
    }
    for (uint32_t i = 0; i < warpFlags; ++i) {
        if (flags[i] != 0u) {
            return false;
        }
    }
    status = LaunchSingleScaleW32(s, std::min(s.blocks, 32u));
    return true;
}

static aclsparseStatus_t LaunchCheckedSingle(const aclsparseContext *context, Ccsrgeam2SingleTilingData t,
    const aclsparseComplex64 *scalar, const int *rows, const int *emptyRows, const int *cols,
    const aclsparseComplex64 *values, int *outRows, int *outCols, aclsparseComplex64 *outValues,
    void *workspace, uint32_t blocks)
{
    if (context->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        t.scalar = {scalar->real, scalar->imag};
    } else {
        t.scalarPtr = reinterpret_cast<uint64_t>(scalar);
    }
    const SingleLaunchArgs args{context, t, rows, emptyRows, cols, values, outRows, outCols, outValues,
                                workspace, blocks};
    const uint32_t span = CeilDiv(static_cast<uint32_t>(t.m), blocks);
    const uintptr_t align16 = reinterpret_cast<uintptr_t>(cols) | reinterpret_cast<uintptr_t>(values) |
                              reinterpret_cast<uintptr_t>(outCols) | reinterpret_cast<uintptr_t>(outValues);
    aclsparseStatus_t fastStatus = ACL_SPARSE_STATUS_SUCCESS;
    if (!(align16 & 15u)) {
        if (TryLaunchSingleSmall(args, fastStatus) || TryLaunchSingleW32(args, span, fastStatus)) {
            return fastStatus;
        }
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ccsrgeam2_checked_single_kernel_do(ToGm(rows), ToGm(emptyRows), ToGm(cols), ToGm(values), ToGm(outRows),
                                       ToGm(outCols), ToGm(outValues), ToGm(workspace), t, blocks, context->stream);
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks> flags{};
    if (!SyncAndReadFlags(context->stream, workspace, flags.data(), blocks)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    for (uint32_t i = 0; i < blocks; ++i) {
        if (flags[i]) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

struct ValidationGrid {
    uint32_t blocks;
    uint32_t warpsPerBlock;
    bool sub8Small;
    bool warpRows;
};

static bool IsSub8Validation(const int *expectedRowC, int m, int n, int nnzA, int nnzB)
{
    return expectedRowC && n < INT32_MAX && nnzA > 0 && nnzB > 0 && m > 512 && m <= 2048 &&
           int64_t(nnzA) + nnzB >= 4LL * m && int64_t(nnzA) + nnzB <= 16384;
}

static bool IsLeanValidation(const int *expectedRowC, int m, int nnzA, int nnzB,
    const int *colA, const int *colB)
{
    const uintptr_t colAlign = reinterpret_cast<uintptr_t>(colA) | reinterpret_cast<uintptr_t>(colB);
    return expectedRowC && nnzA > 0 && nnzB > 0 && m > 0 && m <= 4096 &&
           int64_t(nnzA) + nnzB <= 16384 && !Csrgeam2ProbePairWidth(m, nnzA, nnzB, colAlign);
}

static bool IsWarpRowValidation(const int *expectedRowC, int m, int nnzA, int nnzB)
{
    return expectedRowC && nnzA > 0 && nnzB > 0 &&
           int64_t(nnzA) + nnzB >= int64_t(m) * (m >= 4096 ? 32 : 64);
}

static ValidationGrid SelectValidationGrid(aclrtStream stream, int m, int n, int nnzA, int nnzB,
    const int *colA, const int *colB, const int *expectedRowC)
{
    const bool wideSingle = m > 0 && (nnzA == 0 || nnzB == 0) &&
                            std::max(nnzA, nnzB) >= int64_t(m) * kCsrgeam2SingleWarpEntriesPerRow;
    const uint32_t groups = wideSingle ? static_cast<uint32_t>(m) :
                            std::max(1u, CeilDiv(static_cast<uint32_t>(m), kCsrgeam2WarpSize));
    uint32_t maxBlocks = kCsrgeam2MaxValidationBlocks;
    uint32_t granted = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &granted) == ACL_SUCCESS && granted) {
        maxBlocks = std::min({maxBlocks, granted, GetAivCoreCount()});
    }
    const uint32_t blocks = std::min(groups, maxBlocks);
    if (blocks == 0u) {
        return {0u, 0u, false, false};
    }
    const bool sub8Small = IsSub8Validation(expectedRowC, m, n, nnzA, nnzB);
    const bool leanSmall = !sub8Small && IsLeanValidation(expectedRowC, m, nnzA, nnzB, colA, colB);
    const bool warpRows = !sub8Small && !leanSmall && IsWarpRowValidation(expectedRowC, m, nnzA, nnzB);
    if (sub8Small) {
        const uint32_t warps = kCsrgeam2MaxValidationWarpsPerBlock;
        return {std::min(CeilDiv(static_cast<uint32_t>(m), warps * 4u), maxBlocks), warps, true, false};
    }
    if (leanSmall) {
        const uint32_t warps = std::min(groups, 8u);
        return {std::min(CeilDiv(groups, warps), maxBlocks), warps, false, false};
    }
    const uint32_t warps = std::min((warpRows || wideSingle) ? uint32_t(m) / blocks : CeilDiv(groups, blocks),
                                    kCsrgeam2MaxValidationWarpsPerBlock);
    return {blocks, warps, false, warpRows};
}

static aclsparseStatus_t ReduceTaggedPartials(const uint32_t *partials, uint32_t partialCount,
    bool tagged, bool checkPairTotal, int nnzA, uint32_t maxCount, uint32_t &total, bool *proven)
{
    uint64_t count = 0;
    if (tagged) {
        bool allTagged = true;
        for (uint32_t i = 0; i < partialCount; ++i) {
            const uint32_t value = partials[i];
            if (value == kCsrgeam2InvalidCsr) {
                return ACL_SPARSE_STATUS_INVALID_VALUE;
            }
            allTagged &= (value & kCsrgeam2DisjointPairProof) != 0;
            count += value & ~kCsrgeam2DisjointPairProof;
        }
        if (checkPairTotal && allTagged && count != 2ULL * nnzA) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (proven) {
            *proven = allTagged;
        }
    } else {
        for (uint32_t i = 0; i < partialCount; ++i) {
            count += partials[i];
        }
    }
    if (count > maxCount) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    total = static_cast<uint32_t>(count);
    return ACL_SPARSE_STATUS_SUCCESS;
}

// A synchronous native status must reflect the device data visible to this particular handle stream.
// One subtotal per warp fits inside the existing (m+1)-word workspace.
static aclsparseStatus_t CheckDeviceCsr(aclrtStream stream, int m, int n, int nnzA, int nnzB,
    int baseA, int baseB, int baseC, const int *rowA, const int *colA, const int *rowB, const int *colB,
    const int *expectedRowC, void *workspace, uint32_t &total, bool *provenPairs = nullptr, bool *provenSub8 = nullptr)
{
    const auto grid = SelectValidationGrid(stream, m, n, nnzA, nnzB, colA, colB, expectedRowC);
    if (grid.blocks == 0u || grid.warpsPerBlock == 0u) {
        OP_LOGE("aclsparseCsrgeam2", "device CSR validation requires a nonzero vector core grid");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    const uint32_t partialCount = grid.blocks * grid.warpsPerBlock;
    const uint32_t maxCount = static_cast<uint32_t>(INT32_MAX - baseC);
    const bool countUnion = expectedRowC || int64_t(nnzA) + nnzB > maxCount;
    const Csrgeam2ValidationTilingData tiling{m, n, nnzA, nnzB, baseA, baseB, baseC, countUnion,
                                              grid.blocks, grid.warpsPerBlock, grid.warpRows};
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csrgeam2_validate_kernel_do(ToGm(rowA), ToGm(colA), ToGm(rowB), ToGm(colB),
                                ToGm(expectedRowC), ToGm(workspace), tiling, stream);
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks * kCsrgeam2MaxValidationWarpsPerBlock> partials{};
    if (!SyncAndReadFlags(stream, workspace, partials.data(), partialCount)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    const uintptr_t colAlign = reinterpret_cast<uintptr_t>(colA) | reinterpret_cast<uintptr_t>(colB);
    const bool probe = expectedRowC && Csrgeam2ProbePairWidth(m, nnzA, nnzB, colAlign);
    bool *provenOut = probe ? provenPairs : (grid.sub8Small ? provenSub8 : nullptr);
    return ReduceTaggedPartials(partials.data(), partialCount, probe || grid.sub8Small, probe,
                                nnzA, maxCount, total, provenOut);
}

static bool ScalarLocationMatches(const void *ptr, aclsparsePointerMode_t mode)
{
    if (!ptr || reinterpret_cast<uintptr_t>(ptr) % alignof(int32_t)) {
        return false;
    }
    aclrtPtrAttributes attrs{};
    if (aclrtPointerGetAttributes(ptr, &attrs) != ACL_SUCCESS) {
        return false;
    }
    if (mode == ACL_SPARSE_POINTER_MODE_HOST) {
        // Pageable host, pinned host and host NUMA allocations are all host-accessible.
        // The caller supplies an address with a live, readable/writable host object.
        return attrs.location.type != ACL_MEM_LOCATION_TYPE_DEVICE;
    }
    int32_t device = -1;
    return mode == ACL_SPARSE_POINTER_MODE_DEVICE && attrs.location.type == ACL_MEM_LOCATION_TYPE_DEVICE &&
           aclrtGetDevice(&device) == ACL_SUCCESS && attrs.location.id == static_cast<uint32_t>(device);
}

/// 当 C 为空矩阵时填充 csrRowPtrC 和 nnzC（用于 m=0/n=0 或 nnzA=nnzB=0 提前返回）。
/// 使用 csrgeam2_fill_kernel 在 device 侧填充 baseC 值（全异步）。
/// HOST 模式下 *nnzTotalDevHostPtr = 0 是同步写入：这是 aclsparseXcsrgeam2Nnz
/// 的语义要求（cuSPARSE 规范），HOST 指针必须立即反映结果。
static aclsparseStatus_t FillEmptyCRowPtrC(
    const aclsparseContext *h, aclrtStream stream,
    int32_t *csrSortedRowPtrC, int32_t *nnzTotalDevHostPtr,
    int32_t m, int32_t baseC)
{
    // Callers guarantee m >= 0 (ValidateCommonCsrgeam2Args rejects m < 0)
    size_t countElems = static_cast<size_t>(m) + 1;

    Csrgeam2FillTilingData fillTiling{};
    fillTiling.count = static_cast<uint32_t>(countElems);
    fillTiling.value = baseC;
    auto *gmDst = reinterpret_cast<GM_ADDR>(csrSortedRowPtrC);
    // clear-then-launch-then-peek（issue #357 分族）：Peek 只读不清除，
    // 下发前 aclrtGetLastError 清除陈旧线程级错误，只归因本次下发。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    csrgeam2_fill_kernel_do(gmDst, fillTiling, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCsrgeam2", "kernel enqueue failed: %d",
                static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    if (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        // Synchronous: matches cuSPARSE semantic (this API blocks until result is ready)
        *nnzTotalDevHostPtr = 0;
    } else {
        aclError aclRetNnz = aclrtMemsetAsync(nnzTotalDevHostPtr, sizeof(int32_t), 0, sizeof(int32_t), stream);
        CHECK_RET(aclRetNnz == ACL_ERROR_NONE,
                  OP_LOGE("aclsparseXcsrgeam2Nnz", "memset nnzTotal failed, ret=%d", aclRetNnz);
                  return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

/// 公共参数校验（三个 Validate* 共享）：
///   - 维度 m/n 非负
///   - nnzA/nnzB 非负
///   - descrA/B/C 非空 + type=GENERAL + indexBase 合法
///   - 当 nnz*>0 时，colInd* 必须非空
static aclsparseStatus_t ValidateCommonCsrgeam2Args(
    const char *apiName, int m, int n,
    const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedColIndA, const aclsparseMatDescr_t descrB,
    int nnzB, const int *csrSortedColIndB, const aclsparseMatDescr_t descrC)
{
    if (m < 0) {
        OP_LOGE(apiName, "invalid m: %d", m);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (n < 0) {
        OP_LOGE(apiName, "invalid n: %d", n);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzA < 0) {
        OP_LOGE(apiName, "invalid nnzA: %d", nnzA);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzB < 0) {
        OP_LOGE(apiName, "invalid nnzB: %d", nnzB);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    aclsparseStatus_t st = AclsparseValidateMatDescr(apiName, "descrA", descrA);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = AclsparseValidateMatDescr(apiName, "descrB", descrB);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }
    st = AclsparseValidateMatDescr(apiName, "descrC", descrC);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    if (nnzA > 0 && csrSortedColIndA == nullptr) {
        OP_LOGE(apiName, "csrSortedColIndA is nullptr (nnzA=%d)", nnzA);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzB > 0 && csrSortedColIndB == nullptr) {
        OP_LOGE(apiName, "csrSortedColIndB is nullptr (nnzB=%d)", nnzB);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// Unequal input densities can leave a warp waiting for one long row when
// each lane owns a different row. Use a whole warp per row for this regime.
static bool PreferWarpRows(int m, int nnzA, int nnzB, int minAverageEntries)
{
    const int64_t lo = std::min(nnzA, nnzB);
    const int64_t hi = std::max(nnzA, nnzB);
    const int64_t total = lo + hi;
    const int64_t difference = hi - lo;
    return total >= static_cast<int64_t>(minAverageEntries) * m ||
           (m >= 4096 && lo > 0 && 2 * difference >= m &&
            (total >= 2LL * m || (total >= static_cast<int64_t>(m) && 4 * lo >= hi)));
}

/// 计算多 Block 并行切分参数（两个 Launch* 共享）。
/// 基于行数和 AI Core 数量，确定 useBlocks 和 rowsPerBlock。
static aclsparseStatus_t ComputeBlockSplits(
    const char *apiName, int m,
    uint32_t &useBlocks, uint32_t &rowsPerBlock, bool warpRows = false)
{
    uint32_t aivCoreNum = GetAivCoreCount();
    CHECK_RET(aivCoreNum > 0,
              OP_LOGE(apiName, "GetAivCoreCount returned 0");
              return ACL_SPARSE_STATUS_INTERNAL_ERROR);

    const uint32_t rowsPerGroup = warpRows ? kCsrgeam2WideThreadsPerBlock / kCsrgeam2WarpSize
                                           : kCsrgeam2MaxThreadsPerBlock;
    useBlocks = std::min(aivCoreNum, CeilDiv(static_cast<uint32_t>(m), rowsPerGroup));
    if (useBlocks == 0) {
        useBlocks = 1;
    }
    rowsPerBlock = CeilDiv(static_cast<uint32_t>(m), useBlocks);
    if (rowsPerBlock == 0) {
        rowsPerBlock = 1;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

/// Launch prefix sum kernel 并拷贝 nnzC（从 LaunchNnzKernel 中抽出，以降低函数行数）。
/// Kernel 3 在 device 侧完成 exclusive prefix sum：localPrefix → rowPtrC + nnzC。
static aclsparseStatus_t LaunchPrefixSumAndCopyNnz(
    aclsparseContext *h, aclrtStream stream,
    int32_t m, int32_t baseC, uint32_t rowsPerWarp, uint32_t threadsPerBlock, uint32_t numBlocks,
    void *workspace,
    int32_t *csrSortedRowPtrC, int *nnzTotalDevHostPtr, bool checkIndexLimit)
{
    Csrgeam2PrefixSumTilingData psTiling{};
    psTiling.m = m;
    psTiling.baseC = baseC;
    psTiling.rowsPerWarp = rowsPerWarp;
    psTiling.numBlocks = numBlocks;
    psTiling.threadsPerBlock = threadsPerBlock;

    auto *localPrefix = reinterpret_cast<GM_ADDR>(static_cast<int32_t *>(workspace));
    auto *nnzCDev = reinterpret_cast<int32_t *>(workspace) + m;
    auto *gmRowPtrC = reinterpret_cast<GM_ADDR>(csrSortedRowPtrC);
    auto *gmNnzCDev = reinterpret_cast<GM_ADDR>(nnzCDev);

    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csrgeam2_prefixsum_kernel_do(localPrefix, gmRowPtrC, gmNnzCDev, psTiling, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCsrgeam2", "kernel enqueue failed: %d",
                static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    OP_LOGD("aclsparseXcsrgeam2Nnz",
            "Kernel 3 (prefix sum) launched, m=%d, baseC=%d", m, baseC);

    // When checkIndexLimit is enabled, synchronize on this stream to validate the
    // fused invalid-CSR sentinel and I32 upper bound before publishing nnzC.
    if (checkIndexLimit) {
        uint32_t count = 0;
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
            aclrtMemcpy(&count, sizeof(count), nnzCDev, sizeof(count), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
        if (count > static_cast<uint32_t>(INT32_MAX - baseC)) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }

    // 在 handle 绑定 stream 上排入 nnzC 拷贝（HOST 模式 D2H，DEVICE 模式 D2D）
    if (nnzTotalDevHostPtr != nullptr) {
        aclrtMemcpyKind kind = (h->pointerMode == ACL_SPARSE_POINTER_MODE_HOST)
                                    ? ACL_MEMCPY_DEVICE_TO_HOST
                                    : ACL_MEMCPY_DEVICE_TO_DEVICE;
        aclError aclRet = aclrtMemcpyAsync(nnzTotalDevHostPtr, sizeof(int32_t),
                                           nnzCDev, sizeof(int32_t),
                                           kind, stream);
        CHECK_RET(aclRet == ACL_ERROR_NONE,
                  OP_LOGE("aclsparseXcsrgeam2Nnz",
                          "async copy nnzC failed, ret=%d", aclRet);
                  return ACL_SPARSE_STATUS_EXECUTION_FAILED);
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// bufferSizeExt - 参数校验
// ===========================================================================
static aclsparseStatus_t ValidateBufferSizeExtParams(
    const char *opName, int m, int n, const void *alpha,
    const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedRowPtrA,
    const int *csrSortedColIndA, const void *beta,
    const aclsparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, size_t *pBufferSizeInBytes)
{
    aclsparseStatus_t st = ValidateCommonCsrgeam2Args(
        opName, m, n,
        descrA, nnzA, csrSortedColIndA,
        descrB, nnzB, csrSortedColIndB, descrC);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    if (alpha == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "alpha");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (beta == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "beta");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m > 0 && csrSortedRowPtrA == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedRowPtrA");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m > 0 && csrSortedRowPtrB == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedRowPtrB");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (pBufferSizeInBytes == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "pBufferSizeInBytes");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// Xcsrgeam2Nnz - 参数校验与下发
// ===========================================================================
static aclsparseStatus_t ValidateNnzParams(
    int m, int n, const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedRowPtrA,
    const int *csrSortedColIndA, const aclsparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, int *csrSortedRowPtrC, int *nnzTotalDevHostPtr,
    void *workspace)
{
    aclsparseStatus_t st = ValidateCommonCsrgeam2Args(
        "aclsparseXcsrgeam2Nnz", m, n,
        descrA, nnzA, csrSortedColIndA,
        descrB, nnzB, csrSortedColIndB, descrC);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    if (m > 0) {
        if (csrSortedRowPtrA == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT("aclsparseXcsrgeam2Nnz", "csrSortedRowPtrA");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (csrSortedRowPtrB == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT("aclsparseXcsrgeam2Nnz", "csrSortedRowPtrB");
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    if (csrSortedRowPtrC == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("aclsparseXcsrgeam2Nnz", "csrSortedRowPtrC");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzTotalDevHostPtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("aclsparseXcsrgeam2Nnz", "nnzTotalDevHostPtr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (workspace == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("aclsparseXcsrgeam2Nnz", "workspace");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateNnzMemoryContract(
    const aclsparseContext *context, int m, int n,
    const aclsparseMatDescr_t descrA, int nnzA, const int *rowA, const int *colA,
    const aclsparseMatDescr_t descrB, int nnzB, const int *rowB, const int *colB,
    const aclsparseMatDescr_t descrC, const int *rowC, const int *nnzOut, const void *workspace)
{
    if (!CountsFit(m, n, descrA, nnzA, descrB, nnzB, descrC)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const size_t rowBytes = (static_cast<size_t>(m) + 1) * sizeof(int32_t);
    if (WorkspaceTooSmall(context, workspace, rowBytes)) {
        const auto offset = reinterpret_cast<uintptr_t>(workspace) -
                            reinterpret_cast<uintptr_t>(aclsparseGetEffectiveWorkspace(context));
        const size_t availableBytes = aclsparseGetEffectiveWorkspaceSize(context) - offset;
        OP_LOGE("aclsparseXcsrgeam2Nnz", "workspace too small: requiredBytes=%zu, availableBytes=%zu",
                rowBytes, availableBytes);
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }
    const auto mode = context->pointerMode;
    if (Aliased({{rowC, rowBytes}, {nnzOut, sizeof(int32_t)}, {workspace, rowBytes}},
                {{rowA, rowBytes}, {rowB, rowBytes},
                 {colA, size_t(nnzA) * sizeof(int32_t)}, {colB, size_t(nnzB) * sizeof(int32_t)}}) ||
        !ScalarLocationMatches(nnzOut, mode)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ValidateDeviceLocations({rowA, rowB, nnzA ? colA : nullptr, nnzB ? colB : nullptr, rowC, workspace});
}

static Csrgeam2NnzTilingData BuildNnzTiling(
    int m, int n, int nnzA, int nnzB, bool checkRows, bool warpRows,
    int32_t baseA, int32_t baseB, uint32_t rowsPerBlock, uint32_t &threads)
{
    Csrgeam2NnzTilingData tiling{};
    tiling.n = n;
    tiling.nnzA = nnzA;
    tiling.nnzB = nnzB;
    tiling.checkRows = checkRows;
    tiling.cooperative = warpRows;
    tiling.m = static_cast<int32_t>(m);
    tiling.baseA = baseA;
    tiling.baseB = baseB;
    threads = tiling.cooperative ? kCsrgeam2WideThreadsPerBlock : kCsrgeam2MaxThreadsPerBlock;
    tiling.rowsPerWarp = tiling.cooperative ? CeilDiv(rowsPerBlock, threads / kCsrgeam2WarpSize)
                                            : CeilDiv(rowsPerBlock, threads) * kCsrgeam2WarpSize;
    return tiling;
}

static aclsparseStatus_t LaunchNnzKernel(
    aclsparseHandle_t handle, int m, int n, bool checkRows,
    const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const aclsparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB, const int *csrSortedColIndB,
    const aclsparseMatDescr_t descrC, int *csrSortedRowPtrC, int *nnzTotalDevHostPtr, void *workspace)
{
    auto *h = Csrgeam2ToInternalHandle(handle);
    aclrtStream stream = h->stream;
    const int32_t baseA = Csrgeam2GetBase(descrA);
    const int32_t baseB = Csrgeam2GetBase(descrB);
    const int32_t baseC = Csrgeam2GetBase(descrC);

    if (nnzA == 0 && nnzB == 0) {
        OP_LOGD("aclsparseXcsrgeam2Nnz", "both nnzA=0 and nnzB=0, fill csrRowPtrC and return");
        return FillEmptyCRowPtrC(h, stream, csrSortedRowPtrC, nnzTotalDevHostPtr,
                                 static_cast<int32_t>(m), baseC);
    }

    uint32_t useBlocks = 0;
    uint32_t rowsPerBlock = 0;
    const bool warpRows = PreferWarpRows(m, nnzA, nnzB, 64);
    aclsparseStatus_t splitSt = ComputeBlockSplits("aclsparseXcsrgeam2Nnz",
                                                   m, useBlocks, rowsPerBlock, warpRows);
    if (splitSt != ACL_SPARSE_STATUS_SUCCESS) { return splitSt; }

    uint32_t threads = 0;
    const auto tiling = BuildNnzTiling(m, n, nnzA, nnzB, checkRows, warpRows, baseA, baseB, rowsPerBlock, threads);
    OP_LOGD("aclsparseXcsrgeam2Nnz", "tiling: m=%d, baseA=%d, baseB=%d, rowsPerBlock=%u, numBlocks=%u",
            tiling.m, tiling.baseA, tiling.baseB, rowsPerBlock, useBlocks);

    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csrgeam2_nnz_kernel_do(ToGm(csrSortedRowPtrA), ToGm(csrSortedColIndA), ToGm(csrSortedRowPtrB),
                           ToGm(csrSortedColIndB), ToGm(workspace), tiling, useBlocks, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCsrgeam2", "kernel enqueue failed: %d",
                static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    OP_LOGD("aclsparseXcsrgeam2Nnz", "Kernel 1 (nnz) launched, blocks=%u", useBlocks);
    const bool checkLimit = checkRows || static_cast<int64_t>(nnzA) + nnzB > INT32_MAX - baseC;
    return LaunchPrefixSumAndCopyNnz(h, stream, static_cast<int32_t>(m), baseC, tiling.rowsPerWarp, threads,
                                     useBlocks, workspace, csrSortedRowPtrC, nnzTotalDevHostPtr, checkLimit);
}

// ===========================================================================
// Scsrgeam2 / Ccsrgeam2 - 公共参数校验与 FP32 Kernel launch
// ===========================================================================
template<typename Scalar>
static aclsparseStatus_t ValidateCsrgeam2Compute(
    const char *opName, bool allowEmptyOutput,
    int m, int n, const Scalar *alpha, const Scalar *beta,
    const aclsparseMatDescr_t descrA, int nnzA, const Scalar *csrSortedValA, const int *csrSortedRowPtrA,
    const int *csrSortedColIndA, const aclsparseMatDescr_t descrB, int nnzB, const Scalar *csrSortedValB,
    const int *csrSortedRowPtrB, const int *csrSortedColIndB, const aclsparseMatDescr_t descrC,
    Scalar *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC, void *pBuffer)
{
    aclsparseStatus_t st = ValidateCommonCsrgeam2Args(
        opName, m, n,
        descrA, nnzA, csrSortedColIndA,
        descrB, nnzB, csrSortedColIndB, descrC);
    if (st != ACL_SPARSE_STATUS_SUCCESS) { return st; }

    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, alpha == nullptr ? "alpha" : "beta");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m > 0 && csrSortedRowPtrA == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedRowPtrA");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzA > 0 && csrSortedValA == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedValA");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m > 0 && csrSortedRowPtrB == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedRowPtrB");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nnzB > 0 && csrSortedValB == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedValB");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (csrSortedRowPtrC == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedRowPtrC");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (pBuffer == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "pBuffer");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!allowEmptyOutput && csrSortedColIndC == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedColIndC");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!allowEmptyOutput && csrSortedValC == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "csrSortedValC");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static void BuildComputeTiling(Csrgeam2TilingData &tiling,
    int m, int n, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t rowsPerBlock, const float *alpha, const float *beta,
    aclsparsePointerMode_t pointerMode)
{
    tiling.m = static_cast<int32_t>(m);
    tiling.n = static_cast<int32_t>(n);
    tiling.baseA = baseA;
    tiling.baseB = baseB;
    tiling.baseC = baseC;
    tiling.rowsPerBlock = rowsPerBlock;
    if (pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        tiling.alpha = (alpha != nullptr) ? *alpha : 0.0f;
        tiling.beta = (beta != nullptr) ? *beta : 0.0f;
        tiling.alphaPtr = 0;
        tiling.betaPtr = 0;
    } else {
        tiling.alphaPtr = reinterpret_cast<uint64_t>(alpha);
        tiling.betaPtr = reinterpret_cast<uint64_t>(beta);
    }
}

static aclsparseStatus_t LaunchComputeKernel(
    aclsparseHandle_t handle, int m, int n, const float *alpha,
    const aclsparseMatDescr_t descrA, int nnzA, const float *csrSortedValA, const int *csrSortedRowPtrA,
    const int *csrSortedColIndA, const float *beta,
    const aclsparseMatDescr_t descrB, int nnzB, const float *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC,
    float *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC, void *pBuffer)
{
    (void)nnzA;
    (void)nnzB;
    (void)pBuffer;
    auto *h = Csrgeam2ToInternalHandle(handle);
    uint32_t useBlocks = 0;
    uint32_t rowsPerBlock = 0;
    aclsparseStatus_t splitSt = ComputeBlockSplits("aclsparseScsrgeam2", m, useBlocks, rowsPerBlock);
    if (splitSt != ACL_SPARSE_STATUS_SUCCESS) { return splitSt; }

    Csrgeam2TilingData tiling{};
    BuildComputeTiling(tiling, m, n, Csrgeam2GetBase(descrA), Csrgeam2GetBase(descrB),
                       Csrgeam2GetBase(descrC), rowsPerBlock, alpha, beta, h->pointerMode);

    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csrgeam2_compute_kernel_do(ToGm(csrSortedRowPtrA), ToGm(csrSortedColIndA), ToGm(csrSortedValA),
                               ToGm(csrSortedRowPtrB), ToGm(csrSortedColIndB), ToGm(csrSortedValB),
                               ToGm(csrSortedRowPtrC), ToGm(csrSortedColIndC), ToGm(csrSortedValC),
                               tiling, useBlocks, h->stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCsrgeam2", "kernel enqueue failed: %d",
                static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    OP_LOGD("aclsparseScsrgeam2", "Kernel 2 (compute) launched, blocks=%u", useBlocks);
    return ACL_SPARSE_STATUS_SUCCESS;
}

template<typename Scalar>
static aclsparseStatus_t QueryCsrgeam2Workspace(
    const char *opName, aclsparseHandle_t handle, int m, int n, const Scalar *alpha,
    const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const Scalar *beta, const aclsparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, size_t *pBufferSizeInBytes,
    const Scalar *valA = nullptr, const Scalar *valB = nullptr, const Scalar *valC = nullptr,
    const int *rowC = nullptr, const int *colC = nullptr)
{
    const auto handleStatus = ValidateCsrgeam2Handle(handle);
    if (handleStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return handleStatus;
    }
    aclsparseStatus_t st = ValidateBufferSizeExtParams(
        opName, m, n, alpha, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA, beta,
        descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, pBufferSizeInBytes);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if constexpr (std::is_same_v<Scalar, aclsparseComplex64>) {
        const auto mode = Csrgeam2ToInternalHandle(handle)->pointerMode;
        if (!CountsFit(m, n, descrA, nnzA, descrB, nnzB, descrC) ||
            !ScalarLocationMatches(alpha, mode) || !ScalarLocationMatches(beta, mode) ||
            Aliased({{pBufferSizeInBytes, sizeof(size_t)}}, {{alpha, sizeof(Scalar)}, {beta, sizeof(Scalar)}}) ||
            reinterpret_cast<uintptr_t>(pBufferSizeInBytes) % alignof(size_t) ||
            !ScalarLocationMatches(pBufferSizeInBytes, ACL_SPARSE_POINTER_MODE_HOST)) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        const auto location = ValidateDeviceLocations({m ? csrSortedRowPtrA : nullptr, m ? csrSortedRowPtrB : nullptr,
            nnzA ? csrSortedColIndA : nullptr, nnzB ? csrSortedColIndB : nullptr, nnzA ? valA : nullptr,
            nnzB ? valB : nullptr, rowC, colC, valC});
        if (location != ACL_SPARSE_STATUS_SUCCESS) {
            return location;
        }
    }
    size_t workspaceBytes = (static_cast<size_t>(m) + 1) * sizeof(int32_t);
    *pBufferSizeInBytes = workspaceBytes;
    OP_LOGD(opName, "m=%d, n=%d, workspaceBytes=%zu", m, n, workspaceBytes);
    return ACL_SPARSE_STATUS_SUCCESS;
}

// ===========================================================================
// Ccsrgeam2 - 校验、路径选择与 Kernel 下发辅助函数
// ===========================================================================

enum class Ccsrgeam2CheckedPath {
    NONE,
    SMALL,
    SUB8,
    W8,
    GENERAL,
    TILES
};

struct Ccsrgeam2Args {
    aclsparseHandle_t handle;
    aclsparseContext *context;
    int m;
    int n;
    const aclsparseComplex64 *alpha;
    aclsparseMatDescr_t descrA;
    int nnzA;
    const aclsparseComplex64 *valA;
    const int *rowA;
    const int *colA;
    const aclsparseComplex64 *beta;
    aclsparseMatDescr_t descrB;
    int nnzB;
    const aclsparseComplex64 *valB;
    const int *rowB;
    const int *colB;
    aclsparseMatDescr_t descrC;
    aclsparseComplex64 *valC;
    int *rowC;
    int *colC;
    void *workspace;
};

static std::array<Csrgeam2Region, 9> MakeCcsrgeam2Inputs(const Ccsrgeam2Args &a, size_t rowBytes)
{
    return {{{a.valA, size_t(a.nnzA) * sizeof(*a.valA)}, {a.colA, size_t(a.nnzA) * sizeof(*a.colA)},
             {a.rowA, rowBytes}, {a.valB, size_t(a.nnzB) * sizeof(*a.valB)},
             {a.colB, size_t(a.nnzB) * sizeof(*a.colB)}, {a.rowB, rowBytes},
             {a.rowC, rowBytes}, {a.alpha, sizeof(*a.alpha)}, {a.beta, sizeof(*a.beta)}}};
}

static bool AliasedWithInputs(std::initializer_list<Csrgeam2Region> writes,
    const std::array<Csrgeam2Region, 9> &inputs)
{
    return Aliased(writes, {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                            inputs[5], inputs[6], inputs[7], inputs[8]});
}

static aclsparseStatus_t ValidateCcsrgeam2Inputs(Ccsrgeam2Args &a, size_t rowBytes, size_t minOut)
{
    constexpr const char *opName = "aclsparseCcsrgeam2";
    const auto handleStatus = ValidateCsrgeam2Handle(a.handle);
    if (handleStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return handleStatus;
    }
    const bool allowNullOut = a.m == 0 || a.n == 0 || (a.nnzA == 0 && a.nnzB == 0);
    const auto status = ValidateCsrgeam2Compute(opName, allowNullOut, a.m, a.n, a.alpha, a.beta, a.descrA, a.nnzA,
        a.valA, a.rowA, a.colA, a.descrB, a.nnzB, a.valB, a.rowB, a.colB, a.descrC, a.valC, a.rowC, a.colC,
        a.workspace);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    if (!CountsFit(a.m, a.n, a.descrA, a.nnzA, a.descrB, a.nnzB, a.descrC)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    a.context = Csrgeam2ToInternalHandle(a.handle);
    if (!ScalarLocationMatches(a.alpha, a.context->pointerMode) ||
        !ScalarLocationMatches(a.beta, a.context->pointerMode)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const bool hasOut = a.nnzA != 0 || a.nnzB != 0;
    const auto location = ValidateDeviceLocations({a.rowA, a.rowB, a.rowC,
        a.nnzA ? a.colA : nullptr, a.nnzB ? a.colB : nullptr, hasOut ? a.colC : nullptr,
        a.nnzA ? a.valA : nullptr, a.nnzB ? a.valB : nullptr, hasOut ? a.valC : nullptr, a.workspace});
    if (location != ACL_SPARSE_STATUS_SUCCESS) {
        return location;
    }
    if (WorkspaceTooSmall(a.context, a.workspace, rowBytes)) {
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }
    const auto inputs = MakeCcsrgeam2Inputs(a, rowBytes);
    if (AliasedWithInputs({{a.workspace, rowBytes}, {a.valC, minOut * sizeof(*a.valC)},
                           {a.colC, minOut * sizeof(*a.colC)}}, inputs)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static Ccsrgeam2CheckedPath SelectCheckedPath(const Ccsrgeam2Args &a, uint32_t &itemsPerBlock, uint32_t &blocks)
{
    blocks = CheckedTileBlocks(a.context->stream, a.m, a.nnzA, a.nnzB, itemsPerBlock);
    // On Ascend 950, prefer lean AIV_ONLY validation+compute over 2-entry proof for m <= 4096.
    if (blocks && a.nnzA == int64_t(a.m) * 2 && a.nnzB == a.nnzA && GetUbSize() >= kCcsrgeam2GeneralMinUbBytes) {
        blocks = 0;
    }
    if (a.m == 0 || a.n == 0 || (a.nnzA == 0 && a.nnzB == 0)) {
        return blocks ? Ccsrgeam2CheckedPath::TILES : Ccsrgeam2CheckedPath::NONE;
    }
    if (CanCheckedSmall(a.context->stream, a.m, a.n, a.nnzA, a.nnzB)) {
        blocks = 1;
        return Ccsrgeam2CheckedPath::SMALL;
    }
    if (blocks) {
        return Ccsrgeam2CheckedPath::TILES;
    }
    blocks = CheckedSub8Blocks(a.context->stream, a.m, a.n, a.nnzA, a.nnzB, a.valA, a.valB, a.valC, itemsPerBlock);
    if (blocks) {
        return Ccsrgeam2CheckedPath::SUB8;
    }
    blocks = CheckedW8Blocks(a.context->stream, a.m, a.n, a.nnzA, a.nnzB, a.colA, a.colB, a.valA, a.valB,
                             a.colC, a.valC, itemsPerBlock);
    if (blocks) {
        return Ccsrgeam2CheckedPath::W8;
    }
    blocks = CheckedGeneralBlocks(a.context->stream, a.m, a.n, a.nnzA, a.nnzB, a.colA, a.colB, a.valA, a.valB,
                                  a.colC, a.valC, itemsPerBlock);
    return blocks ? Ccsrgeam2CheckedPath::GENERAL : Ccsrgeam2CheckedPath::NONE;
}

static aclsparseStatus_t FallbackValidateAndSplit(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    Ccsrgeam2TilingData &tiling, uint32_t &blocks, bool &provenPairs, bool *provenSub8)
{
    uint32_t count = 0;
    const auto st = CheckDeviceCsr(a.context->stream, a.m, a.n, a.nnzA, a.nnzB, tiling.baseA, tiling.baseB,
                                   tiling.baseC, a.rowA, a.colA, a.rowB, a.colB, a.rowC, a.workspace, count,
                                   &provenPairs, provenSub8);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (count > check.disjointOutputLimit) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ComputeBlockSplits("aclsparseCcsrgeam2", a.m, blocks, tiling.itemsPerBlock, tiling.cooperative);
}

static aclsparseStatus_t ComputeUncheckedBlocks(const Ccsrgeam2Args &a, bool singleOperand,
    Ccsrgeam2TilingData &tiling, uint32_t &blocks)
{
    const bool sub8Spread = !singleOperand && a.nnzA > 0 && a.nnzB > 0 && a.m > 512 && a.m <= 2048 &&
                            int64_t(a.nnzA) + a.nnzB >= 4LL * a.m && int64_t(a.nnzA) + a.nnzB <= 16384;
    const bool tinySpread = !sub8Spread && !singleOperand && a.nnzA > 0 && a.nnzB > 0 && a.m > 512 &&
                            a.m <= 4096 && int64_t(a.nnzA) + a.nnzB <= 16384;
    if (sub8Spread || tinySpread) {
        const uint32_t aivCores = GetAivCoreCount();
        if (!aivCores) {
            return ACL_SPARSE_STATUS_INTERNAL_ERROR;
        }
        const uint32_t rowsPerCore = sub8Spread ? 64u : 256u;
        blocks = std::min(aivCores, CeilDiv(static_cast<uint32_t>(a.m), rowsPerCore));
        tiling.itemsPerBlock = CeilDiv(static_cast<uint32_t>(a.m), blocks);
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const int workItems = singleOperand ? std::max(a.nnzA, a.nnzB) : a.m;
    return ComputeBlockSplits("aclsparseCcsrgeam2", workItems, blocks, tiling.itemsPerBlock,
                              !singleOperand && tiling.cooperative);
}

static aclsparseStatus_t FillCcsrgeam2Tiling(const Ccsrgeam2Args &a, Ccsrgeam2TilingData &tiling)
{
    const int inputEntriesPerRow = a.m >= 4096 ? 32 : 64;
    tiling.cooperative = PreferWarpRows(a.m, a.nnzA, a.nnzB, inputEntriesPerRow);
    tiling.m = a.m;
    tiling.nnzA = a.nnzA;
    tiling.nnzB = a.nnzB;
    tiling.baseA = Csrgeam2GetBase(a.descrA);
    tiling.baseB = Csrgeam2GetBase(a.descrB);
    tiling.baseC = Csrgeam2GetBase(a.descrC);
    if (a.context->pointerMode == ACL_SPARSE_POINTER_MODE_HOST) {
        tiling.alpha = {a.alpha->real, a.alpha->imag};
        tiling.beta = {a.beta->real, a.beta->imag};
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (a.context->pointerMode == ACL_SPARSE_POINTER_MODE_DEVICE) {
        tiling.alphaPtr = reinterpret_cast<uint64_t>(a.alpha);
        tiling.betaPtr = reinterpret_cast<uint64_t>(a.beta);
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    return ACL_SPARSE_STATUS_INVALID_VALUE;
}

static aclsparseStatus_t RunCheckedSub8Path(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    Ccsrgeam2TilingData &tiling, uint32_t &blocks, bool &provenPairs, bool &provenSub8, bool &done)
{
    ccsrgeam2_checked_sub8_1b_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
        ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks, a.context->stream);
    const uint32_t warpFlags = blocks * 16u;
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks * kCsrgeam2MaxValidationWarpsPerBlock> flags{};
    if (!SyncAndReadFlags(a.context->stream, a.workspace, flags.data(), warpFlags)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    bool invalid = false;
    for (uint32_t i = 0; i < warpFlags; ++i) {
        invalid |= (flags[i] != 0u);
    }
    if (!invalid) {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        ccsrgeam2_compute_sub8_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
            ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, blocks, a.context->stream);
        done = true;
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ?
            ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return FallbackValidateAndSplit(a, check, tiling, blocks, provenPairs, &provenSub8);
}

static aclsparseStatus_t RunCheckedW8Path(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    Ccsrgeam2TilingData &tiling, uint32_t &blocks, bool &provenPairs, bool &done)
{
    ccsrgeam2_checked_w8_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
        ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks, a.context->stream);
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks> flags{};
    if (!SyncAndReadFlags(a.context->stream, a.workspace, flags.data(), blocks)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    bool invalid = false;
    for (uint32_t i = 0; i < blocks; ++i) {
        invalid |= (flags[i] != 0u);
    }
    if (!invalid) {
        done = true;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    return FallbackValidateAndSplit(a, check, tiling, blocks, provenPairs, nullptr);
}

static aclsparseStatus_t TryCheckedW32SplitPath(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    const Ccsrgeam2TilingData &tiling, uint32_t blocks, bool &done)
{
    const uint32_t checkBlocks = std::min(blocks, 16u);
    const uint32_t warpFlags = checkBlocks * 16u;
    if (warpFlags > static_cast<uint32_t>(a.m) + 1u) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    ccsrgeam2_check_w32_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.rowB), ToGm(a.colB), ToGm(a.rowC),
                                  ToGm(a.workspace), tiling, check, checkBlocks, a.context->stream);
    std::array<uint32_t, 256> modeFlags{};
    if (!SyncAndReadFlags(a.context->stream, a.workspace, modeFlags.data(), warpFlags)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    const uint32_t mode = modeFlags[0];
    bool allMatch = mode >= 1u && mode <= 3u;
    for (uint32_t i = 1; i < warpFlags; ++i) {
        allMatch &= (modeFlags[i] == mode);
    }
    if (!allMatch) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const uint32_t writeBlocks = mode == 3u ? blocks : std::min(blocks, 32u);
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ccsrgeam2_write_w32_kernel_do(ToGm(a.colA), ToGm(a.valA), ToGm(a.colB), ToGm(a.valB),
                                  ToGm(a.colC), ToGm(a.valC), tiling, mode, writeBlocks, a.context->stream);
    done = true;
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ?
        ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

static aclsparseStatus_t TryCheckedMixedMedPath(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    const Ccsrgeam2TilingData &tiling, uint32_t blocks, bool &done)
{
    ccsrgeam2_checked_mixed_med_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
        ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks, a.context->stream);
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks> mixedFlags{};
    if (!SyncAndReadFlags(a.context->stream, a.workspace, mixedFlags.data(), blocks)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    bool invalid = false;
    for (uint32_t i = 0; i < blocks; ++i) {
        invalid |= (mixedFlags[i] != 0u);
    }
    if (!invalid) {
        done = true;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static bool SupportsCheckedW32Fast(const Ccsrgeam2Args &a, uint32_t itemsPerBlock)
{
    // Preserve the tuned split-W32 and mixed-medium UB thresholds independently.
    constexpr uint32_t splitW32MaxItems = 80;
    constexpr uint32_t mixedMediumMaxItems = 340;
    constexpr uint64_t splitW32MinUbBytes = 96 * 1024;
    const uintptr_t align16 = reinterpret_cast<uintptr_t>(a.colA) | reinterpret_cast<uintptr_t>(a.colB) |
                              reinterpret_cast<uintptr_t>(a.valC);
    const uintptr_t align8 = reinterpret_cast<uintptr_t>(a.valA) | reinterpret_cast<uintptr_t>(a.valB) |
                             reinterpret_cast<uintptr_t>(a.colC);
    const bool ubOk = (itemsPerBlock <= splitW32MaxItems && GetUbSize() >= splitW32MinUbBytes) ||
                      (itemsPerBlock > splitW32MaxItems && itemsPerBlock <= mixedMediumMaxItems &&
                       GetUbSize() >= kCcsrgeam2GeneralMinUbBytes);
    return a.n < INT32_MAX && !(align16 & 15u) && !(align8 & 7u) && a.nnzA == a.nnzB &&
           a.nnzA == int64_t(a.m) * kCsrgeam2WarpSize && a.m <= INT32_MAX / (2 * kCsrgeam2WarpSize) && ubOk;
}

static aclsparseStatus_t TryCheckedW32FastPath(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    const Ccsrgeam2TilingData &tiling, uint32_t blocks, bool &done)
{
    if (!SupportsCheckedW32Fast(a, tiling.itemsPerBlock)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (tiling.itemsPerBlock <= 80 &&
        !(reinterpret_cast<uintptr_t>(a.valA) & 15u) && !(reinterpret_cast<uintptr_t>(a.valB) & 15u)) {
        return TryCheckedW32SplitPath(a, check, tiling, blocks, done);
    }
    if (tiling.itemsPerBlock > 80) {
        return TryCheckedMixedMedPath(a, check, tiling, blocks, done);
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static bool LaunchCheckedTilesKernel(const Ccsrgeam2Args &a, const Ccsrgeam2CheckedTiles &check,
    const Ccsrgeam2TilingData &tiling, uint32_t blocks)
{
    constexpr int32_t width = kCsrgeam2WarpSize;
    constexpr int32_t span = width + width / 2;
    const uintptr_t inAddr = reinterpret_cast<uintptr_t>(a.valA) | reinterpret_cast<uintptr_t>(a.valB);
    const uintptr_t outAddr = reinterpret_cast<uintptr_t>(a.colC) | reinterpret_cast<uintptr_t>(a.valC);
    if (a.nnzA == int64_t(a.m) * width && a.nnzB == a.nnzA && !(tiling.baseA | tiling.baseB | tiling.baseC) &&
        tiling.itemsPerBlock <= kCcsrgeam2StageRows && int64_t(a.m) * span <= check.disjointOutputLimit &&
        !(inAddr & 7u) && !(outAddr & 31u) && GetUbSize() >= kCcsrgeam2StageMinUbBytes) {
        ccsrgeam2_checked_staged_overlap_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB),
            ToGm(a.colB), ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks,
            a.context->stream);
        return false;
    }
    return ccsrgeam2_checked_tiles_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB),
        ToGm(a.colB), ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks,
        a.context->stream);
}

static aclsparseStatus_t RunCheckedTilesOrStagedPath(const Ccsrgeam2Args &a, Ccsrgeam2CheckedPath path,
    const Ccsrgeam2CheckedTiles &check, Ccsrgeam2TilingData &tiling, uint32_t &blocks, bool &provenPairs, bool &done)
{
    bool needsNumeric = false;
    if (path == Ccsrgeam2CheckedPath::SMALL) {
        ccsrgeam2_checked_small_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
            ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, a.context->stream);
    } else if (path == Ccsrgeam2CheckedPath::GENERAL) {
        ccsrgeam2_checked_staged_general_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB),
            ToGm(a.colB), ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, check, blocks,
            a.context->stream);
    } else {
        const auto fastSt = TryCheckedW32FastPath(a, check, tiling, blocks, done);
        if (fastSt != ACL_SPARSE_STATUS_SUCCESS || done) {
            return fastSt;
        }
        needsNumeric = LaunchCheckedTilesKernel(a, check, tiling, blocks);
    }
    std::array<uint32_t, kCsrgeam2MaxValidationBlocks> flags{};
    if (!SyncAndReadFlags(a.context->stream, a.workspace, flags.data(), blocks)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    bool retry = false;
    for (uint32_t i = 0; i < blocks; ++i) {
        if (flags[i] == kCcsrgeam2NeedsGeneralValidation) {
            retry = true;
        } else if (flags[i]) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    if (!retry && !needsNumeric) {
        done = true;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    return retry ? FallbackValidateAndSplit(a, check, tiling, blocks, provenPairs, nullptr)
                 : ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t LaunchCcsrgeam2Numeric(const Ccsrgeam2Args &a, const Ccsrgeam2TilingData &tiling,
    uint32_t blocks, bool checkedBlocks, bool provenPairs, bool provenSub8)
{
    const uintptr_t pairValues = reinterpret_cast<uintptr_t>(a.valA) | reinterpret_cast<uintptr_t>(a.valB) |
                                 reinterpret_cast<uintptr_t>(a.colC);
    const uintptr_t sub8Vals = reinterpret_cast<uintptr_t>(a.valA) | reinterpret_cast<uintptr_t>(a.valB) |
                               reinterpret_cast<uintptr_t>(a.valC);
    if (provenPairs && !(pairValues & 7u) && !(reinterpret_cast<uintptr_t>(a.valC) & 15u)) {
        ccsrgeam2_write_disjoint_pairs_kernel_do(ToGm(a.colA), ToGm(a.valA), ToGm(a.colB), ToGm(a.valB),
                                                 ToGm(a.colC), ToGm(a.valC), tiling, blocks, a.context->stream);
    } else if (provenSub8 && !(sub8Vals & 7u)) {
        ccsrgeam2_compute_sub8_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
            ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, blocks, a.context->stream);
    } else {
        ccsrgeam2_compute_kernel_do(ToGm(a.rowA), ToGm(a.colA), ToGm(a.valA), ToGm(a.rowB), ToGm(a.colB),
            ToGm(a.valB), ToGm(a.rowC), ToGm(a.colC), ToGm(a.valC), tiling, blocks, a.context->stream);
    }
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS ||
        (checkedBlocks && aclrtSynchronizeStream(a.context->stream) != ACL_SUCCESS)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t PrepareCheckedOrValidate(const Ccsrgeam2Args &a, size_t rowBytes, size_t minOut,
    uint32_t checkedBlocks, Ccsrgeam2CheckedTiles &check, bool &provenPairs, bool &provenSub8)
{
    const auto inputs = MakeCcsrgeam2Inputs(a, rowBytes);
    if (checkedBlocks) {
        const uint32_t upper = uint32_t(std::min<int64_t>(int64_t(a.nnzA) + a.nnzB,
                                                          INT32_MAX - Csrgeam2GetBase(a.descrC)));
        const std::initializer_list<Csrgeam2Region> inList = {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                                                              inputs[5], inputs[6], inputs[7], inputs[8]};
        check = {reinterpret_cast<uint64_t>(a.workspace), a.n,
                 DisjointOutputLimit(uint32_t(minOut), upper, a.valC, a.colC, {a.workspace, rowBytes}, inList)};
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t count = 0;
    const auto checked = CheckDeviceCsr(a.context->stream, a.m, a.n, a.nnzA, a.nnzB, Csrgeam2GetBase(a.descrA),
        Csrgeam2GetBase(a.descrB), Csrgeam2GetBase(a.descrC), a.rowA, a.colA, a.rowB, a.colB, a.rowC,
        a.workspace, count, &provenPairs, &provenSub8);
    if (checked != ACL_SPARSE_STATUS_SUCCESS) {
        return checked;
    }
    if (count != minOut && AliasedWithInputs({{a.workspace, rowBytes}, {a.valC, size_t(count) * sizeof(*a.valC)},
                                              {a.colC, size_t(count) * sizeof(*a.colC)}}, inputs)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ExecuteCcsrgeam2(const Ccsrgeam2Args &a, size_t rowBytes, size_t minOut)
{
    Ccsrgeam2TilingData tiling{};
    uint32_t checkedBlocks = 0;
    const auto path = SelectCheckedPath(a, tiling.itemsPerBlock, checkedBlocks);
    Ccsrgeam2CheckedTiles check{};
    bool provenPairs = false;
    bool provenSub8 = false;
    const auto prepSt = PrepareCheckedOrValidate(a, rowBytes, minOut, checkedBlocks, check, provenPairs, provenSub8);
    if (prepSt != ACL_SPARSE_STATUS_SUCCESS || a.m == 0 || a.n == 0 || (a.nnzA == 0 && a.nnzB == 0)) {
        return prepSt;
    }
    const auto tilingSt = FillCcsrgeam2Tiling(a, tiling);
    if (tilingSt != ACL_SPARSE_STATUS_SUCCESS) {
        return tilingSt;
    }
    uint32_t blocks = checkedBlocks;
    if (!blocks) {
        const auto splitSt = ComputeUncheckedBlocks(a, (a.nnzA == 0) != (a.nnzB == 0), tiling, blocks);
        if (splitSt != ACL_SPARSE_STATUS_SUCCESS) {
            return splitSt;
        }
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (checkedBlocks) {
        bool done = false;
        aclsparseStatus_t st = ACL_SPARSE_STATUS_SUCCESS;
        if (path == Ccsrgeam2CheckedPath::SUB8) {
            st = RunCheckedSub8Path(a, check, tiling, blocks, provenPairs, provenSub8, done);
        } else if (path == Ccsrgeam2CheckedPath::W8) {
            st = RunCheckedW8Path(a, check, tiling, blocks, provenPairs, done);
        } else {
            st = RunCheckedTilesOrStagedPath(a, path, check, tiling, blocks, provenPairs, done);
        }
        if (st != ACL_SPARSE_STATUS_SUCCESS || done) {
            return st;
        }
    }
    return LaunchCcsrgeam2Numeric(a, tiling, blocks, checkedBlocks != 0, provenPairs, provenSub8);
}

}  // namespace

// ============================================================================
// Public APIs
// ============================================================================
extern "C" {

aclsparseStatus_t aclsparseScsrgeam2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n, const float *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const float *csrSortedValA, const int *csrSortedRowPtrA, const int *csrSortedColIndA, const float *beta,
    const aclsparseMatDescr_t descrB, int nnzB, const float *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, const float *csrSortedValC,
    const int *csrSortedRowPtrC, const int *csrSortedColIndC, size_t *pBufferSizeInBytes)
{
    (void)csrSortedValA;
    (void)csrSortedValB;
    (void)csrSortedValC;
    (void)csrSortedRowPtrC;
    (void)csrSortedColIndC;
    return QueryCsrgeam2Workspace("aclsparseScsrgeam2_bufferSizeExt", handle, m, n, alpha, descrA, nnzA,
        csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB,
        descrC, pBufferSizeInBytes);
}

aclsparseStatus_t aclsparseCcsrgeam2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n, const aclsparseComplex64 *alpha, const aclsparseMatDescr_t descrA,
    int nnzA, const aclsparseComplex64 *csrSortedValA, const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const aclsparseComplex64 *beta, const aclsparseMatDescr_t descrB, int nnzB,
    const aclsparseComplex64 *csrSortedValB, const int *csrSortedRowPtrB, const int *csrSortedColIndB,
    const aclsparseMatDescr_t descrC, const aclsparseComplex64 *csrSortedValC, const int *csrSortedRowPtrC,
    const int *csrSortedColIndC, size_t *pBufferSizeInBytes)
{
    return QueryCsrgeam2Workspace("aclsparseCcsrgeam2_bufferSizeExt", handle, m, n, alpha, descrA, nnzA,
        csrSortedRowPtrA, csrSortedColIndA, beta, descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB,
        descrC, pBufferSizeInBytes, csrSortedValA, csrSortedValB, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC);
}

aclsparseStatus_t aclsparseXcsrgeam2Nnz(
    aclsparseHandle_t handle, int m, int n, const aclsparseMatDescr_t descrA, int nnzA, const int *csrSortedRowPtrA,
    const int *csrSortedColIndA, const aclsparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, int *csrSortedRowPtrC, int *nnzTotalDevHostPtr,
    void *workspace)
{
    const auto handleStatus = ValidateCsrgeam2Handle(handle);
    if (handleStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return handleStatus;
    }
    const auto st = ValidateNnzParams(m, n, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA,
        descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr, workspace);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    auto *context = Csrgeam2ToInternalHandle(handle);
    const auto memSt = ValidateNnzMemoryContract(context, m, n, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA,
        descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC, nnzTotalDevHostPtr, workspace);
    if (memSt != ACL_SPARSE_STATUS_SUCCESS) {
        return memSt;
    }

    const bool checkInCount = nnzA > 0 && nnzB > 0 &&
                              (PreferWarpRows(m, nnzA, nnzB, 64) || m >= 4096) &&
                              int64_t(nnzA) + nnzB <= INT32_MAX - Csrgeam2GetBase(descrC);
    if (!checkInCount) {
        uint32_t checkedCount = 0;
        const auto checked = CheckDeviceCsr(context->stream, m, n, nnzA, nnzB, Csrgeam2GetBase(descrA),
            Csrgeam2GetBase(descrB), Csrgeam2GetBase(descrC), csrSortedRowPtrA, csrSortedColIndA,
            csrSortedRowPtrB, csrSortedColIndB, nullptr, workspace, checkedCount);
        if (checked != ACL_SPARSE_STATUS_SUCCESS) {
            return checked;
        }
    }

    if (m == 0 || n == 0) {
        OP_LOGD("aclsparseXcsrgeam2Nnz", "empty matrix (m=%d, n=%d), nnzC=0", m, n);
        return FillEmptyCRowPtrC(context, context->stream, csrSortedRowPtrC, nnzTotalDevHostPtr,
                                 m == 0 ? 0 : static_cast<int32_t>(m), Csrgeam2GetBase(descrC));
    }

    OP_LOGD("aclsparseXcsrgeam2Nnz", "params OK: m=%d, n=%d, nnzA=%d, nnzB=%d", m, n, nnzA, nnzB);
    return LaunchNnzKernel(handle, m, n, checkInCount, descrA, nnzA, csrSortedRowPtrA, csrSortedColIndA,
                           descrB, nnzB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedRowPtrC,
                           nnzTotalDevHostPtr, workspace);
}

aclsparseStatus_t aclsparseScsrgeam2(
    aclsparseHandle_t handle, int m, int n, const float *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const float *csrSortedValA, const int *csrSortedRowPtrA, const int *csrSortedColIndA, const float *beta,
    const aclsparseMatDescr_t descrB, int nnzB, const float *csrSortedValB, const int *csrSortedRowPtrB,
    const int *csrSortedColIndB, const aclsparseMatDescr_t descrC, float *csrSortedValC,
    int *csrSortedRowPtrC, int *csrSortedColIndC, void *pBuffer)
{
    if (handle == nullptr) {
        OP_LOGE("aclsparseScsrgeam2", "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }

    aclsparseStatus_t st = ValidateCsrgeam2Compute("aclsparseScsrgeam2", false, m, n, alpha, beta,
        descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA,
        descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB,
        descrC, csrSortedValC, csrSortedRowPtrC, csrSortedColIndC, pBuffer);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (m == 0 || n == 0) {
        OP_LOGD("aclsparseScsrgeam2", "empty matrix (m=%d, n=%d), skip kernel", m, n);
        return ACL_SPARSE_STATUS_SUCCESS;
    }

    OP_LOGD("aclsparseScsrgeam2", "params OK: m=%d, n=%d, nnzA=%d, nnzB=%d", m, n, nnzA, nnzB);
    return LaunchComputeKernel(handle, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA,
        beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC,
        csrSortedRowPtrC, csrSortedColIndC, pBuffer);
}

aclsparseStatus_t aclsparseCcsrgeam2(
    aclsparseHandle_t handle, int m, int n, const aclsparseComplex64 *alpha,
    const aclsparseMatDescr_t descrA, int nnzA, const aclsparseComplex64 *csrSortedValA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA, const aclsparseComplex64 *beta,
    const aclsparseMatDescr_t descrB, int nnzB, const aclsparseComplex64 *csrSortedValB,
    const int *csrSortedRowPtrB, const int *csrSortedColIndB, const aclsparseMatDescr_t descrC,
    aclsparseComplex64 *csrSortedValC, int *csrSortedRowPtrC, int *csrSortedColIndC, void *pBuffer)
{
    Ccsrgeam2Args args{handle, nullptr, m, n, alpha, descrA, nnzA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA,
        beta, descrB, nnzB, csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC,
        csrSortedRowPtrC, csrSortedColIndC, pBuffer};
    const size_t rowBytes = (static_cast<size_t>(std::max(m, 0)) + 1) * sizeof(int32_t);
    const size_t minOut = static_cast<size_t>(std::max(0, std::max(nnzA, nnzB)));
    const auto validSt = ValidateCcsrgeam2Inputs(args, rowBytes, minOut);
    if (validSt != ACL_SPARSE_STATUS_SUCCESS) {
        return validSt;
    }
    const bool singleOperand = (nnzA == 0) != (nnzB == 0);
    const uint32_t singleBlocks = singleOperand ? CheckedSingleBlocks(args.context->stream, m, uint32_t(minOut)) : 0;
    if (singleBlocks) {
        const bool useA = nnzB == 0;
        const Ccsrgeam2SingleTilingData t{m, n, static_cast<int32_t>(minOut),
            Csrgeam2GetBase(useA ? descrA : descrB), Csrgeam2GetBase(useA ? descrB : descrA),
            Csrgeam2GetBase(descrC), {}, 0};
        return LaunchCheckedSingle(args.context, t, useA ? alpha : beta,
            useA ? csrSortedRowPtrA : csrSortedRowPtrB, useA ? csrSortedRowPtrB : csrSortedRowPtrA,
            useA ? csrSortedColIndA : csrSortedColIndB, useA ? csrSortedValA : csrSortedValB,
            csrSortedRowPtrC, csrSortedColIndC, csrSortedValC, pBuffer, singleBlocks);
    }
    return ExecuteCcsrgeam2(args, rowBytes, minOut);
}

}  // extern "C"
