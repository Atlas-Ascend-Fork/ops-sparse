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
 * \file cgtsv2_nopivot_host.cpp
 * \brief aclsparseCgtsv2_nopivot / aclsparseCgtsv2_nopivot_bufferSizeExt host implementation (arch35).
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "cgtsv2_nopivot_kernel.h"

static_assert(sizeof(aclsparseComplex64) == 8U, "aclsparseComplex64 must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0U, "aclsparseComplex64 real offset must be 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4U, "aclsparseComplex64 imag offset must be 4");

namespace {

bool IsAddressSpanRepresentable(const void *address, size_t bytes)
{
    if (address == nullptr || bytes == 0U) {
        return false;
    }
    if (bytes > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(address);
    return base <= std::numeric_limits<uintptr_t>::max() - (bytes - 1U);
}

bool RangesOverlap(const void *ptrA, size_t bytesA, const void *ptrB, size_t bytesB)
{
    if (bytesA == 0U || bytesB == 0U) {
        return false;
    }
    const uintptr_t startA = reinterpret_cast<uintptr_t>(ptrA);
    const uintptr_t endA = startA + (bytesA - 1U);
    const uintptr_t startB = reinterpret_cast<uintptr_t>(ptrB);
    const uintptr_t endB = startB + (bytesB - 1U);
    return startA <= endB && startB <= endA;
}

aclsparseStatus_t ValidateHandleAndStream(
    const char *tag,
    aclsparseHandle_t handle,
    aclrtStream &stream)
{
    if (handle == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tag, "handle");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    const aclsparseStatus_t streamStatus = aclsparseGetStream(handle, &stream);
    if (streamStatus != ACL_SPARSE_STATUS_SUCCESS) {
        const std::string reason =
            "Pass a valid ACLSparse handle created by aclsparseCreate. aclsparseGetStream returned status " +
            std::to_string(static_cast<int>(streamStatus));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tag, "handle", "invalid handle", reason.c_str());
    }
    return streamStatus;
}

aclsparseStatus_t CheckRequiredPointer(const char *tag, const char *paramName, const void *ptr)
{
    if (ptr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tag, paramName);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t CheckBufferSpan(const char *tag, const char *paramName, const void *ptr, size_t bytes)
{
    if (!IsAddressSpanRepresentable(ptr, bytes)) {
        const std::string val =
            "addr=" + std::to_string(reinterpret_cast<uintptr_t>(ptr)) +
            ", bytes=" + std::to_string(bytes);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, paramName, val.c_str(), "address span exceeds addressable range or ptrdiff_t max");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

struct NamedBuffer {
    const char *name;
    const void *ptr;
    size_t bytes;
};

aclsparseStatus_t CheckBufferNoOverlap(
    const char *tag,
    const NamedBuffer &lhs,
    const NamedBuffer &rhs)
{
    if (RangesOverlap(lhs.ptr, lhs.bytes, rhs.ptr, rhs.bytes)) {
        const std::string paramPair = std::string(lhs.name) + "/" + rhs.name;
        const std::string val =
            std::string(lhs.name) + "(addr=" + std::to_string(reinterpret_cast<uintptr_t>(lhs.ptr)) +
            ", bytes=" + std::to_string(lhs.bytes) + "), " +
            rhs.name + "(addr=" + std::to_string(reinterpret_cast<uintptr_t>(rhs.ptr)) +
            ", bytes=" + std::to_string(rhs.bytes) + ")";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, paramPair.c_str(), val.c_str(), "input/output/workspace buffers must not overlap");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateDimensions(const char *tag, int m, int nrhs, int ldb)
{
    if (m < cgtsv2_nopivot::kMinRows) {
        const std::string reason = "m must be >= " + std::to_string(cgtsv2_nopivot::kMinRows);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, "m", std::to_string(m).c_str(), reason.c_str());
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (nrhs < 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, "nrhs", std::to_string(nrhs).c_str(), "nrhs must be >= 1");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (ldb < m) {
        const std::string reason = "ldb must be >= m (" + std::to_string(m) + ")";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, "ldb", std::to_string(ldb).c_str(), reason.c_str());
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateDimsAndSpans(
    const char *tag,
    int m, int nrhs, int ldb,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    const aclsparseComplex64 *B,
    size_t &workspaceBytes,
    size_t &coeffBytes,
    size_t &bBytes)
{
    aclsparseStatus_t st = ValidateDimensions(tag, m, nrhs, ldb);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const NamedBuffer ptrChecks[] = {{"dl", dl, 0U}, {"d", d, 0U}, {"du", du, 0U}, {"B", B, 0U}};
    for (const NamedBuffer &buf : ptrChecks) {
        st = CheckRequiredPointer(tag, buf.name, buf.ptr);
        if (st != ACL_SPARSE_STATUS_SUCCESS) {
            return st;
        }
    }
    if (!cgtsv2_nopivot::ComputeWorkspaceBytes(m, nrhs, ldb, workspaceBytes)) {
        const std::string val =
            "m=" + std::to_string(m) + ", nrhs=" + std::to_string(nrhs) + ", ldb=" + std::to_string(ldb);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            tag, "m/nrhs/ldb", val.c_str(), "dimension or byte-size calculation overflowed");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    coeffBytes = static_cast<size_t>(m) * cgtsv2_nopivot::kComplexBytes;
    bBytes = static_cast<size_t>(ldb) * static_cast<size_t>(nrhs) * cgtsv2_nopivot::kComplexBytes;
    const NamedBuffer spanChecks[] = {
        {"dl", dl, coeffBytes}, {"d", d, coeffBytes}, {"du", du, coeffBytes}, {"B", B, bBytes}};
    for (const NamedBuffer &buf : spanChecks) {
        st = CheckBufferSpan(tag, buf.name, buf.ptr, buf.bytes);
        if (st != ACL_SPARSE_STATUS_SUCCESS) {
            return st;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateNonOverlappingArrays(
    const char *tag,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    const aclsparseComplex64 *B,
    size_t coeffBytes,
    size_t bBytes)
{
    const NamedBuffer bufs[] = {
        {"dl", dl, coeffBytes}, {"d", d, coeffBytes}, {"du", du, coeffBytes}, {"B", B, bBytes}};
    constexpr size_t kBufCount = sizeof(bufs) / sizeof(bufs[0]);
    for (size_t i = 0U; i < kBufCount; ++i) {
        for (size_t j = i + 1U; j < kBufCount; ++j) {
            const aclsparseStatus_t st = CheckBufferNoOverlap(tag, bufs[i], bufs[j]);
            if (st != ACL_SPARSE_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateCommon(
    const char *tag,
    aclsparseHandle_t handle,
    int m, int nrhs,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    const aclsparseComplex64 *B,
    int ldb,
    aclrtStream &stream,
    size_t &workspaceBytes,
    size_t &coeffBytes,
    size_t &bBytes)
{
    aclsparseStatus_t st = ValidateHandleAndStream(tag, handle, stream);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    st = ValidateDimsAndSpans(tag, m, nrhs, ldb, dl, d, du, B, workspaceBytes, coeffBytes, bBytes);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ValidateNonOverlappingArrays(tag, dl, d, du, B, coeffBytes, bBytes);
}

aclsparseStatus_t ValidateWorkspaceBuffer(
    const void *pBuffer,
    size_t wsBytes,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    const aclsparseComplex64 *B,
    size_t coeffBytes,
    size_t bBytes)
{
    constexpr const char *kTag = "aclsparseCgtsv2_nopivot";
    aclsparseStatus_t st = CheckRequiredPointer(kTag, "pBuffer", pBuffer);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const uintptr_t wsAddr = reinterpret_cast<uintptr_t>(pBuffer);
    if ((wsAddr % cgtsv2_nopivot::kWorkspaceAlignment) != 0U) {
        const std::string addrStr = std::to_string(wsAddr);
        const std::string reason =
            "pBuffer must be " + std::to_string(cgtsv2_nopivot::kWorkspaceAlignment) + "-byte aligned";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kTag, "pBuffer", addrStr.c_str(), reason.c_str());
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    st = CheckBufferSpan(kTag, "pBuffer", pBuffer, wsBytes);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const NamedBuffer wsBuf{"pBuffer", pBuffer, wsBytes};
    const NamedBuffer others[] = {
        {"dl", dl, coeffBytes}, {"d", d, coeffBytes}, {"du", du, coeffBytes}, {"B", B, bBytes}};
    for (const NamedBuffer &other : others) {
        st = CheckBufferNoOverlap(kTag, wsBuf, other);
        if (st != ACL_SPARSE_STATUS_SUCCESS) {
            return st;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

uint32_t ResolveEffectiveAivCores(aclrtStream stream)
{
    uint32_t cores = GetAivCoreCount();
    if (cores == 0U) {
        return 0U;
    }
    uint32_t limit = 0U;
    if (stream != nullptr &&
        aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS &&
        limit > 0U) {
        cores = std::min(cores, limit);
    }
    limit = 0U;
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS &&
        limit > 0U) {
        cores = std::min(cores, limit);
    }
    int32_t devId = 0;
    limit = 0U;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS &&
        aclrtGetDeviceResLimit(devId, ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS &&
        limit > 0U) {
        cores = std::min(cores, limit);
    }
    return cores;
}

uint32_t SelectPathMode(int m, int nrhs, uint32_t aivCoreNum)
{
    if (m <= cgtsv2_nopivot::kWarpPcrMaxM) {
        return (static_cast<uint32_t>(nrhs) <= aivCoreNum)
                   ? cgtsv2_nopivot::PATH_WARP_PCR
                   : cgtsv2_nopivot::PATH_SMALL_M_MANY_RHS;
    }
    if (m <= cgtsv2_nopivot::kUbPcr64MaxM) {
        return cgtsv2_nopivot::PATH_UB_PCR_64;
    }
    if (m <= cgtsv2_nopivot::kUbPcr128MaxM) {
        return cgtsv2_nopivot::PATH_UB_PCR_128;
    }
    if (m <= cgtsv2_nopivot::kUbPcr256MaxM) {
        return cgtsv2_nopivot::PATH_UB_PCR_256;
    }
    if (m <= cgtsv2_nopivot::kSubstruct128MaxM) {
        return cgtsv2_nopivot::PATH_SUBSTRUCT_128;
    }
    if (m <= cgtsv2_nopivot::kSubstruct256MaxM) {
        return cgtsv2_nopivot::PATH_SUBSTRUCT_256;
    }
    if (m <= cgtsv2_nopivot::kSubstruct512MaxM) {
        return cgtsv2_nopivot::PATH_SUBSTRUCT_512;
    }
    return cgtsv2_nopivot::PATH_LARGE_M;
}

Cgtsv2NopivotTilingData BuildTilingData(int m, int nrhs, int ldb, uint32_t aivCoreNum)
{
    const uint32_t pathMode = SelectPathMode(m, nrhs, aivCoreNum);
    uint32_t numBlocks = std::min(static_cast<uint32_t>(nrhs), aivCoreNum);
    if (pathMode == cgtsv2_nopivot::PATH_SMALL_M_MANY_RHS || pathMode == cgtsv2_nopivot::PATH_LARGE_M) {
        const uint32_t rhsBlocks = CeilDiv<uint32_t>(
            static_cast<uint32_t>(nrhs), cgtsv2_nopivot::kLargeRhsThreads);
        numBlocks = std::max(1U, std::min(rhsBlocks, aivCoreNum));
    }
    Cgtsv2NopivotTilingData tiling{};
    tiling.m = m;
    tiling.nrhs = nrhs;
    tiling.ldb = ldb;
    tiling.numBlocks = numBlocks;
    tiling.pathMode = pathMode;
    tiling.reserved = 0U;
    return tiling;
}

}  // namespace

extern "C" {

aclsparseStatus_t aclsparseCgtsv2_nopivot_bufferSizeExt(
    aclsparseHandle_t handle,
    int m, int nrhs,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    const aclsparseComplex64 *B,
    int ldb,
    size_t *bufferSizeInBytes)
{
    if (handle == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("aclsparseCgtsv2_nopivot_bufferSizeExt", "handle");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (bufferSizeInBytes == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT("aclsparseCgtsv2_nopivot_bufferSizeExt", "bufferSizeInBytes");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    aclrtStream stream = nullptr;
    size_t wsBytes = 0U;
    size_t coeffBytes = 0U;
    size_t bBytes = 0U;
    const aclsparseStatus_t st = ValidateCommon(
        "aclsparseCgtsv2_nopivot_bufferSizeExt",
        handle, m, nrhs, dl, d, du, B, ldb,
        stream, wsBytes, coeffBytes, bBytes);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    *bufferSizeInBytes = wsBytes;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t aclsparseCgtsv2_nopivot(
    aclsparseHandle_t handle,
    int m, int nrhs,
    const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d,
    const aclsparseComplex64 *du,
    aclsparseComplex64 *B,
    int ldb,
    void *pBuffer)
{
    aclrtStream stream = nullptr;
    size_t wsBytes = 0U;
    size_t coeffBytes = 0U;
    size_t bBytes = 0U;
    const aclsparseStatus_t st = ValidateCommon(
        "aclsparseCgtsv2_nopivot",
        handle, m, nrhs, dl, d, du, B, ldb,
        stream, wsBytes, coeffBytes, bBytes);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    const aclsparseStatus_t wsStatus = ValidateWorkspaceBuffer(
        pBuffer, wsBytes, dl, d, du, B, coeffBytes, bBytes);
    if (wsStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return wsStatus;
    }

    const uint32_t aivCoreNum = ResolveEffectiveAivCores(stream);
    if (aivCoreNum == 0U) {
        OP_LOGE("aclsparseCgtsv2_nopivot", "GetAivCoreCount returned 0");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }

    const Cgtsv2NopivotTilingData tiling = BuildTilingData(m, nrhs, ldb, aivCoreNum);
    OP_LOGI("aclsparseCgtsv2_nopivot",
            "launch: m=%d, nrhs=%d, ldb=%d, path=%u, blocks=%u, wsBytes=%zu",
            m, nrhs, ldb, tiling.pathMode, tiling.numBlocks, wsBytes);

    return cgtsv2_nopivot_kernel_do(
        reinterpret_cast<GM_ADDR>(const_cast<aclsparseComplex64 *>(dl)),
        reinterpret_cast<GM_ADDR>(const_cast<aclsparseComplex64 *>(d)),
        reinterpret_cast<GM_ADDR>(const_cast<aclsparseComplex64 *>(du)),
        reinterpret_cast<GM_ADDR>(B),
        reinterpret_cast<GM_ADDR>(pBuffer),
        tiling,
        stream);
}

}  // extern "C"
