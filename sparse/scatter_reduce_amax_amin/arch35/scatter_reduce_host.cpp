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
 * \file scatter_reduce_host.cpp
 * \brief aclSparseScatterReduce_{amax,amin} 与一阶反向 Host 侧校验、Tiling 与异步 Kernel 下发。
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_tensor_descr_internal.h"
#include "aclsparse_host_utils.h"
#include "scatter_reduce.h"
#include "scatter_reduce_tiling_data.h"
#include "scatter_reduce_kernel.h"

namespace {

static constexpr const char* kTag = "aclSparseScatterReduce";

static bool MapFloatDtype(aclDataType dt, int32_t& code, int64_t& elemBytes)
{
    switch (dt) {
        case ACL_FLOAT:
            code = SR_VAL_FP32;
            elemBytes = 4;
            return true;
        case ACL_BF16:
            code = SR_VAL_BF16;
            elemBytes = 2;
            return true;
        case ACL_FLOAT16:
            code = SR_VAL_FP16;
            elemBytes = 2;
            return true;
        case ACL_DOUBLE:
            code = SR_VAL_FP64;
            elemBytes = 8;
            return true;
        default:
            return false;
    }
}

static bool MapValueDtype(aclDataType dt, int32_t& code, int64_t& elemBytes)
{
    if (MapFloatDtype(dt, code, elemBytes)) {
        return true;
    }
    switch (dt) {
        case ACL_INT8:
            code = SR_VAL_INT8;
            elemBytes = 1;
            return true;
        case ACL_UINT8:
            code = SR_VAL_UINT8;
            elemBytes = 1;
            return true;
        case ACL_INT16:
            code = SR_VAL_INT16;
            elemBytes = 2;
            return true;
        case ACL_INT32:
            code = SR_VAL_INT32;
            elemBytes = 4;
            return true;
        case ACL_INT64:
            code = SR_VAL_INT64;
            elemBytes = 8;
            return true;
        case ACL_BOOL:
            code = SR_VAL_BOOL;
            elemBytes = 1;
            return true;
        default:
            return false;
    }
}

static bool MapIndexDtype(aclDataType dt, int32_t& code, int64_t& elemBytes)
{
    if (dt == ACL_INT64) {
        code = SR_IDX_I64;
        elemBytes = 8;
        return true;
    }
    if (dt == ACL_INT32) {
        code = SR_IDX_I32;
        elemBytes = 4;
        return true;
    }
    return false;
}

static GM_ADDR EffectivePtr(const aclSparseTensorDescr* d, int64_t elemBytes)
{
    if (d == nullptr || d->data == nullptr) {
        return nullptr;
    }
    return static_cast<uint8_t*>(d->data) + d->storageOffset * elemBytes;
}

static bool ValidateDescr(const aclSparseTensorDescr* d, const char* name)
{
    if (d == nullptr || d->signature != kTensorDescrSignature) {
        OP_LOGE(kTag, "%s descriptor is null or invalid", name);
        return false;
    }
    if (d->ndim < 0 || d->ndim > kScatterReduceMaxRank) {
        OP_LOGE(kTag, "%s ndim=%d out of supported range", name, d->ndim);
        return false;
    }
    if (d->numel > 0 && d->data == nullptr) {
        OP_LOGE(kTag, "%s data is nullptr for non-empty tensor", name);
        return false;
    }
    return true;
}

static bool NormalizeDim(int32_t ndim, int64_t dim, int32_t& normDim)
{
    if (ndim == 0) {
        if (dim == 0 || dim == -1) {
            normDim = 0;
            return true;
        }
        return false;
    }
    int64_t d = (dim < 0) ? (dim + static_cast<int64_t>(ndim)) : dim;
    if (d < 0 || d >= static_cast<int64_t>(ndim)) {
        return false;
    }
    normDim = static_cast<int32_t>(d);
    return true;
}

static int32_t EffectiveRank(const aclSparseTensorDescr* d) { return (d->ndim == 0) ? 1 : d->ndim; }

static aclSparseTensorDescr PromoteScalarTo1D(const aclSparseTensorDescr* d)
{
    aclSparseTensorDescr out = *d;
    if (out.ndim == 0) {
        out.ndim = 1;
        out.shape[0] = 1;
        out.stride[0] = 1;
    }
    return out;
}

struct PromotedFwdDescrs {
    aclSparseTensorDescr self;
    aclSparseTensorDescr out;
    aclSparseTensorDescr idx;
    aclSparseTensorDescr src;
};

static PromotedFwdDescrs PromoteFwdDescrs(const aclSparseTensorDescr* self, const aclSparseTensorDescr* out,
                                          const aclSparseTensorDescr* idx, const aclSparseTensorDescr* src)
{
    return PromotedFwdDescrs{PromoteScalarTo1D(self), PromoteScalarTo1D(out), PromoteScalarTo1D(idx),
                             PromoteScalarTo1D(src)};
}

static bool CheckedSizeMul(size_t a, size_t b, size_t& out)
{
    if (a != 0U && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

static bool CheckedSizeAdd(size_t a, size_t b, size_t& out)
{
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

static bool CheckedAlignUp128(size_t raw, size_t& aligned)
{
    size_t bumped = 0U;
    if (!CheckedSizeAdd(raw, 127U, bumped)) {
        return false;
    }
    aligned = bumped & ~static_cast<size_t>(127U);
    return true;
}

static bool HasProductAtLeast(int64_t a, int64_t b, int64_t threshold)
{
    if (a <= 0 || b <= 0) {
        return false;
    }
    if (a >= threshold || b >= threshold) {
        return true;
    }
    size_t prod = 0U;
    if (!CheckedSizeMul(static_cast<size_t>(a), static_cast<size_t>(b), prod)) {
        return true;
    }
    return prod >= static_cast<size_t>(threshold);
}

static bool IsExactSameLayout(const aclSparseTensorDescr* a, const aclSparseTensorDescr* b, int64_t elemBytes)
{
    if (EffectivePtr(a, elemBytes) != EffectivePtr(b, elemBytes) || a->ndim != b->ndim) {
        return false;
    }
    for (int32_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return false;
        }
        if (a->shape[i] > 1 && a->stride[i] != b->stride[i]) {
            return false;
        }
    }
    return true;
}

static bool CheckFoldableShapes(const aclSparseTensorDescr* self, const aclSparseTensorDescr* idx, int32_t normDim)
{
    if (self->ndim <= 0) {
        return false;
    }
    for (int32_t d = 0; d < self->ndim; ++d) {
        if (d != normDim && idx->shape[d] != self->shape[d]) {
            return false;
        }
    }
    return true;
}

static bool FoldTensorRange(const aclSparseTensorDescr* const* descrs, int32_t count, const int64_t* shape,
                            int32_t begin, int32_t end, int64_t& sizeOut, int64_t* stridesOut)
{
    sizeOut = 1;
    for (int32_t i = 0; i < count; ++i) {
        stridesOut[i] = 0;
    }
    bool hasActive = false;
    for (int32_t d = end - 1; d >= begin; --d) {
        const int64_t sz = shape[d];
        if (sz == 1) {
            continue;
        }
        if (!hasActive) {
            for (int32_t i = 0; i < count; ++i) {
                stridesOut[i] = (descrs[i] != nullptr) ? descrs[i]->stride[d] : 0;
            }
            sizeOut = sz;
            hasActive = true;
            continue;
        }
        for (int32_t i = 0; i < count; ++i) {
            if (descrs[i] != nullptr && descrs[i]->stride[d] != sizeOut * stridesOut[i]) {
                return false;
            }
        }
        sizeOut *= sz;
    }
    return true;
}

static bool TryFold3D(const aclSparseTensorDescr* self, const aclSparseTensorDescr* out,
                      const aclSparseTensorDescr* idx, const aclSparseTensorDescr* src, int32_t normDim,
                      ScatterReduceTilingData& t)
{
    if (!CheckFoldableShapes(self, idx, normDim)) {
        return false;
    }
    const aclSparseTensorDescr* descrs[4] = {self, out, src, idx};
    int64_t outerStr[4] = {};
    int64_t innerStr[4] = {};
    if (!FoldTensorRange(descrs, 4, self->shape, 0, normDim, t.outerSize, outerStr) ||
        !FoldTensorRange(descrs, 4, self->shape, normDim + 1, self->ndim, t.innerSize, innerStr)) {
        return false;
    }
    t.selfOuterStride = outerStr[0];
    t.outOuterStride = outerStr[1];
    t.srcOuterStride = outerStr[2];
    t.idxOuterStride = outerStr[3];
    t.selfInnerStride = innerStr[0];
    t.outInnerStride = innerStr[1];
    t.srcInnerStride = innerStr[2];
    t.idxInnerStride = innerStr[3];
    t.selfDim = self->shape[normDim];
    t.idxDim = idx->shape[normDim];
    t.selfDimStride = self->stride[normDim];
    t.outDimStride = out->stride[normDim];
    t.srcDimStride = src->stride[normDim];
    t.idxDimStride = idx->stride[normDim];
    return true;
}

static bool TryFoldBwd3D(const aclSparseTensorDescr* gOut, const aclSparseTensorDescr* self,
                         const aclSparseTensorDescr* out, const aclSparseTensorDescr* idx,
                         const aclSparseTensorDescr* src, const aclSparseTensorDescr* gSelf,
                         const aclSparseTensorDescr* gSrc, int32_t normDim, ScatterReduceBwdTilingData& t)
{
    if (!CheckFoldableShapes(self, idx, normDim)) {
        return false;
    }
    const aclSparseTensorDescr* descrs[7] = {gOut, self, out, src, idx, gSelf, gSrc};
    int64_t outerStr[7] = {};
    int64_t innerStr[7] = {};
    if (!FoldTensorRange(descrs, 7, self->shape, 0, normDim, t.outerSize, outerStr) ||
        !FoldTensorRange(descrs, 7, self->shape, normDim + 1, self->ndim, t.innerSize, innerStr)) {
        return false;
    }
    t.gradOutOuterStride = outerStr[0];
    t.selfOuterStride = outerStr[1];
    t.outOuterStride = outerStr[2];
    t.srcOuterStride = outerStr[3];
    t.idxOuterStride = outerStr[4];
    t.gradSelfOuterStride = outerStr[5];
    t.gradSrcOuterStride = outerStr[6];
    t.gradOutInnerStride = innerStr[0];
    t.selfInnerStride = innerStr[1];
    t.outInnerStride = innerStr[2];
    t.srcInnerStride = innerStr[3];
    t.idxInnerStride = innerStr[4];
    t.gradSelfInnerStride = innerStr[5];
    t.gradSrcInnerStride = innerStr[6];
    t.selfDim = self->shape[normDim];
    t.idxDim = idx->shape[normDim];
    t.gradOutDimStride = gOut->stride[normDim];
    t.selfDimStride = self->stride[normDim];
    t.outDimStride = out->stride[normDim];
    t.srcDimStride = src->stride[normDim];
    t.idxDimStride = idx->stride[normDim];
    t.gradSelfDimStride = (gSelf != nullptr) ? gSelf->stride[normDim] : 0;
    t.gradSrcDimStride = (gSrc != nullptr) ? gSrc->stride[normDim] : 0;
    return true;
}

static aclsparseStatus_t ValidateHandleAndStream(aclsparseHandle_t handle)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    auto* h = ScatterReduceToInternalHandle(handle);
    if (h->signature != kAclSparseHandleSignature || h->stream == nullptr) {
        OP_LOGE(kTag, "invalid handle or stream is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateForwardShapes(const aclSparseTensorDescr* self, const aclSparseTensorDescr* idx,
                                               const aclSparseTensorDescr* src, const aclSparseTensorDescr* out,
                                               int64_t dim, int32_t& normDim)
{
    const int32_t effRank = EffectiveRank(self);
    if (out->ndim != self->ndim || EffectiveRank(idx) != effRank || EffectiveRank(src) != effRank) {
        OP_LOGE(kTag, "rank mismatch: self=%d index=%d src=%d out=%d", self->ndim, idx->ndim, src->ndim, out->ndim);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!NormalizeDim(self->ndim, dim, normDim)) {
        OP_LOGE(kTag, "dim=%lld out of range for ndim=%d", static_cast<long long>(dim), self->ndim);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const PromotedFwdDescrs p = PromoteFwdDescrs(self, out, idx, src);
    for (int32_t d = 0; d < p.self.ndim; ++d) {
        if (p.out.shape[d] != p.self.shape[d] || p.idx.shape[d] > p.src.shape[d] ||
            (d != normDim && p.idx.shape[d] > p.self.shape[d])) {
            OP_LOGE(kTag, "invalid shape constraint at dim %d", d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateForwardArgs(aclsparseHandle_t handle, aclSparseConstTensorDescr_t selfDesc,
                                             int64_t dim, aclSparseConstTensorDescr_t idxDesc,
                                             aclSparseConstTensorDescr_t srcDesc, aclSparseConstTensorDescr_t outDesc,
                                             int32_t& valCode, int64_t& valBytes, int32_t& idxCode, int64_t& idxBytes,
                                             int32_t& normDim)
{
    aclsparseStatus_t hSt = ValidateHandleAndStream(handle);
    if (hSt != ACL_SPARSE_STATUS_SUCCESS) {
        return hSt;
    }
    const auto* self = ScatterReduceToConstTensor(selfDesc);
    const auto* idx = ScatterReduceToConstTensor(idxDesc);
    const auto* src = ScatterReduceToConstTensor(srcDesc);
    const auto* out = ScatterReduceToConstTensor(outDesc);
    if (!ValidateDescr(self, "self") || !ValidateDescr(idx, "index") || !ValidateDescr(src, "src") ||
        !ValidateDescr(out, "output")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (self->deviceId != idx->deviceId || self->deviceId != src->deviceId || self->deviceId != out->deviceId) {
        OP_LOGE(kTag, "device mismatch across self/index/src/output");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!MapValueDtype(self->dataType, valCode, valBytes)) {
        OP_LOGE(kTag, "unsupported value dtype %d", static_cast<int>(self->dataType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (src->dataType != self->dataType || out->dataType != self->dataType ||
        !MapIndexDtype(idx->dataType, idxCode, idxBytes)) {
        OP_LOGE(kTag, "dtype mismatch or unsupported index dtype");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ValidateForwardShapes(self, idx, src, out, dim, normDim);
}

static uint32_t ComputeGridBlocks(int64_t workItems, uint32_t threadsPerBlock, uint32_t aivCores)
{
    if (workItems <= 0 || threadsPerBlock == 0U || aivCores == 0U) {
        return 1U;
    }
    uint64_t needed = (static_cast<uint64_t>(workItems) + static_cast<uint64_t>(threadsPerBlock) - 1ULL) /
                      static_cast<uint64_t>(threadsPerBlock);
    uint64_t blocks = std::min<uint64_t>(needed, static_cast<uint64_t>(aivCores));
    return blocks == 0ULL ? 1U : static_cast<uint32_t>(blocks);
}

static uint32_t ChooseThreads(int64_t work)
{
    if (work <= 128) {
        return 128U;
    }
    if (work <= 256) {
        return 256U;
    }
    return kScatterReduceMaxThreads;
}

static void FillNdMeta(const aclSparseTensorDescr* self, const aclSparseTensorDescr* out,
                       const aclSparseTensorDescr* idx, const aclSparseTensorDescr* src, int32_t normDim,
                       ScatterReduceTilingData& t)
{
    t.ndim = self->ndim;
    t.dim = normDim;
    for (int32_t d = 0; d < self->ndim; ++d) {
        t.selfShape[d] = self->shape[d];
        t.selfStride[d] = self->stride[d];
        t.outStride[d] = out->stride[d];
        t.idxShape[d] = idx->shape[d];
        t.idxStride[d] = idx->stride[d];
        t.srcStride[d] = src->stride[d];
    }
}

static aclsparseStatus_t PeekAclLaunchStatus()
{
    return (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS) ? ACL_SPARSE_STATUS_SUCCESS :
                                                                        ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

static uint32_t ClampBlocks(int64_t work, uint32_t aivCores)
{
    uint32_t b = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(work), static_cast<uint64_t>(aivCores)));
    return (b == 0U) ? 1U : b;
}

static bool IsDenseContiguous(const aclSparseTensorDescr* d)
{
    int64_t expectedStride = 1;
    for (int32_t i = d->ndim - 1; i >= 0; --i) {
        if (d->shape[i] > 1) {
            if (d->stride[i] != expectedStride) {
                return false;
            }
            expectedStride *= d->shape[i];
        }
    }
    return true;
}

static bool IsSubWordGmDirectSafe(const aclSparseTensorDescr* out, GM_ADDR outPtr, int64_t valBytes)
{
    if (valBytes >= 4) {
        return true;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(outPtr);
    if ((addr & static_cast<uintptr_t>(3U)) != 0U) {
        return false;
    }
    if (!IsDenseContiguous(out)) {
        return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(out->numel) * static_cast<uint64_t>(valBytes);
    return (totalBytes & 3ULL) == 0ULL;
}

static bool TryComputeStagedFwdBytes(int64_t selfNumel, int64_t valBytes, size_t& outBytes)
{
    if (selfNumel == 0) {
        outBytes = 0U;
        return true;
    }
    if (selfNumel < 0 || valBytes <= 0) {
        return false;
    }
    size_t raw = 0U;
    size_t aligned = 0U;
    if (!CheckedSizeMul(static_cast<size_t>(selfNumel), static_cast<size_t>(valBytes), raw) ||
        !CheckedAlignUp128(raw, aligned) || !CheckedSizeAdd(aligned, 128U, outBytes)) {
        return false;
    }
    return true;
}

static aclSparseTensorDescr MakeContiguousDescr(const aclSparseTensorDescr* ref)
{
    aclSparseTensorDescr d{};
    d.signature = kTensorDescrSignature;
    d.ndim = ref->ndim;
    d.dataType = ref->dataType;
    d.deviceId = ref->deviceId;
    d.numel = ref->numel;
    int64_t stride = 1;
    for (int32_t i = ref->ndim - 1; i >= 0; --i) {
        d.shape[i] = ref->shape[i];
        d.stride[i] = stride;
        stride *= (ref->shape[i] > 0) ? ref->shape[i] : 1;
    }
    return d;
}

static bool CanUseForwardUb(bool folded3d, int32_t valCode, const ScatterReduceTilingData& t, bool& use2D)
{
    use2D = false;
    const bool ubEligibleDtype = (valCode != SR_VAL_FP64 && valCode != SR_VAL_INT64);
    if (!folded3d || !ubEligibleDtype || t.selfDim <= 0) {
        return false;
    }
    const int64_t tileC = static_cast<int64_t>(kScatterReduceUb2DTileC);
    const int64_t numCTiles = (t.innerSize > 0) ? ((t.innerSize / tileC) + ((t.innerSize % tileC) != 0 ? 1 : 0)) : 0;
    if (static_cast<uint64_t>(t.selfDim) <= kScatterReduceUb2DMaxSelfDim && t.innerSize >= tileC &&
        HasProductAtLeast(t.outerSize, numCTiles, 16)) {
        use2D = true;
        return true;
    }
    return static_cast<uint64_t>(t.selfDim) <= kScatterReduceUbMaxSelfDim &&
           (HasProductAtLeast(t.outerSize, t.innerSize, 8) || t.idxDim <= 4096);
}

static bool TryLaunchForwardUb(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                               ScatterReduceTilingData& t, bool folded3d, int32_t valCode, uint32_t aivCores,
                               aclrtStream stream, aclsparseStatus_t& outStatus)
{
    bool use2D = false;
    if (!CanUseForwardUb(folded3d, valCode, t, use2D)) {
        return false;
    }
    if (use2D) {
        const int64_t numCTiles = (t.innerSize + static_cast<int64_t>(kScatterReduceUb2DTileC) - 1LL) /
                                  static_cast<int64_t>(kScatterReduceUb2DTileC);
        t.pathMode = SR_PATH_UB_2D_COALESCED;
        t.threadsPerBlock = kScatterReduceMaxThreads;
        t.numBlocks = ClampBlocks(t.outerSize * numCTiles, aivCores);
    } else {
        t.pathMode = SR_PATH_UB_3D;
        t.threadsPerBlock = ChooseThreads(std::max(t.selfDim, t.idxDim));
        t.numBlocks = ClampBlocks(t.outerSize * t.innerSize, aivCores);
    }
    scatter_reduce_fwd_kernel_do(selfPtr, idxPtr, srcPtr, outPtr, t, stream);
    outStatus = PeekAclLaunchStatus();
    return true;
}

static aclsparseStatus_t LaunchForwardGm(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                         ScatterReduceTilingData& t, bool folded3d, bool isInplace, bool includeSelf,
                                         uint32_t aivCores, aclrtStream stream)
{
    t.pathMode = folded3d ? SR_PATH_GM_3D : SR_PATH_GM_ND;
    if (!isInplace) {
        t.threadsPerBlock = ChooseThreads(t.selfNumel);
        t.numBlocks = ComputeGridBlocks(t.selfNumel, t.threadsPerBlock, aivCores);
        scatter_reduce_copy_kernel_do(selfPtr, outPtr, t, stream);
        if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
    }
    t.threadsPerBlock = ChooseThreads(t.idxNumel);
    t.numBlocks = ComputeGridBlocks(t.idxNumel, t.threadsPerBlock, aivCores);
    if (!includeSelf) {
        scatter_reduce_reset_hit_kernel_do(idxPtr, outPtr, t, stream);
        if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
    }
    scatter_reduce_fwd_kernel_do(selfPtr, idxPtr, srcPtr, outPtr, t, stream);
    return PeekAclLaunchStatus();
}

static aclsparseStatus_t LaunchForwardGmStaged(aclsparseContext* h, const aclSparseTensorDescr* self,
                                               const aclSparseTensorDescr* out, const aclSparseTensorDescr* idx,
                                               const aclSparseTensorDescr* src, int32_t normDim, int64_t valBytes,
                                               GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                               const ScatterReduceTilingData& baseTiling, bool includeSelf,
                                               uint32_t aivCores)
{
    size_t needWs = 0U;
    if (!TryComputeStagedFwdBytes(self->numel, valBytes, needWs)) {
        OP_LOGE(kTag, "staged workspace size overflow");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t wsSt = aclsparseEnsureDefaultWorkspace(h, needWs);
    if (wsSt != ACL_SPARSE_STATUS_SUCCESS) {
        return wsSt;
    }
    void* wsBase = aclsparseGetEffectiveWorkspace(h);
    if (wsBase == nullptr) {
        return ACL_SPARSE_STATUS_ALLOC_FAILED;
    }
    const uintptr_t alignedWs =
        (reinterpret_cast<uintptr_t>(wsBase) + static_cast<uintptr_t>(3U)) & ~static_cast<uintptr_t>(3U);
    GM_ADDR tmpOutPtr = reinterpret_cast<GM_ADDR>(alignedWs);
    aclSparseTensorDescr tmpDescr = MakeContiguousDescr(self);

    ScatterReduceTilingData tTmp = baseTiling;
    tTmp.isInplace = 0;
    FillNdMeta(self, &tmpDescr, idx, src, normDim, tTmp);
    const bool tmpFolded3d = TryFold3D(self, &tmpDescr, idx, src, normDim, tTmp);
    aclsparseStatus_t st =
        LaunchForwardGm(selfPtr, idxPtr, srcPtr, tmpOutPtr, tTmp, tmpFolded3d, false, includeSelf, aivCores, h->stream);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    ScatterReduceTilingData tCopyBack{};
    tCopyBack.valType = baseTiling.valType;
    tCopyBack.selfNumel = self->numel;
    tCopyBack.ndim = self->ndim;
    tCopyBack.dim = normDim;
    tCopyBack.pathMode = SR_PATH_COPY_ONLY_ND;
    for (int32_t d = 0; d < self->ndim; ++d) {
        tCopyBack.selfShape[d] = self->shape[d];
        tCopyBack.selfStride[d] = tmpDescr.stride[d];
        tCopyBack.outStride[d] = out->stride[d];
    }
    tCopyBack.threadsPerBlock = ChooseThreads(self->numel);
    tCopyBack.numBlocks = ComputeGridBlocks(self->numel, tCopyBack.threadsPerBlock, aivCores);
    scatter_reduce_copy_kernel_do(tmpOutPtr, outPtr, tCopyBack, h->stream);
    return PeekAclLaunchStatus();
}

static void InitForwardTiling(const aclSparseTensorDescr* self, const aclSparseTensorDescr* out,
                              const aclSparseTensorDescr* idx, const aclSparseTensorDescr* src, int32_t reduceOp,
                              int32_t valCode, int32_t idxCode, bool includeSelf, bool isInplace, int32_t normDim,
                              ScatterReduceTilingData& t)
{
    t.reduceOp = reduceOp;
    t.valType = valCode;
    t.idxType = idxCode;
    t.includeSelf = includeSelf ? 1 : 0;
    t.isInplace = isInplace ? 1 : 0;
    t.selfNumel = self->numel;
    t.idxNumel = idx->numel;
    FillNdMeta(self, out, idx, src, normDim, t);
}

static bool TryLaunchForwardTrivial(const aclSparseTensorDescr* self, const aclSparseTensorDescr* idx, bool isInplace,
                                    GM_ADDR selfPtr, GM_ADDR outPtr, ScatterReduceTilingData& t, uint32_t aivCores,
                                    aclrtStream stream, aclsparseStatus_t& outStatus)
{
    if (idx->numel != 0) {
        return false;
    }
    if (isInplace) {
        outStatus = ACL_SPARSE_STATUS_SUCCESS;
        return true;
    }
    t.pathMode = SR_PATH_COPY_ONLY_ND;
    t.threadsPerBlock = ChooseThreads(self->numel);
    t.numBlocks = ComputeGridBlocks(self->numel, t.threadsPerBlock, aivCores);
    scatter_reduce_copy_kernel_do(selfPtr, outPtr, t, stream);
    outStatus = PeekAclLaunchStatus();
    return true;
}

static aclsparseStatus_t LaunchScatterReduceForward(aclsparseHandle_t handle, int32_t reduceOp,
                                                    aclSparseConstTensorDescr_t selfDesc, int64_t dim,
                                                    aclSparseConstTensorDescr_t idxDesc,
                                                    aclSparseConstTensorDescr_t srcDesc, bool includeSelf,
                                                    aclSparseTensorDescr_t outDesc)
{
    int32_t valCode = 0;
    int64_t valBytes = 0;
    int32_t idxCode = 0;
    int64_t idxBytes = 0;
    int32_t normDim = 0;
    aclsparseStatus_t st = ValidateForwardArgs(handle, selfDesc, dim, idxDesc, srcDesc, outDesc, valCode, valBytes,
                                               idxCode, idxBytes, normDim);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const auto* self = ScatterReduceToConstTensor(selfDesc);
    if (self->numel == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t aivCores = GetAivCoreCount();
    if (aivCores == 0U) {
        OP_LOGE(kTag, "GetAivCoreCount returned 0");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    const PromotedFwdDescrs d = PromoteFwdDescrs(self, ScatterReduceToTensor(outDesc),
                                                 ScatterReduceToConstTensor(idxDesc),
                                                 ScatterReduceToConstTensor(srcDesc));
    const bool isInplace = IsExactSameLayout(&d.self, &d.out, valBytes);
    GM_ADDR selfPtr = EffectivePtr(&d.self, valBytes);
    GM_ADDR idxPtr = EffectivePtr(&d.idx, idxBytes);
    GM_ADDR srcPtr = EffectivePtr(&d.src, valBytes);
    GM_ADDR outPtr = EffectivePtr(&d.out, valBytes);
    aclrtStream stream = ScatterReduceToInternalHandle(handle)->stream;

    ScatterReduceTilingData t{};
    InitForwardTiling(&d.self, &d.out, &d.idx, &d.src, reduceOp, valCode, idxCode, includeSelf, isInplace, normDim, t);
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    aclsparseStatus_t fastStatus = ACL_SPARSE_STATUS_SUCCESS;
    if (TryLaunchForwardTrivial(&d.self, &d.idx, isInplace, selfPtr, outPtr, t, aivCores, stream, fastStatus)) {
        return fastStatus;
    }
    const bool folded3d = TryFold3D(&d.self, &d.out, &d.idx, &d.src, normDim, t);
    if (TryLaunchForwardUb(selfPtr, idxPtr, srcPtr, outPtr, t, folded3d, valCode, aivCores, stream, fastStatus)) {
        return fastStatus;
    }
    if (!IsSubWordGmDirectSafe(&d.out, outPtr, valBytes)) {
        return LaunchForwardGmStaged(ScatterReduceToInternalHandle(handle), &d.self, &d.out, &d.idx, &d.src, normDim,
                                     valBytes, selfPtr, idxPtr, srcPtr, outPtr, t, includeSelf, aivCores);
    }
    return LaunchForwardGm(selfPtr, idxPtr, srcPtr, outPtr, t, folded3d, isInplace, includeSelf, aivCores, stream);
}

static bool ShouldUseBwdUb(bool folded3d, int64_t outerSize, int64_t selfDim, int64_t idxDim, int64_t innerSize,
                           int64_t selfNumel, int64_t idxNumel)
{
    if (!folded3d || selfDim <= 0 || static_cast<uint64_t>(selfDim) > kScatterReduceUbMaxSelfDim) {
        return false;
    }
    // Large 3D coalescable inner dimensions (e.g. [4096, 64] / [65536, 64]) achieve full 56-core
    // coalescing via BwdGm3D + UB hot-bucket aggregation with <= 16 MiB L2-resident count buffer.
    if (innerSize >= 16 && idxNumel >= 524288 && selfNumel <= 4194304) {
        return false;
    }
    return HasProductAtLeast(outerSize, innerSize, 8) || idxDim <= 4096;
}

static bool TryComputeBwdGmWorkspaceBytes(int64_t selfNumel, bool includeSelf, size_t& outBytes,
                                          size_t* countAlignedOut)
{
    if (selfNumel == 0) {
        outBytes = 0U;
        if (countAlignedOut != nullptr) {
            *countAlignedOut = 0U;
        }
        return true;
    }
    if (selfNumel < 0) {
        return false;
    }
    const size_t n = static_cast<size_t>(selfNumel);
    size_t countRaw = 0U;
    size_t countAligned = 0U;
    if (!CheckedSizeMul(n, sizeof(uint32_t), countRaw) || !CheckedAlignUp128(countRaw, countAligned)) {
        return false;
    }
    if (countAlignedOut != nullptr) {
        *countAlignedOut = countAligned;
    }
    if (includeSelf) {
        outBytes = countAligned;
        return true;
    }
    const size_t hitWords = (n / 32U) + ((n % 32U) != 0U ? 1U : 0U);
    size_t hitRaw = 0U;
    size_t hitAligned = 0U;
    if (!CheckedSizeMul(hitWords, sizeof(uint32_t), hitRaw) || !CheckedAlignUp128(hitRaw, hitAligned) ||
        !CheckedSizeAdd(countAligned, hitAligned, outBytes)) {
        return false;
    }
    return true;
}

struct BwdValidatedArgs {
    const aclSparseTensorDescr* gOut;
    const aclSparseTensorDescr* self;
    const aclSparseTensorDescr* idx;
    const aclSparseTensorDescr* src;
    const aclSparseTensorDescr* out;
    const aclSparseTensorDescr* gSelf;
    const aclSparseTensorDescr* gSrc;
    int32_t valCode;
    int64_t valBytes;
    int32_t idxCode;
    int64_t idxBytes;
    int32_t normDim;
};

static bool HasSameShape(const aclSparseTensorDescr* a, const aclSparseTensorDescr* b)
{
    if (a->ndim != b->ndim) {
        return false;
    }
    for (int32_t d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d]) {
            return false;
        }
    }
    return true;
}

static aclsparseStatus_t ValidateBwdIndexAndSrcShape(const aclSparseTensorDescr* self, const aclSparseTensorDescr* idx,
                                                     const aclSparseTensorDescr* src, int64_t dim, int32_t& normDim)
{
    if (!NormalizeDim(self->ndim, dim, normDim)) {
        OP_LOGE(kTag, "backward dim=%lld out of range for ndim=%d", static_cast<long long>(dim), self->ndim);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (EffectiveRank(idx) != EffectiveRank(self) || !HasSameShape(idx, src)) {
        OP_LOGE(kTag, "backward index/src rank or shape mismatch");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const aclSparseTensorDescr sEff = PromoteScalarTo1D(self);
    const aclSparseTensorDescr iEff = PromoteScalarTo1D(idx);
    for (int32_t d = 0; d < sEff.ndim; ++d) {
        if (d != normDim && iEff.shape[d] > sEff.shape[d]) {
            OP_LOGE(kTag, "backward index shape exceeds self at dim %d", d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    // Both include_self=true and include_self=false initialize tie count to 1 when self == output,
    // so index.size(dim) is uniformly bounded by UINT32_MAX - 1 (2^32 - 2) to prevent uint32 wraparound.
    constexpr uint64_t kMaxBwdIdxDim = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1ULL;
    if (iEff.numel > 0 && static_cast<uint64_t>(iEff.shape[normDim]) > kMaxBwdIdxDim) {
        OP_LOGE(kTag, "backward index.shape[%d]=%lld exceeds uint32 tie-count limit %llu", normDim,
                static_cast<long long>(iEff.shape[normDim]), static_cast<unsigned long long>(kMaxBwdIdxDim));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateBwdDevicesAndDtypes(BwdValidatedArgs& v)
{
    const int32_t devId = v.self->deviceId;
    if (v.gOut->deviceId != devId || v.idx->deviceId != devId || v.src->deviceId != devId || v.out->deviceId != devId ||
        (v.gSelf != nullptr && v.gSelf->deviceId != devId) || (v.gSrc != nullptr && v.gSrc->deviceId != devId)) {
        OP_LOGE(kTag, "backward device mismatch across tensor descriptors");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!MapFloatDtype(v.self->dataType, v.valCode, v.valBytes)) {
        OP_LOGE(kTag, "backward unsupported float dtype %d", static_cast<int>(v.self->dataType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    const aclDataType dt = v.self->dataType;
    if (v.gOut->dataType != dt || v.src->dataType != dt || v.out->dataType != dt ||
        (v.gSelf != nullptr && v.gSelf->dataType != dt) || (v.gSrc != nullptr && v.gSrc->dataType != dt) ||
        !MapIndexDtype(v.idx->dataType, v.idxCode, v.idxBytes)) {
        OP_LOGE(kTag, "backward dtype mismatch or unsupported index dtype");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t ValidateBackwardArgs(aclsparseHandle_t handle, aclSparseConstTensorDescr_t gradOutDesc,
                                              aclSparseConstTensorDescr_t selfDesc, int64_t dim,
                                              aclSparseConstTensorDescr_t idxDesc, aclSparseConstTensorDescr_t srcDesc,
                                              aclSparseConstTensorDescr_t outDesc, aclSparseTensorDescr_t gradSelfDesc,
                                              aclSparseTensorDescr_t gradSrcDesc, BwdValidatedArgs& v)
{
    aclsparseStatus_t hSt = ValidateHandleAndStream(handle);
    if (hSt != ACL_SPARSE_STATUS_SUCCESS) {
        return hSt;
    }
    v.gOut = ScatterReduceToConstTensor(gradOutDesc);
    v.self = ScatterReduceToConstTensor(selfDesc);
    v.idx = ScatterReduceToConstTensor(idxDesc);
    v.src = ScatterReduceToConstTensor(srcDesc);
    v.out = ScatterReduceToConstTensor(outDesc);
    v.gSelf = (gradSelfDesc != nullptr) ? ScatterReduceToTensor(gradSelfDesc) : nullptr;
    v.gSrc = (gradSrcDesc != nullptr) ? ScatterReduceToTensor(gradSrcDesc) : nullptr;
    if (!ValidateDescr(v.gOut, "grad_output") || !ValidateDescr(v.self, "self") || !ValidateDescr(v.idx, "index") ||
        !ValidateDescr(v.src, "src") || !ValidateDescr(v.out, "output")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if ((v.gSelf != nullptr && !ValidateDescr(v.gSelf, "grad_self")) ||
        (v.gSrc != nullptr && !ValidateDescr(v.gSrc, "grad_src"))) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t dtSt = ValidateBwdDevicesAndDtypes(v);
    if (dtSt != ACL_SPARSE_STATUS_SUCCESS) {
        return dtSt;
    }
    if (!HasSameShape(v.gOut, v.self) || !HasSameShape(v.out, v.self) ||
        (v.gSelf != nullptr && !HasSameShape(v.gSelf, v.self)) || (v.gSrc != nullptr && !HasSameShape(v.gSrc, v.src))) {
        OP_LOGE(kTag, "backward shape mismatch on grad_output/output/grad_self/grad_src");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ValidateBwdIndexAndSrcShape(v.self, v.idx, v.src, dim, v.normDim);
}

static void FillBwdTilingBase(const BwdValidatedArgs& v, int32_t reduceOp, bool includeSelf,
                              ScatterReduceBwdTilingData& t)
{
    t.reduceOp = reduceOp;
    t.valType = v.valCode;
    t.idxType = v.idxCode;
    t.includeSelf = includeSelf ? 1 : 0;
    t.needGradSelf = (v.gSelf != nullptr) ? 1 : 0;
    t.needGradSrc = (v.gSrc != nullptr && v.idx->numel > 0) ? 1 : 0;
    t.selfNumel = v.self->numel;
    t.idxNumel = v.idx->numel;
    t.ndim = v.self->ndim;
    t.dim = v.normDim;
    for (int32_t d = 0; d < v.self->ndim; ++d) {
        t.selfShape[d] = v.self->shape[d];
        t.gradOutStride[d] = v.gOut->stride[d];
        t.selfStride[d] = v.self->stride[d];
        t.outStride[d] = v.out->stride[d];
        t.idxShape[d] = v.idx->shape[d];
        t.idxStride[d] = v.idx->stride[d];
        t.srcStride[d] = v.src->stride[d];
        t.gradSelfStride[d] = (v.gSelf != nullptr) ? v.gSelf->stride[d] : 0;
        t.gradSrcStride[d] = (v.gSrc != nullptr) ? v.gSrc->stride[d] : 0;
    }
}

struct BwdDevPtrs {
    GM_ADDR gOut;
    GM_ADDR self;
    GM_ADDR idx;
    GM_ADDR src;
    GM_ADDR out;
    GM_ADDR gSelf;
    GM_ADDR gSrc;
};

static aclsparseStatus_t LaunchBackwardEmptyIdx(const BwdValidatedArgs& v, const BwdDevPtrs& p,
                                                ScatterReduceBwdTilingData& t, uint32_t aivCores, aclrtStream stream)
{
    if (v.gSelf != nullptr) {
        t.pathMode = 3;
        t.needGradSrc = 0;
        t.threadsPerBlock = ChooseThreads(v.self->numel);
        t.numBlocks = ComputeGridBlocks(v.self->numel, t.threadsPerBlock, aivCores);
        scatter_reduce_bwd_gm_write_kernel_do(p.gOut, p.self, p.idx, p.src, p.out, nullptr, nullptr, p.gSelf, p.gSrc, t,
                                              stream);
    }
    return PeekAclLaunchStatus();
}

static aclsparseStatus_t ResolveBwdWorkspace(aclsparseContext* h, int64_t selfNumel, bool includeSelf, void* workspace,
                                             size_t workspaceSize, GM_ADDR& countPtr, GM_ADDR& hitPtr)
{
    size_t needWs = 0U;
    size_t countBytesAligned = 0U;
    if (!TryComputeBwdGmWorkspaceBytes(selfNumel, includeSelf, needWs, &countBytesAligned)) {
        OP_LOGE(kTag, "backward workspace size overflow");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    GM_ADDR wsBase = nullptr;
    if (workspace != nullptr && workspaceSize >= needWs) {
        wsBase = static_cast<uint8_t*>(workspace);
    } else {
        aclsparseStatus_t wsSt = aclsparseEnsureDefaultWorkspace(h, needWs);
        if (wsSt != ACL_SPARSE_STATUS_SUCCESS) {
            return wsSt;
        }
        wsBase = static_cast<uint8_t*>(aclsparseGetEffectiveWorkspace(h));
    }
    if (wsBase == nullptr && needWs > 0U) {
        return ACL_SPARSE_STATUS_ALLOC_FAILED;
    }
    countPtr = wsBase;
    hitPtr = includeSelf ? nullptr : (wsBase + countBytesAligned);
    return ACL_SPARSE_STATUS_SUCCESS;
}

static aclsparseStatus_t LaunchBackwardGmPath(GM_ADDR gOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                              GM_ADDR outPtr, GM_ADDR countPtr, GM_ADDR hitPtr, GM_ADDR gSelfPtr,
                                              GM_ADDR gSrcPtr, ScatterReduceBwdTilingData& t, bool folded3d,
                                              uint32_t aivCores, aclrtStream stream)
{
    t.pathMode = folded3d ? 2 : 3;
    t.threadsPerBlock = ChooseThreads(t.selfNumel);
    t.numBlocks = ComputeGridBlocks(t.selfNumel, t.threadsPerBlock, aivCores);
    scatter_reduce_bwd_gm_init_kernel_do(selfPtr, outPtr, countPtr, hitPtr, t, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    t.threadsPerBlock = ChooseThreads(t.idxNumel);
    t.numBlocks = ComputeGridBlocks(t.idxNumel, t.threadsPerBlock, aivCores);
    scatter_reduce_bwd_gm_accum_kernel_do(idxPtr, srcPtr, outPtr, countPtr, hitPtr, t, stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    int64_t writeItems = std::max(t.selfNumel, t.idxNumel);
    t.threadsPerBlock = ChooseThreads(writeItems);
    t.numBlocks = ComputeGridBlocks(writeItems, t.threadsPerBlock, aivCores);
    scatter_reduce_bwd_gm_write_kernel_do(gOutPtr, selfPtr, idxPtr, srcPtr, outPtr, countPtr, hitPtr, gSelfPtr, gSrcPtr,
                                          t, stream);
    return PeekAclLaunchStatus();
}

static BwdDevPtrs ResolveBwdPtrs(const BwdValidatedArgs& v)
{
    return BwdDevPtrs{EffectivePtr(v.gOut, v.valBytes), EffectivePtr(v.self, v.valBytes),
                      EffectivePtr(v.idx, v.idxBytes),  EffectivePtr(v.src, v.valBytes),
                      EffectivePtr(v.out, v.valBytes),  EffectivePtr(v.gSelf, v.valBytes),
                      EffectivePtr(v.gSrc, v.valBytes)};
}

struct BwdPromotedDescrs {
    aclSparseTensorDescr gOut;
    aclSparseTensorDescr self;
    aclSparseTensorDescr idx;
    aclSparseTensorDescr src;
    aclSparseTensorDescr out;
    aclSparseTensorDescr gSelf;
    aclSparseTensorDescr gSrc;
};

static void PromoteBwdDescrs(BwdValidatedArgs& v, BwdPromotedDescrs& d)
{
    d.gOut = PromoteScalarTo1D(v.gOut);
    d.self = PromoteScalarTo1D(v.self);
    d.idx = PromoteScalarTo1D(v.idx);
    d.src = PromoteScalarTo1D(v.src);
    d.out = PromoteScalarTo1D(v.out);
    v.gOut = &d.gOut;
    v.self = &d.self;
    v.idx = &d.idx;
    v.src = &d.src;
    v.out = &d.out;
    if (v.gSelf != nullptr) {
        d.gSelf = PromoteScalarTo1D(v.gSelf);
        v.gSelf = &d.gSelf;
    }
    if (v.gSrc != nullptr) {
        d.gSrc = PromoteScalarTo1D(v.gSrc);
        v.gSrc = &d.gSrc;
    }
}

static aclsparseStatus_t LaunchScatterReduceBackward(
    aclsparseHandle_t handle, int32_t reduceOp, aclSparseConstTensorDescr_t gradOutDesc,
    aclSparseConstTensorDescr_t selfDesc, int64_t dim, aclSparseConstTensorDescr_t idxDesc,
    aclSparseConstTensorDescr_t srcDesc, aclSparseConstTensorDescr_t outDesc, bool includeSelf,
    aclSparseTensorDescr_t gradSelfDesc, aclSparseTensorDescr_t gradSrcDesc, void* workspace, size_t workspaceSize)
{
    BwdValidatedArgs v{};
    aclsparseStatus_t st = ValidateBackwardArgs(handle, gradOutDesc, selfDesc, dim, idxDesc, srcDesc, outDesc,
                                                gradSelfDesc, gradSrcDesc, v);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if ((v.gSelf == nullptr && v.gSrc == nullptr) || v.self->numel == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t aivCores = GetAivCoreCount();
    if (aivCores == 0U) {
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    BwdPromotedDescrs promoted{};
    PromoteBwdDescrs(v, promoted);
    auto* h = ScatterReduceToInternalHandle(handle);
    const BwdDevPtrs p = ResolveBwdPtrs(v);
    ScatterReduceBwdTilingData t{};
    FillBwdTilingBase(v, reduceOp, includeSelf, t);
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    if (v.idx->numel == 0) {
        return LaunchBackwardEmptyIdx(v, p, t, aivCores, h->stream);
    }
    const bool folded3d = TryFoldBwd3D(v.gOut, v.self, v.out, v.idx, v.src, v.gSelf, v.gSrc, v.normDim, t);
    if (ShouldUseBwdUb(folded3d, t.outerSize, t.selfDim, t.idxDim, t.innerSize, v.self->numel, v.idx->numel)) {
        t.pathMode = 1;
        t.threadsPerBlock = ChooseThreads(std::max(t.selfDim, t.idxDim));
        t.numBlocks = ClampBlocks(t.outerSize * t.innerSize, aivCores);
        scatter_reduce_bwd_ub_kernel_do(p.gOut, p.self, p.idx, p.src, p.out, p.gSelf, p.gSrc, t, h->stream);
        return PeekAclLaunchStatus();
    }
    GM_ADDR countPtr = nullptr;
    GM_ADDR hitPtr = nullptr;
    aclsparseStatus_t wsSt = ResolveBwdWorkspace(h, v.self->numel, includeSelf, workspace, workspaceSize, countPtr,
                                                 hitPtr);
    if (wsSt != ACL_SPARSE_STATUS_SUCCESS) {
        return wsSt;
    }
    return LaunchBackwardGmPath(p.gOut, p.self, p.idx, p.src, p.out, countPtr, hitPtr, p.gSelf, p.gSrc, t, folded3d,
                                aivCores, h->stream);
}

static aclsparseStatus_t ValidateBwdWsQueryArgs(aclsparseHandle_t handle, aclSparseConstTensorDescr_t selfDesc,
                                                int64_t dim, aclSparseConstTensorDescr_t idxDesc,
                                                aclSparseConstTensorDescr_t srcDesc, size_t* workspaceSize,
                                                int32_t& normDim)
{
    aclsparseStatus_t hSt = ValidateHandleAndStream(handle);
    if (hSt != ACL_SPARSE_STATUS_SUCCESS) {
        return hSt;
    }
    if (workspaceSize == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *workspaceSize = 0U;
    const auto* self = ScatterReduceToConstTensor(selfDesc);
    const auto* idx = ScatterReduceToConstTensor(idxDesc);
    const auto* src = ScatterReduceToConstTensor(srcDesc);
    if (!ValidateDescr(self, "self") || !ValidateDescr(idx, "index") || !ValidateDescr(src, "src")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (self->deviceId != idx->deviceId || self->deviceId != src->deviceId) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    int32_t valCode = 0;
    int64_t valBytes = 0;
    if (!MapFloatDtype(self->dataType, valCode, valBytes)) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    int32_t idxCode = 0;
    int64_t idxBytes = 0;
    if (src->dataType != self->dataType || !MapIndexDtype(idx->dataType, idxCode, idxBytes)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ValidateBwdIndexAndSrcShape(self, idx, src, dim, normDim);
}

} // namespace

extern "C" {

aclsparseStatus_t aclSparseScatterReduce_amax(aclsparseHandle_t handle, aclSparseConstTensorDescr_t self, int64_t dim,
                                              aclSparseConstTensorDescr_t index, aclSparseConstTensorDescr_t src,
                                              bool include_self, aclSparseTensorDescr_t output)
{
    return LaunchScatterReduceForward(handle, SCATTER_REDUCE_AMAX, self, dim, index, src, include_self, output);
}

aclsparseStatus_t aclSparseScatterReduce_amin(aclsparseHandle_t handle, aclSparseConstTensorDescr_t self, int64_t dim,
                                              aclSparseConstTensorDescr_t index, aclSparseConstTensorDescr_t src,
                                              bool include_self, aclSparseTensorDescr_t output)
{
    return LaunchScatterReduceForward(handle, SCATTER_REDUCE_AMIN, self, dim, index, src, include_self, output);
}

aclsparseStatus_t aclSparseScatterReduce_getWorkspaceSize(aclsparseHandle_t handle, aclSparseConstTensorDescr_t self,
                                                          int64_t dim, aclSparseConstTensorDescr_t index,
                                                          aclSparseConstTensorDescr_t src, bool include_self,
                                                          aclSparseConstTensorDescr_t output, size_t* workspaceSize)
{
    (void)include_self;
    if (workspaceSize == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *workspaceSize = 0U;
    int32_t valCode = 0;
    int64_t valBytes = 0;
    int32_t idxCode = 0;
    int64_t idxBytes = 0;
    int32_t normDim = 0;
    aclsparseStatus_t st = ValidateForwardArgs(handle, self, dim, index, src, output, valCode, valBytes, idxCode,
                                               idxBytes, normDim);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const PromotedFwdDescrs d = PromoteFwdDescrs(ScatterReduceToConstTensor(self), ScatterReduceToConstTensor(output),
                                                 ScatterReduceToConstTensor(index), ScatterReduceToConstTensor(src));
    GM_ADDR outEff = EffectivePtr(&d.out, valBytes);
    if (d.self.numel == 0 || d.idx.numel == 0 || IsSubWordGmDirectSafe(&d.out, outEff, valBytes)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    ScatterReduceTilingData dummy{};
    const bool folded3d = TryFold3D(&d.self, &d.out, &d.idx, &d.src, normDim, dummy);
    bool use2D = false;
    if (CanUseForwardUb(folded3d, valCode, dummy, use2D)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    size_t needWs = 0U;
    if (!TryComputeStagedFwdBytes(d.self.numel, valBytes, needWs)) {
        OP_LOGE(kTag, "staged workspace size overflow");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *workspaceSize = needWs;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t aclSparseScatterReduceBackward_getWorkspaceSize(aclsparseHandle_t handle,
                                                                  aclSparseConstTensorDescr_t selfDesc, int64_t dim,
                                                                  aclSparseConstTensorDescr_t idxDesc,
                                                                  aclSparseConstTensorDescr_t srcDesc,
                                                                  bool include_self, size_t* workspaceSize)
{
    int32_t normDim = 0;
    aclsparseStatus_t st = ValidateBwdWsQueryArgs(handle, selfDesc, dim, idxDesc, srcDesc, workspaceSize, normDim);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    const auto* self = ScatterReduceToConstTensor(selfDesc);
    const auto* idx = ScatterReduceToConstTensor(idxDesc);
    const auto* src = ScatterReduceToConstTensor(srcDesc);
    if (self->numel == 0 || idx->numel == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const PromotedFwdDescrs d = PromoteFwdDescrs(self, self, idx, src);
    ScatterReduceTilingData dummy{};
    const bool folded3d = TryFold3D(&d.self, &d.out, &d.idx, &d.src, normDim, dummy);
    if (ShouldUseBwdUb(folded3d, dummy.outerSize, dummy.selfDim, dummy.idxDim, dummy.innerSize, d.self.numel,
                       d.idx.numel)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    size_t needWs = 0U;
    if (!TryComputeBwdGmWorkspaceBytes(d.self.numel, include_self, needWs, nullptr)) {
        OP_LOGE(kTag, "backward workspace size overflow");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *workspaceSize = needWs;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t aclSparseScatterReduceBackward_amax(aclsparseHandle_t handle, aclSparseConstTensorDescr_t grad_output,
                                                      aclSparseConstTensorDescr_t self, int64_t dim,
                                                      aclSparseConstTensorDescr_t index,
                                                      aclSparseConstTensorDescr_t src,
                                                      aclSparseConstTensorDescr_t output, bool include_self,
                                                      aclSparseTensorDescr_t grad_self, aclSparseTensorDescr_t grad_src,
                                                      void* workspace, size_t workspaceSize)
{
    return LaunchScatterReduceBackward(handle, SCATTER_REDUCE_AMAX, grad_output, self, dim, index, src, output,
                                       include_self, grad_self, grad_src, workspace, workspaceSize);
}

aclsparseStatus_t aclSparseScatterReduceBackward_amin(aclsparseHandle_t handle, aclSparseConstTensorDescr_t grad_output,
                                                      aclSparseConstTensorDescr_t self, int64_t dim,
                                                      aclSparseConstTensorDescr_t index,
                                                      aclSparseConstTensorDescr_t src,
                                                      aclSparseConstTensorDescr_t output, bool include_self,
                                                      aclSparseTensorDescr_t grad_self, aclSparseTensorDescr_t grad_src,
                                                      void* workspace, size_t workspaceSize)
{
    return LaunchScatterReduceBackward(handle, SCATTER_REDUCE_AMIN, grad_output, self, dim, index, src, output,
                                       include_self, grad_self, grad_src, workspace, workspaceSize);
}

} // extern "C"
