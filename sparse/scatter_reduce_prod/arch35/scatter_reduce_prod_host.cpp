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
#include <cstring>
#include <limits>
#include <utility>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "scatter_reduce_tensor_log.h"
#include "scatter_reduce_prod_tiling_data.h"
#include "scatter_reduce_prod_kernel.h"

namespace {
using scatter_reduce_common::TensorMeta;

using namespace scatter_reduce_prod;

constexpr const char *kTag = "aclSparseScatterReduce_prod";

struct DtypeSpec {
    aclDataType aclType;
    int32_t code;
    uint32_t elemBytes;
    uint32_t accBytes;
    bool isFloat;
};

constexpr DtypeSpec kDtypeSpecs[] = {
    {ACL_FLOAT, kDtypeFp32, 4U, 4U, true},
    {ACL_BF16, kDtypeBf16, 2U, 4U, true},
    {ACL_FLOAT16, kDtypeFp16, 2U, 4U, true},
    {ACL_DOUBLE, kDtypeFp64, 8U, 8U, true},
    {ACL_UINT8, kDtypeUint8, 1U, 4U, false},
    {ACL_INT8, kDtypeInt8, 1U, 4U, false},
    {ACL_INT16, kDtypeInt16, 2U, 4U, false},
    {ACL_INT32, kDtypeInt32, 4U, 4U, false},
    {ACL_INT64, kDtypeInt64, 8U, 8U, false},
};

struct DtypeMeta {
    int32_t axis = 0;
    int32_t dtypeCode = 0;
    uint32_t elemBytes = 0U;
    uint32_t accBytes = 0U;
    bool isInplace = false;
};

struct SliceStrideInfo {
    int64_t selfSt = 0;
    int64_t srcSt = 0;
    int64_t idxSt = 0;
    int64_t outSt = 0;
    int64_t goSt = 0;
    int64_t gsSt = 0;
    int64_t gsrcSt = 0;
};

struct PlanEnv {
    uint32_t aivCores = 1U;
    uint64_t ubBudget = 0ULL;
    uint32_t elemBytes = 0U;
    uint32_t accBytes = 0U;
    bool isBackward = false;
    bool includeSelf = false;
    bool isInplace = false;
    bool needGradSelf = false;
    bool needGradSrc = false;
};

inline uint64_t AlignUp64(uint64_t v, uint64_t align)
{
    return (align == 0ULL) ? v : (((v + align - 1ULL) / align) * align);
}

inline uint32_t AlignUp32(uint32_t v, uint32_t align)
{
    return (align == 0U) ? v : (((v + align - 1U) / align) * align);
}

inline uint64_t CalcTransposedUbBytes(uint32_t bucketStride, uint32_t tpb, uint32_t accBytes)
{
    const uint64_t slots = static_cast<uint64_t>(bucketStride) * static_cast<uint64_t>(tpb);
    return AlignUp64(slots * static_cast<uint64_t>(accBytes), 32ULL) + AlignUp64(slots, 32ULL);
}

bool MapDtype(aclDataType dt, int32_t &code, uint32_t &elemBytes, uint32_t &accBytes, bool &isFloat)
{
    for (const auto &spec : kDtypeSpecs) {
        if (spec.aclType == dt) {
            code = spec.code;
            elemBytes = spec.elemBytes;
            accBytes = spec.accBytes;
            isFloat = spec.isFloat;
            return true;
        }
    }
    return false;
}

aclsparseStatus_t ValidateHandle(aclsparseHandle_t handle, aclsparseContext *&ctx)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    ctx = reinterpret_cast<aclsparseContext *>(handle);
    if (ctx->signature != kAclSparseHandleSignature) {
        OP_LOGE(kTag, "invalid handle signature");
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }
    if (ctx->stream == nullptr) {
        OP_LOGE(kTag, "handle stream is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

bool HasInternalOverlap(const TensorMeta *t)
{
    if (t->numel <= 1 || t->ndim <= 0) {
        return false;
    }
    std::pair<int64_t, int64_t> dims[kMaxTensorDims];
    int32_t count = 0;
    for (int32_t d = 0; d < t->ndim; ++d) {
        if (t->shape[d] > 1) {
            if (t->strides[d] == 0) {
                return true;
            }
            dims[count++] = {t->strides[d], t->shape[d]};
        }
    }
    std::sort(dims, dims + count, [](const auto &a, const auto &b) { return a.first < b.first; });
    int64_t maxOffset = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (dims[i].first <= maxOffset) {
            return true;
        }
        maxOffset += (dims[i].second - 1) * dims[i].first;
    }
    return false;
}

void ComputeByteRange(const TensorMeta *t, uint32_t elemBytes, uintptr_t &lo, uintptr_t &hi)
{
    if (t == nullptr || t->numel == 0 || t->data == nullptr) {
        lo = 0U;
        hi = 0U;
        return;
    }
    int64_t maxElemOff = 0;
    for (int32_t d = 0; d < t->ndim; ++d) {
        if (t->shape[d] > 1) {
            maxElemOff += (t->shape[d] - 1) * t->strides[d];
        }
    }
    lo = reinterpret_cast<uintptr_t>(t->data);
    hi = lo + static_cast<uintptr_t>(maxElemOff + 1) * static_cast<uintptr_t>(elemBytes);
}

bool RangesOverlap(uintptr_t aLo, uintptr_t aHi, uintptr_t bLo, uintptr_t bHi)
{
    if (aLo == aHi || bLo == bHi) {
        return false;
    }
    return (aLo < bHi) && (bLo < aHi);
}

bool IsExactSameTensor(const TensorMeta *a, const TensorMeta *b)
{
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a->data != b->data || a->ndim != b->ndim || a->dataType != b->dataType || a->deviceId != b->deviceId) {
        return false;
    }
    for (int32_t d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d] || a->strides[d] != b->strides[d]) {
            return false;
        }
    }
    return true;
}

aclsparseStatus_t NormalizeDim(int32_t ndim, int64_t dim, int32_t &axis)
{
    const int64_t effRank = (ndim == 0) ? 1 : static_cast<int64_t>(ndim);
    if (dim < -effRank || dim >= effRank) {
        OP_LOGE(kTag, "dim=%lld out of range [%lld, %lld]",
                static_cast<long long>(dim), static_cast<long long>(-effRank),
                static_cast<long long>(effRank - 1));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    axis = (ndim == 0) ? 0 : static_cast<int32_t>(dim < 0 ? dim + ndim : dim);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateCommonMeta(
    const TensorMeta *self, int64_t dim, const TensorMeta *index,
    const TensorMeta *src, const TensorMeta *peer, bool requireFloat, DtypeMeta &meta)
{
    if (index->deviceId != self->deviceId || src->deviceId != self->deviceId || peer->deviceId != self->deviceId) {
        OP_LOGE(kTag, "deviceId mismatch among tensors");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (index->ndim != self->ndim || src->ndim != self->ndim || peer->ndim != self->ndim) {
        OP_LOGE(kTag, "ndim mismatch among tensors");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    aclsparseStatus_t st = NormalizeDim(self->ndim, dim, meta.axis);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (index->dataType != ACL_INT64) {
        OP_LOGE(kTag, "index dtype must be ACL_INT64, got %d", static_cast<int>(index->dataType));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (src->dataType != self->dataType || peer->dataType != self->dataType) {
        OP_LOGE(kTag, "dtype mismatch among tensors");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    bool isFloat = false;
    if (!MapDtype(self->dataType, meta.dtypeCode, meta.elemBytes, meta.accBytes, isFloat)) {
        OP_LOGE(kTag, "unsupported dtype %d", static_cast<int>(self->dataType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (requireFloat && !isFloat) {
        OP_LOGE(kTag, "backward only supports floating-point dtypes, got %d", static_cast<int>(self->dataType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateForwardOverlap(
    const TensorMeta *self, const TensorMeta *index,
    const TensorMeta *src, const TensorMeta *output,
    uint32_t elemBytes, bool &isInplace)
{
    if (HasInternalOverlap(output)) {
        OP_LOGE(kTag, "output tensor has internal memory overlap");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    isInplace = IsExactSameTensor(output, self);
    uintptr_t oLo = 0U, oHi = 0U, sLo = 0U, sHi = 0U, srcLo = 0U, srcHi = 0U, iLo = 0U, iHi = 0U;
    ComputeByteRange(output, elemBytes, oLo, oHi);
    ComputeByteRange(self, elemBytes, sLo, sHi);
    ComputeByteRange(src, elemBytes, srcLo, srcHi);
    ComputeByteRange(index, 8U, iLo, iHi);
    if (!isInplace && RangesOverlap(oLo, oHi, sLo, sHi)) {
        OP_LOGE(kTag, "partial alias between output and self is not allowed");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (index->numel > 0 && (RangesOverlap(oLo, oHi, srcLo, srcHi) || RangesOverlap(oLo, oHi, iLo, iHi))) {
        OP_LOGE(kTag, "output overlaps src or index");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateForwardParams(
    const TensorMeta *self, int64_t dim, const TensorMeta *index,
    const TensorMeta *src, const TensorMeta *output, DtypeMeta &meta)
{
    aclsparseStatus_t st = ValidateCommonMeta(self, dim, index, src, output, false, meta);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    for (int32_t d = 0; d < self->ndim; ++d) {
        if (output->shape[d] != self->shape[d] || index->shape[d] > src->shape[d]) {
            OP_LOGE(kTag, "shape mismatch at dim %d", d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (d != meta.axis && index->shape[d] > self->shape[d]) {
            OP_LOGE(kTag, "index.size(%d) exceeds self.size(%d)", d, d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    return ValidateForwardOverlap(self, index, src, output, meta.elemBytes, meta.isInplace);
}

aclsparseStatus_t ValidateBackwardOptOutput(
    const char *name, const TensorMeta *ref, const TensorMeta *opt, bool checkOverlap)
{
    if (opt == nullptr) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (opt->deviceId != ref->deviceId || opt->ndim != ref->ndim || opt->dataType != ref->dataType) {
        OP_LOGE(kTag, "backward %s metadata mismatch", name);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    for (int32_t d = 0; d < ref->ndim; ++d) {
        if (opt->shape[d] != ref->shape[d]) {
            OP_LOGE(kTag, "backward %s shape mismatch at dim %d", name, d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    if (checkOverlap && HasInternalOverlap(opt)) {
        OP_LOGE(kTag, "backward %s has internal overlap", name);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateBackwardParams(
    const TensorMeta *gradOut, const TensorMeta *self, int64_t dim,
    const TensorMeta *index, const TensorMeta *src,
    const TensorMeta *gradSelf, const TensorMeta *gradSrc,
    bool needGradSelf, bool needGradSrc, DtypeMeta &meta)
{
    aclsparseStatus_t st = ValidateCommonMeta(self, dim, index, src, gradOut, true, meta);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    for (int32_t d = 0; d < self->ndim; ++d) {
        if (gradOut->shape[d] != self->shape[d] || src->shape[d] != index->shape[d]) {
            OP_LOGE(kTag, "backward shape mismatch at dim %d", d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        if (d != meta.axis && index->shape[d] > self->shape[d]) {
            OP_LOGE(kTag, "backward index.size(%d) > self.size(%d)", d, d);
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    st = ValidateBackwardOptOutput("gradSelf", self, gradSelf, needGradSelf);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ValidateBackwardOptOutput("gradSrc", src, gradSrc, needGradSrc);
}

SliceStrideInfo ReadSliceStrides(
    const TensorMeta *self, const TensorMeta *index, const TensorMeta *src,
    const TensorMeta *output, const TensorMeta *gradOut,
    const TensorMeta *gradSelf, const TensorMeta *gradSrc, int32_t d)
{
    SliceStrideInfo info{};
    info.selfSt = self->strides[d];
    info.srcSt = src->strides[d];
    info.idxSt = index->strides[d];
    info.outSt = (output != nullptr) ? output->strides[d] : 0;
    info.goSt = (gradOut != nullptr) ? gradOut->strides[d] : 0;
    info.gsSt = (gradSelf != nullptr) ? gradSelf->strides[d] : 0;
    info.gsrcSt = (gradSrc != nullptr) ? gradSrc->strides[d] : 0;
    return info;
}

bool CanMergeSliceDim(
    const ScatterReduceProdTilingData &t, int32_t prev, int64_t sDim, int64_t iDim,
    const SliceStrideInfo &st, bool hasOut, bool hasGo, bool hasGs, bool hasGsrc)
{
    if (prev < 0 || t.selfSliceDims[prev] != t.idxSliceDims[prev] || sDim != iDim) {
        return false;
    }
    return (t.selfSliceStrides[prev] == st.selfSt * sDim) &&
           (t.srcSliceStrides[prev] == st.srcSt * sDim) &&
           (t.idxSliceStrides[prev] == st.idxSt * sDim) &&
           (!hasOut || t.outSliceStrides[prev] == st.outSt * sDim) &&
           (!hasGo || t.gradOutSliceStrides[prev] == st.goSt * sDim) &&
           (!hasGs || t.gradSelfSliceStrides[prev] == st.gsSt * sDim) &&
           (!hasGsrc || t.gradSrcSliceStrides[prev] == st.gsrcSt * sDim);
}

void WriteSliceSlot(ScatterReduceProdTilingData &t, int32_t slot, int64_t sDim, int64_t iDim, const SliceStrideInfo &st)
{
    t.selfSliceDims[slot] = sDim;
    t.idxSliceDims[slot] = iDim;
    t.selfSliceStrides[slot] = st.selfSt;
    t.srcSliceStrides[slot] = st.srcSt;
    t.idxSliceStrides[slot] = st.idxSt;
    t.outSliceStrides[slot] = st.outSt;
    t.gradOutSliceStrides[slot] = st.goSt;
    t.gradSelfSliceStrides[slot] = st.gsSt;
    t.gradSrcSliceStrides[slot] = st.gsrcSt;
}

void SetAxisStrides(int64_t selfDim, int64_t idxDim, const SliceStrideInfo &axisSt, ScatterReduceProdTilingData &t)
{
    t.selfDimSize = selfDim;
    t.idxDimSize = idxDim;
    t.selfDimStride = axisSt.selfSt;
    t.srcDimStride = axisSt.srcSt;
    t.idxDimStride = axisSt.idxSt;
    t.outDimStride = axisSt.outSt;
    t.gradOutDimStride = axisSt.goSt;
    t.gradSelfDimStride = axisSt.gsSt;
    t.gradSrcDimStride = axisSt.gsrcSt;
}

void PopulateViewsAndCompress(
    const TensorMeta *self, const TensorMeta *index, const TensorMeta *src,
    const TensorMeta *output, const TensorMeta *gradOut,
    const TensorMeta *gradSelf, const TensorMeta *gradSrc,
    int32_t axis, ScatterReduceProdTilingData &t)
{
    t.ndim = self->ndim;
    t.selfNumel = self->numel;
    t.idxNumel = index->numel;
    if (self->ndim == 0) {
        t.sliceRank = 0;
        t.selfDimSize = 1;
        t.idxDimSize = 1;
        t.selfSlices = 1;
        t.idxSlices = 1;
        t.partialIndex = 0;
        return;
    }
    const SliceStrideInfo axisSt = ReadSliceStrides(self, index, src, output, gradOut, gradSelf, gradSrc, axis);
    SetAxisStrides(self->shape[axis], index->shape[axis], axisSt, t);

    int32_t sr = 0;
    int64_t selfSlices = 1;
    int64_t idxSlices = 1;
    bool partial = false;
    for (int32_t d = 0; d < self->ndim; ++d) {
        if (d == axis) {
            continue;
        }
        const int64_t sDim = self->shape[d];
        const int64_t iDim = index->shape[d];
        selfSlices *= sDim;
        idxSlices *= iDim;
        partial = partial || (iDim < sDim);
        if (sDim == 1 && iDim == 1) {
            continue;
        }
        const SliceStrideInfo st = ReadSliceStrides(self, index, src, output, gradOut, gradSelf, gradSrc, d);
        if (CanMergeSliceDim(t, sr - 1, sDim, iDim, st, output != nullptr, gradOut != nullptr,
                             gradSelf != nullptr, gradSrc != nullptr)) {
            WriteSliceSlot(t, sr - 1, t.selfSliceDims[sr - 1] * sDim, t.idxSliceDims[sr - 1] * iDim, st);
            continue;
        }
        WriteSliceSlot(t, sr++, sDim, iDim, st);
    }
    t.sliceRank = sr;
    t.selfSlices = selfSlices;
    t.idxSlices = idxSlices;
    t.partialIndex = partial ? 1 : 0;
}

void PlanEmptyOrZeroDim(uint32_t aivCores, ScatterReduceProdTilingData &t)
{
    t.pathKind = kPathEmptyOrZeroDim;
    if (t.ndim == 0) {
        t.numBlocks = 1U;
        t.threadsPerBlock = 1U;
        return;
    }
    const uint64_t totalElems = static_cast<uint64_t>(t.selfSlices) * static_cast<uint64_t>(t.selfDimSize);
    t.threadsPerBlock = std::min(kMaxThreadsPerBlock, static_cast<uint32_t>(std::max<uint64_t>(1ULL, totalElems)));
    t.numBlocks = std::max(1U, std::min(aivCores, CeilDiv<uint32_t>(totalElems, t.threadsPerBlock)));
}

bool TryPlanBlockSliceContigK(const PlanEnv &env, uint64_t wsOffset, ScatterReduceProdTilingData &t)
{
    const int64_t mLen = t.selfDimSize;
    const bool contigAlongK = (t.partialIndex == 0) && (t.idxDimStride == 1) && (t.srcDimStride == 1) &&
                              (t.selfDimStride == 1) && (mLen >= 1 && mLen <= 2048) &&
                              (t.idxDimSize >= 128) && (t.selfSlices >= 16);
    if (!contigAlongK) {
        return false;
    }
    constexpr uint32_t kG = 8U;
    const uint64_t slotsPerSlice = static_cast<uint64_t>(mLen) * static_cast<uint64_t>(kG);
    const uint64_t bytesProd = AlignUp64(slotsPerSlice * static_cast<uint64_t>(env.accBytes), 32ULL);
    const uint64_t bytesHit = AlignUp64(slotsPerSlice, 32ULL);
    const uint64_t perSliceUb = (!env.isBackward) ? (bytesProd + bytesHit) : (2ULL * bytesProd + bytesHit);
    const uint32_t maxSlicesByUb = (perSliceUb > 0ULL) ? static_cast<uint32_t>(env.ubBudget / perSliceUb) : 0U;
    uint32_t slicesPerBlock = std::min<uint32_t>(16U, maxSlicesByUb);
    if (slicesPerBlock >= 4U) {
        slicesPerBlock = (slicesPerBlock / 4U) * 4U;
    }
    if (slicesPerBlock < 1U) {
        return false;
    }
    t.pathKind = kPathBlockSliceContigK;
    const uint32_t neededBlocks = CeilDiv<uint32_t>(static_cast<uint64_t>(t.selfSlices), slicesPerBlock);
    t.numBlocks = std::max(1U, std::min(env.aivCores, neededBlocks));
    t.threadsPerBlock = slicesPerBlock * kG;
    t.ubBucketStride = static_cast<uint32_t>(mLen);
    t.ubAllocBytes = static_cast<uint32_t>(static_cast<uint64_t>(slicesPerBlock) * perSliceUb);
    t.totalWorkspaceBytes = wsOffset;
    return true;
}

void SelectSplitKUbMode(
    const PlanEnv &env, bool singleThreadFitsUb, uint32_t bucketStride, uint32_t tpb, ScatterReduceProdTilingData &t)
{
    int32_t useUbMode = 0;
    uint32_t ubAlloc = 0U;
    const uint64_t needUbStage1 = CalcTransposedUbBytes(bucketStride, tpb, env.accBytes);
    if (singleThreadFitsUb && needUbStage1 <= env.ubBudget) {
        useUbMode = 1;
        ubAlloc = static_cast<uint32_t>(needUbStage1);
        if (env.isBackward && env.needGradSrc) {
            const uint64_t slots = static_cast<uint64_t>(bucketStride) * static_cast<uint64_t>(tpb);
            const uint64_t needUbStage3Dual = 2ULL * AlignUp64(slots * static_cast<uint64_t>(env.accBytes), 32ULL);
            if (needUbStage3Dual <= env.ubBudget) {
                useUbMode = 2;
                ubAlloc = static_cast<uint32_t>(std::max(needUbStage1, needUbStage3Dual));
            }
        }
    }
    t.useUbInSplitK = useUbMode;
    t.ubBucketStride = bucketStride;
    t.ubAllocBytes = ubAlloc;
}

bool TryPlanSplitK(
    const PlanEnv &env, bool singleThreadFitsUb, uint32_t bucketStride,
    uint64_t wsOffset, ScatterReduceProdTilingData &t)
{
    const uint64_t slotBytes = (env.isBackward && env.needGradSrc)
                                   ? (2ULL * static_cast<uint64_t>(env.accBytes) + 1ULL)
                                   : (static_cast<uint64_t>(env.accBytes) + 1ULL);
    const uint64_t totalBuckets = static_cast<uint64_t>(t.selfDimSize) * static_cast<uint64_t>(t.idxSlices);
    const uint64_t oneChunkBytes = totalBuckets * slotBytes;
    const uint64_t maxChunksByWs = (oneChunkBytes > 0ULL) ? (kSplitKWorkspaceCapBytes / oneChunkBytes) : 0ULL;
    const bool eligible = (t.partialIndex == 0) && (t.idxSlices < static_cast<int64_t>(env.aivCores) * 2) &&
                          (t.idxDimSize >= 256) && (maxChunksByWs >= 2ULL);
    if (!eligible) {
        return false;
    }
    const uint64_t cappedChunks = std::min<uint64_t>(std::min(env.aivCores, kMaxSplitKChunks), maxChunksByWs);
    uint32_t chunks = std::min(static_cast<uint32_t>(cappedChunks),
                               static_cast<uint32_t>(std::max<int64_t>(2, t.idxDimSize / 64)));
    uint32_t sliceGroups = 1U;
    if (t.idxSlices >= 64 && chunks < env.aivCores) {
        const uint32_t maxByCores = std::max(1U, (chunks > 0U) ? (env.aivCores / chunks) : 1U);
        sliceGroups = std::max(1U, std::min<uint32_t>(static_cast<uint32_t>(t.idxSlices / 32), maxByCores));
    }
    const uint32_t slicesPerGroup = CeilDiv<uint32_t>(static_cast<uint64_t>(t.idxSlices), sliceGroups);
    const uint32_t tpb = std::max(1U, std::min(kMaxThreadsPerBlock, AlignUp32(slicesPerGroup, kWarpSize)));
    SelectSplitKUbMode(env, singleThreadFitsUb, bucketStride, tpb, t);

    t.pathKind = kPathSplitK;
    t.splitKChunks = chunks;
    t.splitKSliceGroups = sliceGroups;
    t.numBlocks = chunks * sliceGroups;
    t.threadsPerBlock = tpb;
    const uint32_t clampedBuckets = static_cast<uint32_t>(std::max<uint64_t>(32ULL, totalBuckets));
    t.mergeThreadsPerBlock = std::min(kMaxThreadsPerBlock, clampedBuckets);
    t.mergeNumBlocks = std::max(1U, std::min(env.aivCores, CeilDiv<uint32_t>(totalBuckets, t.mergeThreadsPerBlock)));

    const uint64_t prodBytes = static_cast<uint64_t>(chunks) * totalBuckets * static_cast<uint64_t>(env.accBytes);
    const uint64_t hitBytes = static_cast<uint64_t>(chunks) * totalBuckets;
    t.wsChunkProdOffset = wsOffset;
    wsOffset = AlignUp64(wsOffset + prodBytes, kWorkspaceAlignBytes);
    if (env.isBackward && env.needGradSrc) {
        t.wsChunkSuffOffset = wsOffset;
        wsOffset = AlignUp64(wsOffset + prodBytes, kWorkspaceAlignBytes);
    }
    t.wsChunkHitOffset = wsOffset;
    t.totalWorkspaceBytes = AlignUp64(wsOffset + hitBytes, kWorkspaceAlignBytes);
    return true;
}

void PlanUbDirect(const PlanEnv &env, uint32_t bucketStride, uint64_t wsOffset, ScatterReduceProdTilingData &t)
{
    t.pathKind = kPathUbDirect;
    t.ubBucketStride = bucketStride;
    const uint64_t perThreadApprox = static_cast<uint64_t>(bucketStride) * static_cast<uint64_t>(env.accBytes + 1U);
    const uint64_t avail = (env.ubBudget > 64ULL) ? (env.ubBudget - 64ULL) : 0ULL;
    uint32_t maxTpbByUb = (perThreadApprox > 0ULL)
                              ? static_cast<uint32_t>(std::min<uint64_t>(kMaxThreadsPerBlock, avail / perThreadApprox))
                              : 1U;
    maxTpbByUb = std::max(1U, maxTpbByUb);
    while (maxTpbByUb > 1U && CalcTransposedUbBytes(bucketStride, maxTpbByUb, env.accBytes) > env.ubBudget) {
        --maxTpbByUb;
    }
    const bool coalesced = (t.sliceRank >= 1) && (t.idxSliceStrides[t.sliceRank - 1] <= 4) &&
                           (t.idxDimStride > t.idxSliceStrides[t.sliceRank - 1]);
    if (coalesced && t.selfSlices <= static_cast<int64_t>(maxTpbByUb)) {
        t.numBlocks = 1U;
        t.threadsPerBlock = static_cast<uint32_t>(t.selfSlices);
    } else {
        const uint32_t cappedSlices = static_cast<uint32_t>(std::min<int64_t>(t.selfSlices, 1000000));
        t.numBlocks = std::max(1U, std::min(env.aivCores, cappedSlices));
        const uint32_t perBlock = CeilDiv<uint32_t>(static_cast<uint64_t>(t.selfSlices), t.numBlocks);
        t.threadsPerBlock = std::max(1U, std::min(maxTpbByUb, perBlock));
    }
    t.ubAllocBytes = static_cast<uint32_t>(CalcTransposedUbBytes(bucketStride, t.threadsPerBlock, env.accBytes));
    t.totalWorkspaceBytes = wsOffset;
}

void PlanGmStreaming(const PlanEnv &env, uint64_t wsOffset, ScatterReduceProdTilingData &t)
{
    t.pathKind = kPathGmStreaming;
    const uint64_t idxBuckets = static_cast<uint64_t>(t.selfDimSize) * static_cast<uint64_t>(t.idxSlices);
    const uint64_t selfBuckets = static_cast<uint64_t>(t.selfDimSize) * static_cast<uint64_t>(t.selfSlices);
    t.mergeThreadsPerBlock = kMaxThreadsPerBlock;
    t.mergeNumBlocks = std::max(1U, std::min(env.aivCores, CeilDiv<uint32_t>(selfBuckets, t.mergeThreadsPerBlock)));
    if (t.idxSlices <= 64) {
        t.numBlocks = 1U;
        t.threadsPerBlock = static_cast<uint32_t>(t.idxSlices);
    } else {
        t.numBlocks = std::min(env.aivCores, static_cast<uint32_t>(std::min<int64_t>(t.idxSlices, 1000000)));
        const uint32_t perBlockIdx = CeilDiv<uint32_t>(static_cast<uint64_t>(t.idxSlices), t.numBlocks);
        t.threadsPerBlock = std::max(1U, std::min(kMaxThreadsPerBlock, perBlockIdx));
    }
    const bool canReuse = env.isBackward ? (env.needGradSelf && env.accBytes == env.elemBytes)
                                         : (env.accBytes == env.elemBytes && (env.includeSelf || !env.isInplace));
    if (!canReuse) {
        t.wsGmAccOffset = wsOffset;
        wsOffset = AlignUp64(wsOffset + idxBuckets * static_cast<uint64_t>(env.accBytes), kWorkspaceAlignBytes);
    }
    const bool needHit = env.isBackward ? (env.needGradSelf && !env.includeSelf) : (!env.includeSelf || !canReuse);
    if (needHit) {
        t.wsGmHitOffset = wsOffset;
        wsOffset = AlignUp64(wsOffset + idxBuckets, kWorkspaceAlignBytes);
    }
    t.totalWorkspaceBytes = wsOffset;
}

void ResetTilingPlanFields(
    int32_t dtypeCode, bool includeSelf, bool isInplace, bool needGradSelf,
    bool needGradSrc, ScatterReduceProdTilingData &t)
{
    t.dtypeCode = dtypeCode;
    t.includeSelf = includeSelf ? 1 : 0;
    t.isInplace = isInplace ? 1 : 0;
    t.needGradSelf = needGradSelf ? 1 : 0;
    t.needGradSrc = needGradSrc ? 1 : 0;
    t.useFp32PrefixWs = 0;
    t.useUbInSplitK = 0;
    t.reserved0 = 0;
    t.wsChunkProdOffset = UINT64_MAX;
    t.wsChunkSuffOffset = UINT64_MAX;
    t.wsChunkHitOffset = UINT64_MAX;
    t.wsPrefixOffset = UINT64_MAX;
    t.wsGmAccOffset = UINT64_MAX;
    t.wsGmHitOffset = UINT64_MAX;
    t.totalWorkspaceBytes = 0ULL;
}

bool IsEmptyOrZeroDimTiling(const ScatterReduceProdTilingData &t)
{
    return (t.ndim == 0 || t.idxDimSize == 0 || t.selfDimSize == 0 || t.selfSlices == 0 || t.idxSlices == 0);
}

uint64_t ReserveFp32PrefixWsIfNeeded(const PlanEnv &env, int32_t dtypeCode, ScatterReduceProdTilingData &t)
{
    if (!env.isBackward || !env.needGradSrc || (dtypeCode != kDtypeBf16 && dtypeCode != kDtypeFp16)) {
        return 0ULL;
    }
    const uint64_t prefBytes = static_cast<uint64_t>(t.idxSlices) * static_cast<uint64_t>(t.idxDimSize) * 4ULL;
    if (prefBytes > kPrefixFp32WorkspaceCapBytes) {
        return 0ULL;
    }
    t.useFp32PrefixWs = 1;
    t.wsPrefixOffset = 0ULL;
    return AlignUp64(prefBytes, kWorkspaceAlignBytes);
}

aclsparseStatus_t BuildPlan(
    bool isBackward, int32_t dtypeCode, uint32_t elemBytes, uint32_t accBytes,
    bool includeSelf, bool isInplace, bool needGradSelf, bool needGradSrc, ScatterReduceProdTilingData &t)
{
    const uint32_t aivCores = GetAivCoreCount();
    const uint64_t rawUb = GetUbSize();
    if (aivCores == 0U || rawUb <= kSimtDcacheReserveBytes + 4096ULL) {
        OP_LOGE(kTag, "invalid hardware info aivCores=%u rawUb=%llu", aivCores, static_cast<unsigned long long>(rawUb));
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    const PlanEnv env{aivCores, std::min(rawUb - kSimtDcacheReserveBytes, kMaxUbAllocBytes) - 1024ULL,
                      elemBytes, accBytes, isBackward, includeSelf, isInplace, needGradSelf, needGradSrc};
    ResetTilingPlanFields(dtypeCode, includeSelf, isInplace, needGradSelf, needGradSrc, t);

    if (IsEmptyOrZeroDimTiling(t)) {
        PlanEmptyOrZeroDim(aivCores, t);
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const uint64_t wsOffset = ReserveFp32PrefixWsIfNeeded(env, dtypeCode, t);
    if (TryPlanBlockSliceContigK(env, wsOffset, t)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const uint32_t bucketStride = static_cast<uint32_t>(std::min<int64_t>(t.selfDimSize, 1048576));
    const bool singleThreadFitsUb =
        (t.selfDimSize <= 65536) && (CalcTransposedUbBytes(bucketStride, 1U, accBytes) <= env.ubBudget);
    if (TryPlanSplitK(env, singleThreadFitsUb, bucketStride, wsOffset, t)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (singleThreadFitsUb) {
        PlanUbDirect(env, bucketStride, wsOffset, t);
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    PlanGmStreaming(env, wsOffset, t);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ResolveWorkspace(
    aclsparseContext *ctx, uint64_t requiredBytes, void *explicitWs,
    size_t explicitWsSize, bool hasExplicitWs, GM_ADDR &resolvedWs, WorkspaceLease &lease)
{
    resolvedWs = nullptr;
    if (requiredBytes == 0ULL) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    if (hasExplicitWs) {
        if (explicitWs == nullptr || static_cast<uint64_t>(explicitWsSize) < requiredBytes) {
            OP_LOGE(kTag, "explicit workspace insufficient: have=%zu need=%llu",
                    explicitWsSize, static_cast<unsigned long long>(requiredBytes));
            return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
        }
        resolvedWs = reinterpret_cast<GM_ADDR>(explicitWs);
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    aclsparseStatus_t st = aclsparseEnsureDefaultWorkspace(ctx, static_cast<size_t>(requiredBytes));
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    resolvedWs = reinterpret_cast<GM_ADDR>(lease.Get(ctx));
    return resolvedWs != nullptr ? ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

struct PreparedForward {
    TensorMeta selfMeta;
    TensorMeta indexMeta;
    TensorMeta srcMeta;
    TensorMeta outputMeta;
    aclsparseContext *ctx = nullptr;
    const TensorMeta *self = nullptr;
    const TensorMeta *index = nullptr;
    const TensorMeta *src = nullptr;
    const TensorMeta *output = nullptr;
    DtypeMeta meta{};
    ScatterReduceProdTilingData tiling{};
};

template <typename Prepared>
aclsparseStatus_t PrepareInputViews(const aclsparseScatterReduceTensor* selfDescr,
                                    const aclsparseScatterReduceTensor* indexDescr,
                                    const aclsparseScatterReduceTensor* srcDescr, Prepared& prep, const char* api)
{
    if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.selfMeta, selfDescr, kMaxTensorDims, api, "self")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    prep.self = &prep.selfMeta;
    if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.indexMeta, indexDescr, kMaxTensorDims, api, "index")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    prep.index = &prep.indexMeta;
    if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.srcMeta, srcDescr, kMaxTensorDims, api, "src")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    prep.src = &prep.srcMeta;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t PrepareForward(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* selfDescr, int64_t dim,
    const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool includeSelf, const aclsparseScatterReduceTensor* outDescr, PreparedForward &prep, const char* api)
{
    aclsparseStatus_t st = ValidateHandle(handle, prep.ctx);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    st = PrepareInputViews(selfDescr, indexDescr, srcDescr, prep, api);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.outputMeta, outDescr, kMaxTensorDims, api, "output")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    prep.output = &prep.outputMeta;
    st = ValidateForwardParams(prep.self, dim, prep.index, prep.src, prep.output, prep.meta);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    PopulateViewsAndCompress(prep.self, prep.index, prep.src, prep.output, nullptr, nullptr, nullptr, prep.meta.axis,
                             prep.tiling);
    return BuildPlan(false, prep.meta.dtypeCode, prep.meta.elemBytes, prep.meta.accBytes,
                     includeSelf, prep.meta.isInplace, false, false, prep.tiling);
}

void DispatchForwardKernels(
    const PreparedForward &prep, bool includeSelf, GM_ADDR wsGm, aclrtStream stream)
{
    auto *selfGm = reinterpret_cast<GM_ADDR>(prep.self->data);
    auto *idxGm = reinterpret_cast<GM_ADDR>(prep.index->data);
    auto *srcGm = reinterpret_cast<GM_ADDR>(prep.src->data);
    auto *outGm = reinterpret_cast<GM_ADDR>(prep.output->data);
    const auto &t = prep.tiling;

    if (t.pathKind == kPathEmptyOrZeroDim) {
        scatter_reduce_prod_zero_or_copy_do(selfGm, idxGm, srcGm, outGm, t, stream);
    } else if (t.pathKind == kPathBlockSliceContigK) {
        scatter_reduce_prod_block_slice_contigk_do(selfGm, idxGm, srcGm, outGm, t, stream);
    } else if (t.pathKind == kPathUbDirect) {
        scatter_reduce_prod_ub_direct_do(selfGm, idxGm, srcGm, outGm, t, stream);
    } else if (t.pathKind == kPathSplitK) {
        scatter_reduce_prod_splitk_stage1_do(idxGm, srcGm, wsGm, t, stream);
        scatter_reduce_prod_splitk_stage2_do(selfGm, outGm, wsGm, t, stream);
    } else {
        if ((t.wsGmAccOffset != UINT64_MAX) || !prep.meta.isInplace || !includeSelf) {
            scatter_reduce_prod_gm_init_do(selfGm, outGm, wsGm, t, stream);
        }
        scatter_reduce_prod_gm_scan_do(selfGm, idxGm, srcGm, outGm, wsGm, t, stream);
        if ((t.wsGmAccOffset != UINT64_MAX) || (t.wsGmHitOffset != UINT64_MAX)) {
            scatter_reduce_prod_gm_finalize_do(selfGm, outGm, wsGm, t, stream);
        }
    }
}

aclsparseStatus_t ExecuteForward(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* selfDescr, int64_t dim,
    const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool includeSelf, const aclsparseScatterReduceTensor* outDescr,
    void *explicitWs, size_t explicitWsSize, bool hasExplicitWs)
{
    PreparedForward prep{};
    aclsparseStatus_t st = PrepareForward(handle, selfDescr, dim, indexDescr, srcDescr, includeSelf, outDescr, prep,
        hasExplicitWs ? "aclSparseScatterReduce_prod_withWorkspace" : "aclSparseScatterReduce_prod");
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (prep.tiling.selfNumel == 0 ||
        (prep.tiling.pathKind == kPathEmptyOrZeroDim && prep.tiling.ndim > 0 && prep.meta.isInplace)) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    WorkspaceLease lease;
    GM_ADDR wsGm = nullptr;
    st = ResolveWorkspace(prep.ctx, prep.tiling.totalWorkspaceBytes, explicitWs, explicitWsSize, hasExplicitWs, wsGm, lease);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    lease.MarkSubmitted();
    DispatchForwardKernels(prep, includeSelf, wsGm, prep.ctx->stream);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE(kTag, "forward kernel launch failed: %d", static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return lease.Finish();
}

struct PreparedBackward {
    TensorMeta gradOutMeta;
    TensorMeta selfMeta;
    TensorMeta indexMeta;
    TensorMeta srcMeta;
    TensorMeta gradSelfMeta;
    TensorMeta gradSrcMeta;
    aclsparseContext *ctx = nullptr;
    const TensorMeta *gradOut = nullptr;
    const TensorMeta *self = nullptr;
    const TensorMeta *index = nullptr;
    const TensorMeta *src = nullptr;
    const TensorMeta *gradSelf = nullptr;
    const TensorMeta *gradSrc = nullptr;
    DtypeMeta meta{};
    ScatterReduceProdTilingData tiling{};
};

aclsparseStatus_t PrepareBackward(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* gradOutDescr, const aclsparseScatterReduceTensor* selfDescr,
    int64_t dim, const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool includeSelf, const aclsparseScatterReduceTensor* gradSelfDescr, const aclsparseScatterReduceTensor* gradSrcDescr,
    bool needGradSelf, bool needGradSrc, PreparedBackward &prep, const char* api)
{
    aclsparseStatus_t st = ValidateHandle(handle, prep.ctx);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.gradOutMeta, gradOutDescr, kMaxTensorDims, api, "gradOutput")) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    prep.gradOut = &prep.gradOutMeta;
    st = PrepareInputViews(selfDescr, indexDescr, srcDescr, prep, api);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    if (gradSelfDescr != nullptr) {
        if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.gradSelfMeta, gradSelfDescr, kMaxTensorDims, api, "gradSelf")) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        prep.gradSelf = &prep.gradSelfMeta;
    }
    if (gradSrcDescr != nullptr) {
        if (!scatter_reduce_common::InitTensorMetaWithLog(
            prep.gradSrcMeta, gradSrcDescr, kMaxTensorDims, api, "gradSrc")) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
        prep.gradSrc = &prep.gradSrcMeta;
    }
    st = ValidateBackwardParams(prep.gradOut, prep.self, dim, prep.index, prep.src,
                                prep.gradSelf, prep.gradSrc, needGradSelf, needGradSrc, prep.meta);
    if (st != ACL_SPARSE_STATUS_SUCCESS || (!needGradSelf && !needGradSrc)) {
        return st;
    }
    PopulateViewsAndCompress(prep.self, prep.index, prep.src, nullptr, prep.gradOut,
                             prep.gradSelf, prep.gradSrc, prep.meta.axis, prep.tiling);
    return BuildPlan(true, prep.meta.dtypeCode, prep.meta.elemBytes, prep.meta.accBytes,
                     includeSelf, false, needGradSelf, needGradSrc, prep.tiling);
}

void DispatchBackwardGmStreaming(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    bool needGradSelf, bool needGradSrc, ScatterReduceProdTilingData &tiling, aclrtStream stream)
{
    if (needGradSrc) {
        tiling.reserved0 = 0;
        scatter_reduce_prod_bwd_gm_init_do(gradOutGm, selfGm, gradSelfGm, wsGm, tiling, stream);
        scatter_reduce_prod_bwd_gm_fwd_scan_do(selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling, stream);
        tiling.reserved0 = 1;
        scatter_reduce_prod_bwd_gm_init_do(gradOutGm, selfGm, gradSelfGm, wsGm, tiling, stream);
    } else {
        ScatterReduceProdTilingData initTiling = tiling;
        initTiling.includeSelf = 0;
        initTiling.reserved0 = 0;
        scatter_reduce_prod_bwd_gm_init_do(gradOutGm, selfGm, gradSelfGm, wsGm, initTiling, stream);
    }
    scatter_reduce_prod_bwd_gm_rev_scan_do(gradOutGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling, stream);
    if (needGradSelf) {
        scatter_reduce_prod_bwd_gm_finalize_do(gradOutGm, gradSelfGm, wsGm, tiling, stream);
    }
}

void DispatchBackwardKernels(PreparedBackward &prep, GM_ADDR wsGm, bool needGradSelf, bool needGradSrc)
{
    auto *gradOutGm = reinterpret_cast<GM_ADDR>(prep.gradOut->data);
    auto *selfGm = reinterpret_cast<GM_ADDR>(prep.self->data);
    auto *idxGm = reinterpret_cast<GM_ADDR>(prep.index->data);
    auto *srcGm = reinterpret_cast<GM_ADDR>(prep.src->data);
    auto *gradSelfGm = (prep.gradSelf != nullptr) ? reinterpret_cast<GM_ADDR>(prep.gradSelf->data) : nullptr;
    auto *gradSrcGm = (prep.gradSrc != nullptr) ? reinterpret_cast<GM_ADDR>(prep.gradSrc->data) : nullptr;
    aclrtStream stream = prep.ctx->stream;
    auto &t = prep.tiling;

    if (t.pathKind == kPathEmptyOrZeroDim) {
        if (t.ndim == 0 || (needGradSelf && t.selfNumel > 0)) {
            scatter_reduce_prod_bwd_zero_or_copy_do(gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, t, stream);
        }
    } else if (t.pathKind == kPathBlockSliceContigK) {
        scatter_reduce_prod_bwd_block_slice_contigk_do(
            gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, t, stream);
    } else if (t.pathKind == kPathUbDirect) {
        scatter_reduce_prod_bwd_ub_direct_do(gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, t, stream);
    } else if (t.pathKind == kPathSplitK) {
        scatter_reduce_prod_bwd_splitk_stage1_do(idxGm, srcGm, gradSrcGm, wsGm, t, stream);
        scatter_reduce_prod_bwd_splitk_stage2_do(gradOutGm, selfGm, gradSelfGm, wsGm, t, stream);
        if (needGradSrc) {
            scatter_reduce_prod_bwd_splitk_stage3_do(gradOutGm, idxGm, srcGm, gradSrcGm, wsGm, t, stream);
        }
    } else {
        DispatchBackwardGmStreaming(
            gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, needGradSelf, needGradSrc, t, stream);
    }
}

}  // namespace

extern "C" {

aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* selfDescr, int64_t dim,
    const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool include_self, const aclsparseScatterReduceTensor* outDescr, size_t *workspaceSize)
{
    if (workspaceSize == nullptr) {
        OP_LOGE(kTag, "workspaceSize is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    PreparedForward prep{};
    aclsparseStatus_t st = PrepareForward(handle, selfDescr, dim, indexDescr, srcDescr, include_self, outDescr, prep,
        "aclSparseScatterReduce_prod_bufferSize");
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    *workspaceSize = static_cast<size_t>(prep.tiling.totalWorkspaceBytes);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t aclSparseScatterReduce_prod_withWorkspace(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* self, int64_t dim,
    const aclsparseScatterReduceTensor* index, const aclsparseScatterReduceTensor* src,
    bool include_self, const aclsparseScatterReduceTensor* output, void *workspace, size_t workspaceSize)
{
    return ExecuteForward(handle, self, dim, index, src, include_self, output, workspace, workspaceSize, true);
}

aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* self, int64_t dim,
    const aclsparseScatterReduceTensor* index, const aclsparseScatterReduceTensor* src,
    bool include_self, const aclsparseScatterReduceTensor* output)
{
    return ExecuteForward(handle, self, dim, index, src, include_self, output, nullptr, 0U, false);
}

aclsparseStatus_t aclSparseScatterReduce_prod_backward_bufferSize(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* gradOutDescr, const aclsparseScatterReduceTensor* selfDescr,
    int64_t dim, const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool include_self, bool needGradSelf, bool needGradSrc, size_t *workspaceSize)
{
    if (workspaceSize == nullptr) {
        OP_LOGE(kTag, "backward workspaceSize is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    PreparedBackward prep{};
    aclsparseStatus_t st = PrepareBackward(handle, gradOutDescr, selfDescr, dim, indexDescr, srcDescr,
                                           include_self, nullptr, nullptr, needGradSelf, needGradSrc, prep,
                                           "aclSparseScatterReduce_prod_backward_bufferSize");
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    *workspaceSize = (!needGradSelf && !needGradSrc) ? 0U : static_cast<size_t>(prep.tiling.totalWorkspaceBytes);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t aclSparseScatterReduce_prod_backward(
    aclsparseHandle_t handle, const aclsparseScatterReduceTensor* gradOutDescr, const aclsparseScatterReduceTensor* selfDescr,
    int64_t dim, const aclsparseScatterReduceTensor* indexDescr, const aclsparseScatterReduceTensor* srcDescr,
    bool include_self, const aclsparseScatterReduceTensor* gradSelfDescr, const aclsparseScatterReduceTensor* gradSrcDescr,
    void *workspace, size_t workspaceSize)
{
    const bool needGradSelf = (gradSelfDescr != nullptr);
    const bool needGradSrc = (gradSrcDescr != nullptr);
    PreparedBackward prep{};
    aclsparseStatus_t st = PrepareBackward(handle, gradOutDescr, selfDescr, dim, indexDescr, srcDescr,
                                           include_self, gradSelfDescr, gradSrcDescr, needGradSelf, needGradSrc, prep,
                                           "aclSparseScatterReduce_prod_backward");
    if (st != ACL_SPARSE_STATUS_SUCCESS || (!needGradSelf && !needGradSrc)) {
        return st;
    }
    if (prep.tiling.selfNumel == 0 && prep.tiling.idxNumel == 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    const bool hasExplicitWs = (workspace != nullptr || workspaceSize > 0U);
    WorkspaceLease lease;
    GM_ADDR wsGm = nullptr;
    st = ResolveWorkspace(prep.ctx, prep.tiling.totalWorkspaceBytes, workspace, workspaceSize, hasExplicitWs, wsGm, lease);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    lease.MarkSubmitted();
    DispatchBackwardKernels(prep, wsGm, needGradSelf, needGradSrc);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE(kTag, "backward kernel launch failed: %d",
                static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return lease.Finish();
}

}  // extern "C"
