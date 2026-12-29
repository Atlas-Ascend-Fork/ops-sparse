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

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "scatter_reduce_prod_kernel.h"
#include "scatter_reduce_prod_math.h"

namespace scatter_reduce_prod {

constexpr uint32_t kTilingUbBytes = 1024U;
constexpr uint32_t kSubWarpLanes = 8U;

static_assert(sizeof(ScatterReduceProdTilingData) <= kTilingUbBytes,
              "ScatterReduceProdTilingData exceeds kTilingUbBytes");

__aicore__ inline __ubuf__ const ScatterReduceProdTilingData *PrepareUbTiling(
    __ubuf__ uint8_t *&dynUb,
    const ScatterReduceProdTilingData &tiling,
    uint32_t extraUbBytes)
{
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    AscendC::LocalTensor<uint8_t> ubTensor = ubAlloc.Alloc<uint8_t>(kTilingUbBytes + extraUbBytes);
    dynUb = reinterpret_cast<__ubuf__ uint8_t *>(ubTensor.GetPhyAddr());
    auto *ubTiling = CopyTilingToUb(dynUb, tiling);
    AscendC::PipeBarrier<PIPE_ALL>();
    return ubTiling;
}

struct GridThreadInfo {
    uint32_t localTid;
    uint32_t tpb;
    uint64_t globalTid;
    uint64_t gridStride;
};

// Hit state keeps the valid bit and a saturated count of zero factors.
// 0 means no element, 1 means valid with no zero, 3 means one zero, and
// 5 means at least two zeros.  The latter lets backward paths avoid Inf*0.
template <int32_t DtypeId>
__simt_callee__ inline uint8_t UpdateHitState(
    uint8_t state, typename ProdTraits<DtypeId>::AccT value)
{
    if (state == 0U) {
        state = 1U;
    }
    bool isZero = (value == static_cast<typename ProdTraits<DtypeId>::AccT>(0));
    if constexpr (DtypeId == kDtypeFp64) {
        isZero = (value & 0x7FFFFFFFFFFFFFFFULL) == 0ULL;
    }
    if (isZero) {
        uint8_t zeroCount = static_cast<uint8_t>(state >> 1U);
        if (zeroCount < 2U) {
            ++zeroCount;
        }
        state = static_cast<uint8_t>(1U | (zeroCount << 1U));
    }
    return state;
}

__simt_callee__ inline bool HasMultipleZeros(uint8_t state)
{
    return (state >> 1U) >= 2U;
}

__simt_callee__ inline bool HasAnyZeros(uint8_t state)
{
    return (state >> 1U) != 0U;
}

__simt_callee__ inline uint8_t MergeHitState(uint8_t lhs, uint8_t rhs)
{
    const uint8_t zeroCount = static_cast<uint8_t>(((lhs >> 1U) + (rhs >> 1U)) > 2U
                                                       ? 2U
                                                       : ((lhs >> 1U) + (rhs >> 1U)));
    return static_cast<uint8_t>(((lhs | rhs) & 1U) | (zeroCount << 1U));
}

__simt_callee__ inline GridThreadInfo GetGridThreadInfo()
{
    const uint32_t localTid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tpb = static_cast<uint32_t>(blockDim.x);
    const uint64_t globalTid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(tpb) +
                               static_cast<uint64_t>(localTid);
    const uint64_t gridStride = static_cast<uint64_t>(tpb) * static_cast<uint64_t>(gridDim.x);
    return {localTid, tpb, globalTid, gridStride};
}

struct SplitKWork {
    uint32_t chunkIdx;
    uint32_t groupIdx;
    int64_t kStart;
    int64_t kEnd;
    int64_t sStart;
    int64_t sEnd;
    int64_t chunkBase;
    bool valid;
};

__simt_callee__ inline SplitKWork DecodeSplitKWork(__ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    SplitKWork w{0U, 0U, 0, 0, 0, 0, 0, false};
    const uint32_t chunks = tPtr->splitKChunks;
    const uint32_t groups = tPtr->splitKSliceGroups;
    if (chunks == 0U || groups == 0U) {
        return w;
    }
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    w.chunkIdx = bid / groups;
    w.groupIdx = bid % groups;
    if (w.chunkIdx >= chunks) {
        return w;
    }
    const int64_t kLen = tPtr->idxDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const int64_t kPerChunk = (kLen + static_cast<int64_t>(chunks) - 1) / static_cast<int64_t>(chunks);
    w.kStart = static_cast<int64_t>(w.chunkIdx) * kPerChunk;
    w.kEnd = (w.kStart + kPerChunk < kLen) ? (w.kStart + kPerChunk) : kLen;
    const int64_t sPerGroup = (sLen + static_cast<int64_t>(groups) - 1) / static_cast<int64_t>(groups);
    w.sStart = static_cast<int64_t>(w.groupIdx) * sPerGroup;
    w.sEnd = (w.sStart + sPerGroup < sLen) ? (w.sStart + sPerGroup) : sLen;
    w.chunkBase = static_cast<int64_t>(w.chunkIdx) * tPtr->selfDimSize * sLen;
    w.valid = true;
    return w;
}

struct SubWarpInfo {
    uint32_t lane;
    uint32_t sLocal;
    uint32_t slicesPerBlock;
    int64_t strideSlices;
};

__simt_callee__ inline SubWarpInfo GetSubWarpInfo()
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t slicesPerBlock = static_cast<uint32_t>(blockDim.x) / kSubWarpLanes;
    const int64_t strideSlices = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(slicesPerBlock);
    return {tid & (kSubWarpLanes - 1U), tid / kSubWarpLanes, slicesPerBlock, strideSlices};
}

__simt_callee__ inline uint64_t AlignUp32U64(uint64_t bytes)
{
    return (bytes + 31ULL) & ~31ULL;
}

template <int32_t DtypeId>
__simt_callee__ inline void UpdateUbSlot(
    __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ uint8_t *hitPool,
    int64_t bucket,
    int64_t mLen,
    uint32_t slotStride,
    uint32_t laneId,
    typename ProdTraits<DtypeId>::AccT val)
{
    if (bucket >= 0 && bucket < mLen) {
        const uint64_t sl = static_cast<uint64_t>(bucket) * slotStride + laneId;
        accPool[sl] = ProdTraits<DtypeId>::Mul(accPool[sl], val);
        hitPool[sl] = UpdateHitState<DtypeId>(hitPool[sl], val);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void AccumUbRange4x(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    int64_t idxPos,
    int64_t srcPos,
    int64_t iDimStride,
    int64_t srcDimStride,
    int64_t count,
    int64_t mLen,
    uint32_t slotStride,
    uint32_t laneId,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    int64_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const int64_t b0 = idxPtr[idxPos];
        const int64_t b1 = idxPtr[idxPos + iDimStride];
        const int64_t b2 = idxPtr[idxPos + 2 * iDimStride];
        const int64_t b3 = idxPtr[idxPos + 3 * iDimStride];
        const AccT v0 = Tr::Load(src + srcPos);
        const AccT v1 = Tr::Load(src + srcPos + srcDimStride);
        const AccT v2 = Tr::Load(src + srcPos + 2 * srcDimStride);
        const AccT v3 = Tr::Load(src + srcPos + 3 * srcDimStride);
        UpdateUbSlot<DtypeId>(accPool, hitPool, b0, mLen, slotStride, laneId, v0);
        UpdateUbSlot<DtypeId>(accPool, hitPool, b1, mLen, slotStride, laneId, v1);
        UpdateUbSlot<DtypeId>(accPool, hitPool, b2, mLen, slotStride, laneId, v2);
        UpdateUbSlot<DtypeId>(accPool, hitPool, b3, mLen, slotStride, laneId, v3);
        idxPos += 4 * iDimStride;
        srcPos += 4 * srcDimStride;
    }
    for (; k < count; ++k) {
        UpdateUbSlot<DtypeId>(accPool, hitPool, idxPtr[idxPos], mLen, slotStride, laneId, Tr::Load(src + srcPos));
        idxPos += iDimStride;
        srcPos += srcDimStride;
    }
}

#define DISPATCH_FLOAT_4_DTYPES(DTYPE_CODE, FUNC, ...)            \
    do {                                                          \
        switch (DTYPE_CODE) {                                     \
            case kDtypeFp32:                                      \
                asc_vf_call<FUNC<kDtypeFp32>>(__VA_ARGS__);       \
                break;                                            \
            case kDtypeBf16:                                      \
                asc_vf_call<FUNC<kDtypeBf16>>(__VA_ARGS__);       \
                break;                                            \
            case kDtypeFp16:                                      \
                asc_vf_call<FUNC<kDtypeFp16>>(__VA_ARGS__);       \
                break;                                            \
            case kDtypeFp64:                                      \
                asc_vf_call<FUNC<kDtypeFp64>>(__VA_ARGS__);       \
                break;                                            \
            default:                                              \
                break;                                            \
        }                                                         \
    } while (0)

#define DISPATCH_INT_5_DTYPES(DTYPE_CODE, FUNC, ...)              \
    do {                                                          \
        switch (DTYPE_CODE) {                                     \
            case kDtypeUint8:                                     \
                asc_vf_call<FUNC<kDtypeUint8>>(__VA_ARGS__);      \
                break;                                            \
            case kDtypeInt8:                                      \
                asc_vf_call<FUNC<kDtypeInt8>>(__VA_ARGS__);       \
                break;                                            \
            case kDtypeInt16:                                     \
                asc_vf_call<FUNC<kDtypeInt16>>(__VA_ARGS__);      \
                break;                                            \
            case kDtypeInt32:                                     \
                asc_vf_call<FUNC<kDtypeInt32>>(__VA_ARGS__);      \
                break;                                            \
            case kDtypeInt64:                                     \
                asc_vf_call<FUNC<kDtypeInt64>>(__VA_ARGS__);      \
                break;                                            \
            default:                                              \
                break;                                            \
        }                                                         \
    } while (0)

#define DISPATCH_ALL_9_DTYPES(DTYPE_CODE, FUNC, ...)              \
    do {                                                          \
        if ((DTYPE_CODE) <= kDtypeFp64) {                         \
            DISPATCH_FLOAT_4_DTYPES(DTYPE_CODE, FUNC, __VA_ARGS__); \
        } else {                                                  \
            DISPATCH_INT_5_DTYPES(DTYPE_CODE, FUNC, __VA_ARGS__); \
        }                                                         \
    } while (0)

}  // namespace scatter_reduce_prod
