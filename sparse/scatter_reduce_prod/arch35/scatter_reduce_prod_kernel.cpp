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

#include "scatter_reduce_prod_kernel_common.h"

namespace {

using namespace scatter_reduce_prod;

// ============================================================================
// Path 0: 0D scalar or Empty-Index copy
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void
FwdZeroOrCopySimt(
    __gm__ const uint8_t *selfRaw,
    __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *outRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const auto *self = reinterpret_cast<__gm__ const ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *out = reinterpret_cast<__gm__ ElemT *>(outRaw);
    const GridThreadInfo gt = GetGridThreadInfo();

    if (tPtr->ndim == 0) {
        if (gt.globalTid == 0ULL) {
            const AccT sv = Tr::Load(src);
            const AccT res = (tPtr->includeSelf != 0) ? Tr::Mul(Tr::Load(self), sv) : sv;
            Tr::Store(out, res);
        }
        return;
    }
    const int64_t mLen = tPtr->selfDimSize;
    if (tPtr->isInplace != 0 || mLen <= 0) {
        return;
    }
    const int64_t total = tPtr->selfSlices * mLen;
    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < total;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeSelfSlice(tPtr, flat / mLen);
        const int64_t m = flat % mLen;
        out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
    }
}

// ============================================================================
// Path 1: UB-Direct Single-Pass Forward (1 kernel, 0 workspace)
// ============================================================================

template <int32_t DtypeId>
__simt_callee__ inline void FwdUbInitSlice(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    const SliceOffsets &off,
    int64_t mLen,
    int64_t sDimStride,
    bool incSelf,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        accPool[sl] = incSelf ? Tr::Load(self + off.selfBase + m * sDimStride) : Tr::One();
        hitPool[sl] = 0U;
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void FwdUbFlushSlice(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    __gm__ typename ProdTraits<DtypeId>::ElemT *out,
    const SliceOffsets &off,
    int64_t mLen,
    int64_t sDimStride,
    int64_t oDimStride,
    bool inplace,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ const uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        if (hitPool[sl] != 0U) {
            Tr::Store(out + off.outBase + m * oDimStride, accPool[sl]);
        } else if (!inplace) {
            out[off.outBase + m * oDimStride] = self[off.selfBase + m * sDimStride];
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdUbDirectSimt(
    __gm__ const uint8_t *selfRaw, __gm__ const int64_t *idxPtr,
    __gm__ const uint8_t *srcRaw, __gm__ uint8_t *outRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const auto *self = reinterpret_cast<__gm__ const ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *out = reinterpret_cast<__gm__ ElemT *>(outRaw);
    const GridThreadInfo gt = GetGridThreadInfo();

    const int64_t mLen = tPtr->selfDimSize;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool inplace = (tPtr->isInplace != 0);
    const uint64_t accBytes = AlignUp32U64(static_cast<uint64_t>(tPtr->ubBucketStride) * gt.tpb * sizeof(AccT));
    auto *accPool = reinterpret_cast<__ubuf__ AccT *>(ubData);
    auto *hitPool = ubData + accBytes;

    for (int64_t s = static_cast<int64_t>(gt.globalTid); s < tPtr->selfSlices;
         s += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeSelfSlice(tPtr, s);
        if (!off.inIdxDomain) {
            if (!inplace) {
                for (int64_t m = 0; m < mLen; ++m) {
                    out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
                }
            }
            continue;
        }
        FwdUbInitSlice<DtypeId>(self, off, mLen, tPtr->selfDimStride, incSelf, gt.tpb, gt.localTid, accPool, hitPool);
        AccumUbRange4x<DtypeId>(idxPtr, src, off.idxBase, off.srcBase, tPtr->idxDimStride, tPtr->srcDimStride,
                                tPtr->idxDimSize, mLen, gt.tpb, gt.localTid, accPool, hitPool);
        FwdUbFlushSlice<DtypeId>(self, out, off, mLen, tPtr->selfDimStride, tPtr->outDimStride, inplace,
                                 gt.tpb, gt.localTid, accPool, hitPool);
    }
}

// ============================================================================
// Path 2: Split-K Forward (Stage 1 chunk reduce + Stage 2 chunk merge)
// ============================================================================

template <int32_t DtypeId>
__simt_callee__ inline void FwdSplitKSliceUb(
    __gm__ const int64_t *idxPtr, __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkProd, __gm__ uint8_t *chunkHit,
    const SliceOffsets &off, const SplitKWork &w, int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, uint32_t tpb, uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubAcc, __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        ubAcc[sl] = Tr::One();
        ubHit[sl] = 0U;
    }
    AccumUbRange4x<DtypeId>(idxPtr, src, off.idxBase + w.kStart * tPtr->idxDimStride,
                            off.srcBase + w.kStart * tPtr->srcDimStride, tPtr->idxDimStride, tPtr->srcDimStride,
                            w.kEnd - w.kStart, mLen, tpb, localTid, ubAcc, ubHit);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        const int64_t gmOff = w.chunkBase + m * sLen + s;
        chunkProd[gmOff] = ubAcc[sl];
        chunkHit[gmOff] = ubHit[sl];
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void FwdSplitKSliceGm(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkProd,
    __gm__ uint8_t *chunkHit,
    const SliceOffsets &off,
    const SplitKWork &w,
    int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    for (int64_t m = 0; m < mLen; ++m) {
        const int64_t gmOff = w.chunkBase + m * sLen + s;
        chunkProd[gmOff] = Tr::One();
        chunkHit[gmOff] = 0U;
    }
    int64_t idxPos = off.idxBase + w.kStart * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + w.kStart * tPtr->srcDimStride;
    for (int64_t k = w.kStart; k < w.kEnd; ++k) {
        const int64_t bucket = idxPtr[idxPos];
        const typename Tr::AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const int64_t gmOff = w.chunkBase + bucket * sLen + s;
            chunkProd[gmOff] = Tr::Mul(chunkProd[gmOff], val);
            chunkHit[gmOff] = 1U;
        }
        idxPos += tPtr->idxDimStride;
        srcPos += tPtr->srcDimStride;
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdSplitKStage1Simt(
    __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw, __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const SplitKWork w = DecodeSplitKWork(tPtr);
    if (!w.valid) {
        return;
    }
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *chunkProd = reinterpret_cast<__gm__ AccT *>(wsRaw + tPtr->wsChunkProdOffset);
    auto *chunkHit = wsRaw + tPtr->wsChunkHitOffset;
    const uint32_t localTid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tpb = static_cast<uint32_t>(blockDim.x);
    const uint64_t accBytes = AlignUp32U64(static_cast<uint64_t>(tPtr->ubBucketStride) * tpb * sizeof(AccT));
    auto *ubAcc = reinterpret_cast<__ubuf__ AccT *>(ubData);
    auto *ubHit = ubData + accBytes;

    for (int64_t s = w.sStart + static_cast<int64_t>(localTid); s < w.sEnd; s += static_cast<int64_t>(tpb)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        if (tPtr->useUbInSplitK != 0) {
            FwdSplitKSliceUb<DtypeId>(idxPtr, src, chunkProd, chunkHit, off, w, s, tPtr, tpb, localTid, ubAcc, ubHit);
        } else {
            FwdSplitKSliceGm<DtypeId>(idxPtr, src, chunkProd, chunkHit, off, w, s, tPtr);
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdSplitKStage2Simt(
    __gm__ const uint8_t *selfRaw, __gm__ uint8_t *outRaw,
    __gm__ const uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const uint32_t chunks = tPtr->splitKChunks;
    if (mLen <= 0 || sLen <= 0 || chunks == 0U) {
        return;
    }
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    auto *out = reinterpret_cast<__gm__ typename Tr::ElemT *>(outRaw);
    const auto *chunkProd = reinterpret_cast<__gm__ const typename Tr::AccT *>(wsRaw + tPtr->wsChunkProdOffset);
    const auto *chunkHit = wsRaw + tPtr->wsChunkHitOffset;
    const GridThreadInfo gt = GetGridThreadInfo();
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool inplace = (tPtr->isInplace != 0);

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < mLen * sLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / sLen;
        const int64_t s = flat % sLen;
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        typename Tr::AccT acc = incSelf ? Tr::Load(self + off.selfBase + m * tPtr->selfDimStride) : Tr::One();
        uint8_t anyHit = 0U;
        for (uint32_t c = 0U; c < chunks; ++c) {
            const int64_t gmOff = (static_cast<int64_t>(c) * mLen + m) * sLen + s;
            if (chunkHit[gmOff] != 0U) {
                acc = Tr::Mul(acc, chunkProd[gmOff]);
                anyHit = 1U;
            }
        }
        if (anyHit != 0U) {
            Tr::Store(out + off.outBase + m * tPtr->outDimStride, acc);
        } else if (!inplace) {
            out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
        }
    }
}

// ============================================================================
// Path 3: GM-Streaming Large-M Forward (tiny/zero workspace for >500 MiB)
// ============================================================================

template <int32_t DtypeId>
__simt_callee__ inline void InitFwdGmBucket(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    __gm__ typename ProdTraits<DtypeId>::ElemT *out,
    __gm__ typename ProdTraits<DtypeId>::AccT *gmAcc,
    __gm__ uint8_t *gmHit,
    const SliceOffsets &off,
    int64_t m,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool inplace = (tPtr->isInplace != 0);
    const int64_t selfOff = off.selfBase + m * tPtr->selfDimStride;
    const int64_t outOff = off.outBase + m * tPtr->outDimStride;
    if (!off.inIdxDomain) {
        if (!inplace) {
            out[outOff] = self[selfOff];
        }
        return;
    }
    const int64_t pos = m * tPtr->idxSlices + off.idxSliceLinear;
    if (gmAcc != nullptr) {
        gmAcc[pos] = incSelf ? Tr::Load(self + selfOff) : Tr::One();
        if (gmHit != nullptr) {
            gmHit[pos] = 0U;
        }
        return;
    }
    if (incSelf) {
        if (!inplace) {
            out[outOff] = self[selfOff];
        }
        return;
    }
    Tr::Store(out + outOff, Tr::One());
    if (gmHit != nullptr) {
        gmHit[pos] = 0U;
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdGmInitSimt(
    __gm__ const uint8_t *selfRaw, __gm__ uint8_t *outRaw,
    __gm__ uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t totalSelfSlices = tPtr->selfSlices;
    if (mLen <= 0 || totalSelfSlices <= 0) {
        return;
    }
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    auto *out = reinterpret_cast<__gm__ typename Tr::ElemT *>(outRaw);
    auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                      ? reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                      : nullptr;
    auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < totalSelfSlices * mLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / totalSelfSlices;
        const SliceOffsets off = DecodeSelfSlice(tPtr, flat % totalSelfSlices);
        InitFwdGmBucket<DtypeId>(self, out, gmAcc, gmHit, off, m, tPtr);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void UpdateFwdGmBucket(
    __gm__ typename ProdTraits<DtypeId>::ElemT *out,
    __gm__ typename ProdTraits<DtypeId>::AccT *gmAcc,
    __gm__ uint8_t *gmHit,
    int64_t outBase,
    int64_t oDimStride,
    int64_t bucket,
    int64_t s,
    int64_t sLen,
    typename ProdTraits<DtypeId>::AccT val)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t pos = bucket * sLen + s;
    if (gmAcc != nullptr) {
        gmAcc[pos] = Tr::Mul(gmAcc[pos], val);
    } else {
        auto *dstPtr = out + outBase + bucket * oDimStride;
        Tr::Store(dstPtr, Tr::Mul(Tr::Load(dstPtr), val));
    }
    if (gmHit != nullptr) {
        gmHit[pos] = 1U;
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void
FwdGmScanSimt(
    __gm__ const int64_t *idxPtr,
    __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *outRaw,
    __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *out = reinterpret_cast<__gm__ ElemT *>(outRaw);
    auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                      ? reinterpret_cast<__gm__ AccT *>(wsRaw + tPtr->wsGmAccOffset)
                      : nullptr;
    auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t kLen = tPtr->idxDimSize;
    const int64_t sLen = tPtr->idxSlices;

    for (int64_t s = static_cast<int64_t>(gt.globalTid); s < sLen; s += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        int64_t idxPos = off.idxBase;
        int64_t srcPos = off.srcBase;
        for (int64_t k = 0; k < kLen; ++k) {
            const int64_t bucket = idxPtr[idxPos];
            const AccT val = Tr::Load(src + srcPos);
            if (bucket >= 0 && bucket < mLen) {
                UpdateFwdGmBucket<DtypeId>(out, gmAcc, gmHit, off.outBase, tPtr->outDimStride, bucket, s, sLen, val);
            }
            idxPos += tPtr->idxDimStride;
            srcPos += tPtr->srcDimStride;
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdGmFinalizeSimt(
    __gm__ const uint8_t *selfRaw, __gm__ uint8_t *outRaw,
    __gm__ const uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    if (mLen <= 0 || sLen <= 0) {
        return;
    }
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    auto *out = reinterpret_cast<__gm__ typename Tr::ElemT *>(outRaw);
    const auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                            ? reinterpret_cast<__gm__ const typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                            : nullptr;
    const auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();
    const bool inplace = (tPtr->isInplace != 0);

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < mLen * sLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / sLen;
        const int64_t s = flat % sLen;
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        const int64_t pos = m * sLen + s;
        if (gmAcc != nullptr) {
            if (gmHit == nullptr || gmHit[pos] != 0U) {
                Tr::Store(out + off.outBase + m * tPtr->outDimStride, gmAcc[pos]);
            } else if (!inplace) {
                out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
            }
        } else if (gmHit != nullptr && gmHit[pos] == 0U) {
            out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
        }
    }
}

// ============================================================================
// Path 4: Multi-Slice Sub-Warp Coalesced Contiguous-K Forward (0 workspace!)
// ============================================================================

template <int32_t DtypeId>
__simt_callee__ inline void FwdSubWarpAccumK(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    const SliceOffsets &off,
    int64_t kLen,
    int64_t mLen,
    uint32_t lane,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubAcc,
    __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    constexpr int64_t kStep = static_cast<int64_t>(kSubWarpLanes);
    int64_t k = static_cast<int64_t>(lane);
    for (; k + 3 * kStep < kLen; k += 4 * kStep) {
        const int64_t b0 = idxPtr[off.idxBase + k];
        const int64_t b1 = idxPtr[off.idxBase + k + kStep];
        const int64_t b2 = idxPtr[off.idxBase + k + 2 * kStep];
        const int64_t b3 = idxPtr[off.idxBase + k + 3 * kStep];
        const AccT v0 = Tr::Load(src + off.srcBase + k);
        const AccT v1 = Tr::Load(src + off.srcBase + k + kStep);
        const AccT v2 = Tr::Load(src + off.srcBase + k + 2 * kStep);
        const AccT v3 = Tr::Load(src + off.srcBase + k + 3 * kStep);
        UpdateUbSlot<DtypeId>(ubAcc, ubHit, b0, mLen, kSubWarpLanes, lane, v0);
        UpdateUbSlot<DtypeId>(ubAcc, ubHit, b1, mLen, kSubWarpLanes, lane, v1);
        UpdateUbSlot<DtypeId>(ubAcc, ubHit, b2, mLen, kSubWarpLanes, lane, v2);
        UpdateUbSlot<DtypeId>(ubAcc, ubHit, b3, mLen, kSubWarpLanes, lane, v3);
    }
    for (; k < kLen; k += kStep) {
        UpdateUbSlot<DtypeId>(ubAcc, ubHit, idxPtr[off.idxBase + k], mLen, kSubWarpLanes, lane,
                              Tr::Load(src + off.srcBase + k));
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void FwdSubWarpReduceOut(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    __gm__ typename ProdTraits<DtypeId>::ElemT *out,
    const SliceOffsets &off,
    int64_t mLen,
    uint32_t lane,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *ubAcc,
    __ubuf__ const uint64_t *ubHit64)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool inplace = (tPtr->isInplace != 0);
    for (int64_t m = static_cast<int64_t>(lane); m < mLen; m += static_cast<int64_t>(kSubWarpLanes)) {
        if (ubHit64[m] != 0ULL) {
            const uint64_t row = static_cast<uint64_t>(m) * kSubWarpLanes;
            const AccT p0 = Tr::Mul(ubAcc[row + 0U], ubAcc[row + 1U]);
            const AccT p1 = Tr::Mul(ubAcc[row + 2U], ubAcc[row + 3U]);
            const AccT p2 = Tr::Mul(ubAcc[row + 4U], ubAcc[row + 5U]);
            const AccT p3 = Tr::Mul(ubAcc[row + 6U], ubAcc[row + 7U]);
            AccT prod = Tr::Mul(Tr::Mul(p0, p1), Tr::Mul(p2, p3));
            if (incSelf) {
                prod = Tr::Mul(Tr::Load(self + off.selfBase + m * tPtr->selfDimStride), prod);
            }
            Tr::Store(out + off.outBase + m * tPtr->outDimStride, prod);
        } else if (!inplace) {
            out[off.outBase + m * tPtr->outDimStride] = self[off.selfBase + m * tPtr->selfDimStride];
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void FwdBlockSliceContigKSimt(
    __gm__ const uint8_t *selfRaw, __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *outRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    const SubWarpInfo sw = GetSubWarpInfo();
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const typename Tr::ElemT *>(srcRaw);
    auto *out = reinterpret_cast<__gm__ typename Tr::ElemT *>(outRaw);
    const int64_t mLen = tPtr->selfDimSize;
    const uint64_t slotsPerSlice = static_cast<uint64_t>(mLen) * kSubWarpLanes;
    const uint64_t accBytes = AlignUp32U64(slotsPerSlice * sizeof(typename Tr::AccT));
    const uint64_t hitBytes = AlignUp32U64(slotsPerSlice);
    __ubuf__ uint8_t *mySliceUb = ubData + static_cast<uint64_t>(sw.sLocal) * (accBytes + hitBytes);
    auto *ubAcc = reinterpret_cast<__ubuf__ typename Tr::AccT *>(mySliceUb);
    auto *ubHit = mySliceUb + accBytes;
    auto *ubHit64 = reinterpret_cast<__ubuf__ uint64_t *>(ubHit);

    for (int64_t baseSlice = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(sw.slicesPerBlock);
         baseSlice < tPtr->selfSlices; baseSlice += sw.strideSlices) {
        const int64_t s = baseSlice + static_cast<int64_t>(sw.sLocal);
        const bool active = (s < tPtr->selfSlices);
        SliceOffsets off{};
        if (active) {
            off = DecodeSelfSlice(tPtr, s);
            for (int64_t m = 0; m < mLen; ++m) {
                ubAcc[static_cast<uint64_t>(m) * kSubWarpLanes + sw.lane] = Tr::One();
            }
            for (int64_t m = static_cast<int64_t>(sw.lane); m < mLen; m += static_cast<int64_t>(kSubWarpLanes)) {
                ubHit64[m] = 0ULL;
            }
        }
        asc_syncthreads();
        if (active) {
            FwdSubWarpAccumK<DtypeId>(idxPtr, src, off, tPtr->idxDimSize, mLen, sw.lane, ubAcc, ubHit);
        }
        asc_syncthreads();
        if (active) {
            FwdSubWarpReduceOut<DtypeId>(self, out, off, mLen, sw.lane, tPtr, ubAcc, ubHit64);
        }
        asc_syncthreads();
    }
}

}  // namespace

// ============================================================================
// __global__ __aicore__ Entry Points & Launchers
// ============================================================================

extern "C" __global__ __aicore__ void scatter_reduce_prod_zero_or_copy_kernel(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)idxGm;
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdZeroOrCopySimt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ const uint8_t *)srcGm,
                          (__gm__ uint8_t *)outGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_ub_direct_kernel(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, tiling.ubAllocBytes);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdUbDirectSimt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ const int64_t *)idxGm,
                          (__gm__ const uint8_t *)srcGm, (__gm__ uint8_t *)outGm,
                          ubTiling, dynUb + kTilingUbBytes);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_splitk_stage1_kernel(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    const uint32_t extraUb = (tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, extraUb);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdSplitKStage1Simt, blockDim,
                          (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                          (__gm__ uint8_t *)wsGm, ubTiling, dynUb + kTilingUbBytes);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_splitk_stage2_kernel(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdSplitKStage2Simt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ uint8_t *)outGm,
                          (__gm__ const uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_gm_init_kernel(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdGmInitSimt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ uint8_t *)outGm,
                          (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_gm_scan_kernel(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)selfGm;
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdGmScanSimt, blockDim,
                          (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                          (__gm__ uint8_t *)outGm, (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_gm_finalize_kernel(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdGmFinalizeSimt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ uint8_t *)outGm,
                          (__gm__ const uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_block_slice_contigk_kernel(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, tiling.ubAllocBytes);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_ALL_9_DTYPES(tiling.dtypeCode, FwdBlockSliceContigKSimt, blockDim,
                          (__gm__ const uint8_t *)selfGm, (__gm__ const int64_t *)idxGm,
                          (__gm__ const uint8_t *)srcGm, (__gm__ uint8_t *)outGm,
                          ubTiling, dynUb + kTilingUbBytes);
}

extern "C" {

void scatter_reduce_prod_zero_or_copy_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_zero_or_copy_kernel<<<tiling.numBlocks, kTilingUbBytes, stream>>>(
        selfGm, idxGm, srcGm, outGm, tiling);
}

void scatter_reduce_prod_ub_direct_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_ub_direct_kernel<<<tiling.numBlocks, kTilingUbBytes + tiling.ubAllocBytes, stream>>>(
        selfGm, idxGm, srcGm, outGm, tiling);
}

void scatter_reduce_prod_splitk_stage1_do(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    const uint32_t dynUbBytes = kTilingUbBytes + ((tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U);
    scatter_reduce_prod_splitk_stage1_kernel<<<tiling.numBlocks, dynUbBytes, stream>>>(
        idxGm, srcGm, wsGm, tiling);
}

void scatter_reduce_prod_splitk_stage2_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_splitk_stage2_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        selfGm, outGm, wsGm, tiling);
}

void scatter_reduce_prod_gm_init_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_gm_init_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        selfGm, outGm, wsGm, tiling);
}

void scatter_reduce_prod_gm_scan_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_gm_scan_kernel<<<tiling.numBlocks, kTilingUbBytes, stream>>>(
        selfGm, idxGm, srcGm, outGm, wsGm, tiling);
}

void scatter_reduce_prod_gm_finalize_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_gm_finalize_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        selfGm, outGm, wsGm, tiling);
}

void scatter_reduce_prod_block_slice_contigk_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_block_slice_contigk_kernel<<<tiling.numBlocks, kTilingUbBytes + tiling.ubAllocBytes, stream>>>(
        selfGm, idxGm, srcGm, outGm, tiling);
}

}  // extern "C"
