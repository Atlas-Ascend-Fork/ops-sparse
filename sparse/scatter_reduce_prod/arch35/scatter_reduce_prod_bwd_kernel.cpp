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

#include "scatter_reduce_prod_bwd_subwarp.h"

namespace {

using namespace scatter_reduce_prod;

// ============================================================================
// Path 0: 0D scalar or Empty-Index Backward
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void
BwdZeroOrCopySimt(
    __gm__ const uint8_t *gradOutRaw,
    __gm__ const uint8_t *selfRaw,
    __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *gradSelfRaw,
    __gm__ uint8_t *gradSrcRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const auto *gradOut = reinterpret_cast<__gm__ const ElemT *>(gradOutRaw);
    const auto *self = reinterpret_cast<__gm__ const ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *gradSelf = reinterpret_cast<__gm__ ElemT *>(gradSelfRaw);
    auto *gradSrc = reinterpret_cast<__gm__ ElemT *>(gradSrcRaw);
    const GridThreadInfo gt = GetGridThreadInfo();

    if (tPtr->ndim == 0) {
        if (gt.globalTid == 0ULL) {
            const AccT go = Tr::Load(gradOut);
            if (tPtr->needGradSelf != 0) {
                Tr::Store(gradSelf, (tPtr->includeSelf != 0) ? Tr::Mul(go, Tr::Load(src)) : Tr::Zero());
            }
            if (tPtr->needGradSrc != 0) {
                Tr::Store(gradSrc, (tPtr->includeSelf != 0) ? Tr::Mul(go, Tr::Load(self)) : go);
            }
        }
        return;
    }
    const int64_t mLen = tPtr->selfDimSize;
    if (tPtr->needGradSelf == 0 || mLen <= 0) {
        return;
    }
    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < tPtr->selfSlices * mLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeSelfSlice(tPtr, flat / mLen);
        const int64_t m = flat % mLen;
        gradSelf[off.gradSelfBase + m * tPtr->gradSelfDimStride] =
            gradOut[off.gradOutBase + m * tPtr->gradOutDimStride];
    }
}

// ============================================================================
// Path 1: UB-Direct Single-Kernel Prefix x Suffix Backward (no division!)
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdUbDirectSimt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const uint8_t *selfRaw,
    __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *gradSelfRaw, __gm__ uint8_t *gradSrcRaw, __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    using ElemT = typename Tr::ElemT;
    using AccT = typename Tr::AccT;

    const auto *gradOut = reinterpret_cast<__gm__ const ElemT *>(gradOutRaw);
    const auto *self = reinterpret_cast<__gm__ const ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *gradSelf = reinterpret_cast<__gm__ ElemT *>(gradSelfRaw);
    auto *gradSrc = reinterpret_cast<__gm__ ElemT *>(gradSrcRaw);
    auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                             ? reinterpret_cast<__gm__ float *>(wsRaw + tPtr->wsPrefixOffset)
                             : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();
    const uint64_t accBytes = AlignUp32U64(static_cast<uint64_t>(tPtr->ubBucketStride) * gt.tpb * sizeof(AccT));
    auto *accPool = reinterpret_cast<__ubuf__ AccT *>(ubData);
    auto *hitPool = ubData + accBytes;

    for (int64_t s = static_cast<int64_t>(gt.globalTid); s < tPtr->selfSlices;
         s += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeSelfSlice(tPtr, s);
        if (!off.inIdxDomain) {
            if (tPtr->needGradSelf != 0) {
                for (int64_t m = 0; m < tPtr->selfDimSize; ++m) {
                    gradSelf[off.gradSelfBase + m * tPtr->gradSelfDimStride] =
                        gradOut[off.gradOutBase + m * tPtr->gradOutDimStride];
                }
            }
            continue;
        }
        if (tPtr->needGradSrc == 0) {
            BwdUbDirectGradSelfOnly<DtypeId>(gradOut, idxPtr, src, gradSelf, off, tPtr,
                                             gt.tpb, gt.localTid, accPool, hitPool);
            continue;
        }
        BwdUbDirectFwdPass<DtypeId>(self, idxPtr, src, gradSrc, prefixFp32Ws, off, tPtr,
                                    gt.tpb, gt.localTid, accPool, hitPool);
        BwdUbDirectRevPass<DtypeId>(gradOut, idxPtr, src, gradSrc, prefixFp32Ws, off, tPtr,
                                    gt.tpb, gt.localTid, accPool, hitPool);
        if (tPtr->needGradSelf != 0) {
            StoreGradSelfFromUb<DtypeId>(gradOut, gradSelf, off, tPtr->selfDimSize, tPtr,
                                         gt.tpb, gt.localTid, accPool, hitPool);
        }
    }
}

// ============================================================================
// Path 2: Split-K Backward (3-stage lock-free Prefix x Suffix, ZERO division)
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdSplitKStage1Simt(
    __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw, __gm__ uint8_t *gradSrcRaw,
    __gm__ uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    const SplitKWork w = DecodeSplitKWork(tPtr);
    if (!w.valid) {
        return;
    }
    const auto *src = reinterpret_cast<__gm__ const typename Tr::ElemT *>(srcRaw);
    auto *gradSrc = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSrcRaw);
    auto *chunkProd = reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsChunkProdOffset);
    auto *chunkHit = wsRaw + tPtr->wsChunkHitOffset;
    auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                             ? reinterpret_cast<__gm__ float *>(wsRaw + tPtr->wsPrefixOffset)
                             : nullptr;
    const uint32_t localTid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tpb = static_cast<uint32_t>(blockDim.x);
    const uint64_t accBytes =
        AlignUp32U64(static_cast<uint64_t>(tPtr->ubBucketStride) * tpb * sizeof(typename Tr::AccT));
    auto *ubAcc = reinterpret_cast<__ubuf__ typename Tr::AccT *>(ubData);
    auto *ubHit = ubData + accBytes;

    for (int64_t s = w.sStart + static_cast<int64_t>(localTid); s < w.sEnd; s += static_cast<int64_t>(tpb)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        if (tPtr->useUbInSplitK != 0) {
            BwdSplitKStage1SliceUb<DtypeId>(idxPtr, src, gradSrc, chunkProd, chunkHit, prefixFp32Ws,
                                            off, w, s, tPtr, tpb, localTid, ubAcc, ubHit);
        } else {
            BwdSplitKStage1SliceGm<DtypeId>(idxPtr, src, gradSrc, chunkProd, chunkHit, prefixFp32Ws,
                                            off, w, s, tPtr);
        }
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage2Bucket(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkProd,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkSuff,
    __gm__ const uint8_t *chunkHit,
    const SliceOffsets &off,
    int64_t m,
    int64_t baseOff,
    int64_t chunkStride,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const uint32_t chunks = tPtr->splitKChunks;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool needGS = (tPtr->needGradSelf != 0);
    const bool needGSrc = (tPtr->needGradSrc != 0);
    AccT runSuff = Tr::One();
    uint8_t anyHit = 0U;
    for (int32_t c = static_cast<int32_t>(chunks) - 1; c >= 0; --c) {
        const int64_t gmOff = static_cast<int64_t>(c) * chunkStride + baseOff;
        const AccT cp = chunkProd[gmOff];
        if (needGSrc) {
            chunkSuff[gmOff] = runSuff;
        }
        runSuff = Tr::Mul(runSuff, cp);
        if (needGS || needGSrc) {
            anyHit = MergeHitState(anyHit, chunkHit[gmOff]);
        }
    }
    const AccT go = Tr::Load(gradOut + off.gradOutBase + m * tPtr->gradOutDimStride);
    if (needGS) {
        AccT gs = HasAnyZeros(anyHit) ? Tr::Zero()
                                           : (incSelf ? Tr::Mul(go, runSuff) : ((anyHit != 0U) ? Tr::Zero() : go));
        Tr::Store(gradSelf + off.gradSelfBase + m * tPtr->gradSelfDimStride, gs);
    }
    if (needGSrc) {
        AccT runPref = incSelf ? Tr::Load(self + off.selfBase + m * tPtr->selfDimStride) : Tr::One();
        for (uint32_t c = 0U; c < chunks; ++c) {
            const int64_t gmOff = static_cast<int64_t>(c) * chunkStride + baseOff;
            const AccT cp = chunkProd[gmOff];
            chunkProd[gmOff] = HasMultipleZeros(anyHit) ? Tr::Zero() : Tr::Mul(go, runPref);
            runPref = Tr::Mul(runPref, cp);
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdSplitKStage2Simt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const uint8_t *selfRaw, __gm__ uint8_t *gradSelfRaw,
    __gm__ uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const uint32_t chunks = tPtr->splitKChunks;
    if (mLen <= 0 || sLen <= 0 || chunks == 0U || chunks > kMaxSplitKChunks) {
        return;
    }
    const auto *gradOut = reinterpret_cast<__gm__ const typename Tr::ElemT *>(gradOutRaw);
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    auto *gradSelf = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSelfRaw);
    auto *chunkProd = reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsChunkProdOffset);
    auto *chunkSuff = reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsChunkSuffOffset);
    const auto *chunkHit = wsRaw + tPtr->wsChunkHitOffset;
    const GridThreadInfo gt = GetGridThreadInfo();
    const int64_t total = mLen * sLen;

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < total;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / sLen;
        const int64_t s = flat % sLen;
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        BwdSplitKStage2Bucket<DtypeId>(gradOut, self, gradSelf, chunkProd, chunkSuff, chunkHit,
                                       off, m, m * sLen + s, total, tPtr);
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdSplitKStage3Simt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *gradSrcRaw, __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using Tr = ProdTraits<DtypeId>;
    (void)gradOutRaw;
    const SplitKWork w = DecodeSplitKWork(tPtr);
    if (!w.valid || w.kStart >= w.kEnd) {
        return;
    }
    const auto *src = reinterpret_cast<__gm__ const typename Tr::ElemT *>(srcRaw);
    auto *gradSrc = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSrcRaw);
    const auto *chunkGoPref = reinterpret_cast<__gm__ const typename Tr::AccT *>(wsRaw + tPtr->wsChunkProdOffset);
    auto *chunkSuff = reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsChunkSuffOffset);
    const auto *chunkHit = wsRaw + tPtr->wsChunkHitOffset;
    const auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                                   ? reinterpret_cast<__gm__ const float *>(wsRaw + tPtr->wsPrefixOffset)
                                   : nullptr;
    const uint32_t localTid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tpb = static_cast<uint32_t>(blockDim.x);
    const uint64_t suffBytes =
        AlignUp32U64(static_cast<uint64_t>(tPtr->ubBucketStride) * tpb * sizeof(typename Tr::AccT));
    auto *ubSuff = reinterpret_cast<__ubuf__ typename Tr::AccT *>(ubData);
    auto *ubGoPref = reinterpret_cast<__ubuf__ typename Tr::AccT *>(ubData + suffBytes);

    for (int64_t s = w.sStart + static_cast<int64_t>(localTid); s < w.sEnd; s += static_cast<int64_t>(tpb)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        if (tPtr->useUbInSplitK >= 2) {
            BwdSplitKStage3DualUb<DtypeId>(idxPtr, src, gradSrc, chunkGoPref, chunkSuff, chunkHit, prefixFp32Ws,
                                           off, w, s, tPtr, tpb, localTid, ubSuff, ubGoPref);
        } else {
            BwdSplitKStage3SingleUbOrGm<DtypeId>(idxPtr, src, gradSrc, chunkGoPref, chunkSuff, chunkHit, prefixFp32Ws,
                                                 off, w, s, tPtr, tpb, localTid, ubSuff);
        }
    }
}

// ============================================================================
// Path 3: GM-Streaming Large-M Backward (0~20 MiB workspace on MEM-001!)
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdGmInitSimt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const uint8_t *selfRaw, __gm__ uint8_t *gradSelfRaw,
    __gm__ uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t totalSelfSlices = tPtr->selfSlices;
    if (mLen <= 0 || totalSelfSlices <= 0) {
        return;
    }
    const auto *gradOut = reinterpret_cast<__gm__ const typename Tr::ElemT *>(gradOutRaw);
    const auto *self = reinterpret_cast<__gm__ const typename Tr::ElemT *>(selfRaw);
    auto *gradSelf = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSelfRaw);
    auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                      ? reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                      : nullptr;
    auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();
    const bool fillOneOnly = (tPtr->reserved0 != 0);

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < totalSelfSlices * mLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / totalSelfSlices;
        const SliceOffsets off = DecodeSelfSlice(tPtr, flat % totalSelfSlices);
        if (!off.inIdxDomain) {
            if (!fillOneOnly && tPtr->needGradSelf != 0) {
                gradSelf[off.gradSelfBase + m * tPtr->gradSelfDimStride] =
                    gradOut[off.gradOutBase + m * tPtr->gradOutDimStride];
            }
            continue;
        }
        const typename Tr::AccT initVal = (!fillOneOnly && tPtr->includeSelf != 0)
                                              ? Tr::Load(self + off.selfBase + m * tPtr->selfDimStride)
                                              : Tr::One();
        const int64_t pos = m * tPtr->idxSlices + off.idxSliceLinear;
        if (gmAcc != nullptr) {
            gmAcc[pos] = initVal;
        } else {
            Tr::Store(gradSelf + off.gradSelfBase + m * tPtr->gradSelfDimStride, initVal);
        }
        if (!fillOneOnly && gmHit != nullptr) {
            gmHit[pos] = 0U;
        }
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdGmFwdStep(
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf, __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ typename ProdTraits<DtypeId>::AccT *gmAcc, __gm__ uint8_t *gmHit, __gm__ float *prefixFp32Ws,
    const SliceOffsets &off, int64_t bucket, int64_t s, int64_t gsrcPos, int64_t flatPos,
    typename ProdTraits<DtypeId>::AccT val, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t pos = bucket * tPtr->idxSlices + s;
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    if (gmAcc != nullptr) {
        const AccT cur = gmAcc[pos];
        WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatPos, useFp32Ws, cur);
        gmAcc[pos] = Tr::Mul(cur, val);
    } else {
        auto *accPtr = gradSelf + off.gradSelfBase + bucket * tPtr->gradSelfDimStride;
        const AccT cur = Tr::Load(accPtr);
        WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatPos, useFp32Ws, cur);
        Tr::Store(accPtr, Tr::Mul(cur, val));
    }
    if (gmHit != nullptr) {
        gmHit[pos] = UpdateHitState<DtypeId>(gmHit[pos], val);
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdGmFwdScanSimt(
    __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw, __gm__ uint8_t *gradSelfRaw,
    __gm__ uint8_t *gradSrcRaw, __gm__ uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const auto *src = reinterpret_cast<__gm__ const typename Tr::ElemT *>(srcRaw);
    auto *gradSelf = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSelfRaw);
    auto *gradSrc = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSrcRaw);
    auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                      ? reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                      : nullptr;
    auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                             ? reinterpret_cast<__gm__ float *>(wsRaw + tPtr->wsPrefixOffset)
                             : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();

    for (int64_t s = static_cast<int64_t>(gt.globalTid); s < tPtr->idxSlices;
         s += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        const int64_t flatSliceBase = s * tPtr->idxDimSize;
        int64_t idxPos = off.idxBase;
        int64_t srcPos = off.srcBase;
        int64_t gsrcPos = off.gradSrcBase;
        for (int64_t k = 0; k < tPtr->idxDimSize; ++k) {
            const int64_t bucket = idxPtr[idxPos];
            const typename Tr::AccT val = Tr::Load(src + srcPos);
            if (bucket >= 0 && bucket < tPtr->selfDimSize) {
                BwdGmFwdStep<DtypeId>(gradSelf, gradSrc, gmAcc, gmHit, prefixFp32Ws, off, bucket, s,
                                      gsrcPos, flatSliceBase + k, val, tPtr);
            }
            idxPos += tPtr->idxDimStride;
            srcPos += tPtr->srcDimStride;
            gsrcPos += tPtr->gradSrcDimStride;
        }
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdGmRevStep(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf, __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ typename ProdTraits<DtypeId>::AccT *gmAcc, __gm__ uint8_t *gmHit, __gm__ const float *prefixFp32Ws,
    const SliceOffsets &off, int64_t bucket, int64_t s, int64_t gsrcPos, int64_t flatPos,
    typename ProdTraits<DtypeId>::AccT val, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t pos = bucket * tPtr->idxSlices + s;
    auto *accPtr = gradSelf + off.gradSelfBase + bucket * tPtr->gradSelfDimStride;
    const AccT curSuff = (gmAcc != nullptr) ? gmAcc[pos] : Tr::Load(accPtr);
    if (tPtr->needGradSrc != 0) {
        const AccT pref = ReadPrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatPos, tPtr->useFp32PrefixWs != 0);
        const AccT go = Tr::Load(gradOut + off.gradOutBase + bucket * tPtr->gradOutDimStride);
        Tr::Store(gradSrc + gsrcPos, Tr::Mul(go, Tr::Mul(pref, curSuff)));
    }
    const AccT nextSuff = Tr::Mul(curSuff, val);
    if (gmAcc != nullptr) {
        gmAcc[pos] = nextSuff;
    } else {
        Tr::Store(accPtr, nextSuff);
    }
    if (tPtr->needGradSrc == 0 && gmHit != nullptr) {
        gmHit[pos] = UpdateHitState<DtypeId>(gmHit[pos], val);
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdGmRevScanSimt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const int64_t *idxPtr, __gm__ const uint8_t *srcRaw,
    __gm__ uint8_t *gradSelfRaw, __gm__ uint8_t *gradSrcRaw, __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const auto *gradOut = reinterpret_cast<__gm__ const typename Tr::ElemT *>(gradOutRaw);
    const auto *src = reinterpret_cast<__gm__ const typename Tr::ElemT *>(srcRaw);
    auto *gradSelf = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSelfRaw);
    auto *gradSrc = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSrcRaw);
    auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                      ? reinterpret_cast<__gm__ typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                      : nullptr;
    auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                                   ? reinterpret_cast<__gm__ const float *>(wsRaw + tPtr->wsPrefixOffset)
                                   : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();
    const int64_t kLen = tPtr->idxDimSize;

    for (int64_t s = static_cast<int64_t>(gt.globalTid); s < tPtr->idxSlices;
         s += static_cast<int64_t>(gt.gridStride)) {
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        const int64_t flatSliceBase = s * kLen;
        int64_t idxPos = off.idxBase + (kLen - 1) * tPtr->idxDimStride;
        int64_t srcPos = off.srcBase + (kLen - 1) * tPtr->srcDimStride;
        int64_t gsrcPos = off.gradSrcBase + (kLen - 1) * tPtr->gradSrcDimStride;
        for (int64_t k = kLen - 1; k >= 0; --k) {
            const int64_t bucket = idxPtr[idxPos];
            const typename Tr::AccT val = Tr::Load(src + srcPos);
            if (bucket >= 0 && bucket < tPtr->selfDimSize) {
                BwdGmRevStep<DtypeId>(gradOut, gradSelf, gradSrc, gmAcc, gmHit, prefixFp32Ws, off, bucket, s,
                                      gsrcPos, flatSliceBase + k, val, tPtr);
            }
            idxPos -= tPtr->idxDimStride;
            srcPos -= tPtr->srcDimStride;
            gsrcPos -= tPtr->gradSrcDimStride;
        }
    }
}

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdGmFinalizeSimt(
    __gm__ const uint8_t *gradOutRaw, __gm__ uint8_t *gradSelfRaw,
    __gm__ const uint8_t *wsRaw, __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    if (mLen <= 0 || sLen <= 0) {
        return;
    }
    const auto *gradOut = reinterpret_cast<__gm__ const typename Tr::ElemT *>(gradOutRaw);
    auto *gradSelf = reinterpret_cast<__gm__ typename Tr::ElemT *>(gradSelfRaw);
    const auto *gmAcc = (tPtr->wsGmAccOffset != UINT64_MAX)
                            ? reinterpret_cast<__gm__ const typename Tr::AccT *>(wsRaw + tPtr->wsGmAccOffset)
                            : nullptr;
    const auto *gmHit = (tPtr->wsGmHitOffset != UINT64_MAX) ? (wsRaw + tPtr->wsGmHitOffset) : nullptr;
    const GridThreadInfo gt = GetGridThreadInfo();

    for (int64_t flat = static_cast<int64_t>(gt.globalTid); flat < mLen * sLen;
         flat += static_cast<int64_t>(gt.gridStride)) {
        const int64_t m = flat / sLen;
        const int64_t s = flat % sLen;
        const SliceOffsets off = DecodeIdxSlice(tPtr, s);
        const int64_t pos = m * sLen + s;
        const typename Tr::AccT go = Tr::Load(gradOut + off.gradOutBase + m * tPtr->gradOutDimStride);
        auto *gsPtr = gradSelf + off.gradSelfBase + m * tPtr->gradSelfDimStride;
        if (tPtr->includeSelf != 0) {
            const typename Tr::AccT suff = (gmAcc != nullptr) ? gmAcc[pos] : Tr::Load(gsPtr);
            Tr::Store(gsPtr, Tr::Mul(go, suff));
        } else {
            const uint8_t hit = (gmHit != nullptr) ? gmHit[pos] : 1U;
            Tr::Store(gsPtr, (hit != 0U) ? Tr::Zero() : go);
        }
    }
}

// ============================================================================
// Path 4: Multi-Slice Sub-Warp Contiguous-K Backward (G=8 lanes/slice, 0 div!)
// ============================================================================

template <int32_t DtypeId>
__simt_vf__ __aicore__ __launch_bounds__(kMaxThreadsPerBlock) inline void BwdBlockSliceContigKSimt(
    __gm__ const uint8_t *gradOutRaw, __gm__ const uint8_t *selfRaw, __gm__ const int64_t *idxPtr,
    __gm__ const uint8_t *srcRaw, __gm__ uint8_t *gradSelfRaw, __gm__ uint8_t *gradSrcRaw, __gm__ uint8_t *wsRaw,
    __ubuf__ const ScatterReduceProdTilingData *tPtr, __ubuf__ uint8_t *ubData)
{
    using ElemT = typename ProdTraits<DtypeId>::ElemT;
    using AccT = typename ProdTraits<DtypeId>::AccT;
    const SubWarpInfo sw = GetSubWarpInfo();
    const auto *gradOut = reinterpret_cast<__gm__ const ElemT *>(gradOutRaw);
    const auto *self = reinterpret_cast<__gm__ const ElemT *>(selfRaw);
    const auto *src = reinterpret_cast<__gm__ const ElemT *>(srcRaw);
    auto *gradSelf = reinterpret_cast<__gm__ ElemT *>(gradSelfRaw);
    auto *gradSrc = reinterpret_cast<__gm__ ElemT *>(gradSrcRaw);
    auto *prefixFp32Ws = (tPtr->useFp32PrefixWs != 0)
                             ? reinterpret_cast<__gm__ float *>(wsRaw + tPtr->wsPrefixOffset)
                             : nullptr;
    const int64_t mLen = tPtr->selfDimSize;
    const uint64_t bytesProd = AlignUp32U64(static_cast<uint64_t>(mLen) * kSubWarpLanes * sizeof(AccT));
    const uint64_t bytesHit = AlignUp32U64(static_cast<uint64_t>(mLen) * kSubWarpLanes);
    __ubuf__ uint8_t *mySliceUb = ubData + static_cast<uint64_t>(sw.sLocal) * (2ULL * bytesProd + bytesHit);
    auto *ubProd = reinterpret_cast<__ubuf__ AccT *>(mySliceUb);
    auto *ubSuff = reinterpret_cast<__ubuf__ AccT *>(mySliceUb + bytesProd);
    auto *ubHit = mySliceUb + 2ULL * bytesProd;
    const int64_t kPerLane = (tPtr->idxDimSize + static_cast<int64_t>(kSubWarpLanes) - 1) /
                             static_cast<int64_t>(kSubWarpLanes);
    const int64_t kStart = static_cast<int64_t>(sw.lane) * kPerLane;
    const int64_t kEnd = (kStart + kPerLane < tPtr->idxDimSize) ? (kStart + kPerLane) : tPtr->idxDimSize;

    for (int64_t baseSlice = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(sw.slicesPerBlock);
         baseSlice < tPtr->selfSlices; baseSlice += sw.strideSlices) {
        const int64_t s = baseSlice + static_cast<int64_t>(sw.sLocal);
        const bool active = (s < tPtr->selfSlices);
        SliceOffsets off{};
        if (active) {
            off = DecodeSelfSlice(tPtr, s);
            BwdSubWarpInitSlice<DtypeId>(mLen, sw.lane, ubProd, ubHit);
        }
        asc_syncthreads();
        if (active) {
            BwdSubWarpFwdSweep<DtypeId>(idxPtr, src, gradSrc, prefixFp32Ws, off, kStart, kEnd,
                                        sw.lane, tPtr, ubProd, ubHit);
        }
        asc_syncthreads();
        if (active) {
            BwdSubWarpMergeLanes<DtypeId>(gradOut, self, gradSelf, off, sw.lane, tPtr, ubProd, ubSuff, ubHit);
        }
        asc_syncthreads();
        if (active && tPtr->needGradSrc != 0) {
            BwdSubWarpRevSweep<DtypeId>(idxPtr, src, gradSrc, prefixFp32Ws, off, kStart, kEnd,
                                        sw.lane, tPtr, ubProd, ubSuff, ubHit);
        }
        asc_syncthreads();
    }
}

}  // namespace

// ============================================================================
// __global__ __aicore__ Entry Points & Launchers
// ============================================================================

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_zero_or_copy_kernel(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)idxGm;
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdZeroOrCopySimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const uint8_t *)selfGm,
                            (__gm__ const uint8_t *)srcGm, (__gm__ uint8_t *)gradSelfGm,
                            (__gm__ uint8_t *)gradSrcGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_ub_direct_kernel(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, tiling.ubAllocBytes);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdUbDirectSimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const uint8_t *)selfGm,
                            (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                            (__gm__ uint8_t *)gradSelfGm, (__gm__ uint8_t *)gradSrcGm,
                            (__gm__ uint8_t *)wsGm, ubTiling, dynUb + kTilingUbBytes);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_splitk_stage1_kernel(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    const uint32_t extraUb = (tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, extraUb);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdSplitKStage1Simt, blockDim,
                            (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                            (__gm__ uint8_t *)gradSrcGm, (__gm__ uint8_t *)wsGm,
                            ubTiling, dynUb + kTilingUbBytes);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_splitk_stage2_kernel(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdSplitKStage2Simt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const uint8_t *)selfGm,
                            (__gm__ uint8_t *)gradSelfGm, (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_splitk_stage3_kernel(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    const uint32_t extraUb = (tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, extraUb);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdSplitKStage3Simt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const int64_t *)idxGm,
                            (__gm__ const uint8_t *)srcGm, (__gm__ uint8_t *)gradSrcGm,
                            (__gm__ uint8_t *)wsGm, ubTiling, dynUb + kTilingUbBytes);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_gm_init_kernel(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdGmInitSimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const uint8_t *)selfGm,
                            (__gm__ uint8_t *)gradSelfGm, (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_gm_fwd_scan_kernel(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)selfGm;
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdGmFwdScanSimt, blockDim,
                            (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                            (__gm__ uint8_t *)gradSelfGm, (__gm__ uint8_t *)gradSrcGm,
                            (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_gm_rev_scan_kernel(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdGmRevScanSimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const int64_t *)idxGm,
                            (__gm__ const uint8_t *)srcGm, (__gm__ uint8_t *)gradSelfGm,
                            (__gm__ uint8_t *)gradSrcGm, (__gm__ uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_gm_finalize_kernel(
    GM_ADDR gradOutGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, 0U);
    const dim3 blockDim{tiling.mergeThreadsPerBlock > 0U ? tiling.mergeThreadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdGmFinalizeSimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ uint8_t *)gradSelfGm,
                            (__gm__ const uint8_t *)wsGm, ubTiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_prod_bwd_block_slice_contigk_kernel(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint8_t *dynUb = nullptr;
    auto *ubTiling = PrepareUbTiling(dynUb, tiling, tiling.ubAllocBytes);
    const dim3 blockDim{tiling.threadsPerBlock > 0U ? tiling.threadsPerBlock : 1U};
    DISPATCH_FLOAT_4_DTYPES(tiling.dtypeCode, BwdBlockSliceContigKSimt, blockDim,
                            (__gm__ const uint8_t *)gradOutGm, (__gm__ const uint8_t *)selfGm,
                            (__gm__ const int64_t *)idxGm, (__gm__ const uint8_t *)srcGm,
                            (__gm__ uint8_t *)gradSelfGm, (__gm__ uint8_t *)gradSrcGm,
                            (__gm__ uint8_t *)wsGm, ubTiling, dynUb + kTilingUbBytes);
}

extern "C" {

void scatter_reduce_prod_bwd_zero_or_copy_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_zero_or_copy_kernel<<<tiling.numBlocks, kTilingUbBytes, stream>>>(
        gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, tiling);
}

void scatter_reduce_prod_bwd_ub_direct_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_ub_direct_kernel<<<tiling.numBlocks, kTilingUbBytes + tiling.ubAllocBytes, stream>>>(
        gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_splitk_stage1_do(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    const uint32_t dynUbBytes = kTilingUbBytes + ((tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U);
    scatter_reduce_prod_bwd_splitk_stage1_kernel<<<tiling.numBlocks, dynUbBytes, stream>>>(
        idxGm, srcGm, gradSrcGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_splitk_stage2_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_splitk_stage2_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        gradOutGm, selfGm, gradSelfGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_splitk_stage3_do(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    const uint32_t dynUbBytes = kTilingUbBytes + ((tiling.useUbInSplitK != 0) ? tiling.ubAllocBytes : 0U);
    scatter_reduce_prod_bwd_splitk_stage3_kernel<<<tiling.numBlocks, dynUbBytes, stream>>>(
        gradOutGm, idxGm, srcGm, gradSrcGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_gm_init_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_gm_init_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        gradOutGm, selfGm, gradSelfGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_gm_fwd_scan_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_gm_fwd_scan_kernel<<<tiling.numBlocks, kTilingUbBytes, stream>>>(
        selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_gm_rev_scan_do(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_gm_rev_scan_kernel<<<tiling.numBlocks, kTilingUbBytes, stream>>>(
        gradOutGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_gm_finalize_do(
    GM_ADDR gradOutGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    scatter_reduce_prod_bwd_gm_finalize_kernel<<<tiling.mergeNumBlocks, kTilingUbBytes, stream>>>(
        gradOutGm, gradSelfGm, wsGm, tiling);
}

void scatter_reduce_prod_bwd_block_slice_contigk_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream)
{
    const uint32_t dynUb = kTilingUbBytes + tiling.ubAllocBytes;
    scatter_reduce_prod_bwd_block_slice_contigk_kernel<<<tiling.numBlocks, dynUb, stream>>>(
        gradOutGm, selfGm, idxGm, srcGm, gradSelfGm, gradSrcGm, wsGm, tiling);
}

}  // extern "C"
