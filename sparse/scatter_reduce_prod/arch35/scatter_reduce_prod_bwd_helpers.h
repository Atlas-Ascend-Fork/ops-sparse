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

#include "scatter_reduce_prod_kernel_common.h"

namespace scatter_reduce_prod {

template <int32_t DtypeId>
__simt_callee__ inline void WritePrefix(
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    int64_t gradSrcOff,
    __gm__ float *prefixFp32Ws,
    int64_t flatIdxPos,
    bool useFp32Ws,
    typename ProdTraits<DtypeId>::AccT val)
{
    using Tr = ProdTraits<DtypeId>;
    if constexpr (DtypeId == kDtypeBf16 || DtypeId == kDtypeFp16) {
        if (useFp32Ws) {
            prefixFp32Ws[flatIdxPos] = val;
            return;
        }
    }
    (void)prefixFp32Ws;
    (void)flatIdxPos;
    (void)useFp32Ws;
    Tr::Store(gradSrc + gradSrcOff, val);
}

template <int32_t DtypeId>
__simt_callee__ inline typename ProdTraits<DtypeId>::AccT ReadPrefix(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradSrc,
    int64_t gradSrcOff,
    __gm__ const float *prefixFp32Ws,
    int64_t flatIdxPos,
    bool useFp32Ws)
{
    using Tr = ProdTraits<DtypeId>;
    if constexpr (DtypeId == kDtypeBf16 || DtypeId == kDtypeFp16) {
        if (useFp32Ws) {
            return prefixFp32Ws[flatIdxPos];
        }
    }
    (void)prefixFp32Ws;
    (void)flatIdxPos;
    (void)useFp32Ws;
    return Tr::Load(gradSrc + gradSrcOff);
}

template <int32_t DtypeId>
__simt_callee__ inline void StoreGradSelfFromUb(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf,
    const SliceOffsets &off,
    int64_t mLen,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ const uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const bool incSelf = (tPtr->includeSelf != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        const AccT go = Tr::Load(gradOut + off.gradOutBase + m * tPtr->gradOutDimStride);
        AccT gs = go;
        if (hitPool[sl] != 0U) {
            gs = HasAnyZeros(hitPool[sl]) ? Tr::Zero() : (incSelf ? Tr::Mul(go, accPool[sl]) : Tr::Zero());
        }
        Tr::Store(gradSelf + off.gradSelfBase + m * tPtr->gradSelfDimStride, gs);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdUbDirectGradSelfOnly(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut, __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src, __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf,
    const SliceOffsets &off, __ubuf__ const ScatterReduceProdTilingData *tPtr, uint32_t tpb, uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool, __ubuf__ uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const bool incSelf = (tPtr->includeSelf != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        accPool[sl] = Tr::One();
        hitPool[sl] = 0U;
    }
    int64_t idxPos = off.idxBase;
    int64_t srcPos = off.srcBase;
    for (int64_t k = 0; k < tPtr->idxDimSize; ++k) {
        const int64_t bucket = idxPtr[idxPos];
        const typename Tr::AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
            accPool[sl] = incSelf ? Tr::Mul(accPool[sl], val) : accPool[sl];
            hitPool[sl] = UpdateHitState<DtypeId>(hitPool[sl], val);
        }
        idxPos += tPtr->idxDimStride;
        srcPos += tPtr->srcDimStride;
    }
    if (tPtr->needGradSelf != 0) {
        StoreGradSelfFromUb<DtypeId>(gradOut, gradSelf, off, mLen, tPtr, tpb, localTid, accPool, hitPool);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdUbDirectFwdPass(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self, __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src, __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ float *prefixFp32Ws, const SliceOffsets &off, __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb, uint32_t localTid, __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool, __ubuf__ uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        accPool[sl] = incSelf ? Tr::Load(self + off.selfBase + m * tPtr->selfDimStride) : Tr::One();
        hitPool[sl] = 0U;
    }
    int64_t idxPos = off.idxBase;
    int64_t srcPos = off.srcBase;
    int64_t gsrcPos = off.gradSrcBase;
    const int64_t flatSliceBase = off.idxSliceLinear * tPtr->idxDimSize;
    for (int64_t k = 0; k < tPtr->idxDimSize; ++k) {
        const int64_t bucket = idxPtr[idxPos];
        const typename Tr::AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
            WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws, accPool[sl]);
            accPool[sl] = Tr::Mul(accPool[sl], val);
            hitPool[sl] = UpdateHitState<DtypeId>(hitPool[sl], val);
        }
        idxPos += tPtr->idxDimStride;
        srcPos += tPtr->srcDimStride;
        gsrcPos += tPtr->gradSrcDimStride;
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdUbDirectRevPass(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut,
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ const float *prefixFp32Ws,
    const SliceOffsets &off,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *accPool,
    __ubuf__ const uint8_t *hitPool)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t kLen = tPtr->idxDimSize;
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        accPool[static_cast<uint64_t>(m) * tpb + localTid] = Tr::One();
    }
    int64_t idxPos = off.idxBase + (kLen - 1) * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + (kLen - 1) * tPtr->srcDimStride;
    int64_t gsrcPos = off.gradSrcBase + (kLen - 1) * tPtr->gradSrcDimStride;
    const int64_t flatSliceBase = off.idxSliceLinear * kLen;
    for (int64_t k = kLen - 1; k >= 0; --k) {
        const int64_t bucket = idxPtr[idxPos];
        const AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
            const AccT pref = ReadPrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws);
            const AccT go = Tr::Load(gradOut + off.gradOutBase + bucket * tPtr->gradOutDimStride);
            const bool currentIsZero = HasAnyZeros(UpdateHitState<DtypeId>(0U, val));
            const bool zeroGrad = HasMultipleZeros(hitPool[sl]) ||
                                  (HasAnyZeros(hitPool[sl]) && !currentIsZero);
            Tr::Store(gradSrc + gsrcPos, zeroGrad ? Tr::Zero()
                                                  : Tr::Mul(go, Tr::Mul(pref, accPool[sl])));
            accPool[sl] = Tr::Mul(accPool[sl], val);
        }
        idxPos -= tPtr->idxDimStride;
        srcPos -= tPtr->srcDimStride;
        gsrcPos -= tPtr->gradSrcDimStride;
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage1SliceUb(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkProd,
    __gm__ uint8_t *chunkHit,
    __gm__ float *prefixFp32Ws,
    const SliceOffsets &off,
    const SplitKWork &w,
    int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubAcc,
    __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const bool needGSrc = (tPtr->needGradSrc != 0);
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        ubAcc[sl] = Tr::One();
        ubHit[sl] = 0U;
    }
    int64_t idxPos = off.idxBase + w.kStart * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + w.kStart * tPtr->srcDimStride;
    int64_t gsrcPos = off.gradSrcBase + w.kStart * tPtr->gradSrcDimStride;
    const int64_t flatSliceBase = s * tPtr->idxDimSize;
    for (int64_t k = w.kStart; k < w.kEnd; ++k) {
        const int64_t bucket = idxPtr[idxPos];
        const typename Tr::AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
            if (needGSrc) {
                WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws, ubAcc[sl]);
            }
            ubAcc[sl] = Tr::Mul(ubAcc[sl], val);
            ubHit[sl] = UpdateHitState<DtypeId>(ubHit[sl], val);
        }
        idxPos += tPtr->idxDimStride;
        srcPos += tPtr->srcDimStride;
        gsrcPos += tPtr->gradSrcDimStride;
    }
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        const int64_t gmOff = w.chunkBase + m * sLen + s;
        chunkProd[gmOff] = ubAcc[sl];
        chunkHit[gmOff] = ubHit[sl];
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage1SliceGm(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkProd,
    __gm__ uint8_t *chunkHit,
    __gm__ float *prefixFp32Ws,
    const SliceOffsets &off,
    const SplitKWork &w,
    int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr)
{
    using Tr = ProdTraits<DtypeId>;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const bool needGSrc = (tPtr->needGradSrc != 0);
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const int64_t gmOff = w.chunkBase + m * sLen + s;
        chunkProd[gmOff] = Tr::One();
        chunkHit[gmOff] = 0U;
    }
    int64_t idxPos = off.idxBase + w.kStart * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + w.kStart * tPtr->srcDimStride;
    int64_t gsrcPos = off.gradSrcBase + w.kStart * tPtr->gradSrcDimStride;
    const int64_t flatSliceBase = s * tPtr->idxDimSize;
    for (int64_t k = w.kStart; k < w.kEnd; ++k) {
        const int64_t bucket = idxPtr[idxPos];
        const typename Tr::AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const int64_t gmOff = w.chunkBase + bucket * sLen + s;
            const typename Tr::AccT curPref = chunkProd[gmOff];
            if (needGSrc) {
                WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws, curPref);
            }
            chunkProd[gmOff] = Tr::Mul(curPref, val);
            chunkHit[gmOff] = UpdateHitState<DtypeId>(chunkHit[gmOff], val);
        }
        idxPos += tPtr->idxDimStride;
        srcPos += tPtr->srcDimStride;
        gsrcPos += tPtr->gradSrcDimStride;
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage3StepDualUb(
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    int64_t gsrcPos,
    int64_t bucket,
    int64_t mLen,
    uint32_t tpb,
    uint32_t localTid,
    typename ProdTraits<DtypeId>::AccT val,
    typename ProdTraits<DtypeId>::AccT pref,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *ubGoPref)
{
    using Tr = ProdTraits<DtypeId>;
    if (bucket >= 0 && bucket < mLen) {
        const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
        const typename Tr::AccT curSuff = ubSuff[sl];
        Tr::Store(gradSrc + gsrcPos, Tr::Mul(ubGoPref[sl], Tr::Mul(pref, curSuff)));
        ubSuff[sl] = Tr::Mul(curSuff, val);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage3StepDualUbWithHit(
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    int64_t gsrcPos,
    int64_t bucket,
    int64_t mLen,
    uint32_t tpb,
    uint32_t localTid,
    typename ProdTraits<DtypeId>::AccT val,
    typename ProdTraits<DtypeId>::AccT pref,
    uint8_t bucketHit,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *ubGoPref)
{
    using Tr = ProdTraits<DtypeId>;
    if (bucket >= 0 && bucket < mLen) {
        const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
        const typename Tr::AccT curSuff = ubSuff[sl];
        const uint8_t currentHit = UpdateHitState<DtypeId>(0U, val);
        const bool currentIsZero = HasAnyZeros(currentHit);
        const bool zeroGrad = HasMultipleZeros(bucketHit) ||
                              (HasAnyZeros(bucketHit) && !currentIsZero);
        const typename Tr::AccT grad = zeroGrad ? Tr::Zero()
                                                : Tr::Mul(ubGoPref[sl], Tr::Mul(pref, curSuff));
        Tr::Store(gradSrc + gsrcPos, grad);
        ubSuff[sl] = Tr::Mul(curSuff, val);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage3DualUb(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ const typename ProdTraits<DtypeId>::AccT *chunkGoPref,
    __gm__ const typename ProdTraits<DtypeId>::AccT *chunkSuff,
    __gm__ const uint8_t *chunkHit,
    __gm__ const float *prefixFp32Ws,
    const SliceOffsets &off,
    const SplitKWork &w,
    int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubGoPref)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    for (int64_t m = 0; m < mLen; ++m) {
        const uint64_t sl = static_cast<uint64_t>(m) * tpb + localTid;
        const int64_t gmOff = w.chunkBase + m * sLen + s;
        ubSuff[sl] = chunkSuff[gmOff];
        ubGoPref[sl] = chunkGoPref[gmOff];
    }
    int64_t k = w.kEnd - 1;
    int64_t idxPos = off.idxBase + k * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + k * tPtr->srcDimStride;
    int64_t gsrcPos = off.gradSrcBase + k * tPtr->gradSrcDimStride;
    const int64_t flatSliceBase = s * tPtr->idxDimSize;
    for (; k >= w.kStart + 1; k -= 2) {
        const int64_t b0 = idxPtr[idxPos];
        const int64_t b1 = idxPtr[idxPos - tPtr->idxDimStride];
        const AccT v0 = Tr::Load(src + srcPos);
        const AccT v1 = Tr::Load(src + srcPos - tPtr->srcDimStride);
        const AccT p0 = ReadPrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws);
        const AccT p1 = ReadPrefix<DtypeId>(gradSrc, gsrcPos - tPtr->gradSrcDimStride, prefixFp32Ws,
                                            flatSliceBase + k - 1, useFp32Ws);
        const uint8_t h0 = (b0 >= 0 && b0 < mLen) ? chunkHit[w.chunkBase + b0 * sLen + s] : 0U;
        const uint8_t h1 = (b1 >= 0 && b1 < mLen) ? chunkHit[w.chunkBase + b1 * sLen + s] : 0U;
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, gsrcPos, b0, mLen, tpb, localTid, v0, p0, h0, ubSuff, ubGoPref);
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, gsrcPos - tPtr->gradSrcDimStride, b1, mLen, tpb, localTid,
                                                  v1, p1, h1, ubSuff, ubGoPref);
        idxPos -= 2 * tPtr->idxDimStride;
        srcPos -= 2 * tPtr->srcDimStride;
        gsrcPos -= 2 * tPtr->gradSrcDimStride;
    }
    if (k >= w.kStart) {
        const AccT pref = ReadPrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws);
        const int64_t bucket = idxPtr[idxPos];
        const uint8_t bucketHit = (bucket >= 0 && bucket < mLen)
                                      ? chunkHit[w.chunkBase + bucket * sLen + s]
                                      : 0U;
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, gsrcPos, bucket, mLen, tpb, localTid,
                                                  Tr::Load(src + srcPos), pref, bucketHit, ubSuff, ubGoPref);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSplitKStage3SingleUbOrGm(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ const typename ProdTraits<DtypeId>::AccT *chunkGoPref,
    __gm__ typename ProdTraits<DtypeId>::AccT *chunkSuff,
    __gm__ const uint8_t *chunkHit,
    __gm__ const float *prefixFp32Ws,
    const SliceOffsets &off,
    const SplitKWork &w,
    int64_t s,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    uint32_t tpb,
    uint32_t localTid,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t mLen = tPtr->selfDimSize;
    const int64_t sLen = tPtr->idxSlices;
    const bool useUb = (tPtr->useUbInSplitK == 1);
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    if (useUb) {
        for (int64_t m = 0; m < mLen; ++m) {
            ubSuff[static_cast<uint64_t>(m) * tpb + localTid] = chunkSuff[w.chunkBase + m * sLen + s];
        }
    }
    int64_t idxPos = off.idxBase + (w.kEnd - 1) * tPtr->idxDimStride;
    int64_t srcPos = off.srcBase + (w.kEnd - 1) * tPtr->srcDimStride;
    int64_t gsrcPos = off.gradSrcBase + (w.kEnd - 1) * tPtr->gradSrcDimStride;
    const int64_t flatSliceBase = s * tPtr->idxDimSize;
    for (int64_t k = w.kEnd - 1; k >= w.kStart; --k) {
        const int64_t bucket = idxPtr[idxPos];
        const AccT val = Tr::Load(src + srcPos);
        if (bucket >= 0 && bucket < mLen) {
            const int64_t gmOff = w.chunkBase + bucket * sLen + s;
            const uint64_t sl = static_cast<uint64_t>(bucket) * tpb + localTid;
            const AccT curSuff = useUb ? ubSuff[sl] : chunkSuff[gmOff];
            const AccT lPref = ReadPrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatSliceBase + k, useFp32Ws);
            const uint8_t bucketHit = chunkHit[gmOff];
            const uint8_t currentHit = UpdateHitState<DtypeId>(0U, val);
            const bool zeroGrad = HasMultipleZeros(bucketHit) ||
                                  (HasAnyZeros(bucketHit) && HasAnyZeros(currentHit) == false);
            const AccT grad = zeroGrad ? Tr::Zero()
                                       : Tr::Mul(chunkGoPref[gmOff], Tr::Mul(lPref, curSuff));
            Tr::Store(gradSrc + gsrcPos, grad);
            if (useUb) {
                ubSuff[sl] = Tr::Mul(curSuff, val);
            } else {
                chunkSuff[gmOff] = Tr::Mul(curSuff, val);
            }
        }
        idxPos -= tPtr->idxDimStride;
        srcPos -= tPtr->srcDimStride;
        gsrcPos -= tPtr->gradSrcDimStride;
    }
}

}  // namespace scatter_reduce_prod
