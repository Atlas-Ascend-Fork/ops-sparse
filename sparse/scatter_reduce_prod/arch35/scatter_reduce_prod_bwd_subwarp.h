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

#include "scatter_reduce_prod_bwd_helpers.h"

namespace scatter_reduce_prod {

template <int32_t DtypeId>
__simt_callee__ inline void BwdSubWarpFwdStep(
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ float *prefixFp32Ws,
    int64_t gsrcPos,
    int64_t flatPos,
    int64_t bucket,
    int64_t mLen,
    uint32_t lane,
    bool needGSrc,
    bool useFp32Ws,
    typename ProdTraits<DtypeId>::AccT val,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubProd,
    __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    if (bucket >= 0 && bucket < mLen) {
        const uint64_t sl = static_cast<uint64_t>(bucket) * kSubWarpLanes + lane;
        const typename Tr::AccT cur = ubProd[sl];
        if (needGSrc) {
            WritePrefix<DtypeId>(gradSrc, gsrcPos, prefixFp32Ws, flatPos, useFp32Ws, cur);
        }
        ubProd[sl] = Tr::Mul(cur, val);
        ubHit[sl] = UpdateHitState<DtypeId>(ubHit[sl], val);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSubWarpFwdSweep(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ float *prefixFp32Ws,
    const SliceOffsets &off,
    int64_t kStart,
    int64_t kEnd,
    uint32_t lane,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubProd,
    __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t mLen = tPtr->selfDimSize;
    const bool needGSrc = (tPtr->needGradSrc != 0);
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    const int64_t flatSliceBase = off.idxSliceLinear * tPtr->idxDimSize;
    int64_t k = kStart;
    for (; k + 4 <= kEnd; k += 4) {
        const int64_t b0 = idxPtr[off.idxBase + k];
        const int64_t b1 = idxPtr[off.idxBase + k + 1];
        const int64_t b2 = idxPtr[off.idxBase + k + 2];
        const int64_t b3 = idxPtr[off.idxBase + k + 3];
        const AccT v0 = Tr::Load(src + off.srcBase + k);
        const AccT v1 = Tr::Load(src + off.srcBase + k + 1);
        const AccT v2 = Tr::Load(src + off.srcBase + k + 2);
        const AccT v3 = Tr::Load(src + off.srcBase + k + 3);
        BwdSubWarpFwdStep<DtypeId>(gradSrc, prefixFp32Ws, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                   flatSliceBase + k, b0, mLen, lane, needGSrc, useFp32Ws, v0, ubProd, ubHit);
        BwdSubWarpFwdStep<DtypeId>(gradSrc, prefixFp32Ws, off.gradSrcBase + (k + 1) * tPtr->gradSrcDimStride,
                                   flatSliceBase + k + 1, b1, mLen, lane, needGSrc, useFp32Ws, v1, ubProd, ubHit);
        BwdSubWarpFwdStep<DtypeId>(gradSrc, prefixFp32Ws, off.gradSrcBase + (k + 2) * tPtr->gradSrcDimStride,
                                   flatSliceBase + k + 2, b2, mLen, lane, needGSrc, useFp32Ws, v2, ubProd, ubHit);
        BwdSubWarpFwdStep<DtypeId>(gradSrc, prefixFp32Ws, off.gradSrcBase + (k + 3) * tPtr->gradSrcDimStride,
                                   flatSliceBase + k + 3, b3, mLen, lane, needGSrc, useFp32Ws, v3, ubProd, ubHit);
    }
    for (; k < kEnd; ++k) {
        BwdSubWarpFwdStep<DtypeId>(gradSrc, prefixFp32Ws, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                   flatSliceBase + k, idxPtr[off.idxBase + k], mLen, lane, needGSrc, useFp32Ws,
                                   Tr::Load(src + off.srcBase + k), ubProd, ubHit);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSubWarpMergeLanes(
    __gm__ const typename ProdTraits<DtypeId>::ElemT *gradOut,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *self,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSelf,
    const SliceOffsets &off,
    uint32_t lane,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubProd,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff,
    __ubuf__ const uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const bool incSelf = (tPtr->includeSelf != 0);
    const bool needGS = (tPtr->needGradSelf != 0);
    const bool needGSrc = (tPtr->needGradSrc != 0);
    for (int64_t m = static_cast<int64_t>(lane); m < tPtr->selfDimSize; m += static_cast<int64_t>(kSubWarpLanes)) {
        const uint64_t row = static_cast<uint64_t>(m) * kSubWarpLanes;
        uint8_t hitState = 0U;
        for (uint32_t t = 0U; t < kSubWarpLanes; ++t) {
            hitState = MergeHitState(hitState, ubHit[row + t]);
        }
        if (hitState == 0U) {
            if (needGS) {
                gradSelf[off.gradSelfBase + m * tPtr->gradSelfDimStride] =
                    gradOut[off.gradOutBase + m * tPtr->gradOutDimStride];
            }
            continue;
        }
        AccT suff = Tr::One();
        for (int32_t t = static_cast<int32_t>(kSubWarpLanes) - 1; t >= 0; --t) {
            const uint64_t sl = row + static_cast<uint64_t>(t);
            const AccT cp = ubProd[sl];
            ubSuff[sl] = suff;
            suff = Tr::Mul(suff, cp);
        }
        const AccT go = Tr::Load(gradOut + off.gradOutBase + m * tPtr->gradOutDimStride);
        if (needGS) {
            Tr::Store(gradSelf + off.gradSelfBase + m * tPtr->gradSelfDimStride,
                      HasAnyZeros(hitState) ? Tr::Zero() : (incSelf ? Tr::Mul(go, suff) : Tr::Zero()));
        }
        if (needGSrc) {
            AccT pref = incSelf ? Tr::Load(self + off.selfBase + m * tPtr->selfDimStride) : Tr::One();
            for (uint32_t t = 0U; t < kSubWarpLanes; ++t) {
                const uint64_t sl = row + t;
                const AccT cp = ubProd[sl];
                ubProd[sl] = Tr::Mul(go, pref);
                pref = Tr::Mul(pref, cp);
            }
        }
    }
}

template <int32_t DtypeId>
__simt_callee__ inline uint8_t BwdSubWarpBucketHit(
    __ubuf__ const uint8_t *ubHit, int64_t bucket, int64_t mLen)
{
    if (bucket < 0 || bucket >= mLen) {
        return 0U;
    }
    const uint64_t row = static_cast<uint64_t>(bucket) * kSubWarpLanes;
    uint8_t hitState = 0U;
    for (uint32_t t = 0U; t < kSubWarpLanes; ++t) {
        hitState = MergeHitState(hitState, ubHit[row + t]);
    }
    return hitState;
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSubWarpRevSweep(
    __gm__ const int64_t *idxPtr,
    __gm__ const typename ProdTraits<DtypeId>::ElemT *src,
    __gm__ typename ProdTraits<DtypeId>::ElemT *gradSrc,
    __gm__ const float *prefixFp32Ws,
    const SliceOffsets &off,
    int64_t kStart,
    int64_t kEnd,
    uint32_t lane,
    __ubuf__ const ScatterReduceProdTilingData *tPtr,
    __ubuf__ const typename ProdTraits<DtypeId>::AccT *ubGoPref,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubSuff,
    __ubuf__ const uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    using AccT = typename Tr::AccT;
    const int64_t mLen = tPtr->selfDimSize;
    const bool useFp32Ws = (tPtr->useFp32PrefixWs != 0);
    const int64_t flatSliceBase = off.idxSliceLinear * tPtr->idxDimSize;
    int64_t k = kEnd - 1;
    for (; k >= kStart + 3; k -= 4) {
        const int64_t b0 = idxPtr[off.idxBase + k];
        const int64_t b1 = idxPtr[off.idxBase + k - 1];
        const int64_t b2 = idxPtr[off.idxBase + k - 2];
        const int64_t b3 = idxPtr[off.idxBase + k - 3];
        const AccT v0 = Tr::Load(src + off.srcBase + k);
        const AccT v1 = Tr::Load(src + off.srcBase + k - 1);
        const AccT v2 = Tr::Load(src + off.srcBase + k - 2);
        const AccT v3 = Tr::Load(src + off.srcBase + k - 3);
        const AccT p0 = ReadPrefix<DtypeId>(gradSrc, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                            prefixFp32Ws, flatSliceBase + k, useFp32Ws);
        const AccT p1 = ReadPrefix<DtypeId>(gradSrc, off.gradSrcBase + (k - 1) * tPtr->gradSrcDimStride,
                                            prefixFp32Ws, flatSliceBase + k - 1, useFp32Ws);
        const AccT p2 = ReadPrefix<DtypeId>(gradSrc, off.gradSrcBase + (k - 2) * tPtr->gradSrcDimStride,
                                            prefixFp32Ws, flatSliceBase + k - 2, useFp32Ws);
        const AccT p3 = ReadPrefix<DtypeId>(gradSrc, off.gradSrcBase + (k - 3) * tPtr->gradSrcDimStride,
                                            prefixFp32Ws, flatSliceBase + k - 3, useFp32Ws);
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                                  b0, mLen, kSubWarpLanes, lane, v0, p0,
                                                  BwdSubWarpBucketHit<DtypeId>(ubHit, b0, mLen), ubSuff, ubGoPref);
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, off.gradSrcBase + (k - 1) * tPtr->gradSrcDimStride,
                                                  b1, mLen, kSubWarpLanes, lane, v1, p1,
                                                  BwdSubWarpBucketHit<DtypeId>(ubHit, b1, mLen), ubSuff, ubGoPref);
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, off.gradSrcBase + (k - 2) * tPtr->gradSrcDimStride,
                                                  b2, mLen, kSubWarpLanes, lane, v2, p2,
                                                  BwdSubWarpBucketHit<DtypeId>(ubHit, b2, mLen), ubSuff, ubGoPref);
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, off.gradSrcBase + (k - 3) * tPtr->gradSrcDimStride,
                                                  b3, mLen, kSubWarpLanes, lane, v3, p3,
                                                  BwdSubWarpBucketHit<DtypeId>(ubHit, b3, mLen), ubSuff, ubGoPref);
    }
    for (; k >= kStart; --k) {
        const AccT pref = ReadPrefix<DtypeId>(gradSrc, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                              prefixFp32Ws, flatSliceBase + k, useFp32Ws);
        const int64_t bucket = idxPtr[off.idxBase + k];
        BwdSplitKStage3StepDualUbWithHit<DtypeId>(gradSrc, off.gradSrcBase + k * tPtr->gradSrcDimStride,
                                                  bucket, mLen, kSubWarpLanes, lane,
                                                  Tr::Load(src + off.srcBase + k), pref,
                                                  BwdSubWarpBucketHit<DtypeId>(ubHit, bucket, mLen), ubSuff, ubGoPref);
    }
}

template <int32_t DtypeId>
__simt_callee__ inline void BwdSubWarpInitSlice(
    int64_t mLen, uint32_t lane,
    __ubuf__ typename ProdTraits<DtypeId>::AccT *ubProd, __ubuf__ uint8_t *ubHit)
{
    using Tr = ProdTraits<DtypeId>;
    for (int64_t m = 0; m < mLen; ++m) {
        ubProd[static_cast<uint64_t>(m) * kSubWarpLanes + lane] = Tr::One();
    }
    for (int64_t m = 0; m < mLen; ++m) {
        ubHit[static_cast<uint64_t>(m) * kSubWarpLanes + lane] = 0U;
    }
}

}  // namespace scatter_reduce_prod
