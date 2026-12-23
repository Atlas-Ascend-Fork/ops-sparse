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
 * \file scatter_reduce_kernel.cpp
 * \brief aclSparseScatterReduce_{amax,amin} 与一阶反向 Ascend 950 SIMT 核函数实现。
 */

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "scatter_reduce_kernel.h"
#include "scatter_reduce_kernel_utils.h"

namespace {

using scatter_reduce_detail::AtomicReduceGm;
using scatter_reduce_detail::Bf16ToFloat;
using scatter_reduce_detail::CopySingleElem;
using scatter_reduce_detail::EncodeF64Key;
using scatter_reduce_detail::FloatToBf16Rne;
using scatter_reduce_detail::FloatToFp16Rne;
using scatter_reduce_detail::FloatToU32;
using scatter_reduce_detail::Fp16ToFloat;
using scatter_reduce_detail::IdentityUbKey;
using scatter_reduce_detail::IsBetterOrdered;
using scatter_reduce_detail::LoadAsUbKey;
using scatter_reduce_detail::ReadIdx;
using scatter_reduce_detail::StoreFromUbKey;
using scatter_reduce_detail::U32ToFloat;
using scatter_reduce_detail::WriteIdentityGm;

// ---- Forward Kernels ----

// ---- UB Metadata Layout (avoids passing ~1KB tiling structs onto per-thread SIMT stacks) ----

constexpr int32_t FM_SELF_NUMEL = 0;
constexpr int32_t FM_IDX_NUMEL = 1;
constexpr int32_t FM_NDIM = 2;
constexpr int32_t FM_DIM = 3;
constexpr int32_t FM_OUTER = 4;
constexpr int32_t FM_SELF_DIM = 5;
constexpr int32_t FM_IDX_DIM = 6;
constexpr int32_t FM_INNER = 7;
constexpr int32_t FM_S_OUTER = 8;
constexpr int32_t FM_S_DIM = 9;
constexpr int32_t FM_S_INNER = 10;
constexpr int32_t FM_O_OUTER = 11;
constexpr int32_t FM_O_DIM = 12;
constexpr int32_t FM_O_INNER = 13;
constexpr int32_t FM_X_OUTER = 14;
constexpr int32_t FM_X_DIM = 15;
constexpr int32_t FM_X_INNER = 16;
constexpr int32_t FM_I_OUTER = 17;
constexpr int32_t FM_I_DIM = 18;
constexpr int32_t FM_I_INNER = 19;
constexpr int32_t FM_INC_SELF = 20;
constexpr int32_t FM_IS_INPLACE = 21;
constexpr int32_t FM_PATH_MODE = 22;
constexpr int32_t FM_SELF_SHAPE = 32;
constexpr int32_t FM_SELF_STRIDE = 48;
constexpr int32_t FM_OUT_STRIDE = 64;
constexpr int32_t FM_IDX_SHAPE = 80;
constexpr int32_t FM_IDX_STRIDE = 96;
constexpr int32_t FM_SRC_STRIDE = 112;
constexpr int32_t FM_TOTAL_I64 = 128;

constexpr int32_t BM_SELF_NUMEL = 0;
constexpr int32_t BM_IDX_NUMEL = 1;
constexpr int32_t BM_NDIM = 2;
constexpr int32_t BM_DIM = 3;
constexpr int32_t BM_OUTER = 4;
constexpr int32_t BM_SELF_DIM = 5;
constexpr int32_t BM_IDX_DIM = 6;
constexpr int32_t BM_INNER = 7;
constexpr int32_t BM_GO_OUTER = 8;
constexpr int32_t BM_GO_DIM = 9;
constexpr int32_t BM_GO_INNER = 10;
constexpr int32_t BM_S_OUTER = 11;
constexpr int32_t BM_S_DIM = 12;
constexpr int32_t BM_S_INNER = 13;
constexpr int32_t BM_O_OUTER = 14;
constexpr int32_t BM_O_DIM = 15;
constexpr int32_t BM_O_INNER = 16;
constexpr int32_t BM_X_OUTER = 17;
constexpr int32_t BM_X_DIM = 18;
constexpr int32_t BM_X_INNER = 19;
constexpr int32_t BM_I_OUTER = 20;
constexpr int32_t BM_I_DIM = 21;
constexpr int32_t BM_I_INNER = 22;
constexpr int32_t BM_GS_OUTER = 23;
constexpr int32_t BM_GS_DIM = 24;
constexpr int32_t BM_GS_INNER = 25;
constexpr int32_t BM_GX_OUTER = 26;
constexpr int32_t BM_GX_DIM = 27;
constexpr int32_t BM_GX_INNER = 28;
constexpr int32_t BM_INC_SELF = 29;
constexpr int32_t BM_NEED_GS = 30;
constexpr int32_t BM_NEED_GX = 31;
constexpr int32_t BM_PATH_MODE = 32;
constexpr int32_t BM_SELF_SHAPE = 40;
constexpr int32_t BM_GO_STRIDE = 56;
constexpr int32_t BM_S_STRIDE = 72;
constexpr int32_t BM_O_STRIDE = 88;
constexpr int32_t BM_IDX_SHAPE = 104;
constexpr int32_t BM_I_STRIDE = 120;
constexpr int32_t BM_X_STRIDE = 136;
constexpr int32_t BM_GS_STRIDE = 152;
constexpr int32_t BM_GX_STRIDE = 168;
constexpr int32_t BM_TOTAL_I64 = 184;

__aicore__ inline void PackFwdMetaToUb(__ubuf__ int64_t* m, const ScatterReduceTilingData& t)
{
    m[FM_SELF_NUMEL] = t.selfNumel;
    m[FM_IDX_NUMEL] = t.idxNumel;
    m[FM_NDIM] = static_cast<int64_t>(t.ndim);
    m[FM_DIM] = static_cast<int64_t>(t.dim);
    m[FM_OUTER] = t.outerSize;
    m[FM_SELF_DIM] = t.selfDim;
    m[FM_IDX_DIM] = t.idxDim;
    m[FM_INNER] = t.innerSize;
    m[FM_S_OUTER] = t.selfOuterStride;
    m[FM_S_DIM] = t.selfDimStride;
    m[FM_S_INNER] = t.selfInnerStride;
    m[FM_O_OUTER] = t.outOuterStride;
    m[FM_O_DIM] = t.outDimStride;
    m[FM_O_INNER] = t.outInnerStride;
    m[FM_X_OUTER] = t.srcOuterStride;
    m[FM_X_DIM] = t.srcDimStride;
    m[FM_X_INNER] = t.srcInnerStride;
    m[FM_I_OUTER] = t.idxOuterStride;
    m[FM_I_DIM] = t.idxDimStride;
    m[FM_I_INNER] = t.idxInnerStride;
    m[FM_INC_SELF] = static_cast<int64_t>(t.includeSelf);
    m[FM_IS_INPLACE] = static_cast<int64_t>(t.isInplace);
    m[FM_PATH_MODE] = static_cast<int64_t>(t.pathMode);
    for (int32_t d = 0; d < t.ndim; ++d) {
        m[FM_SELF_SHAPE + d] = t.selfShape[d];
        m[FM_SELF_STRIDE + d] = t.selfStride[d];
        m[FM_OUT_STRIDE + d] = t.outStride[d];
        m[FM_IDX_SHAPE + d] = t.idxShape[d];
        m[FM_IDX_STRIDE + d] = t.idxStride[d];
        m[FM_SRC_STRIDE + d] = t.srcStride[d];
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void PackBwdMetaToUb(__ubuf__ int64_t* m, const ScatterReduceBwdTilingData& t)
{
    m[BM_SELF_NUMEL] = t.selfNumel;
    m[BM_IDX_NUMEL] = t.idxNumel;
    m[BM_NDIM] = static_cast<int64_t>(t.ndim);
    m[BM_DIM] = static_cast<int64_t>(t.dim);
    m[BM_OUTER] = t.outerSize;
    m[BM_SELF_DIM] = t.selfDim;
    m[BM_IDX_DIM] = t.idxDim;
    m[BM_INNER] = t.innerSize;
    m[BM_GO_OUTER] = t.gradOutOuterStride;
    m[BM_GO_DIM] = t.gradOutDimStride;
    m[BM_GO_INNER] = t.gradOutInnerStride;
    m[BM_S_OUTER] = t.selfOuterStride;
    m[BM_S_DIM] = t.selfDimStride;
    m[BM_S_INNER] = t.selfInnerStride;
    m[BM_O_OUTER] = t.outOuterStride;
    m[BM_O_DIM] = t.outDimStride;
    m[BM_O_INNER] = t.outInnerStride;
    m[BM_X_OUTER] = t.srcOuterStride;
    m[BM_X_DIM] = t.srcDimStride;
    m[BM_X_INNER] = t.srcInnerStride;
    m[BM_I_OUTER] = t.idxOuterStride;
    m[BM_I_DIM] = t.idxDimStride;
    m[BM_I_INNER] = t.idxInnerStride;
    m[BM_GS_OUTER] = t.gradSelfOuterStride;
    m[BM_GS_DIM] = t.gradSelfDimStride;
    m[BM_GS_INNER] = t.gradSelfInnerStride;
    m[BM_GX_OUTER] = t.gradSrcOuterStride;
    m[BM_GX_DIM] = t.gradSrcDimStride;
    m[BM_GX_INNER] = t.gradSrcInnerStride;
    m[BM_INC_SELF] = static_cast<int64_t>(t.includeSelf);
    m[BM_NEED_GS] = static_cast<int64_t>(t.needGradSelf);
    m[BM_NEED_GX] = static_cast<int64_t>(t.needGradSrc);
    m[BM_PATH_MODE] = static_cast<int64_t>(t.pathMode);
    for (int32_t d = 0; d < t.ndim; ++d) {
        m[BM_SELF_SHAPE + d] = t.selfShape[d];
        m[BM_GO_STRIDE + d] = t.gradOutStride[d];
        m[BM_S_STRIDE + d] = t.selfStride[d];
        m[BM_O_STRIDE + d] = t.outStride[d];
        m[BM_IDX_SHAPE + d] = t.idxShape[d];
        m[BM_I_STRIDE + d] = t.idxStride[d];
        m[BM_X_STRIDE + d] = t.srcStride[d];
        m[BM_GS_STRIDE + d] = t.gradSelfStride[d];
        m[BM_GX_STRIDE + d] = t.gradSrcStride[d];
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <int32_t VAL_TYPE>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void Copy3DSimt(__gm__ const uint8_t* selfPtr,
                                                                                          __gm__ uint8_t* outPtr,
                                                                                          __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    int64_t selfNumel = m[FM_SELF_NUMEL];
    int64_t selfDim = m[FM_SELF_DIM];
    int64_t innerSize = m[FM_INNER];
    int64_t dimInner = selfDim * innerSize;
    if (dimInner <= 0 || innerSize <= 0) {
        return;
    }
    int64_t sOut = m[FM_S_OUTER], sDim = m[FM_S_DIM], sIn = m[FM_S_INNER];
    int64_t oOut = m[FM_O_OUTER], oDim = m[FM_O_DIM], oIn = m[FM_O_INNER];
    for (int64_t linear = tid; linear < selfNumel; linear += stride) {
        int64_t o = linear / dimInner;
        int64_t rem = linear - o * dimInner;
        int64_t j = rem / innerSize;
        int64_t c = rem - j * innerSize;
        CopySingleElem<VAL_TYPE>(selfPtr, o * sOut + j * sDim + c * sIn, outPtr, o * oOut + j * oDim + c * oIn);
    }
}

template <int32_t VAL_TYPE>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void CopyNDSimt(__gm__ const uint8_t* selfPtr,
                                                                                          __gm__ uint8_t* outPtr,
                                                                                          __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    int64_t selfNumel = m[FM_SELF_NUMEL];
    int32_t ndim = static_cast<int32_t>(m[FM_NDIM]);
    for (int64_t linear = tid; linear < selfNumel; linear += stride) {
        int64_t tmp = linear;
        int64_t sOff = 0;
        int64_t dOff = 0;
        for (int32_t d = ndim - 1; d >= 0; --d) {
            int64_t sz = m[FM_SELF_SHAPE + d];
            int64_t coord = (sz > 1) ? (tmp % sz) : 0;
            tmp = (sz > 1) ? (tmp / sz) : tmp;
            sOff += coord * m[FM_SELF_STRIDE + d];
            dOff += coord * m[FM_OUT_STRIDE + d];
        }
        CopySingleElem<VAL_TYPE>(selfPtr, sOff, outPtr, dOff);
    }
}

__simt_callee__ inline void Decode3DCoord(int64_t linear, int64_t dimInner, int64_t innerSize, int64_t& o, int64_t& i,
                                          int64_t& c)
{
    o = (dimInner > 0) ? (linear / dimInner) : 0;
    int64_t rem = linear - o * dimInner;
    i = (innerSize > 0) ? (rem / innerSize) : 0;
    c = rem - i * innerSize;
}

__simt_callee__ inline void DecodeFwdNdOffsets(int64_t linear, __ubuf__ const int64_t* m, int32_t ndim, int32_t dim,
                                               int64_t& idxOff, int64_t& srcOff, int64_t& outOffBase)
{
    int64_t tmp = linear;
    idxOff = 0;
    srcOff = 0;
    outOffBase = 0;
    for (int32_t d = ndim - 1; d >= 0; --d) {
        int64_t sz = m[FM_IDX_SHAPE + d];
        int64_t coord = (sz > 1) ? (tmp % sz) : 0;
        tmp = (sz > 1) ? (tmp / sz) : tmp;
        idxOff += coord * m[FM_IDX_STRIDE + d];
        srcOff += coord * m[FM_SRC_STRIDE + d];
        if (d != dim) {
            outOffBase += coord * m[FM_OUT_STRIDE + d];
        }
    }
}

__simt_callee__ inline void UbAtomicSetHit(__ubuf__ uint32_t* ubHit, int64_t slot, uint32_t bitMask)
{
    if ((ubHit[slot] & bitMask) == 0U) {
        (void)asc_atomic_or(&ubHit[slot], bitMask);
    }
}

template <bool IS_MAX>
__simt_callee__ inline void UbAtomicReduceKey(__ubuf__ uint32_t* ubVal, int64_t slot, uint32_t key)
{
    if (!IsBetterOrdered<IS_MAX>(key, ubVal[slot])) {
        return;
    }
    if constexpr (IS_MAX) {
        (void)asc_atomic_max(&ubVal[slot], key);
    } else {
        (void)asc_atomic_min(&ubVal[slot], key);
    }
}

struct Fwd3DParams {
    int64_t outerSize;
    int64_t selfDim;
    int64_t idxDim;
    int64_t innerSize;
    int64_t sOut, sDim, sIn;
    int64_t oOut, oDim, oIn;
    int64_t xOut, xDim, xIn;
    int64_t iOut, iDim, iIn;
    int64_t includeSelf;
    int64_t isInplace;
};

__simt_callee__ inline Fwd3DParams LoadFwd3DParams(__ubuf__ const int64_t* m)
{
    Fwd3DParams p{};
    p.outerSize = m[FM_OUTER];
    p.selfDim = m[FM_SELF_DIM];
    p.idxDim = m[FM_IDX_DIM];
    p.innerSize = m[FM_INNER];
    p.sOut = m[FM_S_OUTER];
    p.sDim = m[FM_S_DIM];
    p.sIn = m[FM_S_INNER];
    p.oOut = m[FM_O_OUTER];
    p.oDim = m[FM_O_DIM];
    p.oIn = m[FM_O_INNER];
    p.xOut = m[FM_X_OUTER];
    p.xDim = m[FM_X_DIM];
    p.xIn = m[FM_X_INNER];
    p.iOut = m[FM_I_OUTER];
    p.iDim = m[FM_I_DIM];
    p.iIn = m[FM_I_INNER];
    p.includeSelf = m[FM_INC_SELF];
    p.isInplace = m[FM_IS_INPLACE];
    return p;
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX, bool IS_RESET>
__simt_callee__ inline void RunFwdGm3D(__gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr,
                                       __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    int64_t innerSize = m[FM_INNER];
    int64_t dimInner = m[FM_IDX_DIM] * innerSize;
    if (dimInner <= 0 || innerSize <= 0) {
        return;
    }
    int64_t selfDim = m[FM_SELF_DIM];
    for (int64_t linear = tid; linear < m[FM_IDX_NUMEL]; linear += stride) {
        int64_t o = 0;
        int64_t i = 0;
        int64_t c = 0;
        Decode3DCoord(linear, dimInner, innerSize, o, i, c);
        int64_t dstIdx = ReadIdx<IdxT>(idxPtr, o * m[FM_I_OUTER] + i * m[FM_I_DIM] + c * m[FM_I_INNER]);
        if (dstIdx < 0 || dstIdx >= selfDim) {
            continue;
        }
        int64_t outOff = o * m[FM_O_OUTER] + dstIdx * m[FM_O_DIM] + c * m[FM_O_INNER];
        if constexpr (IS_RESET) {
            WriteIdentityGm<VAL_TYPE, IS_MAX>(outPtr, outOff);
        } else {
            int64_t srcOff = o * m[FM_X_OUTER] + i * m[FM_X_DIM] + c * m[FM_X_INNER];
            AtomicReduceGm<VAL_TYPE, IS_MAX>(outPtr, outOff, srcPtr, srcOff);
        }
    }
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX, bool IS_RESET>
__simt_callee__ inline void RunFwdGmND(__gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr,
                                       __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    int32_t ndim = static_cast<int32_t>(m[FM_NDIM]);
    int32_t dim = static_cast<int32_t>(m[FM_DIM]);
    int64_t dimLimit = m[FM_SELF_SHAPE + dim];
    int64_t outDimStride = m[FM_OUT_STRIDE + dim];
    for (int64_t linear = tid; linear < m[FM_IDX_NUMEL]; linear += stride) {
        int64_t idxOff = 0;
        int64_t srcOff = 0;
        int64_t outOffBase = 0;
        DecodeFwdNdOffsets(linear, m, ndim, dim, idxOff, srcOff, outOffBase);
        int64_t dstIdx = ReadIdx<IdxT>(idxPtr, idxOff);
        if (dstIdx < 0 || dstIdx >= dimLimit) {
            continue;
        }
        int64_t outOff = outOffBase + dstIdx * outDimStride;
        if constexpr (IS_RESET) {
            WriteIdentityGm<VAL_TYPE, IS_MAX>(outPtr, outOff);
        } else {
            AtomicReduceGm<VAL_TYPE, IS_MAX>(outPtr, outOff, srcPtr, srcOff);
        }
    }
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ResetHit3DSimt(
    __gm__ const uint8_t* idxPtr, __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    RunFwdGm3D<VAL_TYPE, IdxT, IS_MAX, true>(idxPtr, nullptr, outPtr, m);
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ResetHitNDSimt(
    __gm__ const uint8_t* idxPtr, __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    RunFwdGmND<VAL_TYPE, IdxT, IS_MAX, true>(idxPtr, nullptr, outPtr, m);
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void Ub3DInitSlice(__ubuf__ uint32_t* ubVal, __ubuf__ uint32_t* ubHit,
                                          __gm__ const uint8_t* selfPtr, int64_t selfSliceBase, const Fwd3DParams& p,
                                          int64_t tid, int64_t bdim, int64_t hitWords, uint32_t idKey)
{
    if (p.includeSelf != 0) {
        for (int64_t j = tid; j < p.selfDim; j += bdim) {
            ubVal[j] = LoadAsUbKey<VAL_TYPE, IS_MAX>(selfPtr, selfSliceBase + j * p.sDim);
        }
        return;
    }
    for (int64_t j = tid; j < p.selfDim; j += bdim) {
        ubVal[j] = idKey;
    }
    for (int64_t w = tid; w < hitWords; w += bdim) {
        ubHit[w] = 0U;
    }
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_callee__ inline void Ub3DAccumSlice(__ubuf__ uint32_t* ubVal, __ubuf__ uint32_t* ubHit,
                                           __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr,
                                           int64_t idxSliceBase, int64_t srcSliceBase, const Fwd3DParams& p,
                                           int64_t tid, int64_t bdim)
{
    for (int64_t i = tid; i < p.idxDim; i += bdim) {
        int64_t dst = ReadIdx<IdxT>(idxPtr, idxSliceBase + i * p.iDim);
        if (dst < 0 || dst >= p.selfDim) {
            continue;
        }
        if (p.includeSelf == 0) {
            uint32_t wIdx = static_cast<uint32_t>(dst) >> 5U;
            uint32_t bMask = 1U << (static_cast<uint32_t>(dst) & 31U);
            UbAtomicSetHit(ubHit, static_cast<int64_t>(wIdx), bMask);
        }
        uint32_t key = LoadAsUbKey<VAL_TYPE, IS_MAX>(srcPtr, srcSliceBase + i * p.xDim);
        UbAtomicReduceKey<IS_MAX>(ubVal, dst, key);
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void Ub3DStoreSlice(__ubuf__ const uint32_t* ubVal, __ubuf__ const uint32_t* ubHit,
                                           __gm__ const uint8_t* selfPtr, __gm__ uint8_t* outPtr, int64_t selfSliceBase,
                                           int64_t outSliceBase, const Fwd3DParams& p, int64_t tid, int64_t bdim)
{
    if (p.includeSelf != 0) {
        for (int64_t j = tid; j < p.selfDim; j += bdim) {
            StoreFromUbKey<VAL_TYPE, IS_MAX>(outPtr, outSliceBase + j * p.oDim, ubVal[j]);
        }
        return;
    }
    for (int64_t j = tid; j < p.selfDim; j += bdim) {
        uint32_t hit = (ubHit[static_cast<uint32_t>(j) >> 5U] >> (static_cast<uint32_t>(j) & 31U)) & 1U;
        if (hit != 0U) {
            StoreFromUbKey<VAL_TYPE, IS_MAX>(outPtr, outSliceBase + j * p.oDim, ubVal[j]);
        } else if (p.isInplace == 0) {
            CopySingleElem<VAL_TYPE>(selfPtr, selfSliceBase + j * p.sDim, outPtr, outSliceBase + j * p.oDim);
        }
    }
}

// Path 1: On-chip UB privatized single-launch 3D scatter reduce (<=32-bit value types, selfDim <= 8192).
template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ScatterReduceUb3DSimt(
    __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, __gm__ uint8_t* outPtr,
    __ubuf__ const int64_t* m)
{
    __ubuf__ uint32_t ubVal[kScatterReduceUbMaxSelfDim];
    __ubuf__ uint32_t ubHit[kScatterReduceUbHitWords];
    const Fwd3DParams p = LoadFwd3DParams(m);
    if (p.innerSize <= 0) {
        return;
    }
    const int64_t numSlices = p.outerSize * p.innerSize;
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t bdim = static_cast<int64_t>(blockDim.x);
    const int64_t hitWords = (p.selfDim + 31LL) / 32LL;
    const uint32_t idKey = IdentityUbKey<VAL_TYPE, IS_MAX>();

    for (int64_t slice = static_cast<int64_t>(blockIdx.x); slice < numSlices;
         slice += static_cast<int64_t>(gridDim.x)) {
        int64_t o = slice / p.innerSize;
        int64_t c = slice - o * p.innerSize;
        int64_t selfSliceBase = o * p.sOut + c * p.sIn;
        int64_t outSliceBase = o * p.oOut + c * p.oIn;
        int64_t srcSliceBase = o * p.xOut + c * p.xIn;
        int64_t idxSliceBase = o * p.iOut + c * p.iIn;

        Ub3DInitSlice<VAL_TYPE, IS_MAX>(ubVal, ubHit, selfPtr, selfSliceBase, p, tid, bdim, hitWords, idKey);
        asc_syncthreads();
        Ub3DAccumSlice<VAL_TYPE, IdxT, IS_MAX>(ubVal, ubHit, idxPtr, srcPtr, idxSliceBase, srcSliceBase, p, tid, bdim);
        asc_syncthreads();
        Ub3DStoreSlice<VAL_TYPE, IS_MAX>(ubVal, ubHit, selfPtr, outPtr, selfSliceBase, outSliceBase, p, tid, bdim);
        asc_syncthreads();
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void Ub2DInitTile(__ubuf__ uint32_t* ubVal, __ubuf__ uint32_t* ubHit,
                                         __gm__ const uint8_t* selfPtr, int64_t selfBase, const Fwd3DParams& p,
                                         int64_t lc, int64_t rowLane, int64_t rowStride, int64_t hitWords, bool validC,
                                         uint32_t idKey)
{
    constexpr int64_t kTileC = static_cast<int64_t>(kScatterReduceUb2DTileC);
    if (p.includeSelf != 0) {
        if (!validC) {
            return;
        }
        for (int64_t j = rowLane; j < p.selfDim; j += rowStride) {
            ubVal[j * kTileC + lc] = LoadAsUbKey<VAL_TYPE, IS_MAX>(selfPtr, selfBase + j * p.sDim);
        }
        return;
    }
    for (int64_t j = rowLane; j < p.selfDim; j += rowStride) {
        ubVal[j * kTileC + lc] = idKey;
    }
    for (int64_t w = rowLane; w < hitWords; w += rowStride) {
        ubHit[w * kTileC + lc] = 0U;
    }
}

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_callee__ inline void Ub2DAccumTile(__ubuf__ uint32_t* ubVal, __ubuf__ uint32_t* ubHit,
                                          __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, int64_t idxBase,
                                          int64_t srcBase, const Fwd3DParams& p, int64_t lc, int64_t rowLane,
                                          int64_t rowStride, bool validC)
{
    if (!validC) {
        return;
    }
    constexpr int64_t kTileC = static_cast<int64_t>(kScatterReduceUb2DTileC);
    for (int64_t i = rowLane; i < p.idxDim; i += rowStride) {
        int64_t dst = ReadIdx<IdxT>(idxPtr, idxBase + i * p.iDim);
        if (dst < 0 || dst >= p.selfDim) {
            continue;
        }
        if (p.includeSelf == 0) {
            int64_t hSlot = (dst >> 5LL) * kTileC + lc;
            uint32_t bMask = 1U << (static_cast<uint32_t>(dst) & 31U);
            UbAtomicSetHit(ubHit, hSlot, bMask);
        }
        uint32_t key = LoadAsUbKey<VAL_TYPE, IS_MAX>(srcPtr, srcBase + i * p.xDim);
        UbAtomicReduceKey<IS_MAX>(ubVal, dst * kTileC + lc, key);
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void Ub2DStoreTile(__ubuf__ const uint32_t* ubVal, __ubuf__ const uint32_t* ubHit,
                                          __gm__ const uint8_t* selfPtr, __gm__ uint8_t* outPtr, int64_t selfBase,
                                          int64_t outBase, const Fwd3DParams& p, int64_t lc, int64_t rowLane,
                                          int64_t rowStride, bool validC)
{
    if (!validC) {
        return;
    }
    constexpr int64_t kTileC = static_cast<int64_t>(kScatterReduceUb2DTileC);
    if (p.includeSelf != 0) {
        for (int64_t j = rowLane; j < p.selfDim; j += rowStride) {
            StoreFromUbKey<VAL_TYPE, IS_MAX>(outPtr, outBase + j * p.oDim, ubVal[j * kTileC + lc]);
        }
        return;
    }
    for (int64_t j = rowLane; j < p.selfDim; j += rowStride) {
        uint32_t hit = (ubHit[(j >> 5LL) * kTileC + lc] >> (static_cast<uint32_t>(j) & 31U)) & 1U;
        if (hit != 0U) {
            StoreFromUbKey<VAL_TYPE, IS_MAX>(outPtr, outBase + j * p.oDim, ubVal[j * kTileC + lc]);
        } else if (p.isInplace == 0) {
            CopySingleElem<VAL_TYPE>(selfPtr, selfBase + j * p.sDim, outPtr, outBase + j * p.oDim);
        }
    }
}

// Path 1b: 2D Coalesced Multi-Column UB scatter reduce (TILE_C=16, selfDim <= 512, <=32-bit types).
template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ScatterReduceUb2DSimt(
    __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, __gm__ uint8_t* outPtr,
    __ubuf__ const int64_t* m)
{
    constexpr int64_t kTileC = static_cast<int64_t>(kScatterReduceUb2DTileC);
    __ubuf__ uint32_t ubVal[kScatterReduceUb2DMaxSelfDim * kScatterReduceUb2DTileC];
    __ubuf__ uint32_t ubHit[kScatterReduceUb2DHitWords * kScatterReduceUb2DTileC];
    const Fwd3DParams p = LoadFwd3DParams(m);
    if (p.innerSize <= 0 || p.selfDim <= 0) {
        return;
    }
    const int64_t numCTiles = (p.innerSize + kTileC - 1LL) / kTileC;
    if (numCTiles <= 0) {
        return;
    }
    const int64_t numTiles = p.outerSize * numCTiles;
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t lc = tid & (kTileC - 1LL);
    const int64_t rowLane = tid >> 4LL;
    const int64_t rowStride = static_cast<int64_t>(blockDim.x) >> 4LL;
    const int64_t hitWords = (p.selfDim + 31LL) / 32LL;
    const uint32_t idKey = IdentityUbKey<VAL_TYPE, IS_MAX>();

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < numTiles; tile += static_cast<int64_t>(gridDim.x)) {
        int64_t o = tile / numCTiles;
        int64_t c = (tile - o * numCTiles) * kTileC + lc;
        bool validC = (c < p.innerSize);
        int64_t selfBase = o * p.sOut + c * p.sIn;
        int64_t outBase = o * p.oOut + c * p.oIn;
        int64_t srcBase = o * p.xOut + c * p.xIn;
        int64_t idxBase = o * p.iOut + c * p.iIn;

        Ub2DInitTile<VAL_TYPE, IS_MAX>(ubVal, ubHit, selfPtr, selfBase, p, lc, rowLane, rowStride, hitWords, validC,
                                       idKey);
        asc_syncthreads();
        Ub2DAccumTile<VAL_TYPE, IdxT, IS_MAX>(ubVal, ubHit, idxPtr, srcPtr, idxBase, srcBase, p, lc, rowLane, rowStride,
                                              validC);
        asc_syncthreads();
        Ub2DStoreTile<VAL_TYPE, IS_MAX>(ubVal, ubHit, selfPtr, outPtr, selfBase, outBase, p, lc, rowLane, rowStride,
                                        validC);
        asc_syncthreads();
    }
}

// Path 2a: 3D GM Atomic scatter reduce
template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ScatterReduceGm3DSimt(
    __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    RunFwdGm3D<VAL_TYPE, IdxT, IS_MAX, false>(idxPtr, srcPtr, outPtr, m);
}

// Path 2b: General N-D GM Atomic scatter reduce
template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void ScatterReduceGmNDSimt(
    __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, __gm__ uint8_t* outPtr, __ubuf__ const int64_t* m)
{
    RunFwdGmND<VAL_TYPE, IdxT, IS_MAX, false>(idxPtr, srcPtr, outPtr, m);
}

// ---- Backward Helpers & Kernels (Zero native double ops for dav-3510) ----

__simt_callee__ inline bool F64BitsEqual(uint64_t a, uint64_t b)
{
    const uint64_t absA = a & 0x7FFFFFFFFFFFFFFFULL;
    const uint64_t absB = b & 0x7FFFFFFFFFFFFFFFULL;
    if (absA > 0x7FF0000000000000ULL || absB > 0x7FF0000000000000ULL) {
        return false;
    }
    if (absA == 0ULL && absB == 0ULL) {
        return true;
    }
    return a == b;
}

struct WideU128 {
    uint64_t hi;
    uint64_t lo;
};

__simt_callee__ inline WideU128 MulWideU64(uint64_t a, uint64_t b)
{
    uint64_t a0 = static_cast<uint32_t>(a);
    uint64_t a1 = a >> 32U;
    uint64_t b0 = static_cast<uint32_t>(b);
    uint64_t b1 = b >> 32U;
    uint64_t lo = a0 * b0;
    uint64_t mid = a1 * b0 + (lo >> 32U);
    uint64_t hi = a1 * b1 + (mid >> 32U);
    mid = (mid & 0xFFFFFFFFULL) + a0 * b1;
    hi += mid >> 32U;
    return {hi, (mid << 32U) | static_cast<uint32_t>(lo)};
}

__simt_callee__ inline uint64_t ShiftWideU128(WideU128 p, uint32_t shift)
{
    return (p.hi << (64U - shift)) | (p.lo >> shift);
}

__simt_callee__ inline uint64_t JamShiftU64(uint64_t x, int32_t amount)
{
    if (amount <= 0) {
        return x;
    }
    if (amount >= 64) {
        return (x != 0ULL) ? 1ULL : 0ULL;
    }
    uint32_t s = static_cast<uint32_t>(amount);
    return (x >> s) | (((x << (64U - s)) != 0ULL) ? 1ULL : 0ULL);
}

__simt_callee__ inline uint64_t PackF64Bits(uint64_t sign, int32_t exponent, uint64_t extended)
{
    constexpr uint64_t kHidden = 0x0010000000000000ULL;
    constexpr uint64_t kFrac = 0x000FFFFFFFFFFFFFULL;
    if (exponent <= 0) {
        extended = JamShiftU64(extended, 1 - exponent);
        exponent = 0;
    }
    uint64_t sig = extended >> 3U;
    uint64_t rnd = extended & 7ULL;
    if (rnd > 4ULL || (rnd == 4ULL && (sig & 1ULL) != 0ULL)) {
        sig += 1ULL;
    }
    if (sig >= (kHidden << 1U)) {
        sig >>= 1U;
        exponent += 1;
    } else if (exponent == 0 && sig >= kHidden) {
        exponent = 1;
    }
    if (exponent >= 2047) {
        return sign | 0x7FF0000000000000ULL;
    }
    return sign | (static_cast<uint64_t>(exponent) << 52U) | (sig & kFrac);
}

__simt_callee__ inline void UnpackF64Norm(uint64_t a, int32_t& ea, uint64_t& ma)
{
    constexpr uint64_t kHidden = 0x0010000000000000ULL;
    constexpr uint64_t kFrac = 0x000FFFFFFFFFFFFFULL;
    ea = static_cast<int32_t>((a >> 52U) & 0x7FFULL);
    ma = a & kFrac;
    if (ea != 0) {
        ma |= kHidden;
        return;
    }
    int32_t sh = __clz(static_cast<int64_t>(ma)) - 11;
    ma <<= static_cast<uint32_t>(sh);
    ea = 1 - sh;
}

__simt_callee__ inline uint64_t RefineRecipU64(uint64_t mb)
{
    uint64_t recip = static_cast<uint64_t>((1.0f / static_cast<float>(mb)) * 0x1p114f);
    for (int32_t it = 0; it < 2; ++it) {
        uint64_t est = ShiftWideU128(MulWideU64(mb, recip), 52U);
        uint64_t target = 1ULL << 62U;
        if (est <= target) {
            recip += ShiftWideU128(MulWideU64(recip, target - est), 62U);
        } else {
            recip -= ShiftWideU128(MulWideU64(recip, est - target), 62U);
        }
    }
    return recip;
}

__simt_callee__ inline uint64_t AdjustQuotSticky(uint64_t ma, uint64_t mb, uint64_t quot)
{
    constexpr uint64_t kSign = 0x8000000000000000ULL;
    WideU128 prod = MulWideU64(quot, mb);
    WideU128 divd{ma >> 9U, ma << 55U};
    WideU128 rem{divd.hi - prod.hi - (divd.lo < prod.lo ? 1ULL : 0ULL), divd.lo - prod.lo};
    while ((rem.hi & kSign) != 0ULL) {
        quot -= 1ULL;
        uint64_t oldLo = rem.lo;
        rem.lo += mb;
        rem.hi += (rem.lo < oldLo) ? 1ULL : 0ULL;
    }
    while (rem.hi != 0ULL || rem.lo >= mb) {
        quot += 1ULL;
        rem.hi -= (rem.lo < mb) ? 1ULL : 0ULL;
        rem.lo -= mb;
    }
    return quot | ((rem.lo != 0ULL) ? 1ULL : 0ULL);
}

__simt_callee__ inline uint64_t F64BitsDivU32(uint64_t a, uint32_t d)
{
    if (d <= 1U) {
        return (d == 1U) ? a : 0ULL;
    }
    constexpr uint64_t kSign = 0x8000000000000000ULL;
    const uint64_t sign = a & kSign;
    const uint64_t absA = a & ~kSign;
    if (absA >= 0x7FF0000000000000ULL) {
        return a;
    }
    if (absA == 0ULL) {
        return sign;
    }
    int32_t ea = 0;
    uint64_t ma = 0ULL;
    UnpackF64Norm(a, ea, ma);

    uint64_t d64 = static_cast<uint64_t>(d);
    int32_t lzD = __clz(static_cast<int64_t>(d64));
    int32_t eb = (63 - lzD) + 1023;
    uint64_t mb = d64 << static_cast<uint32_t>(lzD - 11);

    int32_t exponent = ea - eb + 1023;
    if (ma < mb) {
        ma <<= 1U;
        exponent -= 1;
    }
    uint64_t quot = ShiftWideU128(MulWideU64(ma, RefineRecipU64(mb)), 59U);
    return PackF64Bits(sign, exponent, AdjustQuotSticky(ma, mb, quot));
}

__simt_callee__ inline uint64_t LoadF64Bits(__gm__ const uint8_t* base, int64_t off)
{
    return reinterpret_cast<__gm__ const uint64_t*>(base)[off];
}

__simt_callee__ inline void StoreF64Bits(__gm__ uint8_t* base, int64_t off, uint64_t bits)
{
    reinterpret_cast<__gm__ uint64_t*>(base)[off] = bits;
}

template <int32_t VAL_TYPE>
__simt_callee__ inline float LoadFloatAsF32(__gm__ const uint8_t* base, int64_t off)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        return reinterpret_cast<__gm__ const float*>(base)[off];
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        return Bf16ToFloat(reinterpret_cast<__gm__ const uint16_t*>(base)[off]);
    } else {
        return Fp16ToFloat(reinterpret_cast<__gm__ const uint16_t*>(base)[off]);
    }
}

template <int32_t VAL_TYPE>
__simt_callee__ inline void StoreFloatFromF32(__gm__ uint8_t* base, int64_t off, float v)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        reinterpret_cast<__gm__ float*>(base)[off] = v;
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        reinterpret_cast<__gm__ uint16_t*>(base)[off] = FloatToBf16Rne(v);
    } else {
        reinterpret_cast<__gm__ uint16_t*>(base)[off] = FloatToFp16Rne(v);
    }
}

__simt_callee__ inline uint64_t ScaleMaskF64Grad(uint64_t gradOutBits, uint32_t cnt, bool matched)
{
    constexpr uint64_t kF64QNaN = 0x7FF8000000000000ULL;
    constexpr uint64_t kF64ExpMask = 0x7FF0000000000000ULL;
    if (cnt == 0U) {
        return kF64QNaN;
    }
    uint64_t dist = F64BitsDivU32(gradOutBits, cnt);
    if (matched) {
        return dist;
    }
    return ((dist & kF64ExpMask) == kF64ExpMask) ? kF64QNaN : 0ULL;
}

__simt_callee__ inline float ScaleMaskF32Grad(float dist, uint32_t cnt, bool matched)
{
    constexpr uint32_t kF32QNaN = 0x7FC00000U;
    constexpr uint32_t kF32ExpMask = 0x7F800000U;
    if (cnt == 0U) {
        return U32ToFloat(kF32QNaN);
    }
    if (matched) {
        return dist;
    }
    return ((FloatToU32(dist) & kF32ExpMask) == kF32ExpMask) ? U32ToFloat(kF32QNaN) : 0.0f;
}

struct BwdSliceBases {
    int64_t selfBase;
    int64_t outBase;
    int64_t gOutBase;
    int64_t srcBase;
    int64_t idxBase;
    int64_t gSelfBase;
    int64_t gSrcBase;
};

__simt_callee__ inline BwdSliceBases ComputeBwdSliceBases(int64_t slice, __ubuf__ const int64_t* m)
{
    int64_t innerSize = m[BM_INNER];
    int64_t o = (innerSize > 0) ? (slice / innerSize) : 0;
    int64_t c = slice - o * innerSize;
    BwdSliceBases b{};
    b.selfBase = o * m[BM_S_OUTER] + c * m[BM_S_INNER];
    b.outBase = o * m[BM_O_OUTER] + c * m[BM_O_INNER];
    b.gOutBase = o * m[BM_GO_OUTER] + c * m[BM_GO_INNER];
    b.srcBase = o * m[BM_X_OUTER] + c * m[BM_X_INNER];
    b.idxBase = o * m[BM_I_OUTER] + c * m[BM_I_INNER];
    b.gSelfBase = o * m[BM_GS_OUTER] + c * m[BM_GS_INNER];
    b.gSrcBase = o * m[BM_GX_OUTER] + c * m[BM_GX_INNER];
    return b;
}

__simt_callee__ inline bool IsUbMaskedOut(int64_t includeSelf, __ubuf__ const uint32_t* ubHit, int64_t j)
{
    if (includeSelf != 0) {
        return false;
    }
    uint32_t hit = (ubHit[static_cast<uint32_t>(j) >> 5U] >> (static_cast<uint32_t>(j) & 31U)) & 1U;
    return hit != 0U;
}

template <int32_t VAL_TYPE>
__simt_callee__ inline void BwdUbInitSlice(__ubuf__ uint32_t* ubCount, __ubuf__ uint32_t* ubHit, __ubuf__ float* ubOut,
                                           __ubuf__ float* ubDist, __gm__ const uint8_t* gradOutPtr,
                                           __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* outPtr,
                                           const BwdSliceBases& b, __ubuf__ const int64_t* m, int64_t tid, int64_t bdim)
{
    const int64_t selfDim = m[BM_SELF_DIM];
    for (int64_t j = tid; j < selfDim; j += bdim) {
        if constexpr (VAL_TYPE == SR_VAL_FP64) {
            uint64_t sv = LoadF64Bits(selfPtr, b.selfBase + j * m[BM_S_DIM]);
            uint64_t yv = LoadF64Bits(outPtr, b.outBase + j * m[BM_O_DIM]);
            ubCount[j] = F64BitsEqual(sv, yv) ? 1U : 0U;
        } else {
            float sv = LoadFloatAsF32<VAL_TYPE>(selfPtr, b.selfBase + j * m[BM_S_DIM]);
            float yv = LoadFloatAsF32<VAL_TYPE>(outPtr, b.outBase + j * m[BM_O_DIM]);
            ubOut[j] = yv;
            ubDist[j] = LoadFloatAsF32<VAL_TYPE>(gradOutPtr, b.gOutBase + j * m[BM_GO_DIM]);
            ubCount[j] = (sv == yv) ? 1U : 0U;
        }
    }
    if (m[BM_INC_SELF] == 0 && m[BM_NEED_GS] != 0) {
        int64_t hitWords = (selfDim + 31LL) / 32LL;
        for (int64_t w = tid; w < hitWords; w += bdim) {
            ubHit[w] = 0U;
        }
    }
}

template <int32_t VAL_TYPE, typename IdxT>
__simt_callee__ inline void BwdUbAccumSlice(__ubuf__ uint32_t* ubCount, __ubuf__ uint32_t* ubHit,
                                            __ubuf__ const float* ubOut, __gm__ const uint8_t* idxPtr,
                                            __gm__ const uint8_t* srcPtr, __gm__ const uint8_t* outPtr,
                                            const BwdSliceBases& b, __ubuf__ const int64_t* m, int64_t tid,
                                            int64_t bdim)
{
    const int64_t selfDim = m[BM_SELF_DIM];
    const int64_t idxDim = m[BM_IDX_DIM];
    const bool trackHit = (m[BM_INC_SELF] == 0 && m[BM_NEED_GS] != 0);
    uint32_t localCnt0 = 0U;
    uint32_t localHit0 = 0U;
    for (int64_t i = tid; i < idxDim; i += bdim) {
        int64_t dst = ReadIdx<IdxT>(idxPtr, b.idxBase + i * m[BM_I_DIM]);
        if (dst < 0 || dst >= selfDim) {
            continue;
        }
        bool eq = false;
        if constexpr (VAL_TYPE == SR_VAL_FP64) {
            eq = F64BitsEqual(LoadF64Bits(srcPtr, b.srcBase + i * m[BM_X_DIM]),
                              LoadF64Bits(outPtr, b.outBase + dst * m[BM_O_DIM]));
        } else {
            eq = (LoadFloatAsF32<VAL_TYPE>(srcPtr, b.srcBase + i * m[BM_X_DIM]) == ubOut[dst]);
        }
        if (dst == 0) {
            localHit0 = 1U;
            localCnt0 += eq ? 1U : 0U;
            continue;
        }
        if (trackHit) {
            UbAtomicSetHit(ubHit, static_cast<int64_t>(static_cast<uint32_t>(dst) >> 5U),
                           1U << (static_cast<uint32_t>(dst) & 31U));
        }
        if (eq) {
            (void)asc_atomic_add(&ubCount[dst], 1U);
        }
    }
    if (localHit0 != 0U && trackHit) {
        UbAtomicSetHit(ubHit, 0, 1U);
    }
    if (localCnt0 != 0U) {
        (void)asc_atomic_add(&ubCount[0], localCnt0);
    }
}

template <typename IdxT>
__simt_callee__ inline void BwdUbEmitFp64Slice(__ubuf__ const uint32_t* ubCount, __ubuf__ const uint32_t* ubHit,
                                               __gm__ const uint8_t* gradOutPtr, __gm__ const uint8_t* selfPtr,
                                               __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr,
                                               __gm__ const uint8_t* outPtr, __gm__ uint8_t* gradSelfPtr,
                                               __gm__ uint8_t* gradSrcPtr, const BwdSliceBases& b,
                                               __ubuf__ const int64_t* m, int64_t tid, int64_t bdim)
{
    const int64_t selfDim = m[BM_SELF_DIM];
    if (m[BM_NEED_GS] != 0) {
        for (int64_t j = tid; j < selfDim; j += bdim) {
            uint64_t res = 0ULL;
            if (!IsUbMaskedOut(m[BM_INC_SELF], ubHit, j)) {
                bool eq = F64BitsEqual(LoadF64Bits(selfPtr, b.selfBase + j * m[BM_S_DIM]),
                                       LoadF64Bits(outPtr, b.outBase + j * m[BM_O_DIM]));
                res = ScaleMaskF64Grad(LoadF64Bits(gradOutPtr, b.gOutBase + j * m[BM_GO_DIM]), ubCount[j], eq);
            }
            StoreF64Bits(gradSelfPtr, b.gSelfBase + j * m[BM_GS_DIM], res);
        }
    }
    if (m[BM_NEED_GX] == 0) {
        return;
    }
    for (int64_t i = tid; i < m[BM_IDX_DIM]; i += bdim) {
        int64_t dst = ReadIdx<IdxT>(idxPtr, b.idxBase + i * m[BM_I_DIM]);
        uint64_t res = 0ULL;
        if (dst >= 0 && dst < selfDim) {
            bool eq = F64BitsEqual(LoadF64Bits(srcPtr, b.srcBase + i * m[BM_X_DIM]),
                                   LoadF64Bits(outPtr, b.outBase + dst * m[BM_O_DIM]));
            res = ScaleMaskF64Grad(LoadF64Bits(gradOutPtr, b.gOutBase + dst * m[BM_GO_DIM]), ubCount[dst], eq);
        }
        StoreF64Bits(gradSrcPtr, b.gSrcBase + i * m[BM_GX_DIM], res);
    }
}

template <int32_t VAL_TYPE, typename IdxT>
__simt_callee__ inline void BwdUbEmitF32Slice(__ubuf__ const uint32_t* ubCount, __ubuf__ const uint32_t* ubHit,
                                              __ubuf__ const float* ubOut, __ubuf__ float* ubDist,
                                              __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* idxPtr,
                                              __gm__ const uint8_t* srcPtr, __gm__ uint8_t* gradSelfPtr,
                                              __gm__ uint8_t* gradSrcPtr, const BwdSliceBases& b,
                                              __ubuf__ const int64_t* m, int64_t tid, int64_t bdim)
{
    const int64_t selfDim = m[BM_SELF_DIM];
    for (int64_t j = tid; j < selfDim; j += bdim) {
        uint32_t cnt = ubCount[j];
        float dist = (cnt > 0U) ? (ubDist[j] / static_cast<float>(cnt)) : U32ToFloat(0x7FC00000U);
        ubDist[j] = dist;
        if (m[BM_NEED_GS] == 0) {
            continue;
        }
        float res = 0.0f;
        if (!IsUbMaskedOut(m[BM_INC_SELF], ubHit, j)) {
            bool eq = (LoadFloatAsF32<VAL_TYPE>(selfPtr, b.selfBase + j * m[BM_S_DIM]) == ubOut[j]);
            res = ScaleMaskF32Grad(dist, cnt, eq);
        }
        StoreFloatFromF32<VAL_TYPE>(gradSelfPtr, b.gSelfBase + j * m[BM_GS_DIM], res);
    }
    asc_syncthreads();
    if (m[BM_NEED_GX] == 0) {
        return;
    }
    for (int64_t i = tid; i < m[BM_IDX_DIM]; i += bdim) {
        int64_t dst = ReadIdx<IdxT>(idxPtr, b.idxBase + i * m[BM_I_DIM]);
        float res = 0.0f;
        if (dst >= 0 && dst < selfDim) {
            bool eq = (LoadFloatAsF32<VAL_TYPE>(srcPtr, b.srcBase + i * m[BM_X_DIM]) == ubOut[dst]);
            res = ScaleMaskF32Grad(ubDist[dst], ubCount[dst], eq);
        }
        StoreFloatFromF32<VAL_TYPE>(gradSrcPtr, b.gSrcBase + i * m[BM_GX_DIM], res);
    }
}

// Single-launch UB-privatized 3D backward kernel (exact PyTorch 2.10 tie-breaking!)
template <int32_t VAL_TYPE, typename IdxT>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void BwdUb3DSimt(
    __gm__ const uint8_t* gradOutPtr, __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* idxPtr,
    __gm__ const uint8_t* srcPtr, __gm__ const uint8_t* outPtr, __gm__ uint8_t* gradSelfPtr, __gm__ uint8_t* gradSrcPtr,
    __ubuf__ const int64_t* m)
{
    __ubuf__ uint32_t ubCount[kScatterReduceUbMaxSelfDim];
    __ubuf__ uint32_t ubHit[kScatterReduceUbHitWords];
    __ubuf__ float ubOut[VAL_TYPE == SR_VAL_FP64 ? 1U : kScatterReduceUbMaxSelfDim];
    __ubuf__ float ubDist[VAL_TYPE == SR_VAL_FP64 ? 1U : kScatterReduceUbMaxSelfDim];

    if (m[BM_INNER] <= 0) {
        return;
    }
    const int64_t numSlices = m[BM_OUTER] * m[BM_INNER];
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t bdim = static_cast<int64_t>(blockDim.x);

    for (int64_t slice = static_cast<int64_t>(blockIdx.x); slice < numSlices;
         slice += static_cast<int64_t>(gridDim.x)) {
        BwdSliceBases b = ComputeBwdSliceBases(slice, m);
        BwdUbInitSlice<VAL_TYPE>(ubCount, ubHit, ubOut, ubDist, gradOutPtr, selfPtr, outPtr, b, m, tid, bdim);
        asc_syncthreads();
        BwdUbAccumSlice<VAL_TYPE, IdxT>(ubCount, ubHit, ubOut, idxPtr, srcPtr, outPtr, b, m, tid, bdim);
        asc_syncthreads();
        if constexpr (VAL_TYPE == SR_VAL_FP64) {
            BwdUbEmitFp64Slice<IdxT>(ubCount, ubHit, gradOutPtr, selfPtr, idxPtr, srcPtr, outPtr, gradSelfPtr,
                                     gradSrcPtr, b, m, tid, bdim);
        } else {
            BwdUbEmitF32Slice<VAL_TYPE, IdxT>(ubCount, ubHit, ubOut, ubDist, selfPtr, idxPtr, srcPtr, gradSelfPtr,
                                              gradSrcPtr, b, m, tid, bdim);
        }
        asc_syncthreads();
    }
}

// General GM Backward (supports large selfDim > 8192 and general N-D strided tensors)
template <int32_t VAL_TYPE>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void BwdGmInitSimt(
    __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* outPtr, __gm__ uint32_t* countPtr, __gm__ uint32_t* hitPtr,
    __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    int64_t selfNumel = m[BM_SELF_NUMEL];
    int64_t pathMode = m[BM_PATH_MODE];
    int32_t ndim = static_cast<int32_t>(m[BM_NDIM]);

    for (int64_t linear = tid; linear < selfNumel; linear += stride) {
        int64_t sOff = 0;
        int64_t yOff = 0;
        if (pathMode == 2) {
            int64_t innerSize = m[BM_INNER];
            int64_t dimInner = m[BM_SELF_DIM] * innerSize;
            int64_t o = (dimInner > 0) ? (linear / dimInner) : 0;
            int64_t rem = linear - o * dimInner;
            int64_t j = (innerSize > 0) ? (rem / innerSize) : 0;
            int64_t c = rem - j * innerSize;
            sOff = o * m[BM_S_OUTER] + j * m[BM_S_DIM] + c * m[BM_S_INNER];
            yOff = o * m[BM_O_OUTER] + j * m[BM_O_DIM] + c * m[BM_O_INNER];
        } else {
            int64_t tmp = linear;
            for (int32_t d = ndim - 1; d >= 0; --d) {
                int64_t sz = m[BM_SELF_SHAPE + d];
                int64_t coord = (sz > 1) ? (tmp % sz) : 0;
                tmp = (sz > 1) ? (tmp / sz) : tmp;
                sOff += coord * m[BM_S_STRIDE + d];
                yOff += coord * m[BM_O_STRIDE + d];
            }
        }
        bool eq = false;
        if constexpr (VAL_TYPE == SR_VAL_FP64) {
            eq = F64BitsEqual(LoadF64Bits(selfPtr, sOff), LoadF64Bits(outPtr, yOff));
        } else {
            eq = (LoadFloatAsF32<VAL_TYPE>(selfPtr, sOff) == LoadFloatAsF32<VAL_TYPE>(outPtr, yOff));
        }
        countPtr[linear] = eq ? 1U : 0U;
    }

    if (m[BM_INC_SELF] == 0 && m[BM_NEED_GS] != 0 && hitPtr != nullptr) {
        int64_t hitWords = (selfNumel + 31LL) / 32LL;
        for (int64_t w = tid; w < hitWords; w += stride) {
            hitPtr[w] = 0U;
        }
    }
}

struct BwdIdxDecoded {
    int64_t srcOff;
    int64_t gSrcOff;
    int64_t outOff;
    int64_t gOutOff;
    int64_t selfLinear;
    int64_t dstIdx;
    int64_t hotKey;
};

template <typename IdxT>
__simt_callee__ inline BwdIdxDecoded DecodeBwdIdx3D(int64_t linear, __gm__ const uint8_t* idxPtr,
                                                    __ubuf__ const int64_t* m, int64_t hotSlots)
{
    BwdIdxDecoded r{};
    r.hotKey = -1;
    int64_t innerSize = m[BM_INNER];
    int64_t dimInner = m[BM_IDX_DIM] * innerSize;
    int64_t o = (dimInner > 0) ? (linear / dimInner) : 0;
    int64_t rem = linear - o * dimInner;
    int64_t i = (innerSize > 0) ? (rem / innerSize) : 0;
    int64_t c = rem - i * innerSize;
    int64_t idxOff = o * m[BM_I_OUTER] + i * m[BM_I_DIM] + c * m[BM_I_INNER];
    r.srcOff = o * m[BM_X_OUTER] + i * m[BM_X_DIM] + c * m[BM_X_INNER];
    r.gSrcOff = o * m[BM_GX_OUTER] + i * m[BM_GX_DIM] + c * m[BM_GX_INNER];
    r.dstIdx = ReadIdx<IdxT>(idxPtr, idxOff);
    r.outOff = o * m[BM_O_OUTER] + r.dstIdx * m[BM_O_DIM] + c * m[BM_O_INNER];
    r.gOutOff = o * m[BM_GO_OUTER] + r.dstIdx * m[BM_GO_DIM] + c * m[BM_GO_INNER];
    r.selfLinear = (o * m[BM_SELF_DIM] + r.dstIdx) * innerSize + c;
    if (hotSlots > 0 && r.dstIdx == 0) {
        r.hotKey = o * innerSize + c;
    }
    return r;
}

template <typename IdxT>
__simt_callee__ inline BwdIdxDecoded DecodeBwdIdxND(int64_t linear, __gm__ const uint8_t* idxPtr,
                                                    __ubuf__ const int64_t* m)
{
    BwdIdxDecoded r{};
    r.hotKey = -1;
    int32_t ndim = static_cast<int32_t>(m[BM_NDIM]);
    int32_t dim = static_cast<int32_t>(m[BM_DIM]);
    int64_t tmp = linear;
    int64_t idxOff = 0;
    int64_t selfProd = 1;
    int64_t dimProd = 1;
    int64_t outBase = 0;
    int64_t gOutBase = 0;
    int64_t linBase = 0;
    for (int32_t d = ndim - 1; d >= 0; --d) {
        int64_t sz = m[BM_IDX_SHAPE + d];
        int64_t coord = (sz > 1) ? (tmp % sz) : 0;
        tmp = (sz > 1) ? (tmp / sz) : tmp;
        idxOff += coord * m[BM_I_STRIDE + d];
        r.srcOff += coord * m[BM_X_STRIDE + d];
        r.gSrcOff += coord * m[BM_GX_STRIDE + d];
        if (d == dim) {
            dimProd = selfProd;
        } else {
            outBase += coord * m[BM_O_STRIDE + d];
            gOutBase += coord * m[BM_GO_STRIDE + d];
            linBase += coord * selfProd;
        }
        selfProd *= m[BM_SELF_SHAPE + d];
    }
    r.dstIdx = ReadIdx<IdxT>(idxPtr, idxOff);
    r.outOff = outBase + r.dstIdx * m[BM_O_STRIDE + dim];
    r.gOutOff = gOutBase + r.dstIdx * m[BM_GO_STRIDE + dim];
    r.selfLinear = linBase + r.dstIdx * dimProd;
    return r;
}

template <typename IdxT>
__simt_callee__ inline BwdIdxDecoded DecodeBwdIdxEntry(int64_t linear, __gm__ const uint8_t* idxPtr,
                                                       __ubuf__ const int64_t* m, int64_t hotSlots)
{
    if (m[BM_PATH_MODE] == 2) {
        return DecodeBwdIdx3D<IdxT>(linear, idxPtr, m, hotSlots);
    }
    return DecodeBwdIdxND<IdxT>(linear, idxPtr, m);
}

template <int32_t VAL_TYPE>
__simt_callee__ inline bool ValuesEqualGm(__gm__ const uint8_t* aPtr, int64_t aOff, __gm__ const uint8_t* bPtr,
                                          int64_t bOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP64) {
        return F64BitsEqual(LoadF64Bits(aPtr, aOff), LoadF64Bits(bPtr, bOff));
    } else {
        return LoadFloatAsF32<VAL_TYPE>(aPtr, aOff) == LoadFloatAsF32<VAL_TYPE>(bPtr, bOff);
    }
}

__simt_callee__ inline void GmAtomicSetHit(__gm__ uint32_t* hitPtr, int64_t linear)
{
    int64_t wIdx = linear >> 5LL;
    uint32_t bMask = 1U << static_cast<uint32_t>(linear & 31LL);
    if ((hitPtr[wIdx] & bMask) == 0U) {
        (void)asc_atomic_or(&hitPtr[wIdx], bMask);
    }
}

__simt_callee__ inline void FlushBwdHot0Slots(__ubuf__ const uint32_t* ubHot0, __gm__ uint32_t* countPtr,
                                              int64_t hotSlots, int64_t innerSize, int64_t selfDim)
{
    if (innerSize <= 0) {
        return;
    }
    for (int64_t k = static_cast<int64_t>(threadIdx.x); k < hotSlots; k += static_cast<int64_t>(blockDim.x)) {
        uint32_t acc = ubHot0[k];
        if (acc != 0U) {
            int64_t o = k / innerSize;
            int64_t c = k - o * innerSize;
            (void)asc_atomic_add(&countPtr[(o * selfDim) * innerSize + c], acc);
        }
    }
}

template <int32_t VAL_TYPE, typename IdxT>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void BwdGmAccumSimt(
    __gm__ const uint8_t* idxPtr, __gm__ const uint8_t* srcPtr, __gm__ const uint8_t* outPtr, __gm__ uint32_t* countPtr,
    __gm__ uint32_t* hitPtr, __ubuf__ const int64_t* m)
{
    __ubuf__ uint32_t ubHot0[kScatterReduceBwdHotSlots];
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                        static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    const int64_t dimLimit = (m[BM_PATH_MODE] == 2) ? m[BM_SELF_DIM] : m[BM_SELF_SHAPE + m[BM_DIM]];
    const int64_t innerSize = m[BM_INNER];
    const int64_t hotSlots = (m[BM_PATH_MODE] == 2 && m[BM_OUTER] > 0 && innerSize > 0 &&
                              m[BM_OUTER] * innerSize <= static_cast<int64_t>(kScatterReduceBwdHotSlots)) ?
                                 (m[BM_OUTER] * innerSize) :
                                 0LL;
    if (hotSlots > 0) {
        for (int64_t k = static_cast<int64_t>(threadIdx.x); k < hotSlots; k += static_cast<int64_t>(blockDim.x)) {
            ubHot0[k] = 0U;
        }
        asc_syncthreads();
    }
    const bool trackHit = (m[BM_INC_SELF] == 0 && m[BM_NEED_GS] != 0 && hitPtr != nullptr);
    for (int64_t linear = tid; linear < m[BM_IDX_NUMEL]; linear += stride) {
        BwdIdxDecoded dec = DecodeBwdIdxEntry<IdxT>(linear, idxPtr, m, hotSlots);
        if (dec.dstIdx < 0 || dec.dstIdx >= dimLimit) {
            continue;
        }
        if (trackHit) {
            GmAtomicSetHit(hitPtr, dec.selfLinear);
        }
        if (!ValuesEqualGm<VAL_TYPE>(srcPtr, dec.srcOff, outPtr, dec.outOff)) {
            continue;
        }
        if (dec.hotKey >= 0) {
            (void)asc_atomic_add(&ubHot0[dec.hotKey], 1U);
        } else {
            (void)asc_atomic_add(&countPtr[dec.selfLinear], 1U);
        }
    }
    if (hotSlots > 0) {
        asc_syncthreads();
        FlushBwdHot0Slots(ubHot0, countPtr, hotSlots, innerSize, m[BM_SELF_DIM]);
    }
}

__simt_callee__ inline void DecodeBwdSelfOffsets(int64_t linear, __ubuf__ const int64_t* m, int64_t& sOff,
                                                 int64_t& yOff, int64_t& gOutOff, int64_t& gSelfOff)
{
    sOff = 0;
    yOff = 0;
    gOutOff = 0;
    gSelfOff = 0;
    if (m[BM_PATH_MODE] == 2) {
        int64_t innerSize = m[BM_INNER];
        int64_t dimInner = m[BM_SELF_DIM] * innerSize;
        int64_t o = (dimInner > 0) ? (linear / dimInner) : 0;
        int64_t rem = linear - o * dimInner;
        int64_t j = (innerSize > 0) ? (rem / innerSize) : 0;
        int64_t c = rem - j * innerSize;
        sOff = o * m[BM_S_OUTER] + j * m[BM_S_DIM] + c * m[BM_S_INNER];
        yOff = o * m[BM_O_OUTER] + j * m[BM_O_DIM] + c * m[BM_O_INNER];
        gOutOff = o * m[BM_GO_OUTER] + j * m[BM_GO_DIM] + c * m[BM_GO_INNER];
        gSelfOff = o * m[BM_GS_OUTER] + j * m[BM_GS_DIM] + c * m[BM_GS_INNER];
        return;
    }
    int32_t ndim = static_cast<int32_t>(m[BM_NDIM]);
    int64_t tmp = linear;
    for (int32_t d = ndim - 1; d >= 0; --d) {
        int64_t sz = m[BM_SELF_SHAPE + d];
        int64_t coord = (sz > 1) ? (tmp % sz) : 0;
        tmp = (sz > 1) ? (tmp / sz) : tmp;
        sOff += coord * m[BM_S_STRIDE + d];
        yOff += coord * m[BM_O_STRIDE + d];
        gOutOff += coord * m[BM_GO_STRIDE + d];
        gSelfOff += coord * m[BM_GS_STRIDE + d];
    }
}

template <int32_t VAL_TYPE>
__simt_callee__ inline void EmitDividedGradGm(__gm__ const uint8_t* gradOutPtr, int64_t gOutOff, uint32_t cnt,
                                              bool maskedOut, bool matched, __gm__ uint8_t* dstPtr, int64_t dstOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP64) {
        uint64_t res = maskedOut ? 0ULL : ScaleMaskF64Grad(LoadF64Bits(gradOutPtr, gOutOff), cnt, matched);
        StoreF64Bits(dstPtr, dstOff, res);
    } else {
        float res = 0.0f;
        if (!maskedOut) {
            float dist = (cnt > 0U) ? (LoadFloatAsF32<VAL_TYPE>(gradOutPtr, gOutOff) / static_cast<float>(cnt)) :
                                      U32ToFloat(0x7FC00000U);
            res = ScaleMaskF32Grad(dist, cnt, matched);
        }
        StoreFloatFromF32<VAL_TYPE>(dstPtr, dstOff, res);
    }
}

template <int32_t VAL_TYPE>
__simt_callee__ inline void BwdGmWriteSelfLoop(__gm__ const uint8_t* gradOutPtr, __gm__ const uint8_t* selfPtr,
                                               __gm__ const uint8_t* outPtr, __gm__ const uint32_t* countPtr,
                                               __gm__ const uint32_t* hitPtr, __gm__ uint8_t* gradSelfPtr,
                                               __ubuf__ const int64_t* m, int64_t tid, int64_t stride)
{
    const bool checkHit = (m[BM_INC_SELF] == 0 && hitPtr != nullptr);
    for (int64_t linear = tid; linear < m[BM_SELF_NUMEL]; linear += stride) {
        int64_t sOff = 0;
        int64_t yOff = 0;
        int64_t gOutOff = 0;
        int64_t gSelfOff = 0;
        DecodeBwdSelfOffsets(linear, m, sOff, yOff, gOutOff, gSelfOff);
        bool maskedOut = checkHit && (((hitPtr[linear >> 5LL] >> static_cast<uint32_t>(linear & 31LL)) & 1U) != 0U);
        bool matched = !maskedOut && ValuesEqualGm<VAL_TYPE>(selfPtr, sOff, outPtr, yOff);
        uint32_t cnt = (countPtr != nullptr) ? countPtr[linear] : (matched ? 1U : 0U);
        EmitDividedGradGm<VAL_TYPE>(gradOutPtr, gOutOff, cnt, maskedOut, matched, gradSelfPtr, gSelfOff);
    }
}

template <int32_t VAL_TYPE, typename IdxT>
__simt_callee__ inline void BwdGmWriteSrcLoop(__gm__ const uint8_t* gradOutPtr, __gm__ const uint8_t* idxPtr,
                                              __gm__ const uint8_t* srcPtr, __gm__ const uint8_t* outPtr,
                                              __gm__ const uint32_t* countPtr, __gm__ uint8_t* gradSrcPtr,
                                              __ubuf__ const int64_t* m, int64_t tid, int64_t stride)
{
    const int64_t dimLimit = (m[BM_PATH_MODE] == 2) ? m[BM_SELF_DIM] : m[BM_SELF_SHAPE + m[BM_DIM]];
    for (int64_t linear = tid; linear < m[BM_IDX_NUMEL]; linear += stride) {
        BwdIdxDecoded dec = DecodeBwdIdxEntry<IdxT>(linear, idxPtr, m, 0);
        bool inRange = (dec.dstIdx >= 0 && dec.dstIdx < dimLimit);
        uint32_t cnt = inRange ? countPtr[dec.selfLinear] : 0U;
        bool matched = inRange && ValuesEqualGm<VAL_TYPE>(srcPtr, dec.srcOff, outPtr, dec.outOff);
        EmitDividedGradGm<VAL_TYPE>(gradOutPtr, dec.gOutOff, cnt, !inRange, matched, gradSrcPtr, dec.gSrcOff);
    }
}

template <int32_t VAL_TYPE, typename IdxT>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceMaxThreads) inline void BwdGmWriteSimt(
    __gm__ const uint8_t* gradOutPtr, __gm__ const uint8_t* selfPtr, __gm__ const uint8_t* idxPtr,
    __gm__ const uint8_t* srcPtr, __gm__ const uint8_t* outPtr, __gm__ const uint32_t* countPtr,
    __gm__ const uint32_t* hitPtr, __gm__ uint8_t* gradSelfPtr, __gm__ uint8_t* gradSrcPtr, __ubuf__ const int64_t* m)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                  static_cast<int64_t>(threadIdx.x);
    int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    if (m[BM_NEED_GS] != 0) {
        BwdGmWriteSelfLoop<VAL_TYPE>(gradOutPtr, selfPtr, outPtr, countPtr, hitPtr, gradSelfPtr, m, tid, stride);
    }
    if (m[BM_NEED_GX] != 0) {
        BwdGmWriteSrcLoop<VAL_TYPE, IdxT>(gradOutPtr, idxPtr, srcPtr, outPtr, countPtr, gradSrcPtr, m, tid, stride);
    }
}

// ---- Dispatch helpers ----

template <int32_t VAL_TYPE, typename IdxT, bool IS_MAX>
__aicore__ inline void DispatchFwdImpl(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                       const ScatterReduceTilingData& t, __ubuf__ const int64_t* ubMeta)
{
    const dim3 bdim{t.threadsPerBlock ? t.threadsPerBlock : kScatterReduceMaxThreads};
    if (t.pathMode == SR_PATH_UB_2D_COALESCED) {
        if constexpr (VAL_TYPE != SR_VAL_FP64 && VAL_TYPE != SR_VAL_INT64) {
            asc_vf_call<ScatterReduceUb2DSimt<VAL_TYPE, IdxT, IS_MAX>>(
                bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr,
                (__gm__ uint8_t*)outPtr, ubMeta);
        }
    } else if (t.pathMode == SR_PATH_UB_3D) {
        if constexpr (VAL_TYPE != SR_VAL_FP64 && VAL_TYPE != SR_VAL_INT64) {
            asc_vf_call<ScatterReduceUb3DSimt<VAL_TYPE, IdxT, IS_MAX>>(
                bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr,
                (__gm__ uint8_t*)outPtr, ubMeta);
        }
    } else if (t.pathMode == SR_PATH_GM_3D) {
        asc_vf_call<ScatterReduceGm3DSimt<VAL_TYPE, IdxT, IS_MAX>>(
            bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr, (__gm__ uint8_t*)outPtr, ubMeta);
    } else {
        asc_vf_call<ScatterReduceGmNDSimt<VAL_TYPE, IdxT, IS_MAX>>(
            bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr, (__gm__ uint8_t*)outPtr, ubMeta);
    }
}

template <typename IdxT, bool IS_MAX>
__aicore__ inline void DispatchFwdByValType(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                            const ScatterReduceTilingData& t, __ubuf__ const int64_t* ubMeta)
{
    switch (t.valType) {
        case SR_VAL_FP32:
            DispatchFwdImpl<SR_VAL_FP32, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_BF16:
            DispatchFwdImpl<SR_VAL_BF16, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_FP16:
            DispatchFwdImpl<SR_VAL_FP16, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_FP64:
            DispatchFwdImpl<SR_VAL_FP64, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_INT8:
            DispatchFwdImpl<SR_VAL_INT8, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_UINT8:
            DispatchFwdImpl<SR_VAL_UINT8, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_INT16:
            DispatchFwdImpl<SR_VAL_INT16, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_INT32:
            DispatchFwdImpl<SR_VAL_INT32, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        case SR_VAL_INT64:
            DispatchFwdImpl<SR_VAL_INT64, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
        default:
            DispatchFwdImpl<SR_VAL_BOOL, IdxT, IS_MAX>(selfPtr, idxPtr, srcPtr, outPtr, t, ubMeta);
            break;
    }
}

template <typename IdxT, bool IS_MAX>
__aicore__ inline void DispatchResetHitByValType(GM_ADDR idxPtr, GM_ADDR outPtr, const ScatterReduceTilingData& t,
                                                 __ubuf__ const int64_t* ubMeta)
{
    const dim3 bdim{t.threadsPerBlock ? t.threadsPerBlock : kScatterReduceMaxThreads};
    const bool is3d = (t.pathMode == SR_PATH_GM_3D);
#define DISPATCH_RH(VT)                                                                                             \
    if (is3d) {                                                                                                     \
        asc_vf_call<ResetHit3DSimt<VT, IdxT, IS_MAX>>(bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ uint8_t*)outPtr, \
                                                      ubMeta);                                                      \
    } else {                                                                                                        \
        asc_vf_call<ResetHitNDSimt<VT, IdxT, IS_MAX>>(bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ uint8_t*)outPtr, \
                                                      ubMeta);                                                      \
    }
    switch (t.valType) {
        case SR_VAL_FP32:
            DISPATCH_RH(SR_VAL_FP32);
            break;
        case SR_VAL_BF16:
            DISPATCH_RH(SR_VAL_BF16);
            break;
        case SR_VAL_FP16:
            DISPATCH_RH(SR_VAL_FP16);
            break;
        case SR_VAL_FP64:
            DISPATCH_RH(SR_VAL_FP64);
            break;
        case SR_VAL_INT8:
            DISPATCH_RH(SR_VAL_INT8);
            break;
        case SR_VAL_UINT8:
            DISPATCH_RH(SR_VAL_UINT8);
            break;
        case SR_VAL_INT16:
            DISPATCH_RH(SR_VAL_INT16);
            break;
        case SR_VAL_INT32:
            DISPATCH_RH(SR_VAL_INT32);
            break;
        case SR_VAL_INT64:
            DISPATCH_RH(SR_VAL_INT64);
            break;
        default:
            DISPATCH_RH(SR_VAL_BOOL);
            break;
    }
#undef DISPATCH_RH
}

template <typename IdxT>
__aicore__ inline void DispatchBwdUb(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                     GM_ADDR outPtr, GM_ADDR gradSelfPtr, GM_ADDR gradSrcPtr,
                                     const ScatterReduceBwdTilingData& t, __ubuf__ const int64_t* ubMeta)
{
    const dim3 bdim{t.threadsPerBlock ? t.threadsPerBlock : kScatterReduceMaxThreads};
#define DISPATCH_BWD_UB(VT)                                                                                         \
    asc_vf_call<BwdUb3DSimt<VT, IdxT>>(bdim, (__gm__ const uint8_t*)gradOutPtr, (__gm__ const uint8_t*)selfPtr,     \
                                       (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr,                \
                                       (__gm__ const uint8_t*)outPtr, (__gm__ uint8_t*)gradSelfPtr,                 \
                                       (__gm__ uint8_t*)gradSrcPtr, ubMeta)
    switch (t.valType) {
        case SR_VAL_FP32:
            DISPATCH_BWD_UB(SR_VAL_FP32);
            break;
        case SR_VAL_BF16:
            DISPATCH_BWD_UB(SR_VAL_BF16);
            break;
        case SR_VAL_FP16:
            DISPATCH_BWD_UB(SR_VAL_FP16);
            break;
        default:
            DISPATCH_BWD_UB(SR_VAL_FP64);
            break;
    }
#undef DISPATCH_BWD_UB
}

} // namespace

extern "C" __global__ __aicore__ void scatter_reduce_copy_kernel(GM_ADDR selfPtr, GM_ADDR outPtr,
                                                                 const ScatterReduceTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[FM_TOTAL_I64];
    PackFwdMetaToUb(ubMeta, tiling);
    const dim3 bdim{tiling.threadsPerBlock ? tiling.threadsPerBlock : kScatterReduceMaxThreads};
    const bool is3d = (tiling.pathMode == SR_PATH_COPY_ONLY_3D || tiling.pathMode == SR_PATH_GM_3D);
#define DISPATCH_CP(VT)                                                                                     \
    if (is3d) {                                                                                             \
        asc_vf_call<Copy3DSimt<VT>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ uint8_t*)outPtr, ubMeta); \
    } else {                                                                                                \
        asc_vf_call<CopyNDSimt<VT>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ uint8_t*)outPtr, ubMeta); \
    }
    switch (tiling.valType) {
        case SR_VAL_FP64:
        case SR_VAL_INT64:
            DISPATCH_CP(SR_VAL_INT64);
            break;
        case SR_VAL_FP32:
        case SR_VAL_INT32:
            DISPATCH_CP(SR_VAL_FP32);
            break;
        case SR_VAL_BF16:
        case SR_VAL_FP16:
        case SR_VAL_INT16:
            DISPATCH_CP(SR_VAL_BF16);
            break;
        default:
            DISPATCH_CP(SR_VAL_UINT8);
            break;
    }
#undef DISPATCH_CP
}

extern "C" __global__ __aicore__ void scatter_reduce_reset_hit_kernel(GM_ADDR idxPtr, GM_ADDR outPtr,
                                                                      const ScatterReduceTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[FM_TOTAL_I64];
    PackFwdMetaToUb(ubMeta, tiling);
    if (tiling.reduceOp == SCATTER_REDUCE_AMAX) {
        if (tiling.idxType == SR_IDX_I64) {
            DispatchResetHitByValType<int64_t, true>(idxPtr, outPtr, tiling, ubMeta);
        } else {
            DispatchResetHitByValType<int32_t, true>(idxPtr, outPtr, tiling, ubMeta);
        }
    } else {
        if (tiling.idxType == SR_IDX_I64) {
            DispatchResetHitByValType<int64_t, false>(idxPtr, outPtr, tiling, ubMeta);
        } else {
            DispatchResetHitByValType<int32_t, false>(idxPtr, outPtr, tiling, ubMeta);
        }
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_fwd_kernel(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                                                GM_ADDR outPtr, const ScatterReduceTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[FM_TOTAL_I64];
    PackFwdMetaToUb(ubMeta, tiling);
    if (tiling.reduceOp == SCATTER_REDUCE_AMAX) {
        if (tiling.idxType == SR_IDX_I64) {
            DispatchFwdByValType<int64_t, true>(selfPtr, idxPtr, srcPtr, outPtr, tiling, ubMeta);
        } else {
            DispatchFwdByValType<int32_t, true>(selfPtr, idxPtr, srcPtr, outPtr, tiling, ubMeta);
        }
    } else {
        if (tiling.idxType == SR_IDX_I64) {
            DispatchFwdByValType<int64_t, false>(selfPtr, idxPtr, srcPtr, outPtr, tiling, ubMeta);
        } else {
            DispatchFwdByValType<int32_t, false>(selfPtr, idxPtr, srcPtr, outPtr, tiling, ubMeta);
        }
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_bwd_ub_kernel(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr,
                                                                   GM_ADDR srcPtr, GM_ADDR outPtr, GM_ADDR gradSelfPtr,
                                                                   GM_ADDR gradSrcPtr,
                                                                   const ScatterReduceBwdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[BM_TOTAL_I64];
    PackBwdMetaToUb(ubMeta, tiling);
    if (tiling.idxType == SR_IDX_I64) {
        DispatchBwdUb<int64_t>(gradOutPtr, selfPtr, idxPtr, srcPtr, outPtr, gradSelfPtr, gradSrcPtr, tiling, ubMeta);
    } else {
        DispatchBwdUb<int32_t>(gradOutPtr, selfPtr, idxPtr, srcPtr, outPtr, gradSelfPtr, gradSrcPtr, tiling, ubMeta);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_bwd_gm_init_kernel(GM_ADDR selfPtr, GM_ADDR outPtr,
                                                                        GM_ADDR countPtr, GM_ADDR hitPtr,
                                                                        const ScatterReduceBwdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[BM_TOTAL_I64];
    PackBwdMetaToUb(ubMeta, tiling);
    const dim3 bdim{tiling.threadsPerBlock ? tiling.threadsPerBlock : kScatterReduceMaxThreads};
    switch (tiling.valType) {
        case SR_VAL_FP32:
            asc_vf_call<BwdGmInitSimt<SR_VAL_FP32>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)outPtr,
                                                    (__gm__ uint32_t*)countPtr, (__gm__ uint32_t*)hitPtr, ubMeta);
            break;
        case SR_VAL_BF16:
            asc_vf_call<BwdGmInitSimt<SR_VAL_BF16>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)outPtr,
                                                    (__gm__ uint32_t*)countPtr, (__gm__ uint32_t*)hitPtr, ubMeta);
            break;
        case SR_VAL_FP16:
            asc_vf_call<BwdGmInitSimt<SR_VAL_FP16>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)outPtr,
                                                    (__gm__ uint32_t*)countPtr, (__gm__ uint32_t*)hitPtr, ubMeta);
            break;
        default:
            asc_vf_call<BwdGmInitSimt<SR_VAL_FP64>>(bdim, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)outPtr,
                                                    (__gm__ uint32_t*)countPtr, (__gm__ uint32_t*)hitPtr, ubMeta);
            break;
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_bwd_gm_accum_kernel(GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                                                         GM_ADDR countPtr, GM_ADDR hitPtr,
                                                                         const ScatterReduceBwdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[BM_TOTAL_I64];
    PackBwdMetaToUb(ubMeta, tiling);
    const dim3 bdim{tiling.threadsPerBlock ? tiling.threadsPerBlock : kScatterReduceMaxThreads};
#define DISPATCH_BWD_ACC(VT)                                                                                         \
    if (tiling.idxType == SR_IDX_I64) {                                                                              \
        asc_vf_call<BwdGmAccumSimt<VT, int64_t>>(bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr, \
                                                 (__gm__ const uint8_t*)outPtr, (__gm__ uint32_t*)countPtr,          \
                                                 (__gm__ uint32_t*)hitPtr, ubMeta);                                  \
    } else {                                                                                                         \
        asc_vf_call<BwdGmAccumSimt<VT, int32_t>>(bdim, (__gm__ const uint8_t*)idxPtr, (__gm__ const uint8_t*)srcPtr, \
                                                 (__gm__ const uint8_t*)outPtr, (__gm__ uint32_t*)countPtr,          \
                                                 (__gm__ uint32_t*)hitPtr, ubMeta);                                  \
    }
    switch (tiling.valType) {
        case SR_VAL_FP32:
            DISPATCH_BWD_ACC(SR_VAL_FP32);
            break;
        case SR_VAL_BF16:
            DISPATCH_BWD_ACC(SR_VAL_BF16);
            break;
        case SR_VAL_FP16:
            DISPATCH_BWD_ACC(SR_VAL_FP16);
            break;
        default:
            DISPATCH_BWD_ACC(SR_VAL_FP64);
            break;
    }
#undef DISPATCH_BWD_ACC
}

extern "C" __global__ __aicore__ void scatter_reduce_bwd_gm_write_kernel(GM_ADDR gradOutPtr, GM_ADDR selfPtr,
                                                                         GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                                                         GM_ADDR countPtr, GM_ADDR hitPtr,
                                                                         GM_ADDR gradSelfPtr, GM_ADDR gradSrcPtr,
                                                                         const ScatterReduceBwdTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int64_t ubMeta[BM_TOTAL_I64];
    PackBwdMetaToUb(ubMeta, tiling);
    const dim3 bdim{tiling.threadsPerBlock ? tiling.threadsPerBlock : kScatterReduceMaxThreads};
#define DISPATCH_BWD_WR(VT)                                                                                         \
    if (tiling.idxType == SR_IDX_I64) {                                                                             \
        asc_vf_call<BwdGmWriteSimt<VT, int64_t>>(                                                                   \
            bdim, (__gm__ const uint8_t*)gradOutPtr, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)idxPtr, \
            (__gm__ const uint8_t*)srcPtr, (__gm__ const uint8_t*)outPtr, (__gm__ const uint32_t*)countPtr,         \
            (__gm__ const uint32_t*)hitPtr, (__gm__ uint8_t*)gradSelfPtr, (__gm__ uint8_t*)gradSrcPtr, ubMeta);     \
    } else {                                                                                                        \
        asc_vf_call<BwdGmWriteSimt<VT, int32_t>>(                                                                   \
            bdim, (__gm__ const uint8_t*)gradOutPtr, (__gm__ const uint8_t*)selfPtr, (__gm__ const uint8_t*)idxPtr, \
            (__gm__ const uint8_t*)srcPtr, (__gm__ const uint8_t*)outPtr, (__gm__ const uint32_t*)countPtr,         \
            (__gm__ const uint32_t*)hitPtr, (__gm__ uint8_t*)gradSelfPtr, (__gm__ uint8_t*)gradSrcPtr, ubMeta);     \
    }
    switch (tiling.valType) {
        case SR_VAL_FP32:
            DISPATCH_BWD_WR(SR_VAL_FP32);
            break;
        case SR_VAL_BF16:
            DISPATCH_BWD_WR(SR_VAL_BF16);
            break;
        case SR_VAL_FP16:
            DISPATCH_BWD_WR(SR_VAL_FP16);
            break;
        default:
            DISPATCH_BWD_WR(SR_VAL_FP64);
            break;
    }
#undef DISPATCH_BWD_WR
}

extern "C" {

void scatter_reduce_copy_kernel_do(GM_ADDR selfPtr, GM_ADDR outPtr, const ScatterReduceTilingData& tiling, void* stream)
{
    scatter_reduce_copy_kernel<<<tiling.numBlocks, nullptr, stream>>>(selfPtr, outPtr, tiling);
}

void scatter_reduce_reset_hit_kernel_do(GM_ADDR idxPtr, GM_ADDR outPtr, const ScatterReduceTilingData& tiling,
                                        void* stream)
{
    scatter_reduce_reset_hit_kernel<<<tiling.numBlocks, nullptr, stream>>>(idxPtr, outPtr, tiling);
}

void scatter_reduce_fwd_kernel_do(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                  const ScatterReduceTilingData& tiling, void* stream)
{
    scatter_reduce_fwd_kernel<<<tiling.numBlocks, nullptr, stream>>>(selfPtr, idxPtr, srcPtr, outPtr, tiling);
}

void scatter_reduce_bwd_ub_kernel_do(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                     GM_ADDR outPtr, GM_ADDR gradSelfPtr, GM_ADDR gradSrcPtr,
                                     const ScatterReduceBwdTilingData& tiling, void* stream)
{
    scatter_reduce_bwd_ub_kernel<<<tiling.numBlocks, nullptr, stream>>>(gradOutPtr, selfPtr, idxPtr, srcPtr, outPtr,
                                                                        gradSelfPtr, gradSrcPtr, tiling);
}

void scatter_reduce_bwd_gm_init_kernel_do(GM_ADDR selfPtr, GM_ADDR outPtr, GM_ADDR countPtr, GM_ADDR hitPtr,
                                          const ScatterReduceBwdTilingData& tiling, void* stream)
{
    scatter_reduce_bwd_gm_init_kernel<<<tiling.numBlocks, nullptr, stream>>>(selfPtr, outPtr, countPtr, hitPtr, tiling);
}

void scatter_reduce_bwd_gm_accum_kernel_do(GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr, GM_ADDR countPtr,
                                           GM_ADDR hitPtr, const ScatterReduceBwdTilingData& tiling, void* stream)
{
    scatter_reduce_bwd_gm_accum_kernel<<<tiling.numBlocks, nullptr, stream>>>(idxPtr, srcPtr, outPtr, countPtr, hitPtr,
                                                                              tiling);
}

void scatter_reduce_bwd_gm_write_kernel_do(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                           GM_ADDR outPtr, GM_ADDR countPtr, GM_ADDR hitPtr, GM_ADDR gradSelfPtr,
                                           GM_ADDR gradSrcPtr, const ScatterReduceBwdTilingData& tiling, void* stream)
{
    scatter_reduce_bwd_gm_write_kernel<<<tiling.numBlocks, nullptr, stream>>>(
        gradOutPtr, selfPtr, idxPtr, srcPtr, outPtr, countPtr, hitPtr, gradSelfPtr, gradSrcPtr, tiling);
}

} // extern "C"
