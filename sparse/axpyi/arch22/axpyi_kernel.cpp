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
 * \file axpyi_kernel.cpp
 * \brief aclsparseAxpyi kernel（arch22）：y[idx[i]] += alpha * x[i]。
 */

#include "kernel_operator.h"
#define AXPYI_DEVICE_TU 1
#include "axpyi_tiling_data.h"
#include "axpyi_kernel.h"

#include <acl/acl.h>

using namespace AscendC;

// ---------------------------------------------------------------------------
// KernelAxpyi — in-place scaled sparse-vector add:  y[idx[i]] += alpha * x[i]
//
// Scatter has no vector primitive, so the shape of the kernel is dictated by
// three rules of the A2/A3 vector core:
//
//   1. Scalar GM reads hit the per-core L1, which is not invalidated between
//      launches; torch reuses buffer addresses, so y is read through MTE2.
//   2. The UB source address of DataCopyPad must be 32B aligned, so each
//      scattered element is staged in its own 32B slot.
//   3. UB buffers are reused by the next tile, so both directions need explicit
//      synchronisation: S->MTE2 (scalar reads finished before MTE2 overwrites)
//      and V/MTE3->next (staging finished before it is rewritten).
//
// Precision: every path accumulates in FP32 and rounds once on the way out.
//   - FP32 destination (including the optional mixed 2-byte x_val -> FP32
//     path): scale the tile with one vector Muls,
//     expand each value into its own 32B slot with Brcb, then scatter the
//     increment with SetAtomicAdd. One 4-byte DMA per entry; a single FP32 add
//     is bit-equivalent to read-modify-write.
//   - FP16/BF16 destination (same-dtype path, C API and PyTorch façade): read
//     the old value with MTE2, add in FP32, round once with PackF32, write back
//     with MTE3.
//
// Index uniqueness is an API contract (indices[i] - idxBase in [0, yLen) and
// distinct), so neither path needs extra mutual exclusion.
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kTile = AXPYI_TILE_LENGTH;
constexpr uint32_t kSlotBytes = AXPYI_SLOT_BYTES;

#define AXPYI_ALIGN32(n) (((n) + 31u) & ~31u)

__aicore__ inline DataCopyExtParams OneBlockBytes(uint32_t bytes)
{
    DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = bytes;
    p.srcStride = 0;
    p.dstStride = 0;
    p.rsv = 0;
    return p;
}

__aicore__ inline float ToF32(float value)
{
    return value;
}

__aicore__ inline float ToF32(half value)
{
    return static_cast<float>(value);
}

// bf16 casts are rejected by the bisheng host pass; bf16 is the upper half of fp32.
__aicore__ inline float ToF32(bfloat16_t value)
{
    uint16_t bits = *reinterpret_cast<uint16_t *>(&value);
    uint32_t wide = static_cast<uint32_t>(bits) << 16;
    return *reinterpret_cast<float *>(&wide);
}

__aicore__ inline void PackF32(float *dst, float value)
{
    *dst = value;
}

__aicore__ inline void PackF32(half *dst, float value)
{
    *dst = static_cast<half>(value);
}

__aicore__ inline void PackF32(bfloat16_t *dst, float value)
{
    // Round half to even, matching the hardware conversion at the end of the
    // other paths; half-up differs by one ulp on exact ties and can break the
    // 5e-3 bf16 tolerance on a handful of elements.
    uint32_t wide = *reinterpret_cast<uint32_t *>(&value);
    if ((wide & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN must stay a non-zero NaN: the rounding bias would otherwise carry
        // a payload near 0x7FFFFFFF into 0x8000 (-0.0) or 0x0000 (+0.0).
        *reinterpret_cast<uint16_t *>(dst) = static_cast<uint16_t>((wide >> 16) | 0x0040u);
        return;
    }
    uint32_t lsb = (wide >> 16) & 1u;
    uint16_t bits = static_cast<uint16_t>((wide + 0x7FFFu + lsb) >> 16);
    *reinterpret_cast<uint16_t *>(dst) = bits;
}

template <typename X, typename IndexT>
__aicore__ inline void ProcessVectorAtomicTile(uint64_t i, uint32_t cnt, const AxpyiTilingData &tiling,
    LocalTensor<X> &xInput, LocalTensor<float> &valueLocal, LocalTensor<IndexT> &indexLocal,
    LocalTensor<float> &stageLocal, GlobalTensor<X> &valueGm, GlobalTensor<IndexT> &indexGm,
    GlobalTensor<float> &yGm, event_t eSToMte2, event_t eMte2ToS, event_t eVToMte3, event_t eMte3ToV)
{
    using T = float;
    constexpr int32_t kSlotElems = static_cast<int32_t>(kSlotBytes / sizeof(T));
    const DataCopyExtParams oneEntry = OneBlockBytes(static_cast<uint32_t>(sizeof(T)));
    // Brcb always reads whole groups of 8 lanes, so Cast/Muls cover the padded
    // tail of the last group instead of leaving lanes cnt..padded-1 stale.
    const uint32_t padded = (cnt + 7u) & ~7u;
    const DataCopyPadExtParams<T> valuePad{false, 0, 0, 0};
    const DataCopyPadExtParams<X> sparsePad{false, 0, 0, 0};
    const DataCopyPadExtParams<IndexT> indexPad{false, 0, 0, 0};

    // The scalar unit consumed the previous tile's index buffer; MTE2 may overwrite it now.
    SetFlag<HardEvent::S_MTE2>(eSToMte2);
    WaitFlag<HardEvent::S_MTE2>(eSToMte2);
    DataCopyPad(indexLocal, indexGm[i], OneBlockBytes(cnt * static_cast<uint32_t>(sizeof(IndexT))), indexPad);
    if constexpr (sizeof(X) == sizeof(T)) {
        DataCopyPad(valueLocal, valueGm[i], OneBlockBytes(cnt * static_cast<uint32_t>(sizeof(T))), valuePad);
    } else {
        DataCopyPad(xInput, valueGm[i], OneBlockBytes(cnt * static_cast<uint32_t>(sizeof(X))), sparsePad);
    }
    SetFlag<HardEvent::MTE2_S>(eMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eMte2ToS);
    // Ensure MTE2 data is visible to the vector unit before Muls/Cast reads it.
    PipeBarrier<PIPE_ALL>();

    if constexpr (sizeof(X) != sizeof(T)) {
        Cast(valueLocal, xInput, RoundMode::CAST_NONE, static_cast<int32_t>(padded));
        PipeBarrier<PIPE_V>();
    }
    Muls(valueLocal, valueLocal, tiling.alpha, static_cast<int32_t>(padded));
    PipeBarrier<PIPE_V>();
    // Brcb expands each scaled value into its own 32B slot (kSlotElems lanes);
    // slots >= cnt are discarded by the cnt-entry scatter below.
    Brcb(stageLocal, valueLocal, static_cast<uint8_t>(padded >> 3), BrcbRepeatParams(1, 8));
    SetFlag<HardEvent::V_MTE3>(eVToMte3);
    WaitFlag<HardEvent::V_MTE3>(eVToMte3);
    for (uint32_t j = 0; j < cnt; ++j) {
        const uint64_t off = static_cast<uint64_t>(
            static_cast<int64_t>(indexLocal.GetValue(j)) - static_cast<int64_t>(tiling.idxBaseOffset));
        DataCopyPad(yGm[off], stageLocal[j * kSlotElems], oneEntry);
    }
    SetFlag<HardEvent::MTE3_V>(eMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eMte3ToV);
}

//! FP32 destination: scale the whole tile with one Muls, expand each value into
//! a 32B slot with Brcb, then scatter the increment through the MTE3 atomic unit.
//! One DMA per entry; numerically a single FP32 add, identical to read-modify-write.
template <typename X, typename IndexT>
__aicore__ inline void ProcessVectorAtomic(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling)
{
    using T = float;

    TPipe pipe;
    TBuf<TPosition::VECCALC> sparseIn;
    TBuf<TPosition::VECCALC> valueBuf;
    TBuf<TPosition::VECCALC> indexBuf;
    TBuf<TPosition::VECCALC> stageBuf;
    if constexpr (sizeof(X) != sizeof(T)) {
        pipe.InitBuffer(sparseIn, AXPYI_ALIGN32(kTile * sizeof(X)));
    }
    pipe.InitBuffer(valueBuf, AXPYI_ALIGN32(kTile * sizeof(T)));
    pipe.InitBuffer(indexBuf, AXPYI_ALIGN32(kTile * sizeof(IndexT)));
    pipe.InitBuffer(stageBuf, AXPYI_ALIGN32(kTile * kSlotBytes));

    LocalTensor<X> xInput;
    if constexpr (sizeof(X) != sizeof(T)) {
        xInput = sparseIn.Get<X>();
    }
    LocalTensor<T> valueLocal = valueBuf.Get<T>();
    LocalTensor<IndexT> indexLocal = indexBuf.Get<IndexT>();
    LocalTensor<T> stageLocal = stageBuf.Get<T>();

    GlobalTensor<X> valueGm;
    GlobalTensor<IndexT> indexGm;
    GlobalTensor<T> yGm;
    valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ X *>(xValues), tiling.nnz);
    indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT *>(xIndices), tiling.nnz);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y), tiling.yLen);

    const event_t eMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    const event_t eSToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
    const event_t eMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    const event_t eVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

    uint64_t start = 0;
    uint64_t end = 0;
    if (!AxpyiCoreRange(tiling.nnz, tiling.nnzPerCore, GetBlockIdx(), start, end)) {
        return;
    }

    SetAtomicAdd<T>();
    // 64-bit tile index and loop counter: nnz may be up to UINT32_MAX, so a
    // 32-bit i += kTile could wrap and re-enter the range near the last core.
    for (uint64_t i = start; i < end; i += kTile) {
        const uint32_t cnt = static_cast<uint32_t>((end - i) < kTile ? (end - i) : kTile);
        ProcessVectorAtomicTile<X, IndexT>(i, cnt, tiling, xInput, valueLocal, indexLocal,
            stageLocal, valueGm, indexGm, yGm, eSToMte2, eMte2ToS, eVToMte3, eMte3ToV);
    }
    SetAtomicNone();
    PipeBarrier<PIPE_ALL>();
}

template <typename T, typename IndexT>
__aicore__ inline void ProcessInPlaceTile(uint64_t i, uint32_t cnt, const AxpyiTilingData &tiling,
    LocalTensor<T> &valueLocal, LocalTensor<IndexT> &indexLocal, LocalTensor<T> &gatherLocal,
    LocalTensor<T> &storeLocal, GlobalTensor<T> &valueGm, GlobalTensor<IndexT> &indexGm,
    GlobalTensor<T> &yGm, event_t mte2ToS, event_t sToMte2, event_t sToMte3, event_t mte3ToS)
{
    constexpr uint32_t kSlotElems = kSlotBytes / sizeof(T);
    const DataCopyExtParams oneEntry = OneBlockBytes(static_cast<uint32_t>(sizeof(T)));
    const DataCopyPadExtParams<T> valuePad{false, 0, 0, 0};
    const DataCopyPadExtParams<IndexT> indexPad{false, 0, 0, 0};

    SetFlag<HardEvent::S_MTE2>(sToMte2);
    WaitFlag<HardEvent::S_MTE2>(sToMte2);

    DataCopyPad(valueLocal, valueGm[i], OneBlockBytes(cnt * static_cast<uint32_t>(sizeof(T))), valuePad);
    DataCopyPad(indexLocal, indexGm[i], OneBlockBytes(cnt * static_cast<uint32_t>(sizeof(IndexT))), indexPad);

    SetFlag<HardEvent::MTE2_S>(mte2ToS);
    WaitFlag<HardEvent::MTE2_S>(mte2ToS);

    SetFlag<HardEvent::S_MTE2>(sToMte2);
    WaitFlag<HardEvent::S_MTE2>(sToMte2);

    for (uint32_t j = 0; j < cnt; ++j) {
        // Compute the destination offset in 64 bits so I64 indices are not
        // narrowed; indexLocal stays valid until the next tile overwrites it.
        const uint64_t offset = static_cast<uint64_t>(
            static_cast<int64_t>(indexLocal.GetValue(j)) - static_cast<int64_t>(tiling.idxBaseOffset));
        DataCopyPad(gatherLocal[j * kSlotElems], yGm[offset], oneEntry, valuePad);
    }

    SetFlag<HardEvent::MTE2_S>(mte2ToS);
    WaitFlag<HardEvent::MTE2_S>(mte2ToS);

    for (uint32_t j = 0; j < cnt; ++j) {
        const float value = ToF32(gatherLocal.GetValue(j * kSlotElems)) +
            tiling.alpha * ToF32(valueLocal.GetValue(j));
        T packed;
        PackF32(&packed, value);
        storeLocal.SetValue(j * kSlotElems, packed);
    }

    SetFlag<HardEvent::S_MTE3>(sToMte3);
    WaitFlag<HardEvent::S_MTE3>(sToMte3);

    for (uint32_t j = 0; j < cnt; ++j) {
        const uint64_t offset = static_cast<uint64_t>(
            static_cast<int64_t>(indexLocal.GetValue(j)) - static_cast<int64_t>(tiling.idxBaseOffset));
        DataCopyPad(yGm[offset], storeLocal[j * kSlotElems], oneEntry);
    }

    SetFlag<HardEvent::MTE3_S>(mte3ToS);
    WaitFlag<HardEvent::MTE3_S>(mte3ToS);
}

//! 2-byte destination: gather the old value, add in FP32, store once (single rounding).
template <typename T, typename IndexT>
__aicore__ inline void ProcessInPlace(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> valueBuf;
    TBuf<TPosition::VECCALC> indexBuf;
    TBuf<TPosition::VECCALC> gatherBuf;
    TBuf<TPosition::VECCALC> storeBuf;
    pipe.InitBuffer(valueBuf, AXPYI_ALIGN32(kTile * sizeof(T)));
    pipe.InitBuffer(indexBuf, AXPYI_ALIGN32(kTile * sizeof(IndexT)));
    pipe.InitBuffer(gatherBuf, AXPYI_ALIGN32(kTile * kSlotBytes));
    pipe.InitBuffer(storeBuf, AXPYI_ALIGN32(kTile * kSlotBytes));

    LocalTensor<T> valueLocal = valueBuf.Get<T>();
    LocalTensor<IndexT> indexLocal = indexBuf.Get<IndexT>();
    LocalTensor<T> gatherLocal = gatherBuf.Get<T>();
    LocalTensor<T> storeLocal = storeBuf.Get<T>();

    GlobalTensor<T> valueGm;
    GlobalTensor<IndexT> indexGm;
    GlobalTensor<T> yGm;
    valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xValues), tiling.nnz);
    indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT *>(xIndices), tiling.nnz);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y), tiling.yLen);

    const event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    const event_t sToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
    const event_t sToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    const event_t mte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));

    uint64_t start = 0;
    uint64_t end = 0;
    if (!AxpyiCoreRange(tiling.nnz, tiling.nnzPerCore, GetBlockIdx(), start, end)) {
        return;
    }

    // 64-bit tile index and loop counter, see ProcessVectorAtomic.
    for (uint64_t i = start; i < end; i += kTile) {
        const uint32_t cnt = static_cast<uint32_t>((end - i) < kTile ? (end - i) : kTile);
        ProcessInPlaceTile<T, IndexT>(i, cnt, tiling, valueLocal, indexLocal, gatherLocal,
            storeLocal, valueGm, indexGm, yGm, mte2ToS, sToMte2, sToMte3, mte3ToS);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename X, typename IndexT>
__aicore__ inline void DispatchAtomicByValueType(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling)
{
    if (tiling.xValType == AXPYI_VAL_FP32) {
        ProcessVectorAtomic<float, IndexT>(xValues, xIndices, y, tiling);
    } else if (tiling.xValType == AXPYI_VAL_FP16) {
        ProcessVectorAtomic<half, IndexT>(xValues, xIndices, y, tiling);
    } else {
        ProcessVectorAtomic<bfloat16_t, IndexT>(xValues, xIndices, y, tiling);
    }
}

template <typename IndexT>
__aicore__ inline void DispatchByIndexType(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling)
{
    if (tiling.yIsFp32 != 0) {
        DispatchAtomicByValueType<float, IndexT>(xValues, xIndices, y, tiling);
        return;
    }
    if (tiling.xValType == AXPYI_VAL_FP16) {
        ProcessInPlace<half, IndexT>(xValues, xIndices, y, tiling);
    } else {
        ProcessInPlace<bfloat16_t, IndexT>(xValues, xIndices, y, tiling);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void axpyi_kernel(
    GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y, AxpyiTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.nnz == 0) {
        return;
    }
    if (tiling.idxIs64 != 0) {
        DispatchByIndexType<int64_t>(xValues, xIndices, y, tiling);
    } else {
        DispatchByIndexType<int32_t>(xValues, xIndices, y, tiling);
    }
}

void axpyi_kernel_do(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling, uint32_t blockNum, void *stream)
{
    axpyi_kernel<<<blockNum, nullptr, stream>>>(xValues, xIndices, y, tiling);
}
