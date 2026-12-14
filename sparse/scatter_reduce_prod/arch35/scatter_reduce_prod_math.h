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
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "scatter_reduce_prod_tiling_data.h"

namespace scatter_reduce_prod {

// ============================================================================
// Exact IEEE-754 binary64 software multiplication (AI Core has no native FP64)
// Preserves NaN, +/-Inf, +/-0.0 sign bits, subnormals, and round-to-nearest-even.
// ============================================================================

namespace soft_f64 {

constexpr uint64_t kSign = 0x8000000000000000ULL;
constexpr uint64_t kFraction = 0x000fffffffffffffULL;
constexpr uint64_t kHidden = 0x0010000000000000ULL;
constexpr uint64_t kInfinity = 0x7ff0000000000000ULL;
constexpr uint64_t kNaN = 0x7ff8000000000000ULL;
constexpr uint64_t kOne = 0x3ff0000000000000ULL;

__simt_callee__ inline bool IsNaN(uint64_t x) { return (x & ~kSign) > kInfinity; }
__simt_callee__ inline bool IsInf(uint64_t x) { return (x & ~kSign) == kInfinity; }
__simt_callee__ inline bool IsZero(uint64_t x) { return (x & ~kSign) == 0ULL; }

__simt_callee__ inline uint64_t Jam(uint64_t x, int32_t amount)
{
    if (amount <= 0) {
        return x;
    }
    if (amount >= 64) {
        return x != 0ULL ? 1ULL : 0ULL;
    }
    return (x >> amount) | (((x << (64 - amount)) != 0ULL) ? 1ULL : 0ULL);
}

__simt_callee__ inline uint64_t Pack(uint64_t sign, int32_t exponent, uint64_t extended)
{
    if (exponent <= 0) {
        extended = Jam(extended, 1 - exponent);
        exponent = 0;
    }
    uint64_t sig = extended >> 3;
    const uint64_t rounding = extended & 7ULL;
    if (rounding > 4ULL || (rounding == 4ULL && ((sig & 1ULL) != 0ULL))) {
        ++sig;
    }
    if (sig >= (kHidden << 1)) {
        sig >>= 1;
        ++exponent;
    } else if (exponent == 0 && sig >= kHidden) {
        exponent = 1;
    }
    if (exponent >= 2047) {
        return sign | kInfinity;
    }
    return sign | (static_cast<uint64_t>(exponent) << 52) | (sig & kFraction);
}

__simt_callee__ inline void Unpack(uint64_t a, int32_t &exponent, uint64_t &sig)
{
    exponent = static_cast<int32_t>((a >> 52) & 2047ULL);
    sig = a & kFraction;
    if (exponent != 0) {
        sig |= kHidden;
        return;
    }
    exponent = 1;
    while (sig != 0ULL && sig < kHidden) {
        sig <<= 1;
        --exponent;
    }
}

__simt_callee__ inline uint64_t Mul(uint64_t a, uint64_t b)
{
    const uint64_t sign = (a ^ b) & kSign;
    if (IsNaN(a) || IsNaN(b)) {
        return kNaN;
    }
    if (IsInf(a) || IsInf(b)) {
        return (IsZero(a) || IsZero(b)) ? kNaN : (sign | kInfinity);
    }
    if (IsZero(a) || IsZero(b)) {
        return sign;
    }
    int32_t ea = 0;
    int32_t eb = 0;
    uint64_t ma = 0ULL;
    uint64_t mb = 0ULL;
    Unpack(a, ea, ma);
    Unpack(b, eb, mb);
    const uint64_t a0 = static_cast<uint32_t>(ma);
    const uint64_t a1 = ma >> 32;
    const uint64_t b0 = static_cast<uint32_t>(mb);
    const uint64_t b1 = mb >> 32;
    uint64_t low = a0 * b0;
    uint64_t middle = a1 * b0 + (low >> 32);
    uint64_t high = a1 * b1 + (middle >> 32);
    middle = (middle & 0xffffffffULL) + a0 * b1;
    high += middle >> 32;
    low = (middle << 32) | static_cast<uint32_t>(low);
    const int32_t extra = ((high & (1ULL << 41)) != 0ULL) ? 1 : 0;
    const int32_t shift = 49 + extra;
    uint64_t result = (high << (64 - shift)) | (low >> shift);
    if ((low << (64 - shift)) != 0ULL) {
        result |= 1ULL;
    }
    return Pack(sign, ea + eb - 1023 + extra, result);
}

}  // namespace soft_f64

// ============================================================================
// Dtype Traits for all 9 supported PyTorch / ACL data types
// ============================================================================

template <int32_t DtypeId>
struct ProdTraits;

template <>
struct ProdTraits<kDtypeFp32> {
    using ElemT = float;
    using AccT = float;
    static __simt_callee__ inline AccT One() { return 1.0F; }
    static __simt_callee__ inline AccT Zero() { return 0.0F; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return *p; }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = v; }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return a * b; }
};

template <>
struct ProdTraits<kDtypeBf16> {
    using ElemT = bfloat16_t;
    using AccT = float;
    static __simt_callee__ inline AccT One() { return 1.0F; }
    static __simt_callee__ inline AccT Zero() { return 0.0F; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return __bfloat162float(*p); }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = __float2bfloat16_rn(v); }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return a * b; }
};

template <>
struct ProdTraits<kDtypeFp16> {
    using ElemT = half;
    using AccT = float;
    static __simt_callee__ inline AccT One() { return 1.0F; }
    static __simt_callee__ inline AccT Zero() { return 0.0F; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return __half2float(*p); }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = __float2half_rn(v); }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return a * b; }
};

template <>
struct ProdTraits<kDtypeFp64> {
    using ElemT = uint64_t;
    using AccT = uint64_t;
    static __simt_callee__ inline AccT One() { return soft_f64::kOne; }
    static __simt_callee__ inline AccT Zero() { return 0ULL; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return *p; }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = v; }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return soft_f64::Mul(a, b); }
};

template <>
struct ProdTraits<kDtypeUint8> {
    using ElemT = uint8_t;
    using AccT = uint32_t;
    static __simt_callee__ inline AccT One() { return 1U; }
    static __simt_callee__ inline AccT Zero() { return 0U; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return static_cast<uint32_t>(*p); }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = static_cast<uint8_t>(v); }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return (a * b) & 0xFFU; }
};

template <>
struct ProdTraits<kDtypeInt8> {
    using ElemT = uint8_t;
    using AccT = uint32_t;
    static __simt_callee__ inline AccT One() { return 1U; }
    static __simt_callee__ inline AccT Zero() { return 0U; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return static_cast<uint32_t>(*p); }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = static_cast<uint8_t>(v); }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return (a * b) & 0xFFU; }
};

template <>
struct ProdTraits<kDtypeInt16> {
    using ElemT = uint16_t;
    using AccT = uint32_t;
    static __simt_callee__ inline AccT One() { return 1U; }
    static __simt_callee__ inline AccT Zero() { return 0U; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return static_cast<uint32_t>(*p); }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = static_cast<uint16_t>(v); }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return (a * b) & 0xFFFFU; }
};

template <>
struct ProdTraits<kDtypeInt32> {
    using ElemT = uint32_t;
    using AccT = uint32_t;
    static __simt_callee__ inline AccT One() { return 1U; }
    static __simt_callee__ inline AccT Zero() { return 0U; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return *p; }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = v; }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return a * b; }
};

template <>
struct ProdTraits<kDtypeInt64> {
    using ElemT = uint64_t;
    using AccT = uint64_t;
    static __simt_callee__ inline AccT One() { return 1ULL; }
    static __simt_callee__ inline AccT Zero() { return 0ULL; }
    static __simt_callee__ inline AccT Load(__gm__ const ElemT *p) { return *p; }
    static __simt_callee__ inline void Store(__gm__ ElemT *p, AccT v) { *p = v; }
    static __simt_callee__ inline AccT Mul(AccT a, AccT b) { return a * b; }
};

// ============================================================================
// Strided ND Slice Offset Decoding (fast path for sliceRank <= 1)
// ============================================================================

struct SliceOffsets {
    int64_t selfBase;
    int64_t srcBase;
    int64_t idxBase;
    int64_t outBase;
    int64_t gradOutBase;
    int64_t gradSelfBase;
    int64_t gradSrcBase;
    int64_t idxSliceLinear;
    bool inIdxDomain;
};

__aicore__ inline __ubuf__ const ScatterReduceProdTilingData *CopyTilingToUb(
    __ubuf__ uint8_t *ubBase, const ScatterReduceProdTilingData &tiling)
{
    const auto *srcWords = reinterpret_cast<const uint32_t *>(&tiling);
    auto *dstWords = reinterpret_cast<__ubuf__ uint32_t *>(ubBase);
    constexpr uint32_t kNumWords = static_cast<uint32_t>(sizeof(ScatterReduceProdTilingData) / sizeof(uint32_t));
    for (uint32_t i = 0U; i < kNumWords; ++i) {
        dstWords[i] = srcWords[i];
    }
    return reinterpret_cast<__ubuf__ const ScatterReduceProdTilingData *>(ubBase);
}

__simt_callee__ inline SliceOffsets DecodeSelfSlice(__ubuf__ const ScatterReduceProdTilingData *t, int64_t sliceIdx)
{
    SliceOffsets o{0, 0, 0, 0, 0, 0, 0, 0, true};
    if (t->sliceRank == 0) {
        return o;
    }
    if (t->sliceRank == 1) {
        o.selfBase = sliceIdx * t->selfSliceStrides[0];
        o.outBase = sliceIdx * t->outSliceStrides[0];
        o.gradOutBase = sliceIdx * t->gradOutSliceStrides[0];
        o.gradSelfBase = sliceIdx * t->gradSelfSliceStrides[0];
        if (t->partialIndex != 0 && sliceIdx >= t->idxSliceDims[0]) {
            o.inIdxDomain = false;
            return o;
        }
        o.idxSliceLinear = sliceIdx;
        o.srcBase = sliceIdx * t->srcSliceStrides[0];
        o.idxBase = sliceIdx * t->idxSliceStrides[0];
        o.gradSrcBase = sliceIdx * t->gradSrcSliceStrides[0];
        return o;
    }
    int64_t rem = sliceIdx;
    int64_t idxMul = 1;
    for (int32_t d = t->sliceRank - 1; d >= 0; --d) {
        const int64_t dimSz = t->selfSliceDims[d];
        const int64_t coord = (dimSz > 0) ? (rem % dimSz) : 0;
        rem = (dimSz > 0) ? (rem / dimSz) : 0;
        o.selfBase += coord * t->selfSliceStrides[d];
        o.outBase += coord * t->outSliceStrides[d];
        o.gradOutBase += coord * t->gradOutSliceStrides[d];
        o.gradSelfBase += coord * t->gradSelfSliceStrides[d];
        if (t->partialIndex != 0 && coord >= t->idxSliceDims[d]) {
            o.inIdxDomain = false;
        } else {
            o.idxSliceLinear += coord * idxMul;
            idxMul *= t->idxSliceDims[d];
            o.srcBase += coord * t->srcSliceStrides[d];
            o.idxBase += coord * t->idxSliceStrides[d];
            o.gradSrcBase += coord * t->gradSrcSliceStrides[d];
        }
    }
    return o;
}

__simt_callee__ inline SliceOffsets DecodeIdxSlice(__ubuf__ const ScatterReduceProdTilingData *t, int64_t sliceIdx)
{
    SliceOffsets o{0, 0, 0, 0, 0, 0, 0, sliceIdx, true};
    if (t->sliceRank == 0) {
        return o;
    }
    if (t->sliceRank == 1) {
        o.selfBase = sliceIdx * t->selfSliceStrides[0];
        o.srcBase = sliceIdx * t->srcSliceStrides[0];
        o.idxBase = sliceIdx * t->idxSliceStrides[0];
        o.outBase = sliceIdx * t->outSliceStrides[0];
        o.gradOutBase = sliceIdx * t->gradOutSliceStrides[0];
        o.gradSelfBase = sliceIdx * t->gradSelfSliceStrides[0];
        o.gradSrcBase = sliceIdx * t->gradSrcSliceStrides[0];
        return o;
    }
    int64_t rem = sliceIdx;
    for (int32_t d = t->sliceRank - 1; d >= 0; --d) {
        const int64_t dimSz = t->idxSliceDims[d];
        const int64_t coord = (dimSz > 0) ? (rem % dimSz) : 0;
        rem = (dimSz > 0) ? (rem / dimSz) : 0;
        o.selfBase += coord * t->selfSliceStrides[d];
        o.srcBase += coord * t->srcSliceStrides[d];
        o.idxBase += coord * t->idxSliceStrides[d];
        o.outBase += coord * t->outSliceStrides[d];
        o.gradOutBase += coord * t->gradOutSliceStrides[d];
        o.gradSelfBase += coord * t->gradSelfSliceStrides[d];
        o.gradSrcBase += coord * t->gradSrcSliceStrides[d];
    }
    return o;
}

}  // namespace scatter_reduce_prod
