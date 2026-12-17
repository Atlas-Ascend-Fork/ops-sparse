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
 * \file scatter_reduce_kernel_utils.h
 * \brief aclSparseScatterReduce_{amax,amin} 核函数内联编码、数据类型转换与原子归约工具。
 */

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "scatter_reduce_tiling_data.h"

namespace scatter_reduce_detail {

union FloatBits32 {
    float f;
    uint32_t u;
};

__simt_callee__ inline uint32_t FloatToU32(float x)
{
    FloatBits32 v;
    v.f = x;
    return v.u;
}

__simt_callee__ inline float U32ToFloat(uint32_t u)
{
    FloatBits32 v;
    v.u = u;
    return v.f;
}

__simt_callee__ inline float Bf16ToFloat(uint16_t b) { return U32ToFloat(static_cast<uint32_t>(b) << 16U); }

__simt_callee__ inline uint16_t FloatToBf16Rne(float x)
{
    uint32_t u = FloatToU32(x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0x7FC0U;
    }
    uint32_t lsb = (u >> 16U) & 1U;
    return static_cast<uint16_t>((u + 0x7FFFU + lsb) >> 16U);
}

__simt_callee__ inline float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16U;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;
    if (exp == 0U) {
        if (mant == 0U) {
            return U32ToFloat(sign);
        }
        exp = 1U;
        while ((mant & 0x0400U) == 0U) {
            mant <<= 1U;
            exp -= 1U;
        }
        mant &= 0x03FFU;
        uint32_t fExp = (exp + 112U) << 23U;
        return U32ToFloat(sign | fExp | (mant << 13U));
    }
    if (exp == 31U) {
        if (mant == 0U) {
            return U32ToFloat(sign | 0x7F800000U);
        }
        return U32ToFloat(sign | 0x7FC00000U | (mant << 13U));
    }
    uint32_t fExp = (exp + 112U) << 23U;
    return U32ToFloat(sign | fExp | (mant << 13U));
}

__simt_callee__ inline uint16_t FloatToFp16Rne(float x)
{
    uint32_t u = FloatToU32(x);
    uint16_t sign = static_cast<uint16_t>((u >> 16U) & 0x8000U);
    uint32_t absU = u & 0x7FFFFFFFU;
    if (absU > 0x7F800000U) {
        return static_cast<uint16_t>(sign | 0x7E00U);
    }
    if (absU >= 0x47800000U) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (absU < 0x38800000U) {
        if (absU < 0x33000000U) {
            return sign;
        }
        uint32_t exp = absU >> 23U;
        uint32_t shift = 113U - exp;
        uint32_t mant = (absU & 0x007FFFFFU) | 0x00800000U;
        uint32_t roundBit = 1U << (shift + 12U);
        uint32_t stickyMask = roundBit - 1U;
        uint32_t halfMant = mant >> (shift + 13U);
        uint32_t rem = mant & ((roundBit << 1U) - 1U);
        if (rem > roundBit || (rem == roundBit && (halfMant & 1U) != 0U)) {
            halfMant += 1U;
        }
        return static_cast<uint16_t>(sign | halfMant);
    }
    uint32_t biased = absU - 0x38000000U;
    uint32_t lsb = (biased >> 13U) & 1U;
    return static_cast<uint16_t>(sign | ((biased + 0x0FFFU + lsb) >> 13U));
}

// ---- Order-preserving key codecs (NaN absorbing, -0.0 < +0.0) ----

template <bool IS_MAX>
__simt_callee__ inline uint32_t EncodeF32Key(uint32_t u)
{
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return IS_MAX ? 0xFFFFFFFFU : 0x00000000U;
    }
    return (u & 0x80000000U) ? (~u) : (u | 0x80000000U);
}

template <bool IS_MAX>
__simt_callee__ inline uint32_t DecodeF32Key(uint32_t k)
{
    if (k == (IS_MAX ? 0xFFFFFFFFU : 0x00000000U)) {
        return 0x7FC00000U;
    }
    return (k & 0x80000000U) ? (k & 0x7FFFFFFFU) : (~k);
}

template <bool IS_MAX>
__simt_callee__ inline uint32_t EncodeBf16Key(uint16_t u)
{
    if ((u & 0x7FFFU) > 0x7F80U) {
        return IS_MAX ? 0xFFFFU : 0x0000U;
    }
    uint32_t v = static_cast<uint32_t>(u);
    return (v & 0x8000U) ? (~v & 0xFFFFU) : (v | 0x8000U);
}

template <bool IS_MAX>
__simt_callee__ inline uint16_t DecodeBf16Key(uint32_t k)
{
    if (k == (IS_MAX ? 0xFFFFU : 0x0000U)) {
        return 0x7FC0U;
    }
    uint32_t v = (k & 0x8000U) ? (k & 0x7FFFU) : (~k & 0xFFFFU);
    return static_cast<uint16_t>(v);
}

template <bool IS_MAX>
__simt_callee__ inline uint32_t EncodeFp16Key(uint16_t u)
{
    if ((u & 0x7FFFU) > 0x7C00U) {
        return IS_MAX ? 0xFFFFU : 0x0000U;
    }
    uint32_t v = static_cast<uint32_t>(u);
    return (v & 0x8000U) ? (~v & 0xFFFFU) : (v | 0x8000U);
}

template <bool IS_MAX>
__simt_callee__ inline uint16_t DecodeFp16Key(uint32_t k)
{
    if (k == (IS_MAX ? 0xFFFFU : 0x0000U)) {
        return 0x7E00U;
    }
    uint32_t v = (k & 0x8000U) ? (k & 0x7FFFU) : (~k & 0xFFFFU);
    return static_cast<uint16_t>(v);
}

template <bool IS_MAX>
__simt_callee__ inline uint64_t EncodeF64Key(uint64_t u)
{
    if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) {
        return IS_MAX ? 0xFFFFFFFFFFFFFFFFULL : 0x0000000000000000ULL;
    }
    return (u & 0x8000000000000000ULL) ? (~u) : (u | 0x8000000000000000ULL);
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline uint32_t LoadAsUbKey(__gm__ const uint8_t* base, int64_t elemOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        return EncodeF32Key<IS_MAX>(reinterpret_cast<__gm__ const uint32_t*>(base)[elemOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        return EncodeBf16Key<IS_MAX>(reinterpret_cast<__gm__ const uint16_t*>(base)[elemOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_FP16) {
        return EncodeFp16Key<IS_MAX>(reinterpret_cast<__gm__ const uint16_t*>(base)[elemOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_INT32) {
        uint32_t raw = reinterpret_cast<__gm__ const uint32_t*>(base)[elemOff];
        return raw ^ 0x80000000U;
    } else if constexpr (VAL_TYPE == SR_VAL_INT16) {
        uint32_t raw = static_cast<uint32_t>(reinterpret_cast<__gm__ const uint16_t*>(base)[elemOff]);
        return raw ^ 0x8000U;
    } else if constexpr (VAL_TYPE == SR_VAL_INT8) {
        uint32_t raw = static_cast<uint32_t>(base[elemOff]);
        return raw ^ 0x80U;
    } else if constexpr (VAL_TYPE == SR_VAL_UINT8) {
        return static_cast<uint32_t>(base[elemOff]);
    } else {
        return base[elemOff] != 0U ? 1U : 0U;
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline uint32_t IdentityUbKey()
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        return IS_MAX ? 0x007FFFFFU : 0xFF800000U;
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        return IS_MAX ? 0x007FU : 0xFF80U;
    } else if constexpr (VAL_TYPE == SR_VAL_FP16) {
        return IS_MAX ? 0x03FFU : 0xFC00U;
    } else if constexpr (VAL_TYPE == SR_VAL_INT32) {
        return IS_MAX ? 0x00000000U : 0xFFFFFFFFU;
    } else if constexpr (VAL_TYPE == SR_VAL_INT16) {
        return IS_MAX ? 0x0000U : 0xFFFFU;
    } else if constexpr (VAL_TYPE == SR_VAL_INT8 || VAL_TYPE == SR_VAL_UINT8) {
        return IS_MAX ? 0x00U : 0xFFU;
    } else {
        return IS_MAX ? 0U : 1U;
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void StoreFromUbKey(__gm__ uint8_t* base, int64_t elemOff, uint32_t key)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        reinterpret_cast<__gm__ uint32_t*>(base)[elemOff] = DecodeF32Key<IS_MAX>(key);
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        reinterpret_cast<__gm__ uint16_t*>(base)[elemOff] = DecodeBf16Key<IS_MAX>(key);
    } else if constexpr (VAL_TYPE == SR_VAL_FP16) {
        reinterpret_cast<__gm__ uint16_t*>(base)[elemOff] = DecodeFp16Key<IS_MAX>(key);
    } else if constexpr (VAL_TYPE == SR_VAL_INT32) {
        reinterpret_cast<__gm__ uint32_t*>(base)[elemOff] = key ^ 0x80000000U;
    } else if constexpr (VAL_TYPE == SR_VAL_INT16) {
        reinterpret_cast<__gm__ uint16_t*>(base)[elemOff] = static_cast<uint16_t>(key ^ 0x8000U);
    } else if constexpr (VAL_TYPE == SR_VAL_INT8) {
        base[elemOff] = static_cast<uint8_t>(key ^ 0x80U);
    } else if constexpr (VAL_TYPE == SR_VAL_UINT8) {
        base[elemOff] = static_cast<uint8_t>(key);
    } else {
        base[elemOff] = static_cast<uint8_t>(key != 0U ? 1U : 0U);
    }
}

template <int32_t VAL_TYPE>
__simt_callee__ inline void CopySingleElem(__gm__ const uint8_t* src, int64_t srcOff, __gm__ uint8_t* dst,
                                           int64_t dstOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP64 || VAL_TYPE == SR_VAL_INT64) {
        reinterpret_cast<__gm__ uint64_t*>(dst)[dstOff] = reinterpret_cast<__gm__ const uint64_t*>(src)[srcOff];
    } else if constexpr (VAL_TYPE == SR_VAL_FP32 || VAL_TYPE == SR_VAL_INT32) {
        reinterpret_cast<__gm__ uint32_t*>(dst)[dstOff] = reinterpret_cast<__gm__ const uint32_t*>(src)[srcOff];
    } else if constexpr (VAL_TYPE == SR_VAL_BF16 || VAL_TYPE == SR_VAL_FP16 || VAL_TYPE == SR_VAL_INT16) {
        reinterpret_cast<__gm__ uint16_t*>(dst)[dstOff] = reinterpret_cast<__gm__ const uint16_t*>(src)[srcOff];
    } else {
        dst[dstOff] = src[srcOff];
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void WriteIdentityFloatGm(__gm__ uint8_t* dst, int64_t dstOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        reinterpret_cast<__gm__ uint32_t*>(dst)[dstOff] = IS_MAX ? 0xFF800000U : 0x7F800000U;
    } else if constexpr (VAL_TYPE == SR_VAL_BF16) {
        reinterpret_cast<__gm__ uint16_t*>(dst)[dstOff] = IS_MAX ? 0xFF80U : 0x7F80U;
    } else if constexpr (VAL_TYPE == SR_VAL_FP16) {
        reinterpret_cast<__gm__ uint16_t*>(dst)[dstOff] = IS_MAX ? 0xFC00U : 0x7C00U;
    } else {
        reinterpret_cast<__gm__ uint64_t*>(dst)[dstOff] = IS_MAX ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL;
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void WriteIdentityIntGm(__gm__ uint8_t* dst, int64_t dstOff)
{
    if constexpr (VAL_TYPE == SR_VAL_INT8) {
        reinterpret_cast<__gm__ int8_t*>(dst)[dstOff] = IS_MAX ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
    } else if constexpr (VAL_TYPE == SR_VAL_UINT8) {
        dst[dstOff] = IS_MAX ? 0U : 255U;
    } else if constexpr (VAL_TYPE == SR_VAL_INT16) {
        reinterpret_cast<__gm__ int16_t*>(dst)[dstOff] = IS_MAX ? static_cast<int16_t>(-32768) :
                                                                  static_cast<int16_t>(32767);
    } else if constexpr (VAL_TYPE == SR_VAL_INT32) {
        reinterpret_cast<__gm__ int32_t*>(dst)[dstOff] = IS_MAX ? static_cast<int32_t>(-2147483647 - 1) :
                                                                  static_cast<int32_t>(2147483647);
    } else if constexpr (VAL_TYPE == SR_VAL_INT64) {
        reinterpret_cast<__gm__ int64_t*>(dst)[dstOff] = IS_MAX ? static_cast<int64_t>(-9223372036854775807LL - 1LL) :
                                                                  static_cast<int64_t>(9223372036854775807LL);
    } else {
        dst[dstOff] = IS_MAX ? 0U : 1U;
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void WriteIdentityGm(__gm__ uint8_t* dst, int64_t dstOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32 || VAL_TYPE == SR_VAL_BF16 || VAL_TYPE == SR_VAL_FP16 ||
                  VAL_TYPE == SR_VAL_FP64) {
        WriteIdentityFloatGm<VAL_TYPE, IS_MAX>(dst, dstOff);
    } else {
        WriteIdentityIntGm<VAL_TYPE, IS_MAX>(dst, dstOff);
    }
}

template <bool IS_MAX, typename T>
__simt_callee__ inline bool IsBetterOrdered(T cand, T cur)
{
    return IS_MAX ? (cand > cur) : (cand < cur);
}

template <bool IS_MAX>
__simt_callee__ inline uint32_t SelectF16KeyBits(uint32_t oldKey, uint32_t candKey, uint32_t oldBits, uint32_t candBits,
                                                 uint32_t qnanBits)
{
    if (!IsBetterOrdered<IS_MAX>(candKey, oldKey)) {
        return oldBits;
    }
    const uint32_t nanKey = IS_MAX ? 0xFFFFU : 0x0000U;
    return (candKey == nanKey) ? qnanBits : candBits;
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline uint32_t ReduceSubWordBits(uint32_t oldBits, uint32_t candBits)
{
    if constexpr (VAL_TYPE == SR_VAL_BF16) {
        return SelectF16KeyBits<IS_MAX>(EncodeBf16Key<IS_MAX>(static_cast<uint16_t>(oldBits)),
                                        EncodeBf16Key<IS_MAX>(static_cast<uint16_t>(candBits)), oldBits, candBits,
                                        0x7FC0U);
    } else if constexpr (VAL_TYPE == SR_VAL_FP16) {
        return SelectF16KeyBits<IS_MAX>(EncodeFp16Key<IS_MAX>(static_cast<uint16_t>(oldBits)),
                                        EncodeFp16Key<IS_MAX>(static_cast<uint16_t>(candBits)), oldBits, candBits,
                                        0x7E00U);
    } else if constexpr (VAL_TYPE == SR_VAL_INT16) {
        return IsBetterOrdered<IS_MAX>(static_cast<int16_t>(candBits), static_cast<int16_t>(oldBits)) ? candBits :
                                                                                                        oldBits;
    } else if constexpr (VAL_TYPE == SR_VAL_INT8) {
        return IsBetterOrdered<IS_MAX>(static_cast<int8_t>(candBits), static_cast<int8_t>(oldBits)) ? candBits :
                                                                                                      oldBits;
    } else if constexpr (VAL_TYPE == SR_VAL_UINT8) {
        return IsBetterOrdered<IS_MAX>(candBits, oldBits) ? candBits : oldBits;
    } else {
        uint32_t a = (oldBits != 0U) ? 1U : 0U;
        uint32_t b = (candBits != 0U) ? 1U : 0U;
        return IsBetterOrdered<IS_MAX>(b, a) ? b : a;
    }
}

// Precondition (enforced by Host): elemAddr belongs to a 4-byte-aligned, contiguous, 4-byte-padded buffer.
template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void AtomicReduceSubWordGm(__gm__ uint8_t* elemAddr, uint32_t candBits, uint32_t elemBytes)
{
    uintptr_t raw = reinterpret_cast<uintptr_t>(elemAddr);
    uintptr_t aligned = raw & ~static_cast<uintptr_t>(3U);
    uint32_t shift = static_cast<uint32_t>(raw - aligned) * 8U;
    uint32_t subMask = (elemBytes == 2U) ? 0xFFFFU : 0xFFU;
    uint32_t mask = subMask << shift;
    auto* wordPtr = reinterpret_cast<__gm__ uint32_t*>(aligned);
    uint32_t oldWord = *wordPtr;
    while (true) {
        uint32_t oldSub = (oldWord >> shift) & subMask;
        uint32_t newSub = ReduceSubWordBits<VAL_TYPE, IS_MAX>(oldSub, candBits & subMask);
        if (newSub == oldSub) {
            break;
        }
        uint32_t newWord = (oldWord & ~mask) | ((newSub & subMask) << shift);
        uint32_t prev = asc_atomic_cas(wordPtr, oldWord, newWord);
        if (prev == oldWord) {
            break;
        }
        oldWord = prev;
    }
}

template <bool IS_MAX>
__simt_callee__ inline void AtomicReduceF32Gm(__gm__ uint32_t* dstPtr, uint32_t candBits)
{
    uint32_t candKey = EncodeF32Key<IS_MAX>(candBits);
    uint32_t nanKey = IS_MAX ? 0xFFFFFFFFU : 0x00000000U;
    uint32_t candStore = (candKey == nanKey) ? 0x7FC00000U : candBits;
    uint32_t oldBits = *dstPtr;
    while (IsBetterOrdered<IS_MAX>(candKey, EncodeF32Key<IS_MAX>(oldBits))) {
        uint32_t prev = asc_atomic_cas(dstPtr, oldBits, candStore);
        if (prev == oldBits) {
            break;
        }
        oldBits = prev;
    }
}

template <bool IS_MAX>
__simt_callee__ inline void AtomicReduceF64Gm(__gm__ uint64_t* dstPtr, uint64_t candBits)
{
    uint64_t candKey = EncodeF64Key<IS_MAX>(candBits);
    uint64_t nanKey = IS_MAX ? 0xFFFFFFFFFFFFFFFFULL : 0x0000000000000000ULL;
    uint64_t candStore = (candKey == nanKey) ? 0x7FF8000000000000ULL : candBits;
    uint64_t oldBits = *dstPtr;
    while (IsBetterOrdered<IS_MAX>(candKey, EncodeF64Key<IS_MAX>(oldBits))) {
        uint64_t prev = asc_atomic_cas(dstPtr, oldBits, candStore);
        if (prev == oldBits) {
            break;
        }
        oldBits = prev;
    }
}

template <typename IntT, bool IS_MAX>
__simt_callee__ inline void AtomicReduceIntWordGm(__gm__ IntT* dstPtr, IntT cand)
{
    if (!IsBetterOrdered<IS_MAX>(cand, *dstPtr)) {
        return;
    }
    if constexpr (IS_MAX) {
        (void)asc_atomic_max(dstPtr, cand);
    } else {
        (void)asc_atomic_min(dstPtr, cand);
    }
}

template <int32_t VAL_TYPE, bool IS_MAX>
__simt_callee__ inline void AtomicReduceGm(__gm__ uint8_t* outBase, int64_t outOff, __gm__ const uint8_t* srcBase,
                                           int64_t srcOff)
{
    if constexpr (VAL_TYPE == SR_VAL_FP32) {
        AtomicReduceF32Gm<IS_MAX>(reinterpret_cast<__gm__ uint32_t*>(outBase) + outOff,
                                  reinterpret_cast<__gm__ const uint32_t*>(srcBase)[srcOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_FP64) {
        AtomicReduceF64Gm<IS_MAX>(reinterpret_cast<__gm__ uint64_t*>(outBase) + outOff,
                                  reinterpret_cast<__gm__ const uint64_t*>(srcBase)[srcOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_INT32) {
        AtomicReduceIntWordGm<int32_t, IS_MAX>(reinterpret_cast<__gm__ int32_t*>(outBase) + outOff,
                                               reinterpret_cast<__gm__ const int32_t*>(srcBase)[srcOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_INT64) {
        AtomicReduceIntWordGm<int64_t, IS_MAX>(reinterpret_cast<__gm__ int64_t*>(outBase) + outOff,
                                               reinterpret_cast<__gm__ const int64_t*>(srcBase)[srcOff]);
    } else if constexpr (VAL_TYPE == SR_VAL_BF16 || VAL_TYPE == SR_VAL_FP16 || VAL_TYPE == SR_VAL_INT16) {
        uint32_t candBits = static_cast<uint32_t>(reinterpret_cast<__gm__ const uint16_t*>(srcBase)[srcOff]);
        AtomicReduceSubWordGm<VAL_TYPE, IS_MAX>(outBase + outOff * 2LL, candBits, 2U);
    } else {
        AtomicReduceSubWordGm<VAL_TYPE, IS_MAX>(outBase + outOff, static_cast<uint32_t>(srcBase[srcOff]), 1U);
    }
}

template <typename IdxT>
__simt_callee__ inline int64_t ReadIdx(__gm__ const uint8_t* idxBase, int64_t off)
{
    return static_cast<int64_t>(reinterpret_cast<__gm__ const IdxT*>(idxBase)[off]);
}

} // namespace scatter_reduce_detail
