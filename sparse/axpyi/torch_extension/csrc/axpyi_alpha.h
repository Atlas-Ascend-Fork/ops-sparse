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
 * \file axpyi_alpha.h
 * \brief Host-side alpha packing for the aclsparseAxpyi PyTorch wrapper.
 *
 * Pure bit-level helpers with no Torch dependency, so the rounding rules
 * (FP16/BF16 ties-to-even, subnormals, Inf and NaN) can be unit-tested by
 * test/axpyi directly.
 */

#ifndef AXPYI_ALPHA_H_
#define AXPYI_ALPHA_H_

#include <cstdint>

#include <acl/acl_base.h>

namespace axpyi_alpha {

//! Packed host alpha: FP32 bits, or the 16-bit FP16/BF16 pattern in the low half.
struct AlphaStorage {
    uint32_t bits = 0;
};

inline float BitsToFloat(uint32_t bits)
{
    union Bits {
        uint32_t u;
        float f;
    } conv;
    conv.u = bits;
    return conv.f;
}

inline uint32_t FloatToBits(float value)
{
    union Bits {
        uint32_t u;
        float f;
    } conv;
    conv.f = value;
    return conv.u;
}

//! Convert the Python alpha (rounded once to FP32) to the C element type of
//! vecX.valueType. Same-dtype calls pass FP16/BF16; the mixed path passes FP32.
inline AlphaStorage PackAlpha(double alpha, aclDataType type)
{
    AlphaStorage out;
    const float f = static_cast<float>(alpha);
    const uint32_t bits = FloatToBits(f);
    if (type == ACL_FLOAT) {
        out.bits = bits;
        return out;
    }
    if (type == ACL_BF16) {
        // NaN must stay a non-zero NaN: the rounding bias would otherwise carry
        // 0x7FFFFFFF into 0x8000 (-0.0) and 0xFFFFFFFF into 0x0000 (+0.0).
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            out.bits = (bits >> 16) | 0x0040u;
            return out;
        }
        const uint32_t lsb = (bits >> 16) & 1u;
        out.bits = (bits + 0x7FFFu + lsb) >> 16;
        return out;
    }
    // FP16: round-to-nearest-even conversion, including subnormals and Inf/NaN.
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    uint32_t halfBits = 0;
    if (absBits >= 0x47800000u) {
        halfBits = absBits > 0x7F800000u ? 0x7E00u : 0x7C00u;
    } else if (absBits < 0x38800000u) {
        const float absValue = BitsToFloat(absBits);
        // Scale by 2^24 so the half subnormal unit becomes 1, then round the
        // integer to nearest, ties to even. Rounding up to 0x400 is the
        // smallest normal half and must not be saturated to 0x3FF.
        const float scaled = absValue * 16777216.0f;
        uint32_t v = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(v);
        if (frac > 0.5f || (frac == 0.5f && (v & 1u) != 0u)) {
            ++v;
        }
        halfBits = v > 0x400u ? 0x400u : v;
    } else {
        // Round to nearest, ties to even: add 0x0FFF plus the retained LSB so an
        // exact tie only rounds up when the result would be odd.
        uint32_t mant = (absBits & 0x7FFFFFu) + 0x0FFFu + ((absBits >> 13) & 1u);
        uint32_t exp = (absBits >> 23) - 112u;
        if ((mant & 0x800000u) != 0u) {
            mant = 0;
            exp += 1u;
        }
        halfBits = (exp << 10) | (mant >> 13);
    }
    out.bits = sign | halfBits;
    return out;
}

}  // namespace axpyi_alpha

#endif  // AXPYI_ALPHA_H_
