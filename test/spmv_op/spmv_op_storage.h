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

/**
 * Independent IEEE round-to-nearest-even storage conversion for test inputs.
 */
#ifndef TEST_SPMV_OP_STORAGE_H_
#define TEST_SPMV_OP_STORAGE_H_
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include "securec.h"
#include <vector>
#include "acl/acl.h"
namespace sparse_test {
inline uint32_t SpmvFloatBits(float value) {
    uint32_t bits;
    if (memcpy_s(&bits, sizeof(bits), &value, sizeof(bits)) != EOK) {
        throw std::runtime_error("FP32 bit encoding copy failed");
    }
    return bits;
}
inline float SpmvBitsFloat(uint32_t bits) {
    float value;
    if (memcpy_s(&value, sizeof(value), &bits, sizeof(value)) != EOK) {
        throw std::runtime_error("FP32 bit decoding copy failed");
    }
    return value;
}
inline uint16_t SpmvEncode16(float value, aclDataType type) {
    const uint32_t bits = SpmvFloatBits(value);
    if (type == ACL_BF16) {
        if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((bits >> 16) | 0x40U);
        return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t mantissa = bits & 0x7fffffU;
    const int exponent = static_cast<int>((bits >> 23) & 255U) - 127;
    if (exponent == 128) return static_cast<uint16_t>(sign | 0x7c00U | (mantissa ? 0x200U : 0));
    if (exponent > 15) return static_cast<uint16_t>(sign | 0x7c00U);
    if (exponent < -25) return static_cast<uint16_t>(sign);
    if (exponent < -14) {
        const uint32_t significand = mantissa | 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(-exponent - 1);
        const uint32_t rounded = (significand + ((1U << (shift - 1)) - 1U) + ((significand >> shift) & 1U)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t rounded = mantissa + 0xfffU + ((mantissa >> 13) & 1U);
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exponent + 15) << 10) + (rounded >> 13)));
}
inline float SpmvDecode16(uint16_t bits, aclDataType type) {
    if (type == ACL_BF16) return SpmvBitsFloat(static_cast<uint32_t>(bits) << 16);
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
    uint32_t exponent = (bits >> 10) & 31U, mantissa = bits & 1023U;
    if (exponent == 31) return SpmvBitsFloat(sign | 0x7f800000U | (mantissa << 13));
    if (exponent == 0) return std::copysign(std::ldexp(static_cast<float>(mantissa), -24), sign ? -1.0f : 1.0f);
    return SpmvBitsFloat(sign | ((exponent + 112U) << 23) | (mantissa << 13));
}
inline size_t SpmvStorageBytes(aclDataType type) { return type == ACL_FLOAT ? 4 : 2; }
inline std::vector<uint8_t> SpmvPack(const std::vector<float>& values, aclDataType type) {
    std::vector<uint8_t> bytes(values.size() * SpmvStorageBytes(type));
    for (size_t i = 0; i < values.size(); ++i) {
        if (type == ACL_FLOAT) {
            if (memcpy_s(bytes.data() + i * sizeof(float), sizeof(float), &values[i], sizeof(float)) != EOK) {
                throw std::runtime_error("FP32 storage packing copy failed");
            }
        } else {
            const uint16_t bits = SpmvEncode16(values[i], type);
            if (memcpy_s(bytes.data() + i * sizeof(bits), sizeof(bits), &bits, sizeof(bits)) != EOK) {
                throw std::runtime_error("16-bit storage packing copy failed");
            }
        }
    }
    return bytes;
}
inline std::vector<float> SpmvUnpack(const std::vector<uint8_t>& bytes, aclDataType type) {
    std::vector<float> values(bytes.size() / SpmvStorageBytes(type));
    for (size_t i = 0; i < values.size(); ++i) {
        if (type == ACL_FLOAT) {
            if (memcpy_s(&values[i], sizeof(float), bytes.data() + i * sizeof(float), sizeof(float)) != EOK) {
                throw std::runtime_error("FP32 storage unpacking copy failed");
            }
        } else {
            uint16_t bits;
            if (memcpy_s(&bits, sizeof(bits), bytes.data() + i * sizeof(bits), sizeof(bits)) != EOK) {
                throw std::runtime_error("16-bit storage unpacking copy failed");
            }
            values[i] = SpmvDecode16(bits, type);
        }
    }
    return values;
}
inline std::vector<float> SpmvQuantize(const std::vector<float>& values, aclDataType type) {
    return SpmvUnpack(SpmvPack(values, type), type);
}
} // namespace sparse_test
#endif
