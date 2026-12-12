/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include "fill.h"
#include "gather_golden.h"
#include "gather_param.h"

namespace sparse_test {

// Raw bit payload generator for tests that carry FP16/BF16/COMPLEX64 values as
// uint16_t/uint64_t.  Numeric generation must not be used for these payloads:
// a negative float cast to an unsigned type is undefined and only a few
// degenerate bit patterns would be covered.
template <typename T>
inline std::vector<T> makeBitPayloads(int64_t count, uint32_t seed)
{
    static_assert(std::is_integral<T>::value, "makeBitPayloads requires an integer payload type");
    std::mt19937 rng(seed);
    std::vector<T> payloads(static_cast<std::size_t>(count));
    for (auto& payload : payloads) {
        if constexpr (sizeof(T) == sizeof(uint64_t)) {
            payload = static_cast<T>((static_cast<uint64_t>(rng()) << 32U) | static_cast<uint64_t>(rng()));
        } else {
            payload = static_cast<T>(rng());
        }
    }
    return payloads;
}

template <typename T>
inline std::vector<T> makeGatherPayloads(int64_t count, uint32_t seed)
{
    if constexpr (std::is_same_v<T, uint16_t> || std::is_same_v<T, uint64_t>) {
        return makeBitPayloads<T>(count, seed);
    } else {
        return makeDense<T>(count, -2.0, 2.0, seed);
    }
}

template <typename Value, typename Index>
struct GatherHostCase {
    std::vector<Value> values;
    std::vector<Index> indices;
    std::vector<Value> expected;
};

template <typename Value, typename Index>
GatherHostCase<Value, Index> makeGatherHostCase(const GatherTestParam& p)
{
    GatherHostCase<Value, Index> data;
    data.values = makeGatherPayloads<Value>(p.vec_size, p.seed);
    data.indices.resize(p.nnz);
    std::mt19937 rng(p.seed);
    std::uniform_int_distribution<Index> indexDist(p.idx_base, p.vec_size - 1 + p.idx_base);
    for (auto& index : data.indices) {
        index = indexDist(rng);
    }
    data.expected = GatherGolden<Value, Index>(data.values, data.indices, p.idx_base);
    return data;
}

} // namespace sparse_test
