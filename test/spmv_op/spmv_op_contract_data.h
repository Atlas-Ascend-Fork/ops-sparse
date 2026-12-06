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

// Shared host-side matrix and cancellation fixtures; independent of NPU execution.
#ifndef TEST_SPMV_OP_CONTRACT_DATA_H_
#define TEST_SPMV_OP_CONTRACT_DATA_H_
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "fill.h"

namespace sparse_test {
inline long double SpmvAccurateSum(const std::vector<long double>& terms) {
    std::vector<long double> partials;
    for (long double value : terms) {
        size_t write = 0;
        for (long double previous : partials) {
            if (std::fabs(value) < std::fabs(previous)) std::swap(value, previous);
            const long double high = value + previous;
            const long double low = previous - (high - value);
            if (low != 0) partials[write++] = low;
            value = high;
        }
        partials.resize(write); partials.push_back(value);
    }
    long double result = 0;
    for (long double partial : partials) result += partial;
    return result;
}
inline CsrMatrix SpmvContractShape(const std::string& pattern) {
    CsrMatrix csr;
    csr.rows = 67;
    csr.cols = 113;
    if (pattern == "zero_rows") csr.rows = 0;
    if (pattern == "zero_cols") csr.cols = 0;
    if (pattern.find("benchmark_") == 0) csr.rows = 4097;
    if (pattern == "benchmark_short") csr.cols = 8191;
    if (pattern == "long" || pattern == "benchmark_skew") csr.cols = 65537;
    if (pattern == "tile_edges") { csr.rows = 259; csr.cols = 49153; }
    if (pattern == "long_cancel") { csr.rows = 7; csr.cols = 20865; }
    return csr;
}
inline int SpmvContractRowCount(const std::string& pattern, int64_t row, int64_t cols) {
    if (cols == 0 || pattern == "empty") return 0;
    if (pattern == "single") return row == 3 ? 1 : 0;
    if (pattern == "cancel") return row % 7 == 0 ? 0 : 66;
    if (pattern == "midpoint") return 2;
    if (pattern == "long_cancel") {
        constexpr int lengths[] = {127, 128, 129, 4095, 4096, 4097, 8193};
        return lengths[row];
    }
    int count = row % 7 == 0 ? 0 : (row % 13) + 1;
    if (row == 33) count = (pattern == "long" || pattern == "benchmark_skew") ? 65537 : 113;
    if (pattern == "tile_edges") {
        if (row == 3) count = 6;
        if (row == 66) count = 4095;
        if (row == 129) count = 4096;
        if (row == 130 || row == 221) count = 4097;
    }
    return count;
}
inline float SpmvContractValue(const std::string& pattern, int64_t row, int entry) {
    if (pattern == "cancel") {
        return (entry % 2 ? -1.0f : 1.0f) * (entry % 3 ? 128.0f : 0.000244140625f);
    }
    if (pattern == "midpoint") {
        const float halfQuantum = row % 4 < 2 ? 0.00048828125f : 0.00390625f;
        const float start = row % 8 < 4 ? 1.0f : 1.0f + 2.0f * halfQuantum;
        return (row % 2 ? -1.0f : 1.0f) * (entry == 0 ? start : halfQuantum);
    }
    return static_cast<float>((entry * 11 + row * 7) % 31 - 15) / 16.0f;
}
inline CsrMatrix SpmvContractMatrix(const std::string& pattern) {
    CsrMatrix csr = SpmvContractShape(pattern);
    if (csr.cols == 0) {
        csr.rowOffsets.assign(static_cast<size_t>(csr.rows) + 1, 0);
        return csr;
    }
    csr.rowOffsets.push_back(0);
    for (int64_t row = 0; row < csr.rows; ++row) {
        const int count = SpmvContractRowCount(pattern, row, csr.cols);
        for (int entry = 0; entry < count; ++entry) {
            // A nonmonotonic permutation gives legal unsorted, unique columns.
            static constexpr int32_t windowEdges[] = {0, 24575, 24576, 24577, 49151, 49152};
            csr.colIndices.push_back(pattern == "tile_edges" && row == 3 ? windowEdges[entry] :
                (entry * 37 + static_cast<int>(row) * 17) % csr.cols);
            csr.values.push_back(SpmvContractValue(pattern, row, entry));
        }
        csr.rowOffsets.push_back(static_cast<int32_t>(csr.values.size()));
    }
    csr.nnz = static_cast<int64_t>(csr.values.size());
    return csr;
}
inline void SpmvLongCancellationRow(CsrMatrix& csr, std::vector<float>& x, aclDataType type, int64_t row) {
    const int32_t begin = csr.rowOffsets[row], count = csr.rowOffsets[row + 1] - begin;
    const float large = type == ACL_FLOAT16 ? 65504.0f : std::ldexp(1.0f, 56);
    const float tiny = type == ACL_FLOAT16 ? std::ldexp(1.0f, -24) :
        std::ldexp(1.0f, row % 3 == 0 ? -133 : (row % 3 == 1 ? -61 : -60));
    for (int32_t j = 0; j < count; ++j) {
        const int32_t group = (j / 4) * 4;
        float value = 0;
        if (group + 2 < count) {
            if (j % 4 == 0) value = large;
            if (j % 4 == 1) value = tiny;
            if (j % 4 == 2) value = -large;
        }
        csr.values[begin + j] = value;
        if (type == ACL_FLOAT16) {
            // Disjoint columns keep X magnitudes independently encoded
            // for every product, with no duplicate CSR column indices.
            csr.colIndices[begin + j] = begin + j;
            x[begin + j] = (j % 4 == 1) ? tiny : (value == 0 ? 1.0f : large);
        }
    }
}
inline void SpmvLongCancellationCounterexample(CsrMatrix& csr, std::vector<float>& x) {
    // seed=123, shuffle iteration=66: original CSR Dot2 retains
    // 2^-48, while the rejected uncompensated-range tree returns 0.
    // Freeze the permutation rather than relying on std::shuffle.
    constexpr int permutation[128] = {
        47, 79, 107, 36, 78, 109, 11, 23, 51, 44, 16, 26, 69, 118, 56, 81,
        53, 74, 89, 88, 68, 83, 126, 34, 87, 30, 6, 100, 48, 42, 29, 37,
        113, 86, 67, 119, 38, 60, 4, 101, 92, 127, 103, 54, 72, 62, 117, 31,
        73, 1, 57, 28, 84, 70, 3, 122, 65, 46, 111, 120, 15, 58, 96, 115,
        61, 93, 95, 8, 25, 21, 5, 90, 98, 17, 55, 116, 105, 12, 32, 27,
        108, 102, 80, 7, 50, 121, 39, 35, 22, 41, 77, 124, 13, 97, 91, 75,
        114, 112, 82, 18, 59, 10, 20, 99, 63, 94, 49, 19, 40, 52, 71, 110,
        0, 64, 33, 2, 125, 85, 104, 76, 24, 123, 66, 45, 14, 9, 106, 43
    };
    const int32_t begin = csr.rowOffsets[1]; // The 128-entry row.
    for (int j = 0; j < 128; ++j) {
        const int entry = permutation[j];
        csr.values[begin + j] = entry < 63 ? 65504.0f :
            (entry < 126 ? -65504.0f : (entry == 126 ? std::ldexp(1.0f, -24) : 0.0f));
        x[begin + j] = entry < 126 ? 65504.0f :
            (entry == 126 ? std::ldexp(1.0f, -24) : 1.0f);
    }
}
inline void SpmvPrepareLongCancellation(CsrMatrix& csr, std::vector<float>& x, aclDataType type) {
    std::fill(x.begin(), x.end(), 1.0f);
    for (int64_t row = 0; row < csr.rows; ++row) SpmvLongCancellationRow(csr, x, type, row);
    if (type == ACL_FLOAT16) SpmvLongCancellationCounterexample(csr, x);
}
} // namespace sparse_test
#endif
