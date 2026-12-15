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
#ifndef TEST_SPMV_OP_ARCH35_PREPROCESS_TESTS_H_
#define TEST_SPMV_OP_ARCH35_PREPROCESS_TESTS_H_
#include "securec.h"
#include <numeric>
#include <type_traits>
#include "../spmv_op_contract_session.h"
#include "../spmv_op_acl_fixture.h"

// Exercise preprocessing metadata without allocating fictitious >I32 NNZ data.
extern "C" void spmv_op_preprocess_kernel_do(
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, uint32_t, int32_t, void*);

namespace sparse_test {
class SpMVOpReview5 : public SpmvOpAclTest {};
inline std::vector<int32_t> SpmvPreprocessExpectedBins(
    const std::vector<int64_t>& rows, const std::vector<int32_t>& order, uint32_t blocks)
{
    const auto m = static_cast<int32_t>(order.size());
    std::vector<int32_t> bins(blocks + 1, m);
    bins[0] = 0;
    if (m == 0) { std::fill(bins.begin(), bins.end(), 0); return bins; }
    const auto total = static_cast<unsigned __int128>(rows.back() - rows.front());
    const auto target = blocks == 0 ? 0 : (total + blocks - 1) / blocks;
    unsigned __int128 consumed = 0;
    uint32_t bin = 1;
    for (int32_t i = 0; i < m; ++i) {
        consumed += rows[order[i] + 1] - rows[order[i]];
        if (bin < blocks && consumed >= target * bin) { bins[bin++] = i + 1; }
    }
    return bins;
}

template <typename RowT>
void SpmvCheckPreprocessMetadata(aclrtStream stream, const std::vector<int64_t>& rows, uint32_t blocks)
{
    const int32_t m = static_cast<int32_t>(rows.size()) - 1;
    std::vector<RowT> packed(rows.begin(), rows.end());
    auto deviceRows = DeviceBuffer::copyFrom(packed.data(), packed.size() * sizeof(RowT));
    SpmvOpWorkspaceLayout layout; layout.Compute(m, blocks);
    constexpr size_t guard = 64;
    std::vector<uint8_t> bytes(layout.totalBytes + 2 * guard, 0xA5);
    auto workspace = DeviceBuffer::copyFrom(bytes.data(), bytes.size());
    auto* data = static_cast<uint8_t*>(workspace.get()) + guard;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    spmv_op_preprocess_kernel_do(m == 0 ? nullptr : static_cast<uint8_t*>(deviceRows.get()),
        data + layout.reorderOffset, data + layout.tmpReorderOffset,
        data + layout.scratchOffset, data + layout.tmpScratchOffset, data + layout.binEdgeOffset,
        m, blocks, std::is_same_v<RowT, int32_t> ? SPMV_OP_IDX_RT_I32 : SPMV_OP_IDX_RT_I64, stream);
    const auto launchStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    const auto syncStatus = aclrtSynchronizeStream(stream);
    ASSERT_EQ(launchStatus, ACL_SUCCESS); ASSERT_EQ(syncStatus, ACL_SUCCESS);
    workspace.copyToHost(bytes.data(), bytes.size());
    std::vector<int32_t> order(m), bins(blocks + 1), expected(m);
    if (!order.empty()) {
        const auto orderCopyStatus = memcpy_s(order.data(), order.size() * sizeof(int32_t),
            bytes.data() + guard + layout.reorderOffset, order.size() * sizeof(int32_t));
        if (orderCopyStatus != EOK) {
            FAIL() << "workspace order copy failed: " << orderCopyStatus;
        }
    }
    const auto binCopyStatus = memcpy_s(bins.data(), bins.size() * sizeof(int32_t),
        bytes.data() + guard + layout.binEdgeOffset, bins.size() * sizeof(int32_t));
    if (binCopyStatus != EOK) {
        FAIL() << "workspace bin copy failed: " << binCopyStatus;
    }
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](int32_t a, int32_t b) {
        return rows[a + 1] - rows[a] > rows[b + 1] - rows[b];
    });
    EXPECT_EQ(order, expected); EXPECT_EQ(bins, SpmvPreprocessExpectedBins(rows, expected, blocks));
    std::vector<bool> writable(bytes.size(), false);
    const auto allow = [&](size_t offset, size_t size) {
        std::fill(writable.begin() + guard + offset, writable.begin() + guard + offset + size, true);
    };
    for (auto offset : {layout.reorderOffset, layout.tmpReorderOffset, layout.scratchOffset, layout.tmpScratchOffset}) {
        allow(offset, static_cast<size_t>(m) * sizeof(int32_t));
    }
    allow(layout.binEdgeOffset, bins.size() * sizeof(int32_t));
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (!writable[i]) { ASSERT_EQ(bytes[i], 0xA5) << "workspace guard/padding byte " << i; }
    }
    std::vector<RowT> unchanged(packed.size()); deviceRows.copyToHost(unchanged.data(), unchanged.size() * sizeof(RowT));
    EXPECT_EQ(unchanged, packed);
}

TEST_F(SpMVOpReview5, Arch35CachedRowLengthMetadata)
{
    auto& env = Env();
    for (int base : {0, 1}) {
        for (uint32_t blocks : {1u, 2u, 17u, 64u}) {
            for (auto rows : {std::vector<int64_t>{0}, std::vector<int64_t>{0, 3, 3, 10, 10, 17, 20, 20},
                std::vector<int64_t>{0, INT32_MAX - 1, INT32_MAX - 1}}) {
                for (auto& value : rows) { value += base; }
                ASSERT_NO_FATAL_FAILURE(SpmvCheckPreprocessMetadata<int32_t>(env.stream(), rows, blocks));
                ASSERT_NO_FATAL_FAILURE(SpmvCheckPreprocessMetadata<int64_t>(env.stream(), rows, blocks));
            }
            std::vector<int64_t> widePrefix{base, int64_t{INT32_MAX} + base,
                int64_t{INT32_MAX} + base + 1, int64_t{INT32_MAX} * 2 + base};
            ASSERT_NO_FATAL_FAILURE(SpmvCheckPreprocessMetadata<int64_t>(env.stream(), widePrefix, blocks));
        }
    }
}

TEST_F(SpMVOpReview5, Arch35WideI64RowLengthFallback)
{
    auto& env = Env();
    for (int base : {0, 1}) {
        for (uint32_t blocks : {1u, 2u, 17u, 64u}) {
            std::vector<int64_t> rows{base, int64_t{INT32_MAX} + base + 1,
                int64_t{INT32_MAX} + base + 1, INT64_MAX - 2 + base, INT64_MAX - 1 + base};
            ASSERT_NO_FATAL_FAILURE(SpmvCheckPreprocessMetadata<int64_t>(env.stream(), rows, blocks));
        }
    }
}
} // namespace sparse_test
#endif
