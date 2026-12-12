/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <pthread.h>
#include <random>
#include <thread>
#include <vector>

namespace {
// Execute the device helper on all lanes, including inactive tail lanes. Each
// collective publishes its inputs and waits for all reads before reusing them.
constexpr unsigned kLanes = 32;
struct CpuWarp {
    pthread_barrier_t barrier{};
    std::array<int32_t, kLanes> inputs{};
};
thread_local CpuWarp *warp;
thread_local unsigned laneId;

int32_t ShuffleUp(int32_t value, unsigned delta)
{
    warp->inputs[laneId] = value;
    pthread_barrier_wait(&warp->barrier);
    const auto result = warp->inputs[laneId >= delta ? laneId - delta : laneId];
    pthread_barrier_wait(&warp->barrier);
    return result;
}

uint32_t Ballot(bool predicate)
{
    warp->inputs[laneId] = predicate;
    pthread_barrier_wait(&warp->barrier);
    uint32_t mask = 0;
    for (unsigned i = 0; i < kLanes; ++i) {
        mask |= static_cast<uint32_t>(warp->inputs[i]) << i;
    }
    pthread_barrier_wait(&warp->barrier);
    return mask;
}
} // namespace

#define asc_shfl_up ShuffleUp
#define asc_ballot Ballot
#define __gm__
#define __simt_callee__
#include "../../../sparse/csrgeam2/arch35/ccsrgeam2_short_row.h"
#include "../../../sparse/csrgeam2/arch35/ccsrgeam2_paired_suffix.h"
#include "../../../sparse/csrgeam2/arch35/csrgeam2_validate.h"
#undef __simt_callee__
#undef __gm__
#undef asc_ballot
#undef asc_shfl_up

namespace {
constexpr int kBeginA = 2, kBeginB = 3, kOut = 2, kCapacity = 320;
struct RowCase {
    int bases;
    std::vector<int32_t> a, b;
    std::vector<float> va, vb;
    std::array<int32_t, kCapacity> cols;
    std::array<float, kCapacity * 2> vals;
    std::array<bool, kLanes> handled{};
    Ccsrgeam2Coefficient alpha, beta;
};

void AddCase(std::vector<RowCase> &rows, const std::vector<int32_t> &a, const std::vector<int32_t> &b, int bases)
{
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const float inputs[]{0.0F, -0.0F, 3.0F, -4.0F, inf, -inf, nan};
    RowCase row{};
    row.bases = bases;
    row.alpha = {1.0F, -1.0F};
    row.beta = bases & 1 ? Ccsrgeam2Coefficient{0.0F, 0.0F} : Ccsrgeam2Coefficient{-1.0F, 1.0F};
    row.a.resize(kBeginA, -77);
    row.b.resize(kBeginB, -77);
    for (unsigned i = 0; i < a.size(); ++i) {
        row.a.push_back(a[i] + (bases & 1));
        row.b.push_back(b[i] + ((bases >> 1) & 1));
    }
    row.va.resize(2 * row.a.size());
    row.vb.resize(2 * row.b.size());
    for (unsigned i = 0; i < row.va.size(); ++i) row.va[i] = inputs[i % 7];
    for (unsigned i = 0; i < row.vb.size(); ++i) row.vb[i] = inputs[(i + 2) % 7];
    row.cols.fill(-77);
    row.vals.fill(-77);
    rows.push_back(std::move(row));
}

void CheckRow(const RowCase &r)
{
    const int ba = r.bases & 1, bb = (r.bases >> 1) & 1, bc = r.bases >> 2;
    const int length = static_cast<int>(r.a.size()) - kBeginA;
    bool ordered = true;
    for (int i = 1; i < length; ++i) {
        ordered &= std::max(r.a[kBeginA + i - 1] - ba, r.b[kBeginB + i - 1] - bb) <
                   std::min(r.a[kBeginA + i] - ba, r.b[kBeginB + i] - bb);
    }
    for (bool handled : r.handled) ASSERT_EQ(handled, ordered);
    std::array<int32_t, kCapacity> wantCols;
    std::array<float, kCapacity * 2> wantVals;
    wantCols.fill(-77);
    wantVals.fill(-77);
    // Rejection must occur before any store; accepted rows must exactly match
    // the independently tested two-cursor merge, including output guards.
    if (ordered) {
        Ccsrgeam2MergeRow(kBeginA, kBeginA + length, kBeginB, kBeginB + length, kOut,
            r.a.data(), r.va.data(), r.b.data(), r.vb.data(), wantCols.data(), wantVals.data(),
            ba, bb, bc, r.alpha, r.beta);
    }
    EXPECT_EQ(r.cols, wantCols);
    for (unsigned i = 0; i < wantVals.size(); ++i) {
        if (std::isnan(wantVals[i])) {
            EXPECT_TRUE(std::isnan(r.vals[i]));
        } else {
            EXPECT_EQ(std::memcmp(&r.vals[i], &wantVals[i], sizeof(float)), 0);
        }
    }
}
} // namespace

TEST(Ccsrgeam2Host, ShortRankPairsMatchSortedMergeOrLeaveOutputUntouched)
{
    std::mt19937 random(950);
    std::vector<RowCase> rows;
    for (int bases = 0; bases < 8; ++bases) {
        for (int length : {0, 1, 2, 7, 8, 16, 31, 32}) {
            std::vector<int32_t> a(length), b(length);
            for (int i = 0; i < length; ++i) {
                a[i] = INT32_MAX - 128 + 3 * i + (i % 3 == 0);
                b[i] = INT32_MAX - 128 + 3 * i + (i % 3 == 1);
            }
            AddCase(rows, a, b, bases);
            for (int rotation : {0, 1, 17, 64}) {
                for (int i = 0; i < length; ++i) {
                    a[i] = (rotation + 2 * i) % 67;
                    b[i] = (rotation + 2 * i + (i >= length / 2)) % 67;
                }
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                AddCase(rows, a, b, bases);
            }
            std::vector<int> domain(96);
            std::iota(domain.begin(), domain.end(), 0);
            for (auto *keys : {&a, &b}) {
                std::shuffle(domain.begin(), domain.end(), random);
                std::copy_n(domain.begin(), length, keys->begin());
                std::sort(keys->begin(), keys->end());
            }
            AddCase(rows, a, b, bases);
        }
        AddCase(rows, {0, 2, 8}, {2, 7, 10}, bases);  // Tie across adjacent pairs.
        AddCase(rows, {0, INT32_MAX - 1}, {1, INT32_MAX - 1}, bases);
    }
    CpuWarp shared;
    ASSERT_EQ(pthread_barrier_init(&shared.barrier, nullptr, kLanes), 0);
    std::array<std::thread, kLanes> workers;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
        workers[lane] = std::thread([&, lane]() {
            warp = &shared;
            laneId = lane;
            for (auto &r : rows) {
                r.handled[lane] = Ccsrgeam2TryShortRow(kBeginA, kBeginB, r.a.size() - kBeginA, kOut, lane,
                    r.a.data(), r.va.data(), r.b.data(), r.vb.data(), r.cols.data(), r.vals.data(),
                    r.bases & 1, (r.bases >> 1) & 1, r.bases >> 2, r.alpha, r.beta);
            }
        });
    }
    for (auto &worker : workers) worker.join();
    ASSERT_EQ(pthread_barrier_destroy(&shared.barrier), 0);
    for (const auto &row : rows) CheckRow(row);
}

namespace {
void BuildPairedSuffixCases(std::vector<RowCase> &rows, std::vector<bool> &expected, std::vector<int32_t> &unions)
{
    auto add = [&](const std::vector<int32_t> &a, const std::vector<int32_t> &b, int bases, bool accepted) {
        std::vector<int32_t> merged(a.size() + b.size());
        const auto end = std::set_union(a.begin(), a.end(), b.begin(), b.end(), merged.begin());
        unions.push_back(static_cast<int32_t>(end - merged.begin()));
        expected.push_back(accepted);
        AddCase(rows, a, b, bases);
    };
    std::mt19937 rng(7133);
    for (int bases = 0; bases < 8; ++bases) {
        for (int tail : {1, 17, 31, 32, 33, 63, 64, 65}) {
            // Leave visible gaps in the common prefix. Either input can own
            // either coordinate of each pair, independently across warp tiles.
            std::vector<int32_t> a, b;
            for (int i = 0; i < 75; ++i) a.push_back(3 * i);
            b = a;
            int first = INT32_MAX - 2 * tail;
            for (int i = 0; i < tail; ++i) {
                const int reverse = rng() & 1;
                a.push_back(first + 2 * i + reverse);
                b.push_back(first + 2 * i + 1 - reverse);
            }
            add(a, b, bases, tail <= 64);
            if (tail > 1) {
                // Same union and cardinality, different pair ownership: one
                // input now owns both keys in the middle output pair.
                for (int i = tail - 2; i < tail; ++i) {
                    a[75 + i] = first + 2 * (tail - 2) + (i - (tail - 2));
                    b[75 + i] = a[75 + i] + 2;
                }
                add(a, b, bases, false);
            }
        }
        // A prefix key reaches into the other suffix and replaces a missing prefix match.
        add({0, 2, 4, 6}, {0, 4, 5, 7}, bases, false);
        add({0, 4, 5, 7}, {0, 2, 4, 6}, bases, false);
        add({}, {}, bases, false);
        add({1, 9}, {1, 9}, bases, false);
        add({1, 9}, {2, 10}, bases, false);
    }
}

void RunPairedSuffixWarp(std::vector<RowCase> &rows, const std::vector<int32_t> &unions)
{
    CpuWarp shared;
    ASSERT_EQ(pthread_barrier_init(&shared.barrier, nullptr, kLanes), 0);
    std::array<std::thread, kLanes> workers;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
        workers[lane] = std::thread([&, lane]() {
            warp = &shared;
            laneId = lane;
            for (size_t i = 0; i < rows.size(); ++i) {
                auto &r = rows[i];
                r.handled[lane] = Ccsrgeam2TryPairedSuffix(kBeginA, kBeginB, r.a.size() - kBeginA, unions[i],
                    kOut, lane, r.a.data(), r.va.data(), r.b.data(), r.vb.data(), r.cols.data(), r.vals.data(),
                    r.bases & 1, (r.bases >> 1) & 1, r.bases >> 2, r.alpha, r.beta);
            }
        });
    }
    for (auto &worker : workers) worker.join();
    ASSERT_EQ(pthread_barrier_destroy(&shared.barrier), 0);
}

void VerifyPairedSuffixRow(const RowCase &r, bool expectAccepted)
{
    for (const bool accepted : r.handled) ASSERT_EQ(accepted, expectAccepted);
    std::array<int32_t, kCapacity> cols;
    std::array<float, kCapacity * 2> vals;
    cols.fill(-77);
    vals.fill(-77);
    if (expectAccepted) {
        Ccsrgeam2MergeRow(kBeginA, r.a.size(), kBeginB, r.b.size(), kOut,
            r.a.data(), r.va.data(), r.b.data(), r.vb.data(), cols.data(), vals.data(),
            r.bases & 1, (r.bases >> 1) & 1, r.bases >> 2, r.alpha, r.beta);
    }
    EXPECT_EQ(cols, r.cols);
    for (size_t j = 0; j < vals.size(); ++j) {
        if (std::isnan(vals[j])) EXPECT_TRUE(std::isnan(r.vals[j]));
        else EXPECT_EQ(std::memcmp(&vals[j], &r.vals[j], sizeof(float)), 0);
    }
}

void CheckFlatColumnsTail(const std::vector<int32_t> &offsets, int base, int a, int b)
{
    for (int c = -1; c <= 4; ++c) {
        for (int d = -1; d <= 4; ++d) {
            const int32_t col[] = {a + base, b + base, c + base, d + base};
            const bool expected = a >= 0 && a < b && b < c && c < 4 && d >= 0 && d < 4;
            bool actual = true;
            for (unsigned lane = 0; lane < 3; ++lane) {
                actual &= Csrgeam2FlatColumnsOrdered(offsets.data(), col, 5, 4, 4, base, lane, 3);
            }
            ASSERT_EQ(actual, expected);
        }
    }
}
} // namespace

TEST(Ccsrgeam2Host, PairedSuffixProvesThePrefixBeforeWriting)
{
    std::vector<RowCase> rows;
    std::vector<bool> expected;
    std::vector<int32_t> unions;
    BuildPairedSuffixCases(rows, expected, unions);
    RunPairedSuffixWarp(rows, unions);
    for (size_t i = 0; i < rows.size(); ++i) {
        SCOPED_TRACE(i);
        VerifyPairedSuffixRow(rows[i], expected[i]);
    }
}

TEST(Ccsrgeam2Host, FourDisjointTilesPreserveMergeOrderAndOutputGuards)
{
    constexpr int width = 128, first = 17;
    std::mt19937 gen(6509);
    for (int bases = 0; bases < 8; ++bases) {
        for (int layout = 0; layout < 3; ++layout) {
            std::vector<int32_t> keys(2 * width);
            std::iota(keys.begin(), keys.end(), first);
            if (layout == 0) {
                std::stable_partition(keys.begin(), keys.end(), [](int col) { return col % 2 == 0; });
            } else if (layout == 1) {
                std::shuffle(keys.begin(), keys.end(), gen);
            }
            std::vector<int32_t> a(keys.begin(), keys.begin() + width), b(keys.begin() + width, keys.end());
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::vector<RowCase> rows;
            AddCase(rows, a, b, bases);
            const auto &r = rows.front();
            for (int out : {1, 2}) {
                alignas(16) std::array<int32_t, kCapacity> cols, expectedCols;
                alignas(16) std::array<float, 2 * kCapacity> vals, expectedVals;
                cols.fill(-77);
                vals.fill(-77);
                expectedCols = cols;
                expectedVals = vals;
                const int ba = bases & 1, bb = (bases >> 1) & 1, bc = bases >> 2;
                for (unsigned lane = 0; lane < kLanes; ++lane) {
                    ASSERT_EQ(Ccsrgeam2WriteFourDisjointTiles(kBeginA, kBeginB, out, first, lane,
                        r.a.data(), r.va.data(), r.b.data(), r.vb.data(), cols.data(), vals.data(),
                        ba, bb, bc, r.alpha, r.beta), out == 2);
                }
                if (out == 2) {
                    Ccsrgeam2MergeRow(kBeginA, kBeginA + width, kBeginB, kBeginB + width, out,
                        r.a.data(), r.va.data(), r.b.data(), r.vb.data(), expectedCols.data(), expectedVals.data(),
                        ba, bb, bc, r.alpha, r.beta);
                }
                ASSERT_EQ(cols, expectedCols);
                for (size_t i = 0; i < vals.size(); ++i) {
                    if (std::isnan(expectedVals[i])) ASSERT_TRUE(std::isnan(vals[i]));
                    else ASSERT_EQ(std::memcmp(&vals[i], &expectedVals[i], sizeof(float)), 0);
                }
            }
        }
    }
}

TEST(Ccsrgeam2Host, FlatColumnChecksRespectEmptyRowsAndIndependentBases)
{
    for (int base = 0; base < 2; ++base) {
        std::vector<int32_t> offsets{base, base + 3, base + 3, base + 3, base + 4, base + 4};
        for (int a = -1; a <= 4; ++a) {
            for (int b = -1; b <= 4; ++b) {
                CheckFlatColumnsTail(offsets, base, a, b);
            }
        }
        const int32_t extremes[] = {INT32_MIN, 0, 1, INT32_MAX};
        EXPECT_FALSE(Csrgeam2FlatColumnsOrdered(offsets.data(), extremes, 5, 4, 4, base, 0, 1));
        EXPECT_TRUE(Csrgeam2FlatColumnsOrdered(offsets.data(), nullptr, 5, 4, 0, base, 0, 1));
    }
}

TEST(Ccsrgeam2Host, CheckedDenseAndSparseRowsHaveTheSameUnionCount)
{
    constexpr int n = 5;
    for (int ba : {0, 1}) for (int bb : {0, 1}) for (int bc : {0, 1}) {
        for (int maskA = 0; maskA < 1 << n; ++maskA) for (int maskB = 0; maskB < 1 << n; ++maskB) {
            std::vector<int32_t> a, b;
            for (int i = 0; i < n; ++i) {
                if (maskA & (1 << i)) a.push_back(ba + i);
                if (maskB & (1 << i)) b.push_back(bb + i);
            }
            const int32_t ra[] = {ba, ba + int(a.size())}, rb[] = {bb, bb + int(b.size())};
            int32_t rc[] = {bc, bc + __builtin_popcount(unsigned(maskA | maskB))};
            Csrgeam2ValidationTilingData t{1, n, int(a.size()), int(b.size()), ba, bb, bc, 1, 1, 1};
            const uint32_t expected = uint32_t(rc[1] - bc);
            ASSERT_EQ(Csrgeam2ValidateRow<true>(ra, a.data(), rb, b.data(), rc, 0, t), expected);
            ++rc[1];
            ASSERT_EQ(Csrgeam2ValidateRow<true>(ra, a.data(), rb, b.data(), rc, 0, t), kCsrgeam2InvalidCsr);
        }
    }
}
