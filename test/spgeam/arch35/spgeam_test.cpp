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

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "aclsparse_handle_internal.h"
#include "descriptor_manager.h"
#include "acl_test_fixture.h"

namespace {
using sparse_test::DeviceBuffer;
using sparse_test::SpMatManager;
constexpr auto OK = ACL_SPARSE_STATUS_SUCCESS;
constexpr auto invalid = ACL_SPARSE_STATUS_INVALID_VALUE;
constexpr auto unsupported = ACL_SPARSE_STATUS_NOT_SUPPORTED;
constexpr auto noTranspose = ACL_SPARSE_OP_NON_TRANSPOSE;

struct Plan {
    aclsparseSpGEAMDescr_t p = nullptr;
    ~Plan()
    {
        if (p != nullptr) {
            (void)aclsparseSpGEAM_destroyDescr(p);
        }
    }
};

template<typename T>
DeviceBuffer Upload(const std::vector<T> &v)
{
    return DeviceBuffer::copyFrom(v.data(), sizeof(T) * v.size());
}

template<typename T>
std::vector<T> Download(const DeviceBuffer &d)
{
    std::vector<T> result(d.size() / sizeof(T));
    d.copyToHost(result.data(), d.size());
    return result;
}

void AppendValue(std::vector<float> &v, bool complex, float re, float im)
{
    v.push_back(re);
    if (complex) {
        v.push_back(im);
    }
}

template<typename I>
struct MergeCase {
    std::vector<I> ra, rb, expectedRow, ca, cb, expectedCol;
    std::vector<float> va, vb, expected;
};

template<typename I>
void AppendActiveMergeRow(MergeCase<I> &mc, bool complex, int base, bool inactiveA, bool inactiveB)
{
    mc.ca.insert(mc.ca.end(), {I(base), I(base + 2)});
    mc.cb.insert(mc.cb.end(), {I(base), I(base + 3)});
    AppendValue(mc.va, complex, inactiveA ? std::numeric_limits<float>::quiet_NaN() : 1.0f, 2.0f);
    AppendValue(mc.va, complex, 0.0f, 0.0f);
    AppendValue(mc.vb, complex, -1.0f, -2.0f);
    AppendValue(mc.vb, complex, 3.0f, 1.0f);
    if (!inactiveA || !inactiveB) {
        mc.expectedCol.push_back(I(base));
        const float sign = inactiveA ? -1.0f : (inactiveB ? 1.0f : 0.0f);
        AppendValue(mc.expected, complex, sign * (complex ? -2.0f : 1.0f), sign);
    }
    if (!inactiveA) {
        mc.expectedCol.push_back(I(base + 2));
        AppendValue(mc.expected, complex, 0.0f, 0.0f);
    }
    if (!inactiveB) {
        mc.expectedCol.push_back(I(base + 3));
        AppendValue(mc.expected, complex, complex ? -1.0f : 3.0f, 3.0f);
    }
}

template<typename I>
MergeCase<I> BuildMergeCase(bool complex, int base, bool inactiveA, bool inactiveB, unsigned rows, bool emptyColumns)
{
    // At each nonempty row A=[1+2i, 0] and B=[-1-2i, 3+i].
    // The two first entries share a column and cancel. The zero at A's second column remains structural.
    MergeCase<I> mc{{I(base)}, {I(base)}, {I(base)}, {}, {}, {}, {}, {}, {}};
    for (unsigned r = 0; r < rows; ++r) {
        if (!emptyColumns && r % 7 == 0) {
            AppendActiveMergeRow(mc, complex, base, inactiveA, inactiveB);
        }
        mc.ra.push_back(static_cast<I>(base + mc.ca.size()));
        mc.rb.push_back(static_cast<I>(base + mc.cb.size()));
        mc.expectedRow.push_back(static_cast<I>(base + mc.expectedCol.size()));
    }
    return mc;
}

template<typename I>
void RunMergeRepeats(aclsparseHandle_t h, aclrtStream stream, const float *alpha, const float *beta,
    aclsparseConstSpMatDescr_t a, aclsparseConstSpMatDescr_t b, aclsparseSpMatDescr_t c,
    aclDataType valueType, aclsparseSpGEAMAlg_t alg, aclsparseSpGEAMDescr_t plan,
    DeviceBuffer &dRc, void *ws, const MergeCase<I> &mc)
{
    for (int repeat = 0; repeat < 3; ++repeat) {
        ASSERT_EQ(aclsparseSpGEAM_nnz(h, noTranspose, noTranspose, alpha, a, beta, b, c, valueType, alg, plan, ws), OK);
        int64_t stored = -1;
        ASSERT_EQ(aclsparseSpMatGetSize(c, nullptr, nullptr, &stored), OK);
        ASSERT_EQ(stored, static_cast<int64_t>(mc.expectedCol.size()));
        ASSERT_EQ(Download<I>(dRc), mc.expectedRow);
        auto dCc = DeviceBuffer::alloc(mc.expectedCol.size() * sizeof(I));
        auto dVc = DeviceBuffer::alloc(mc.expected.size() * sizeof(float));
        ASSERT_EQ(aclsparseCsrSetPointers(c, dRc.get(), dCc.get(), dVc.get()), OK);
        ASSERT_EQ(aclsparseSpGEAM(h, noTranspose, noTranspose, alpha, a, beta, b, c, valueType, alg, plan, ws), OK);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        EXPECT_EQ(Download<I>(dRc), mc.expectedRow);
        EXPECT_EQ(Download<I>(dCc), mc.expectedCol);
        EXPECT_EQ(Download<float>(dVc), mc.expected);
    }
}

void CheckWorkspaceGuards(const DeviceBuffer &guarded, uintptr_t raw, uintptr_t aligned, size_t bytes)
{
    auto guards = Download<uint8_t>(guarded);
    const auto offset = aligned - raw;
    EXPECT_TRUE(std::all_of(guards.begin(), guards.begin() + offset, [](uint8_t v) { return v == 0x6a; }));
    EXPECT_TRUE(std::all_of(guards.begin() + offset + bytes, guards.end(), [](uint8_t v) { return v == 0x6a; }));
}

template<typename I>
void CheckMerge(aclsparseHandle_t h, aclrtStream stream, bool complex, int base, bool inactiveA,
    bool inactiveB, unsigned rows, bool emptyColumns)
{
    const auto idx = sizeof(I) == 4 ? ACL_SPARSE_INDEX_32I : ACL_SPARSE_INDEX_64I;
    const auto valueType = complex ? ACL_COMPLEX64 : ACL_FLOAT;
    const auto indexBase = base != 0 ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO;
    const auto alg = base != 0 ? ACL_SPARSE_SPGEAM_ALG1 : ACL_SPARSE_SPGEAM_ALG_DEFAULT;
    const auto mc = BuildMergeCase<I>(complex, base, inactiveA, inactiveB, rows, emptyColumns);
    auto dRa = Upload(mc.ra), dRb = Upload(mc.rb), dCa = Upload(mc.ca), dCb = Upload(mc.cb);
    auto dVa = Upload(mc.va), dVb = Upload(mc.vb);
    auto dRc = DeviceBuffer::alloc(mc.ra.size() * sizeof(I));
    const int64_t cols = emptyColumns ? 0 : 4;
    auto a = SpMatManager::createCsr(rows, cols, mc.ca.size(), dRa.get(), dCa.get(), dVa.get(),
        idx, idx, indexBase, valueType);
    auto b = SpMatManager::createCsr(rows, cols, mc.cb.size(), dRb.get(), dCb.get(), dVb.get(),
        idx, idx, indexBase, valueType);
    auto c = SpMatManager::createCsr(rows, cols, 0, nullptr, nullptr, nullptr, idx, idx, indexBase, valueType);
    const float alpha[] = {(!complex && !inactiveA) ? 1.0f : 0.0f, (complex && !inactiveA) ? 1.0f : 0.0f};
    const float beta[] = {(!complex && !inactiveB) ? 1.0f : 0.0f, (complex && !inactiveB) ? 1.0f : 0.0f};
    Plan plan;
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&plan.p), OK);
    size_t bytes = 0;
    ASSERT_EQ(aclsparseSpGEAM_bufferSize(h, noTranspose, noTranspose, alpha, a.get(), beta,
        b.get(), c.get(), valueType, alg, plan.p, &bytes), OK);
    auto guarded = Upload(std::vector<uint8_t>(bytes + 384, 0x6a));
    const auto raw = reinterpret_cast<uintptr_t>(guarded.get());
    const auto aligned = ((raw + 127) & ~uintptr_t(127)) + 128;
    void *ws = reinterpret_cast<void *>(aligned);
    EXPECT_EQ(aclsparseSpGEAM_nnz(h, noTranspose, noTranspose, alpha, a.get(), beta, b.get(), c.get(),
        valueType, alg, plan.p, ws), invalid);
    ASSERT_EQ(aclsparseCsrSetPointers(c.get(), dRc.get(), nullptr, nullptr), OK);
    EXPECT_EQ(aclsparseSpGEAM(h, noTranspose, noTranspose, alpha, a.get(), beta, b.get(), c.get(),
        valueType, alg, plan.p, ws), invalid);
    EXPECT_EQ(aclsparseSpGEAM_nnz(h, noTranspose, noTranspose, alpha, a.get(), beta, b.get(), c.get(),
        valueType, alg, plan.p, reinterpret_cast<void *>(aligned + 1)), invalid);
    RunMergeRepeats(h, stream, alpha, beta, a.get(), b.get(), c.get(), valueType, alg, plan.p, dRc, ws, mc);
    CheckWorkspaceGuards(guarded, raw, aligned, bytes);
}

void CooperativeRowPattern(int r, int k, bool &inA, bool &inB)
{
    inA = (k % 3 == 0);
    inB = (k % 5 == 1);
    switch (r) {
        case 0:
            inB = inA;
            break;
        case 1:
            inB = inA || inB;
            break;
        case 2:
            inA = (k % 2 == 0);
            inB = !inA;
            break;
        case 3:
            inB = (k % 3 == 1);
            break;
        case 4:
            inA = (k == 127);
            break;
        case 5:
            inA = false;
            break;
        case 6:
            inA = false;
            inB = false;
            break;
        case 7:
            inA = true;
            break;
        case 8:
            inB = false;
            break;
        default:
            break;
    }
}

MergeCase<int64_t> BuildCooperativeCase(int rows, int width, int64_t offset)
{
    MergeCase<int64_t> mc{{1}, {1}, {1}, {}, {}, {}, {}, {}, {}};
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < width; ++k) {
            bool inA = false;
            bool inB = false;
            CooperativeRowPattern(r, k, inA, inB);
            const int64_t col = offset + k + 1;
            if (inA) {
                mc.ca.push_back(col);
                mc.va.push_back(static_cast<float>(k + r));
            }
            if (inB) {
                mc.cb.push_back(col);
                mc.vb.push_back(static_cast<float>(2 * k - r));
            }
            if (inA || inB) {
                mc.expectedCol.push_back(col);
                const float termA = inA ? 2.0f * static_cast<float>(k + r) : 0.0f;
                const float termB = inB ? static_cast<float>(2 * k - r) : 0.0f;
                mc.expected.push_back(termA - termB);
            }
        }
        mc.ra.push_back(static_cast<int64_t>(mc.ca.size() + 1));
        mc.rb.push_back(static_cast<int64_t>(mc.cb.size() + 1));
        mc.expectedRow.push_back(static_cast<int64_t>(mc.expectedCol.size() + 1));
    }
    return mc;
}

class SpGeam : public sparse_test::AclTestFixture<SpGeam> {};

TEST_F(SpGeam, CooperativeSortedUnion)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    constexpr int rows = 10;
    constexpr int width = 257;
    constexpr int64_t offset = int64_t{1} << 32;
    const auto mc = BuildCooperativeCase(rows, width, offset);
    auto dra = Upload(mc.ra), dca = Upload(mc.ca), dva = Upload(mc.va);
    auto drb = Upload(mc.rb), dcb = Upload(mc.cb), dvb = Upload(mc.vb);
    auto drc = DeviceBuffer::alloc(mc.expectedRow.size() * sizeof(int64_t));
    auto dcc = DeviceBuffer::alloc(mc.expectedCol.size() * sizeof(int64_t));
    auto dvc = DeviceBuffer::alloc(mc.expected.size() * sizeof(float));
    auto make = [&](size_t n, void *row, void *col, void *val) {
        return SpMatManager::createCsr(rows, offset + width, n, row, col, val, ACL_SPARSE_INDEX_64I,
            ACL_SPARSE_INDEX_64I, ACL_SPARSE_INDEX_BASE_ONE, ACL_FLOAT);
    };
    auto a = make(mc.ca.size(), dra.get(), dca.get(), dva.get());
    auto b = make(mc.cb.size(), drb.get(), dcb.get(), dvb.get());
    auto c = make(0, drc.get(), nullptr, nullptr);
    Plan plan;
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&plan.p), OK);
    const float alpha = 2.0f;
    const float beta = -1.0f;
    size_t bytes = 0;
    ASSERT_EQ(aclsparseSpGEAM_bufferSize(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta, b.get(),
        c.get(), ACL_FLOAT, ACL_SPARSE_SPGEAM_ALG1, plan.p, &bytes), OK);
    auto scratch = DeviceBuffer::alloc(bytes + 127);
    void *ws = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(scratch.get()) + 127) & ~uintptr_t(127));
    ASSERT_EQ(aclsparseSpGEAM_nnz(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta, b.get(),
        c.get(), ACL_FLOAT, ACL_SPARSE_SPGEAM_ALG1, plan.p, ws), OK);
    ASSERT_EQ(Download<int64_t>(drc), mc.expectedRow);
    ASSERT_EQ(aclsparseCsrSetPointers(c.get(), drc.get(), dcc.get(), dvc.get()), OK);
    ASSERT_EQ(aclsparseSpGEAM(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta, b.get(),
        c.get(), ACL_FLOAT, ACL_SPARSE_SPGEAM_ALG1, plan.p, ws), OK);
    ASSERT_EQ(aclrtSynchronizeStream(env.stream()), ACL_SUCCESS);
    EXPECT_EQ(Download<int64_t>(dcc), mc.expectedCol);
    EXPECT_EQ(Download<float>(dvc), mc.expected);
}

TEST_F(SpGeam, StructuralAndNumerical)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    for (int base : {0, 1}) {
        for (bool complex : {false, true}) {
            for (int mask = 0; mask < 4; ++mask) {
                CheckMerge<int32_t>(handle.get(), env.stream(), complex, base, (mask & 1) != 0,
                    (mask & 2) != 0, 265, false);
                CheckMerge<int64_t>(handle.get(), env.stream(), complex, base, (mask & 1) != 0,
                    (mask & 2) != 0, 265, false);
            }
            CheckMerge<int64_t>(handle.get(), env.stream(), complex, base, false, false, 0, false);
            CheckMerge<int32_t>(handle.get(), env.stream(), complex, base, false, false, 4, true);
        }
    }
}

TEST_F(SpGeam, CountScanBoundaries)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    // Include the transition to two groups and the first row count requiring the wide fallback.
    for (unsigned rows : {32U, 33U, 127U, 128U, 129U, 16383U, 16384U, 16385U}) {
        CheckMerge<int32_t>(handle.get(), env.stream(), false, 0, false, false, rows, false);
        CheckMerge<int64_t>(handle.get(), env.stream(), true, 1, true, false, rows, false);
    }
}

void CheckInvalidBasicQueries(aclsparseHandle_t handle, DeviceBuffer &va, aclsparseSpMatDescr_t a,
    aclsparseSpMatDescr_t b, aclsparseSpMatDescr_t c, aclsparseSpGEAMDescr_t plan)
{
    const float alpha = 1.0f;
    const float beta = 1.0f;
    constexpr auto alg = ACL_SPARSE_SPGEAM_ALG_DEFAULT;
    size_t bytes = 0;
    auto query = [&](aclsparseHandle_t h, aclsparseOperation_t oa, const void *x,
                     aclsparseConstSpMatDescr_t second, aclsparseSpMatDescr_t out, aclDataType type) {
        return aclsparseSpGEAM_bufferSize(h, oa, noTranspose, x, a, &beta, second, out, type, alg, plan, &bytes);
    };
    EXPECT_EQ(query(nullptr, noTranspose, &alpha, b, c, ACL_FLOAT), ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    aclsparseContext uninitialized{};
    uninitialized.signature = 0;
    EXPECT_EQ(query(&uninitialized, noTranspose, &alpha, b, c, ACL_FLOAT), ACL_SPARSE_STATUS_NOT_INITIALIZED);
    // Operation 3 is the unused bit pattern after the three public values.
    EXPECT_EQ(query(handle, static_cast<aclsparseOperation_t>(3), &alpha, b, c, ACL_FLOAT), invalid);
    EXPECT_EQ(aclsparseSpGEAM_bufferSize(handle, noTranspose, static_cast<aclsparseOperation_t>(3),
        &alpha, a, &beta, b, c, ACL_FLOAT, alg, plan, &bytes), invalid);
    EXPECT_EQ(query(handle, noTranspose, nullptr, b, c, ACL_FLOAT), invalid);
    EXPECT_EQ(query(handle, noTranspose, &alpha, b, a, ACL_FLOAT), invalid);
    EXPECT_EQ(query(handle, ACL_SPARSE_OP_TRANSPOSE, &alpha, b, c, ACL_FLOAT), unsupported);
    EXPECT_EQ(query(handle, noTranspose, va.get(), b, c, ACL_FLOAT), unsupported);
    EXPECT_EQ(query(handle, noTranspose, &alpha, b, c, ACL_DOUBLE), unsupported);
    auto sizeOutput = Upload(std::vector<size_t>{0x1234});
    EXPECT_EQ(aclsparseSpGEAM_bufferSize(handle, noTranspose, noTranspose, &alpha, a, &beta,
        b, c, ACL_FLOAT, alg, plan, static_cast<size_t *>(sizeOutput.get())), invalid);
    EXPECT_EQ(Download<size_t>(sizeOutput), std::vector<size_t>{0x1234});
    EXPECT_EQ(aclsparseSpGEAM_bufferSize(handle, noTranspose, noTranspose, &alpha, a, &beta,
        b, c, ACL_FLOAT, alg, plan, nullptr), invalid);
}

void CheckInvalidDescriptorVariants(aclsparseHandle_t handle, DeviceBuffer &ra, DeviceBuffer &ca,
    DeviceBuffer &va, aclsparseSpMatDescr_t a, aclsparseSpMatDescr_t b, aclsparseSpMatDescr_t c,
    aclsparseSpGEAMDescr_t plan)
{
    const float alpha = 1.0f;
    const float beta = 1.0f;
    constexpr auto alg = ACL_SPARSE_SPGEAM_ALG_DEFAULT;
    size_t bytes = 0;
    auto queryB = [&](aclsparseConstSpMatDescr_t second) {
        return aclsparseSpGEAM_bufferSize(handle, noTranspose, noTranspose, &alpha, a, &beta,
            second, c, ACL_FLOAT, alg, plan, &bytes);
    };
    auto mixed = SpMatManager::createCsr(1, 1, 1, ra.get(), ca.get(), va.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_64I);
    EXPECT_EQ(queryB(mixed.get()), unsupported);
    auto complexValues = Upload(std::vector<float>{9.0f, 2.0f});
    auto complexB = SpMatManager::createCsr(1, 1, 1, ra.get(), ca.get(), complexValues.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_COMPLEX64);
    EXPECT_EQ(queryB(complexB.get()), unsupported);
    auto oneBasedRow = Upload(std::vector<int32_t>{1, 2});
    auto oneBasedCol = Upload(std::vector<int32_t>{1});
    auto oneBasedB = SpMatManager::createCsr(1, 1, 1, oneBasedRow.get(), oneBasedCol.get(), va.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ONE);
    EXPECT_EQ(queryB(oneBasedB.get()), invalid);
    auto wrongShape = SpMatManager::createCsr(1, 3, 1, ra.get(), ca.get(), va.get());
    EXPECT_EQ(queryB(wrongShape.get()), invalid);
    auto coo = SpMatManager::createCoo(1, 1, 1, ra.get(), ca.get(), va.get());
    EXPECT_EQ(queryB(coo.get()), unsupported);
    auto overflow = SpMatManager::createCsr(INT64_MAX, 1, 0, ra.get(), nullptr, nullptr);
    EXPECT_EQ(aclsparseSpGEAM_bufferSize(handle, noTranspose, noTranspose, &alpha, overflow.get(), &beta,
        b, c, ACL_FLOAT, alg, plan, &bytes), ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES);
}

TEST_F(SpGeam, InvalidMetadataAndPhase)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    auto ra = Upload(std::vector<int32_t>{0, 1}), ca = Upload(std::vector<int32_t>{0});
    auto va = Upload(std::vector<float>{9.0f}), rowC = DeviceBuffer::alloc(2 * sizeof(int32_t));
    auto a = SpMatManager::createCsr(1, 1, 1, ra.get(), ca.get(), va.get());
    auto b = SpMatManager::createCsr(1, 1, 1, ra.get(), ca.get(), va.get());
    auto c = SpMatManager::createCsr(1, 1, 0, rowC.get(), nullptr, nullptr);
    Plan plan;
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&plan.p), OK);
    CheckInvalidBasicQueries(handle.get(), va, a.get(), b.get(), c.get(), plan.p);
    CheckInvalidDescriptorVariants(handle.get(), ra, ca, va, a.get(), b.get(), c.get(), plan.p);
    const float alpha = 1.0f;
    float beta = 1.0f;
    constexpr auto alg = ACL_SPARSE_SPGEAM_ALG_DEFAULT;
    size_t bytes = 0;
    ASSERT_EQ(aclsparseSpGEAM_bufferSize(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta,
        b.get(), c.get(), ACL_FLOAT, alg, plan.p, &bytes), OK);
    auto ws = DeviceBuffer::alloc(bytes + 128);
    void *aligned = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws.get()) + 127) & ~uintptr_t(127));
    auto nnz = [&] {
        return aclsparseSpGEAM_nnz(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta,
            b.get(), c.get(), ACL_FLOAT, alg, plan.p, aligned);
    };
    auto compute = [&] {
        return aclsparseSpGEAM(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta,
            b.get(), c.get(), ACL_FLOAT, alg, plan.p, aligned);
    };
    ASSERT_EQ(nnz(), OK);
    EXPECT_EQ(compute(), invalid); // nnz>0 but payload is missing.
    ASSERT_EQ(aclsparseCsrSetPointers(c.get(), rowC.get(), ca.get(), va.get()), OK);
    EXPECT_EQ(compute(), invalid); // Aliased input payload, detected before enqueue.
    beta = 0.0f;
    EXPECT_EQ(nnz(), invalid); // Changed zero category requires a new query.
    beta = 1.0f;
    auto otherCols = Upload(std::vector<int32_t>{0});
    ASSERT_EQ(aclsparseCsrSetPointers(b.get(), ra.get(), otherCols.get(), va.get()), OK);
    EXPECT_EQ(nnz(), invalid); // The input descriptor structure generation changed.
}

TEST_F(SpGeam, Int64ColumnsBeyondIntMaxAndEmptySide)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    constexpr auto idx = ACL_SPARSE_INDEX_64I;
    constexpr auto base = ACL_SPARSE_INDEX_BASE_ONE;
    const int64_t wideCol = int64_t(INT32_MAX) + 19;
    auto ra = Upload(std::vector<int64_t>{1, 1, 2}), rb = Upload(std::vector<int64_t>{1, 1, 1});
    auto ca = Upload(std::vector<int64_t>{wideCol}), va = Upload(std::vector<float>{-2.0f});
    auto rc = DeviceBuffer::alloc(3 * sizeof(int64_t));
    auto a = SpMatManager::createCsr(2, wideCol, 1, ra.get(), ca.get(), va.get(), idx, idx, base);
    auto b = SpMatManager::createCsr(2, wideCol, 0, rb.get(), nullptr, nullptr, idx, idx, base);
    auto c = SpMatManager::createCsr(2, wideCol, 0, rc.get(), nullptr, nullptr, idx, idx, base);
    Plan plan;
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&plan.p), OK);
    const float alpha = 3.0f;
    const float beta = 2.0f;
    size_t bytes = 0;
    constexpr auto alg = ACL_SPARSE_SPGEAM_ALG1;
    ASSERT_EQ(aclsparseSpGEAM_bufferSize(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta,
        b.get(), c.get(), ACL_FLOAT, alg, plan.p, &bytes), OK);
    auto ws = DeviceBuffer::alloc(bytes + 127);
    void *aligned = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws.get()) + 127) & ~uintptr_t(127));
    ASSERT_EQ(aclsparseSpGEAM_nnz(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta, b.get(), c.get(),
        ACL_FLOAT, alg, plan.p, aligned), OK);
    int64_t nnz = -1;
    ASSERT_EQ(aclsparseSpMatGetSize(c.get(), nullptr, nullptr, &nnz), OK);
    ASSERT_EQ(nnz, 1);
    auto cc = DeviceBuffer::alloc(sizeof(int64_t)), vc = DeviceBuffer::alloc(sizeof(float));
    ASSERT_EQ(aclsparseCsrSetPointers(c.get(), rc.get(), cc.get(), vc.get()), OK);
    ASSERT_EQ(aclsparseSpGEAM(handle.get(), noTranspose, noTranspose, &alpha, a.get(), &beta, b.get(), c.get(),
        ACL_FLOAT, alg, plan.p, aligned), OK);
    ASSERT_EQ(aclrtSynchronizeStream(env.stream()), ACL_SUCCESS);
    EXPECT_EQ(Download<int64_t>(rc), (std::vector<int64_t>{1, 1, 2}));
    EXPECT_EQ(Download<int64_t>(cc), std::vector<int64_t>{wideCol});
    EXPECT_EQ(Download<float>(vc), std::vector<float>{-6.0f});
}

MergeCase<int32_t> BuildZeroAlphaNonFiniteCase(bool complex)
{
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    MergeCase<int32_t> mc{{0, 3, 4}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2, 3}, {1, 3}, {1, 3}, {}, {}, {}};
    AppendValue(mc.va, complex, nanVal, infVal);
    AppendValue(mc.va, complex, infVal, -infVal);
    AppendValue(mc.va, complex, -infVal, nanVal);
    AppendValue(mc.va, complex, nanVal, nanVal);
    AppendValue(mc.vb, complex, 2.0f, -1.0f);
    AppendValue(mc.vb, complex, -3.0f, 4.0f);
    // Complex: (2+3i)*(2-i) = 7+4i, (2+3i)*(-3+4i) = -18-i. Real: 4, -6.
    AppendValue(mc.expected, complex, complex ? 7.0f : 4.0f, 4.0f);
    AppendValue(mc.expected, complex, complex ? -18.0f : -6.0f, -1.0f);
    return mc;
}

void RunSpGeamNnzStage(aclsparseHandle_t h, const void *alpha, aclsparseSpMatDescr_t a, const void *beta,
    aclsparseSpMatDescr_t b, aclsparseSpMatDescr_t c, aclDataType valueType, Plan &plan,
    DeviceBuffer &scratch, void *&ws, int64_t &nnz)
{
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&plan.p), OK);
    size_t bytes = 0;
    ASSERT_EQ(aclsparseSpGEAM_bufferSize(h, noTranspose, noTranspose, alpha, a, beta, b, c,
        valueType, ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, &bytes), OK);
    scratch = DeviceBuffer::alloc(bytes + 127);
    ws = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(scratch.get()) + 127) & ~uintptr_t(127));
    ASSERT_EQ(aclsparseSpGEAM_nnz(h, noTranspose, noTranspose, alpha, a, beta, b, c,
        valueType, ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, ws), OK);
    nnz = -1;
    ASSERT_EQ(aclsparseSpMatGetSize(c, nullptr, nullptr, &nnz), OK);
}

void CheckRealProductSum(aclrtStream stream, float alpha, float beta, const MergeCase<int32_t> &mc)
{
    if (::testing::Test::HasFatalFailure()) {
        return;
    }
    sparse_test::HandleManager handle;
    handle.setStream(stream);
    const auto count = static_cast<int64_t>(mc.expected.size());
    auto ra = Upload(mc.ra);
    auto ca = Upload(mc.ca);
    auto va = Upload(mc.va);
    auto rb = Upload(mc.rb);
    auto cb = Upload(mc.cb);
    auto vb = Upload(mc.vb);
    auto rc = DeviceBuffer::alloc(2 * sizeof(int32_t));
    auto a = SpMatManager::createCsr(1, count, count, ra.get(), ca.get(), va.get());
    auto b = SpMatManager::createCsr(1, count, count, rb.get(), cb.get(), vb.get());
    auto c = SpMatManager::createCsr(1, count, 0, rc.get(), nullptr, nullptr);
    Plan plan;
    DeviceBuffer scratch;
    void *ws = nullptr;
    int64_t nnz = 0;
    RunSpGeamNnzStage(handle.get(), &alpha, a.get(), &beta, b.get(), c.get(),
        ACL_FLOAT, plan, scratch, ws, nnz);
    if (::testing::Test::HasFatalFailure()) {
        return;
    }
    ASSERT_EQ(nnz, count);
    RunMergeRepeats(handle.get(), stream, &alpha, &beta, a.get(), b.get(), c.get(),
        ACL_FLOAT, ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, rc, ws, mc);
}

TEST_F(SpGeam, OppositeOverflowingProductsHaveFiniteSum)
{
    const float large = 0x1p127f;
    const float next = 0x1.000002p127f;
    CheckRealProductSum(Env().stream(), 2.0f, -2.0f, {{0, 3}, {0, 3}, {0, 3}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2},
        {large, next, large}, {large, large, next}, {0.0f, 0x1p105f, -0x1p105f}});
}

TEST_F(SpGeam, CancellationAtFloatLimit)
{
    const float alpha = -0x1.9c971p+64f;
    const float beta = 0x1.90c158p+65f;
    const float x = 0x1.65c0dep+64f;
    const float y = 0x1.09ecbep+64f;
    const float limit = std::numeric_limits<float>::max();
    const float expected = static_cast<float>(static_cast<double>(alpha) * x + static_cast<double>(beta) * y);
    ASSERT_EQ(expected, limit);
    CheckRealProductSum(Env().stream(), alpha, beta, {{0, 1}, {0, 1}, {0, 1}, {0}, {0}, {0}, {x}, {y}, {limit}});
    CheckRealProductSum(Env().stream(), -alpha, -beta, {{0, 1}, {0, 1}, {0, 1}, {0}, {0}, {0}, {x}, {y}, {-limit}});
    const float nearLimit = 0x1.fffffep127f;
    const float factor = 0x1.000002p51f;
    const float value = 0x1.fffffcp51f;
    CheckRealProductSum(Env().stream(), nearLimit, factor,
        {{0, 1}, {0, 1}, {0, 1}, {0}, {0}, {0}, {1.0f}, {value}, {limit}});
    CheckRealProductSum(Env().stream(), factor, nearLimit,
        {{0, 1}, {0, 1}, {0, 1}, {0}, {0}, {0}, {value}, {1.0f}, {limit}});
}

void CheckZeroAlphaNonFiniteIsolation(aclsparseHandle_t h, aclrtStream stream, bool complex)
{
    const auto valueType = complex ? ACL_COMPLEX64 : ACL_FLOAT;
    const auto mc = BuildZeroAlphaNonFiniteCase(complex);
    const float alpha[2] = {0.0f, 0.0f};
    const float beta[2] = {2.0f, complex ? 3.0f : 0.0f};
    auto dRa = Upload(mc.ra), dCa = Upload(mc.ca), dVa = Upload(mc.va);
    auto dRb = Upload(mc.rb), dCb = Upload(mc.cb), dVb = Upload(mc.vb);
    auto dRc = DeviceBuffer::alloc(mc.ra.size() * sizeof(int32_t));
    auto a = SpMatManager::createCsr(2, 4, mc.ca.size(), dRa.get(), dCa.get(), dVa.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, valueType);
    auto b = SpMatManager::createCsr(2, 4, mc.cb.size(), dRb.get(), dCb.get(), dVb.get(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, valueType);
    auto c = SpMatManager::createCsr(2, 4, 0, dRc.get(), nullptr, nullptr,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, valueType);
    Plan plan;
    DeviceBuffer scratch;
    void *ws = nullptr;
    int64_t nnz = -1;
    RunSpGeamNnzStage(h, alpha, a.get(), beta, b.get(), c.get(), valueType, plan, scratch, ws, nnz);
    ASSERT_EQ(nnz, 2);
    auto dCc = DeviceBuffer::alloc(mc.expectedCol.size() * sizeof(int32_t));
    auto dVc = DeviceBuffer::alloc(mc.expected.size() * sizeof(float));
    ASSERT_EQ(aclsparseCsrSetPointers(c.get(), dRc.get(), dCc.get(), dVc.get()), OK);
    ASSERT_EQ(aclsparseSpGEAM(h, noTranspose, noTranspose, alpha, a.get(), beta, b.get(), c.get(),
        valueType, ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, ws), OK);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_EQ(Download<int32_t>(dRc), mc.expectedRow);
    EXPECT_EQ(Download<int32_t>(dCc), mc.expectedCol);
    const auto actual = Download<float>(dVc);
    EXPECT_TRUE(std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }));
    EXPECT_EQ(actual, mc.expected);
}

TEST_F(SpGeam, ZeroAlphaIsolatesNanAndInf)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    CheckZeroAlphaNonFiniteIsolation(handle.get(), env.stream(), false);
    CheckZeroAlphaNonFiniteIsolation(handle.get(), env.stream(), true);
}

template<typename I>
void CheckZeroByZeroMatrix(aclsparseHandle_t h, aclrtStream stream, bool complex, int base)
{
    const auto idx = sizeof(I) == 4 ? ACL_SPARSE_INDEX_32I : ACL_SPARSE_INDEX_64I;
    const auto valueType = complex ? ACL_COMPLEX64 : ACL_FLOAT;
    const auto indexBase = base != 0 ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO;
    const std::vector<I> emptyRow{I(base)};
    auto dRa = Upload(emptyRow), dRb = Upload(emptyRow);
    auto dRc = DeviceBuffer::alloc(sizeof(I));
    auto a = SpMatManager::createCsr(0, 0, 0, dRa.get(), nullptr, nullptr, idx, idx, indexBase, valueType);
    auto b = SpMatManager::createCsr(0, 0, 0, dRb.get(), nullptr, nullptr, idx, idx, indexBase, valueType);
    auto c = SpMatManager::createCsr(0, 0, 0, dRc.get(), nullptr, nullptr, idx, idx, indexBase, valueType);
    const float alpha[2] = {1.0f, complex ? 2.0f : 0.0f};
    const float beta[2] = {-1.0f, complex ? 0.5f : 0.0f};
    Plan plan;
    DeviceBuffer scratch;
    void *ws = nullptr;
    int64_t nnz = -1;
    RunSpGeamNnzStage(h, alpha, a.get(), beta, b.get(), c.get(), valueType, plan, scratch, ws, nnz);
    EXPECT_EQ(nnz, 0);
    EXPECT_EQ(Download<I>(dRc), emptyRow);
    ASSERT_EQ(aclsparseSpGEAM(h, noTranspose, noTranspose, alpha, a.get(), beta, b.get(), c.get(),
        valueType, ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, ws), OK);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_EQ(Download<I>(dRc), emptyRow);
}

TEST_F(SpGeam, ZeroByZeroEmptyMatrices)
{
    auto& env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    for (int base : {0, 1}) {
        for (bool complex : {false, true}) {
            CheckZeroByZeroMatrix<int32_t>(handle.get(), env.stream(), complex, base);
            CheckZeroByZeroMatrix<int64_t>(handle.get(), env.stream(), complex, base);
        }
    }
}

TEST_F(SpGeam, DescriptorLifecycle)
{
    EXPECT_EQ(aclsparseSpGEAM_createDescr(nullptr), invalid);
    EXPECT_EQ(aclsparseSpGEAM_destroyDescr(nullptr), invalid);
    // Out-parameter must not be read before initialization (C API ABI contract).
    auto uninitSentinel = reinterpret_cast<aclsparseSpGEAMDescr_t>(uintptr_t{0xdeadbeefU});
    ASSERT_EQ(aclsparseSpGEAM_createDescr(&uninitSentinel), OK);
    ASSERT_NE(uninitSentinel, nullptr);
    ASSERT_NE(uninitSentinel, reinterpret_cast<aclsparseSpGEAMDescr_t>(uintptr_t{0xdeadbeefU}));
    ASSERT_EQ(aclsparseSpGEAM_destroyDescr(uninitSentinel), OK);
    for (int round = 0; round < 100; ++round) {
        aclsparseSpGEAMDescr_t desc = nullptr;
        ASSERT_EQ(aclsparseSpGEAM_createDescr(&desc), OK);
        ASSERT_NE(desc, nullptr);
        ASSERT_EQ(aclsparseSpGEAM_destroyDescr(desc), OK);
    }
}
#include "spgeam_complex_overflow_tests.h"
} // namespace
