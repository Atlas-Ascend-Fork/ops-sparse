/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SPGEAM_COMPLEX_OVERFLOW_TESTS_H
#define SPGEAM_COMPLEX_OVERFLOW_TESTS_H

template<typename I>
void CheckComplexOverflow(aclsparseHandle_t h, aclrtStream stream, unsigned rows,
    const std::vector<float> &valueA, const std::vector<float> &valueB,
    const float *alpha, const float *beta, const std::vector<float> &expected, bool separateColumns = false)
{
    if (::testing::Test::HasFatalFailure()) {
        return;
    }
    const unsigned width = separateColumns ? 2U : 1U;
    MergeCase<I> mc{{0}, {0}, {0}, {}, {}, {}, {}, {}, {}};
    for (unsigned r = 0; r < rows; ++r) {
        mc.ra.push_back(I(r + 1));
        mc.rb.push_back(I(r + 1));
        mc.expectedRow.push_back(I(width * (r + 1)));
        mc.ca.push_back(I(width * r));
        mc.cb.push_back(I(width * r + width - 1));
        mc.expectedCol.push_back(I(width * r));
        if (separateColumns) {
            mc.expectedCol.push_back(I(width * r + 1));
        }
        mc.va.insert(mc.va.end(), valueA.begin(), valueA.end());
        mc.vb.insert(mc.vb.end(), valueB.begin(), valueB.end());
        mc.expected.insert(mc.expected.end(), expected.begin(), expected.end());
    }
    const auto idx = sizeof(I) == 4 ? ACL_SPARSE_INDEX_32I : ACL_SPARSE_INDEX_64I;
    auto ra = Upload(mc.ra);
    auto rb = Upload(mc.rb);
    auto ca = Upload(mc.ca);
    auto cb = Upload(mc.cb);
    auto va = Upload(mc.va);
    auto vb = Upload(mc.vb);
    auto rc = DeviceBuffer::alloc(mc.expectedRow.size() * sizeof(I));
    auto make = [&](void *row, void *col, void *val, int64_t count) {
        return SpMatManager::createCsr(rows, width * rows, count, row, col, val, idx, idx,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_COMPLEX64);
    };
    auto a = make(ra.get(), ca.get(), va.get(), rows);
    auto b = make(rb.get(), cb.get(), vb.get(), rows);
    auto c = make(rc.get(), nullptr, nullptr, 0);
    Plan plan;
    DeviceBuffer scratch;
    void *ws = nullptr;
    int64_t nnz = -1;
    RunSpGeamNnzStage(h, alpha, a.get(), beta, b.get(), c.get(), ACL_COMPLEX64, plan, scratch, ws, nnz);
    if (::testing::Test::HasFatalFailure()) {
        return;
    }
    ASSERT_EQ(nnz, width * rows);
    RunMergeRepeats(h, stream, alpha, beta, a.get(), b.get(), c.get(), ACL_COMPLEX64,
        ACL_SPARSE_SPGEAM_ALG_DEFAULT, plan.p, rc, ws, mc);
}

template<typename I>
void RunComplexSingleSideCases(aclsparseHandle_t h, aclrtStream stream, unsigned rows)
{
    const float high = 0x1p127f;
    const float inf = std::numeric_limits<float>::infinity();
    const float real[] = {2.0f, 0.0f};
    const float imaginary[] = {0.0f, 2.0f};
    CheckComplexOverflow<I>(h, stream, rows, {high, high}, {high, high}, real, imaginary,
        {inf, inf, -inf, inf}, true);
    CheckComplexOverflow<I>(h, stream, rows, {high, high}, {high, high}, imaginary, real,
        {-inf, inf, inf, inf}, true);
    const float positive[] = {2.0f, 2.0f};
    const float negative[] = {2.0f, -2.0f};
    CheckComplexOverflow<I>(h, stream, rows, {high, high}, {high, high}, positive, negative,
        {0.0f, inf, inf, 0.0f}, true);
    CheckComplexOverflow<I>(h, stream, rows, {high, high}, {high, high}, negative, positive,
        {inf, 0.0f, 0.0f, inf}, true);
}

template<typename I>
void RunComplexOverflowCases(aclsparseHandle_t h, aclrtStream stream, unsigned rows)
{
    const float high = 0x1p127f;
    const float alpha[] = {2.0f, 0.0f};
    const float beta[] = {-2.0f, 0.0f};
    CheckComplexOverflow<I>(h, stream, rows, {high, 0}, {high, 0}, alpha, beta, {0, 0});
    CheckComplexOverflow<I>(h, stream, rows, {high, 0}, {std::nextafter(high, 0.0f), 0},
        alpha, beta, {0x1p104f, 0});
    const float complexAlpha[] = {2.0f, 2.0f};
    const float complexBeta[] = {-2.0f, -2.0f};
    CheckComplexOverflow<I>(h, stream, rows, {high, high}, {high, high}, complexAlpha, complexBeta, {0, 0});
    const float mixedAlpha[] = {high, 1.0f};
    const float mixedBeta[] = {-high, 0.0f};
    CheckComplexOverflow<I>(h, stream, rows, {2, 1}, {2, 0}, mixedAlpha, mixedBeta, {-1, high});
}

TEST_F(SpGeam, ComplexFiniteOverflowCancellation)
{
    auto &env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    for (unsigned rows : {1U, 129U, 1024U}) {
        RunComplexOverflowCases<int32_t>(handle.get(), env.stream(), rows);
        RunComplexOverflowCases<int64_t>(handle.get(), env.stream(), rows);
    }
}

TEST_F(SpGeam, ComplexSingleSideOverflow)
{
    auto &env = Env();
    sparse_test::HandleManager handle;
    handle.setStream(env.stream());
    for (unsigned rows : {1U, 129U, 1024U}) {
        RunComplexSingleSideCases<int32_t>(handle.get(), env.stream(), rows);
        RunComplexSingleSideCases<int64_t>(handle.get(), env.stream(), rows);
    }
}
#endif
