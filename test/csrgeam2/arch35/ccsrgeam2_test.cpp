/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "test_common.h"
#include "csrgeam2_npu_wrapper.h"
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>

#define __simt_callee__
#define __gm__
#include "../../../sparse/csrgeam2/arch35/ccsrgeam2_row.h"
#undef __gm__
#undef __simt_callee__

using sparse_test::AclEnvScope;
using sparse_test::DeviceBuffer;
using sparse_test::HandleManager;

TEST(Ccsrgeam2Host, PublicAbiAndNullHandle)
{
    static_assert(sizeof(aclsparseComplex64) == 8 && offsetof(aclsparseComplex64, imag) == 4);
    std::size_t bytes = 127;
    EXPECT_EQ(aclsparseCcsrgeam2_bufferSizeExt(nullptr, 0, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &bytes),
        ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(bytes, 127U);
    EXPECT_EQ(aclsparseCcsrgeam2(nullptr, 0, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
        ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

TEST(Ccsrgeam2Host, MergeMatchesComplex128ForAllBases)
{
    std::mt19937 rng(0xFC52);
    std::uniform_real_distribution<float> value(-5, 5);
    for (int run = 0; run < 64; ++run) {
        Ccsrgeam2Coefficient alpha{value(rng), value(rng)}, beta{value(rng), value(rng)};
        if (run % 3 == 0) alpha = {0, 0};
        if (run % 5 == 0) beta = {0, 0};
        for (int bases = 0; bases < 8; ++bases) {
            const int ba = bases & 1, bb = (bases >> 1) & 1, bc = bases >> 2;
            std::vector<int> ca, cb;
            std::vector<float> va, vb;
            std::map<int, std::complex<double>> golden;
            for (int col = 0; col < 127; ++col) {
                auto insert = [&](int base, auto scalar, auto &columns, auto &values) {
                    const float real = value(rng), imag = value(rng);
                    columns.push_back(col + base);
                    values.push_back(real);
                    values.push_back(imag);
                    golden[col] += std::complex<double>(scalar.real, scalar.imag) * std::complex<double>(real, imag);
                };
                if (run % 7 && rng() % 4 == 0) insert(ba, alpha, ca, va);
                if (run % 11 && rng() % 3 == 0) insert(bb, beta, cb, vb);
            }
            std::vector<int> cc(golden.size() + 2, -42);
            std::vector<float> vc(2 * cc.size(), -42.0F);
            Ccsrgeam2MergeRow(0, ca.size(), 0, cb.size(), 1, ca.data(), va.data(), cb.data(), vb.data(),
                cc.data(), vc.data(), ba, bb, bc, alpha, beta);
            int pos = 1;
            for (const auto &[col, expected] : golden) {
                EXPECT_EQ(cc[pos], col + bc);
                EXPECT_NEAR(vc[2 * pos], expected.real(), 0.00012);
                EXPECT_NEAR(vc[2 * pos + 1], expected.imag(), 0.00012);
                ++pos;
            }
            EXPECT_EQ(cc.front(), -42);
            EXPECT_EQ(cc.back(), -42);
            EXPECT_EQ(vc.front(), -42.0F);
            EXPECT_EQ(vc.back(), -42.0F);
        }
    }
}

TEST(Ccsrgeam2Host, CancellationAndNonfiniteValues)
{
    const int columns[] = {0, 2, INT32_MAX - 1};
    const float values[] = {3, 4, INFINITY, 0, 0, 0};
    const float subtract[] = {3, 4};
    const int overlap[] = {1};
    std::array<int, 3> outCol{};
    std::array<float, 6> out{};
    Ccsrgeam2MergeRow(0, 3, 0, 1, 0, columns, values, overlap, subtract, outCol.data(), out.data(),
        0, 1, 1, {1, 0}, {-1, 0});
    EXPECT_EQ(outCol, (std::array<int, 3>{1, 3, INT32_MAX}));
    EXPECT_EQ(out[0], 0);
    EXPECT_EQ(out[1], 0);
    EXPECT_TRUE(std::isinf(out[2]) && out[2] > 0);
    EXPECT_TRUE(std::isnan(out[3]));
    EXPECT_EQ(out[4], 0);
    EXPECT_EQ(out[5], 0);
}

namespace {
template<typename T, size_t N>
void ExpectDeviceInput(const DeviceBuffer &buffer, const T (&expected)[N])
{
    std::array<T, N> got{};
    buffer.copyToHost(got.data(), sizeof(expected));
    EXPECT_EQ(std::memcmp(got.data(), expected, sizeof(expected)), 0);
}

struct ThreeStageBuffers {
    MatDescrGuard descrA;
    MatDescrGuard descrB;
    MatDescrGuard descrC;
    DeviceBuffer ra;
    DeviceBuffer rb;
    DeviceBuffer ca;
    DeviceBuffer cb;
    DeviceBuffer va;
    DeviceBuffer da;
    DeviceBuffer db;
    DeviceBuffer rc;
    DeviceBuffer dc;
    DeviceBuffer cc;
    DeviceBuffer vc;
};

int *AsInts(const DeviceBuffer &buf)
{
    return static_cast<int *>(buf.raw());
}

aclsparseComplex64 *AsVals(const DeviceBuffer &buf)
{
    return static_cast<aclsparseComplex64 *>(buf.raw());
}

void VerifyThreeStagePass(AclEnvScope &env, HandleManager &handle, const ThreeStageBuffers &bufs,
    const DeviceBuffer &vb, const DeviceBuffer &work, const aclsparseComplex64 *a, const aclsparseComplex64 *b,
    bool deviceMode, int baseC, int pass, int &count)
{
    ASSERT_EQ(aclsparseCcsrgeam2(handle.get(), 2, 3, a, bufs.descrA.cget(), 3, AsVals(bufs.va), AsInts(bufs.ra),
        AsInts(bufs.ca), b, bufs.descrB.cget(), 2, AsVals(vb), AsInts(bufs.rb), AsInts(bufs.cb), bufs.descrC.cget(),
        AsVals(bufs.vc), AsInts(bufs.rc), AsInts(bufs.cc), work.raw()), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(env.stream()), ACL_SUCCESS);
    if (deviceMode) {
        bufs.dc.copyToHost(&count, sizeof(count));
    }
    ASSERT_EQ(count, 4);
    std::array<int, 3> rows{};
    std::array<int, 4> columns{};
    std::array<float, 8> values{};
    bufs.rc.copyToHost(rows.data(), sizeof(rows));
    bufs.cc.copyToHost(columns.data(), sizeof(columns));
    bufs.vc.copyToHost(values.data(), sizeof(values));
    EXPECT_EQ(rows, (std::array<int, 3>{baseC, baseC + 3, baseC + 4}));
    EXPECT_EQ(columns, (std::array<int, 4>{baseC, baseC + 1, baseC + 2, baseC + 1}));
    EXPECT_EQ(values, (std::array<float, 8>{-2, 1, 1, -2, pass ? 3.0F : 0.0F, pass ? -2.0F : 0.0F, 0, 0}));
}

void CheckThreeStages(AclEnvScope &env, HandleManager &handle, int baseA, int baseB, int baseC)
{
    // Two rows. The first has one cancelling overlap, the second an explicit zero.
    int rowA[] = {baseA, baseA + 2, baseA + 3}, rowB[] = {baseB, baseB + 2, baseB + 2};
    int colA[] = {baseA, baseA + 2, baseA + 1}, colB[] = {baseB + 1, baseB + 2};
    aclsparseComplex64 valA[] = {{1, 2}, {3, 4}, {0, 0}};
    aclsparseComplex64 alpha{0, 1}, beta{0, -1};
    ThreeStageBuffers bufs{{}, {}, {}, DeviceBuffer::copyFrom(rowA, sizeof(rowA)),
        DeviceBuffer::copyFrom(rowB, sizeof(rowB)), DeviceBuffer::copyFrom(colA, sizeof(colA)),
        DeviceBuffer::copyFrom(colB, sizeof(colB)), DeviceBuffer::copyFrom(valA, sizeof(valA)),
        DeviceBuffer::copyFrom(&alpha, sizeof(alpha)), DeviceBuffer::copyFrom(&beta, sizeof(beta)),
        DeviceBuffer::alloc(3 * sizeof(int)), DeviceBuffer::alloc(sizeof(int)),
        DeviceBuffer::alloc(4 * sizeof(int)), DeviceBuffer::alloc(4 * sizeof(aclsparseComplex64))};
    bufs.descrA.setIndexBase(baseA);
    bufs.descrB.setIndexBase(baseB);
    bufs.descrC.setIndexBase(baseC);
    for (bool deviceMode : {false, true}) {
        SCOPED_TRACE(deviceMode ? "device scalars" : "host scalars");
        aclsparseComplex64 valB[] = {{2, 1}, {3, 4}};
        auto vb = DeviceBuffer::copyFrom(valB, sizeof(valB));
        ASSERT_EQ(aclsparseSetPointerMode(handle.get(), deviceMode ? ACL_SPARSE_POINTER_MODE_DEVICE :
            ACL_SPARSE_POINTER_MODE_HOST), ACL_SPARSE_STATUS_SUCCESS);
        auto a = deviceMode ? AsVals(bufs.da) : &alpha, b = deviceMode ? AsVals(bufs.db) : &beta;
        size_t bytes = 0;
        ASSERT_EQ(aclsparseCcsrgeam2_bufferSizeExt(handle.get(), 2, 3, a, bufs.descrA.get(), 3, AsVals(bufs.va),
            AsInts(bufs.ra), AsInts(bufs.ca), b, bufs.descrB.get(), 2, AsVals(vb), AsInts(bufs.rb), AsInts(bufs.cb),
            bufs.descrC.get(), nullptr, nullptr, nullptr, &bytes), ACL_SPARSE_STATUS_SUCCESS);
        auto work = DeviceBuffer::alloc(bytes);
        int count = -1;
        ASSERT_EQ(aclsparseXcsrgeam2Nnz(handle.get(), 2, 3, bufs.descrA.get(), 3, AsInts(bufs.ra), AsInts(bufs.ca),
            bufs.descrB.get(), 2, AsInts(bufs.rb), AsInts(bufs.cb), bufs.descrC.get(), AsInts(bufs.rc),
            deviceMode ? AsInts(bufs.dc) : &count, work.raw()), ACL_SPARSE_STATUS_SUCCESS);
        // Reuse rowC and the workspace without a second structural query.
        for (int pass = 0; pass < 3; ++pass) {
            SCOPED_TRACE(pass);
            if (pass == 1) {
                valB[1] = {5, 7};
                ASSERT_EQ(aclrtMemcpy(vb.raw(), vb.size(), valB, sizeof(valB), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
            }
            VerifyThreeStagePass(env, handle, bufs, vb, work, a, b, deviceMode, baseC, pass, count);
            ExpectDeviceInput(bufs.ra, rowA);
            ExpectDeviceInput(bufs.ca, colA);
            ExpectDeviceInput(bufs.va, valA);
            ExpectDeviceInput(bufs.rb, rowB);
            ExpectDeviceInput(bufs.cb, colB);
            ExpectDeviceInput(vb, valB);
        }
    }
}

void CheckEmptyShapeMode(AclEnvScope &env, HandleManager &handle, MatDescrGuard &descrA, MatDescrGuard &descrB,
    MatDescrGuard &descrC, const DeviceBuffer &ra, const DeviceBuffer &rb, const DeviceBuffer &da,
    const DeviceBuffer &db, const DeviceBuffer &dc, const aclsparseComplex64 &alpha, const aclsparseComplex64 &beta,
    int m, int n, bool deviceMode)
{
    SCOPED_TRACE(deviceMode ? "device scalars" : "host scalars");
    ASSERT_EQ(aclsparseSetPointerMode(handle.get(), deviceMode ? ACL_SPARSE_POINTER_MODE_DEVICE :
        ACL_SPARSE_POINTER_MODE_HOST), ACL_SPARSE_STATUS_SUCCESS);
    const auto *a = deviceMode ? AsVals(da) : &alpha;
    const auto *b = deviceMode ? AsVals(db) : &beta;
    size_t bytes = 0;
    ASSERT_EQ(aclsparseCcsrgeam2_bufferSizeExt(handle.get(), m, n, a, descrA.get(), 0, nullptr,
        AsInts(ra), nullptr, b, descrB.get(), 0, nullptr, AsInts(rb), nullptr, descrC.get(),
        nullptr, nullptr, nullptr, &bytes), ACL_SPARSE_STATUS_SUCCESS);
    auto work = DeviceBuffer::alloc(bytes);
    const int sentinel[] = {-9, -9, -9, -9, -9};
    auto rc = DeviceBuffer::copyFrom(sentinel, sizeof(sentinel));
    int count = -1;
    ASSERT_EQ(aclsparseXcsrgeam2Nnz(handle.get(), m, n, descrA.get(), 0, AsInts(ra), nullptr,
        descrB.get(), 0, AsInts(rb), nullptr, descrC.get(), AsInts(rc), deviceMode ? AsInts(dc) : &count,
        work.raw()), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclsparseCcsrgeam2(handle.get(), m, n, a, descrA.get(), 0, nullptr, AsInts(ra), nullptr,
        b, descrB.get(), 0, nullptr, AsInts(rb), nullptr, descrC.get(), nullptr, AsInts(rc), nullptr,
        work.raw()), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(env.stream()), ACL_SUCCESS);
    if (deviceMode) {
        dc.copyToHost(&count, sizeof(count));
    }
    EXPECT_EQ(count, 0);
    std::array<int, 5> got{};
    rc.copyToHost(got.data(), sizeof(sentinel));
    for (int i = 0; i < static_cast<int>(got.size()); ++i) {
        EXPECT_EQ(got[i], i <= m ? 1 : sentinel[i]);
    }
}
} // namespace

TEST(Ccsrgeam2Device, ThreeStagesPreserveZeroCoordinatesForHostAndDeviceScalars)
{
    AclEnvScope env;
    HandleManager handle;
    handle.setStream(env.stream());
    for (int mask = 0; mask < 8; ++mask) {
        SCOPED_TRACE(mask);
        CheckThreeStages(env, handle, mask & 1, (mask >> 1) & 1, mask >> 2);
    }
}

TEST(Ccsrgeam2Device, EmptyStorageAcceptsNullColumnsAndValues)
{
    AclEnvScope env;
    HandleManager handle;
    handle.setStream(env.stream());
    MatDescrGuard descrA, descrB, descrC;
    descrB.setIndexBase(1);
    descrC.setIndexBase(1);
    const int rowA[] = {0, 0, 0, 0}, rowB[] = {1, 1, 1, 1};
    auto ra = DeviceBuffer::copyFrom(rowA, sizeof(rowA)), rb = DeviceBuffer::copyFrom(rowB, sizeof(rowB));
    aclsparseComplex64 alpha{0, 1}, beta{-2, 3};
    auto da = DeviceBuffer::copyFrom(&alpha, sizeof(alpha)), db = DeviceBuffer::copyFrom(&beta, sizeof(beta));
    auto dc = DeviceBuffer::alloc(sizeof(int));

    const int shapes[][2] = {{3, 4}, {3, 0}, {0, 4}, {0, 0}};
    for (const auto &shape : shapes) {
        const int m = shape[0], n = shape[1];
        SCOPED_TRACE(::testing::Message() << "m=" << m << ", n=" << n);
        for (bool deviceMode : {false, true}) {
            CheckEmptyShapeMode(env, handle, descrA, descrB, descrC, ra, rb, da, db, dc, alpha, beta, m, n, deviceMode);
            ExpectDeviceInput(ra, rowA);
            ExpectDeviceInput(rb, rowB);
        }
    }
}
