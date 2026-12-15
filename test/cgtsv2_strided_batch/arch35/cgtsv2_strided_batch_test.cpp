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


#include <climits>
#include <complex>
#include <cstring>

#include "test_common.h"

namespace {
using Value = aclsparseComplex64;
using Complex = std::complex<double>;
using Values = std::vector<Value>;
constexpr Value kGuard{123.5f, -72.25f};
constexpr size_t kTail = 5;
constexpr double kTolerance = 1.0 / 8192.0;

Complex Promote(Value value)
{
    return {value.real, value.imag};
}

Value Narrow(Complex value)
{
    return {static_cast<float>(value.real()), static_cast<float>(value.imag())};
}

struct KnownSystem {
    int rows;
    int batches;
    int stride;
    Values lower;
    Values diagonal;
    Values upper;
    Values rhs;
    std::vector<Complex> expected;
};

KnownSystem MakeKnownSystem(int rows, int batches, int stride)
{
    const size_t count = static_cast<size_t>(batches - 1) * stride + rows + kTail;
    KnownSystem system{
        rows,
        batches,
        stride,
        Values(count, kGuard),
        Values(count, kGuard),
        Values(count, kGuard),
        Values(count, kGuard),
        std::vector<Complex>(count),
    };
    for (int batch = 0; batch < batches; ++batch) {
        const size_t base = static_cast<size_t>(batch) * stride;
        for (int row = 0; row < rows; ++row) {
            const size_t i = base + row;
            system.lower[i] = row == 0 ? Value{} : Value{0.15f, -0.21f};
            system.diagonal[i] = {2.0f + 0.04f * ((row + batch) % 9), -0.31f};
            system.upper[i] = row == rows - 1 ? Value{} : Value{-0.25f, 0.13f};
            system.expected[i] = {
                0.125 * ((3 * row + batch) % 17 - 8),
                0.0625 * ((row + 5 * batch) % 13 - 6),
            };
        }
        for (int row = 0; row < rows; ++row) {
            const size_t i = base + row;
            auto value = Promote(system.diagonal[i]) * system.expected[i];
            if (row > 0) {
                value += Promote(system.lower[i]) * system.expected[i - 1];
            }
            if (row < rows - 1) {
                value += Promote(system.upper[i]) * system.expected[i + 1];
            }
            system.rhs[i] = Narrow(value);
        }
    }
    return system;
}

void CheckSolution(const KnownSystem& system, const Values& result)
{
    ASSERT_GT(system.stride, 0);
    const size_t count = system.rhs.size();
    int row = 0;
    for (size_t i = 0; i < count; ++i, ++row) {
        if (row == system.stride) {
            row = 0;
        }
        if (i >= count - kTail || row >= system.rows) {
            ASSERT_EQ(std::memcmp(&result[i], &system.rhs[i], sizeof(Value)), 0) << "padding at " << i;
            continue;
        }
        const auto got = Promote(result[i]);
        const auto ref = system.expected[i];
        ASSERT_NEAR(got.real(), ref.real(), kTolerance * (1 + std::abs(ref.real()))) << i;
        ASSERT_NEAR(got.imag(), ref.imag(), kTolerance * (1 + std::abs(ref.imag()))) << i;
        auto reconstructed = Promote(system.diagonal[i]) * got;
        if (row > 0) {
            reconstructed += Promote(system.lower[i]) * Promote(result[i - 1]);
        }
        if (row < system.rows - 1) {
            reconstructed += Promote(system.upper[i]) * Promote(result[i + 1]);
        }
        ASSERT_LT(std::abs(reconstructed - Promote(system.rhs[i])), 4 * kTolerance) << i;
    }
}

struct DeviceSystem {
    sparse_test::DeviceBuffer lower;
    sparse_test::DeviceBuffer diagonal;
    sparse_test::DeviceBuffer upper;
    sparse_test::DeviceBuffer rhs;
};

class Cgtsv2StridedBatchTest : public testing::Test {
protected:
    static void SetUpTestSuite()
    {
        env_ = std::make_unique<sparse_test::AclEnvScope>();
    }

    static void TearDownTestSuite()
    {
        env_.reset();
    }

    void SetUp() override
    {
        handle_ = std::make_unique<sparse_test::HandleManager>();
        ASSERT_EQ(aclsparseSetStream(handle_->get(), env_->stream()), ACL_SPARSE_STATUS_SUCCESS);
    }

    aclsparseStatus_t Solve(const KnownSystem& system, DeviceSystem& device, void* workspace)
    {
        return aclsparseCgtsv2StridedBatch(
            handle_->get(),
            system.rows,
            static_cast<const Value*>(device.lower.get()),
            static_cast<const Value*>(device.diagonal.get()),
            static_cast<const Value*>(device.upper.get()),
            static_cast<Value*>(device.rhs.get()),
            system.batches,
            system.stride,
            workspace
        );
    }

    void CheckRepeatedSolve(const KnownSystem& system, DeviceSystem& device, void* workspace)
    {
        const size_t bytes = system.rhs.size() * sizeof(Value);
        Values result(system.rhs.size());
        device.rhs.copyToHost(result.data(), bytes);
        ASSERT_EQ(std::memcmp(result.data(), system.rhs.data(), bytes), 0);
        Values previous(system.rhs.size());
        for (int repeat = 0; repeat < 2; ++repeat) {
            ASSERT_EQ(aclrtMemcpy(device.rhs.get(), bytes, system.rhs.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                ACL_SUCCESS);
            ASSERT_EQ(Solve(system, device, workspace), ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);
            device.rhs.copyToHost(result.data(), bytes);

            ASSERT_NO_FATAL_FAILURE(CheckSolution(system, result));
            if (repeat == 0) {
                previous = result;
            } else {
                ASSERT_EQ(std::memcmp(previous.data(), result.data(), bytes), 0);
            }
        }
        device.lower.copyToHost(result.data(), bytes);
        ASSERT_EQ(std::memcmp(result.data(), system.lower.data(), bytes), 0);
        device.diagonal.copyToHost(result.data(), bytes);
        ASSERT_EQ(std::memcmp(result.data(), system.diagonal.data(), bytes), 0);
        device.upper.copyToHost(result.data(), bytes);
        ASSERT_EQ(std::memcmp(result.data(), system.upper.data(), bytes), 0);
    }

    void RunKnownSolution(int m, int batches, int stride, bool expectWorkspace)
    {
        SCOPED_TRACE(testing::Message() << "m=" << m << " batches=" << batches << " stride=" << stride);
        ASSERT_GE(stride, m);
        const auto system = MakeKnownSystem(m, batches, stride);
        const size_t bytes = system.rhs.size() * sizeof(Value);
        DeviceSystem device{
            sparse_test::DeviceBuffer::copyFrom(system.lower.data(), bytes),
            sparse_test::DeviceBuffer::copyFrom(system.diagonal.data(), bytes),
            sparse_test::DeviceBuffer::copyFrom(system.upper.data(), bytes),
            sparse_test::DeviceBuffer::copyFrom(system.rhs.data(), bytes),
        };

        size_t workspaceBytes = 0;
        ASSERT_EQ(aclsparseCgtsv2StridedBatch_bufferSizeExt(
            handle_->get(),
            m,
            static_cast<const Value*>(device.lower.get()),
            static_cast<const Value*>(device.diagonal.get()),
            static_cast<const Value*>(device.upper.get()),
            static_cast<const Value*>(device.rhs.get()),
            batches,
            stride,
            &workspaceBytes
        ), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(workspaceBytes > 0, expectWorkspace);
        auto workspace = sparse_test::DeviceBuffer::alloc(workspaceBytes);
        if (expectWorkspace) {
            ASSERT_EQ(workspaceBytes % 128, 0U);
            EXPECT_EQ(Solve(system, device, nullptr), ACL_SPARSE_STATUS_INVALID_VALUE);
            auto* unaligned = static_cast<uint8_t*>(workspace.get()) + 4;
            EXPECT_EQ(Solve(system, device, unaligned), ACL_SPARSE_STATUS_INVALID_VALUE);
        }
        CheckRepeatedSolve(system, device, workspace.get());
    }

    void CheckDiagonalDivision(int batches, Value pivot, Value input)
    {
        constexpr int rows = 3;
        const size_t count = rows * batches;
        const size_t bytes = count * sizeof(Value);
        const Values zeros(count, Value{});
        const Values diagonal(count, pivot);
        const Values rhs(count, input);
        auto dl = sparse_test::DeviceBuffer::copyFrom(zeros.data(), bytes);
        auto d = sparse_test::DeviceBuffer::copyFrom(diagonal.data(), bytes);
        auto du = sparse_test::DeviceBuffer::copyFrom(zeros.data(), bytes);
        auto x = sparse_test::DeviceBuffer::copyFrom(rhs.data(), bytes);

        ASSERT_EQ(aclsparseCgtsv2StridedBatch(
            handle_->get(),
            rows,
            static_cast<const Value*>(dl.get()),
            static_cast<const Value*>(d.get()),
            static_cast<const Value*>(du.get()),
            static_cast<Value*>(x.get()),
            batches,
            rows,
            nullptr
        ), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);

        Values result(count);
        x.copyToHost(result.data(), bytes);
        const auto expected = Promote(input) / Promote(pivot);
        for (const auto& value : result) {
            ASSERT_FLOAT_EQ(value.real, static_cast<float>(expected.real()));
            ASSERT_FLOAT_EQ(value.imag, static_cast<float>(expected.imag()));
        }
    }

    inline static std::unique_ptr<sparse_test::AclEnvScope> env_;
    std::unique_ptr<sparse_test::HandleManager> handle_;
};

TEST_F(Cgtsv2StridedBatchTest, MinimalCompact)
{
    RunKnownSolution(3, 1, 3, false);
}

TEST_F(Cgtsv2StridedBatchTest, LargeFiniteNumerator)
{
    CheckDiagonalDivision(1, {1.0f, 1.0f}, {0x1p127f, 0x1p127f});
}

TEST_F(Cgtsv2StridedBatchTest, ShortBatchesLargeFiniteNumerator)
{
    // Reach the short-batch kernel on 950PR with 512 compact three-row systems.
    CheckDiagonalDivision(512, {0.4f, -0.2f}, {0x1p127f, 0x1p125f});
}

TEST_F(Cgtsv2StridedBatchTest, CompactManyBatches)
{
    RunKnownSolution(31, 151, 31, false);
}

TEST_F(Cgtsv2StridedBatchTest, PaddedNonPowerOfTwo)
{
    RunKnownSolution(63, 17, 81, false);
}

TEST_F(Cgtsv2StridedBatchTest, PaddedShortPairedBatches)
{
    RunKnownSolution(127, 64, 135, false);
}

TEST_F(Cgtsv2StridedBatchTest, PaddedPairedBatches)
{
    RunKnownSolution(257, 64, 260, false);
}

TEST_F(Cgtsv2StridedBatchTest, PairedInternalSegments)
{
    RunKnownSolution(511, 64, 527, false);
}

TEST_F(Cgtsv2StridedBatchTest, LongPowerOfTwo)
{
    RunKnownSolution(4096, 32, 4096, true);
}

TEST_F(Cgtsv2StridedBatchTest, WorkspacePath)
{
    RunKnownSolution(4097, 9, 4101, true);
}

TEST_F(Cgtsv2StridedBatchTest, RejectsInvalidDimensionsAndWritableOverlap)
{
    constexpr size_t bytes = 3 * sizeof(Value);
    auto coeff = sparse_test::DeviceBuffer::alloc(bytes);
    auto rhs = sparse_test::DeviceBuffer::alloc(bytes);
    const auto* p = static_cast<const Value*>(coeff.get());
    auto* x = static_cast<Value*>(rhs.get());
    size_t workspaceBytes = 0;
    const auto query = [&](int m, const Value* output, int batchCount, int stride) {
        return aclsparseCgtsv2StridedBatch_bufferSizeExt(
            handle_->get(), m, p, p, p, output, batchCount, stride, &workspaceBytes
        );
    };

    EXPECT_EQ(query(3, x, 1, 3), ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(query(2, x, 1, 3), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(3, x, 0, 3), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(3, x, 1, 2), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(INT_MAX, x, INT_MAX, INT_MAX), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(3, nullptr, 1, 3), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(query(3, p, 1, 3), ACL_SPARSE_STATUS_INVALID_VALUE);
}
} // namespace
