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

#include "test_common.h"

#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cgtsv_interleaved_batch_npu_wrapper.h"

namespace sparse_test {
namespace {

// Every equation has the exact known solution 1+0i. Mixed scales use independent
// diagonals, so rescaling a neighbouring row must not erase the smaller pivot.
CgtsvBatch MakeExtremeSystem(int m, int batches, int kind)
{
    CgtsvBatch data;
    data.m = m;
    data.batchCount = batches;
    const size_t count = CgtsvElementCount(m, batches);
    data.dl.assign(count, C64{0.0f, 0.0f});
    data.d.resize(count);
    data.du.assign(count, C64{0.0f, 0.0f});
    data.x.resize(count);
    for (int row = 0; row < m; ++row) {
        const int exponent = kind == 2 ? (row % 2 == 0 ? 127 : -100) : kind == 3 ? -100 : 127;
        const float scale = std::ldexp(1.0f, exponent);
        const C64 diagonal{scale, kind == 1 ? 0.0f : scale};
        const float low = row > 0 && kind != 2 ? scale * 0.125f : 0.0f;
        for (int batch = 0; batch < batches; ++batch) {
            const size_t index = At(row, batch, batches);
            const bool ordinary = batch % 3 == 1;
            data.dl[index] = C64{ordinary ? (low == 0.0f ? 0.0f : 0.125f) : low, 0.0f};
            data.d[index] = ordinary ? C64{1.0f, diagonal.imag == 0.0f ? 0.0f : 1.0f} : diagonal;
            data.x[index] = C64{data.d[index].real + data.dl[index].real, data.d[index].imag};
        }
    }
    return data;
}

void CheckExtremeSolution(const CgtsvRun &run, const CgtsvBatch &data, const std::string &name,
                          bool firstRowOnly = false)
{
    ASSERT_EQ(run.queryStatus, ACL_SPARSE_STATUS_SUCCESS) << name;
    ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << name;
    const std::vector<float> actual = CgtsvComponents(run.x, data.m, data.batchCount, 0);
    std::vector<double> golden(actual.size(), 0.0);
    for (size_t i = 0; i < golden.size(); i += 2) {
        golden[i] = !firstRowOnly || i % (2 * static_cast<size_t>(data.m)) == 0 ? 1.0 : 0.0;
    }
    VerifyConfig cfg;
    const MixedToleranceDefaults defaults = getMixedToleranceDefaults(ACL_FLOAT);
    applyMixedToleranceInternal(cfg, defaults);
    cfg.mixedMaxAbsErrorLimit = defaults.maxAbsErrorLimitFixed;
    cfg.mode = PrecisionMode::MIXED_TOLERANCE_ANCHOR;
    EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, name));
}

CgtsvBatch MakeScratchReuseSystem(int batches, size_t active, int pass)
{
    CgtsvBatch data = MakeExtremeSystem(65, batches, 0);
    if (active == 0) {
        ADD_FAILURE() << "Scratch workspace must contain an active slot";
        return data;
    }
    for (int batch = 0; batch < batches; ++batch) {
        const int directRow = (static_cast<size_t>(batch) / active + pass) % 2 == 0 ? 0 : 64;
        for (int row = 0; row < data.m; ++row) {
            const size_t index = At(row, batch, batches);
            const float value = row == directRow ? 0x1p+127f : 1.0f;
            data.dl[index] = C64{0.0f, 0.0f};
            data.d[index] = C64{value, value};
            data.du[index] = C64{0.0f, 0.0f};
            data.x[index] = data.d[index];
        }
    }
    return data;
}

CgtsvBatch MakeSmallComponentSystem(int batches, int kind)
{
    CgtsvBatch data = MakeExtremeSystem(2, batches, 0);
    for (int batch = 0; batch < batches; ++batch) {
        const size_t first = At(0, batch, batches);
        const size_t next = At(1, batch, batches);
        data.d[first] = C64{kind == 0 ? 0x1p+60f : kind == 1 ? 0x1p-124f : 1.0f, 0.0f};
        data.d[next] = C64{kind == 0 ? 0x1p-63f : kind == 1 ? 0x1p+61f : 1.0f, 0.0f};
        data.du[first] = C64{kind == 0 ? 0x1p-122f : kind == 1 ? 1.0f : 0.0f, 0.0f};
        data.dl[next] = kind == 2 ? C64{0x1p+127f, 0x1p+127f} :
            C64{kind == 0 ? 0x1p+121f : 0.0f, 0.0f};
        data.x[first] = C64{kind == 0 ? 0x1.4p-62f : kind == 1 ? 0.0f : 1.0f, 0.0f};
        data.x[next] = kind == 2 ? data.dl[next] : C64{kind == 0 ? 0.25f : 0x1p-63f, 0.0f};
    }
    return data;
}

class CgtsvExtremeTest : public ::testing::Test {
protected:
#ifndef GTEST_REMOVE_LEGACY_TEST_CASEAPI_
    static void TearDownTestCase() { env_.reset(); }
#else
    static void TearDownTestSuite() { env_.reset(); }
#endif

    void SetUp() override
    {
        if (!env_) env_ = std::make_unique<AclEnvScope>();
        ASSERT_NE(env_, nullptr);
        handle_ = std::make_unique<HandleManager>();
        handle_->setStream(env_->stream());
    }

    void TearDown() override
    {
        if (env_) {
            const aclError status = aclrtSynchronizeStream(env_->stream());
            EXPECT_EQ(status, ACL_SUCCESS);
            handle_.reset();
            if (status != ACL_SUCCESS) env_.reset();
        }
    }

    inline static std::unique_ptr<AclEnvScope> env_;
    std::unique_ptr<HandleManager> handle_;
};

TEST_F(CgtsvExtremeTest, FiniteLargeAndMixedScalesInResidentAndGlobalPaths)
{
    // 65537 systems exceed every supported resident grid (64 systems/core),
    // while one system fits in UB. m=1 isolates the final complex division.
    const std::pair<int, int> shapes[] = {{1, 1}, {3, 1}, {1, 65537}, {3, 65537},
        {63, 1}, {64, 1}, {65, 1}, {63, 8193}, {64, 8193}, {65, 8193}};
    for (const auto &shape : shapes) {
        for (int kind = 0; kind < 4; ++kind) {
            const CgtsvBatch data = MakeExtremeSystem(shape.first, shape.second, kind);
            for (int algo = 0; algo < 3; ++algo) {
                const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), algo, data);
                const std::string name = "extreme-m" + std::to_string(shape.first) + "-b" +
                    std::to_string(shape.second) + "-k" + std::to_string(kind) + "-a" + std::to_string(algo);
                CheckExtremeSolution(run, data, name);
            }
        }
    }
}

TEST_F(CgtsvExtremeTest, LargePivotCreatedDuringElimination)
{
    for (int batches : {1, 8193}) {
        CgtsvBatch data = MakeExtremeSystem(2, batches, 0);
        for (int batch = 0; batch < batches; ++batch) {
            const size_t first = At(0, batch, batches);
            const size_t next = At(1, batch, batches);
            data.d[first] = C64{1.0f, 0.0f};
            data.du[first] = C64{-0x1p+127f, -0x1p+127f};
            data.dl[next] = C64{1.0f, 0.0f};
            data.d[next] = C64{0x1p+120f, 0x1p+120f};
            data.x[first] = data.du[first];
            data.x[next] = data.d[next];
        }
        for (int algo : {0, 1}) {
            const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), algo, data);
            ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS);
            const auto values = CgtsvComponents(run.x, 2, batches, 0);
            for (int batch = 0; batch < batches; ++batch) {
                EXPECT_NEAR(values[4 * batch + 2], 1.0f, 1e-5f);
                EXPECT_NEAR(values[4 * batch + 3], 0.0f, 1e-5f);
            }
        }
    }
}

TEST_F(CgtsvExtremeTest, QrRotationExceedsFloatRange)
{
    for (int batches : {1, 8193}) {
        CgtsvBatch data = MakeExtremeSystem(2, batches, 0);
        const C64 large{3.0e38f, 0.0f};
        for (int batch = 0; batch < batches; ++batch) {
            const size_t first = At(0, batch, batches);
            const size_t next = At(1, batch, batches);
            data.d[first] = data.x[first] = large;
            data.d[next] = data.dl[next] = data.x[next] = large;
        }
        for (float upper : {0.0f, 0x1p-120f, 0x1p-124f, 0x1p-125f, 0x1p-126f}) {
            for (int batch = 0; batch < batches; ++batch) {
                data.du[At(0, batch, batches)] = C64{upper, 0.0f};
            }
            const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), 2, data);
            CheckExtremeSolution(run, data, "qr-rotation-b" + std::to_string(batches), true);
        }
    }
}

TEST_F(CgtsvExtremeTest, QrPreservesSmallPivotWithLargeUpperBand)
{
    const float tiny = 0x1p-100f;
    const float huge = 0x1p+100f;
    for (int batches : {1, 8193}) {
        for (bool coupled : {false, true}) {
            CgtsvBatch data = MakeExtremeSystem(2, batches, 0);
            for (int batch = 0; batch < batches; ++batch) {
                const size_t first = At(0, batch, batches);
                const size_t next = At(1, batch, batches);
                data.dl[first] = C64{0.0f, 0.0f};
                data.dl[next] = C64{coupled ? tiny : 0.0f, 0.0f};
                data.d[first] = C64{tiny, 0.0f};
                data.d[next] = C64{coupled ? -huge : 1.0f, 0.0f};
                data.du[first] = C64{huge, 0.0f};
                data.du[next] = C64{0.0f, 0.0f};
                data.x[first] = C64{tiny, 0.0f};
                data.x[next] = C64{coupled ? tiny : 0.0f, 0.0f};
            }
            for (int algo = 0; algo < 3; ++algo) {
                const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), algo, data);
                const std::string name = "dynamic-range-b" + std::to_string(batches) + "-c" +
                    std::to_string(coupled) + "-a" + std::to_string(algo);
                CheckExtremeSolution(run, data, name, true);
            }
        }
    }
}

// After a large pivot the next normal multiplier has a small but essential
// imaginary component. Computing its numerator first would flush it to zero.
TEST_F(CgtsvExtremeTest, LuReturnsToNormalRange)
{
    for (int batches : {1, 8193}) {
        CgtsvBatch data = MakeExtremeSystem(3, batches, 0);
        for (int batch = 0; batch < batches; ++batch) {
            const size_t i = At(0, batch, batches);
            const size_t j = At(1, batch, batches);
            const size_t k = At(2, batch, batches);
            data.d[i] = data.x[i] = C64{0x1p+80f, 0.0f};
            data.dl[j] = C64{0.0f, 0.0f};
            data.d[j] = C64{0x1p-60f, 0x1p-60f};
            data.du[j] = data.x[j] = C64{0x1p+100f, 0.0f};
            data.dl[k] = C64{0x1p-126f, 0x1.000002p-126f};
            data.d[k] = data.x[k] = C64{0x1p+34f, 0.0f};
        }
        const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), 1, data);
        ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS);
        const auto values = CgtsvComponents(run.x, 3, batches, 0);
        for (size_t i = 0; i < values.size(); ++i) {
            EXPECT_NEAR(values[i], i % 6 == 0 || i % 6 == 4 ? 1.0f : 0.0f, 1e-5f);
        }
    }
}

TEST_F(CgtsvExtremeTest, ScalingPreservesSmallComponents)
{
    for (int batches : {1, 8193}) {
        for (int kind = 0; kind < 3; ++kind) {
            const CgtsvBatch data = MakeSmallComponentSystem(batches, kind);
            for (int algo = kind == 0 ? 2 : 0; algo < 3; ++algo) {
                const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), algo, data);
                ASSERT_EQ(run.queryStatus, ACL_SPARSE_STATUS_SUCCESS);
                ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS);
                const auto values = CgtsvComponents(run.x, 2, batches, 0);
                for (int batch = 0; batch < batches; ++batch) {
                    const size_t first = 4 * static_cast<size_t>(batch);
                    const float firstScale = kind == 0 ? 0x1p+124f : 1.0f;
                    const float nextScale = kind == 0 ? 0x1p-60f : kind == 1 ? 0x1p+124f : 1.0f;
                    EXPECT_NEAR(values[first] * firstScale, kind == 1 ? -1.0f : 1.0f, 1e-5f);
                    EXPECT_NEAR(values[first + 2] * nextScale, kind == 2 ? 0.0f : 1.0f, 1e-5f);
                    EXPECT_NEAR(values[first + 1], 0.0f, 1e-5f);
                    EXPECT_NEAR(values[first + 3], 0.0f, 1e-5f);
                }
            }
        }
    }
}

TEST_F(CgtsvExtremeTest, ExtremeRowsChangeAcrossReusedScratchSlots)
{
    for (int batches : {1, 65537}) {
        for (int algo = 0; algo < 3; ++algo) {
            size_t bytes = 0;
            ASSERT_EQ(CgtsvQueryWorkspace(handle_->get(), algo, 65, batches, nullptr, nullptr, nullptr,
                nullptr, bytes), ACL_SPARSE_STATUS_SUCCESS);
            const size_t slotBytes = ((algo == 0 ? 1u : 3u) * 65u) * sizeof(C64);
            const size_t active = batches == 1 ? 1u : bytes / slotBytes;
            ASSERT_GT(active, 0u);
            if (batches > 1) {
                ASSERT_LT(active, static_cast<size_t>(batches));
            }
            for (int pass = 0; pass < 2; ++pass) {
                const CgtsvBatch data = MakeScratchReuseSystem(batches, active, pass);
                const CgtsvRun run = CgtsvRunOnNpu(handle_->get(), env_->stream(), algo, data);
                CheckExtremeSolution(run, data, "scratch-reuse-b" + std::to_string(batches) +
                    "-a" + std::to_string(algo) + "-p" + std::to_string(pass));
            }
        }
    }
}

} // namespace
} // namespace sparse_test
