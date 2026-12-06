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
 * Shared arch22/arch35 contract tests; all arithmetic is executed by public APIs.
 */
#ifndef TEST_SPMV_OP_CONTRACT_TESTS_H_
#define TEST_SPMV_OP_CONTRACT_TESTS_H_
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <limits>
#include <memory>
#include "spmv_op_contract_session.h"
#include "spmv_op_storage.h"
#include "tiling/platform/platform_ascendc.h"
// Only the targeted scheduling check inspects the shared workspace layout.
#include "../../sparse/spmv_op/spmv_op.h"

namespace sparse_test {
inline std::vector<SpmvContractParam> SpmvContractCases() {
    std::vector<SpmvContractParam> cases;
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        const std::string dtype = type == ACL_FLOAT ? "FP32" : type == ACL_FLOAT16 ? "FP16" : "BF16";
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG_DEFAULT, ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (auto row : {ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_64I}) for (int base : {0, 1}) {
                SpmvContractParam p; p.type = type; p.alg = alg; p.rowType = row; p.base = base;
                p.device = base != 0; p.alias = row == ACL_SPARSE_INDEX_64I;
                p.name = dtype + "_A" + std::to_string(alg) + (row == ACL_SPARSE_INDEX_64I ? "_I64" : "_I32") + "_B" + std::to_string(base);
                cases.push_back(p);
            }
            for (const auto& pattern : {"zero_rows", "zero_cols", "empty", "single", "cancel", "midpoint", "long", "null_y"}) {
                SpmvContractParam p; p.type = type; p.alg = alg; p.device = true; p.base = 1; p.rowType = ACL_SPARSE_INDEX_64I;
                p.nullY = std::string(pattern) == "null_y"; p.pattern = p.nullY ? "skew" : pattern;
                p.name = dtype + "_A" + std::to_string(alg) + "_" + pattern;
                cases.push_back(p);
            }
        }
    }
    for (auto type : {ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (bool alias : {false, true}) {
                SpmvContractParam p; p.type = type; p.alg = alg;
                p.rowType = ACL_SPARSE_INDEX_64I; p.base = 1; p.device = true;
                p.alias = alias; p.pattern = "tile_edges";
                p.name = std::string(type == ACL_FLOAT16 ? "FP16" : "BF16") + "_Multicore_A" +
                    std::to_string(alg) + (alias ? "_alias" : "_separate");
                cases.push_back(p);
            }
        }
    }
    for (auto type : {ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            SpmvContractParam p; p.type = type; p.alg = alg;
            p.rowType = ACL_SPARSE_INDEX_64I; p.base = 1; p.device = true; p.pattern = "long_cancel";
            p.name = std::string(type == ACL_FLOAT16 ? "FP16" : "BF16") + "_LongCancellation_A" + std::to_string(alg);
            cases.push_back(p);
        }
    }
    return cases;
}
class SpMVOpContractTest : public ::testing::TestWithParam<SpmvContractParam> {
public:
    static void SetUpTestSuite() {
        env_ = std::make_unique<AclEnvScope>();
    }
    static void TearDownTestSuite() {
        env_.reset();
    }
protected:
    void SetUp() override {
        if (!env_) {
            GTEST_SKIP() << "ACL suite initialization failed; original SetUpTestSuite failure is retained";
        }
        handle_ = std::make_unique<HandleManager>();
        handle_->setStream(env_->stream());
    }
    void TearDown() override { handle_.reset(); }
    inline static std::unique_ptr<AclEnvScope> env_;
    std::unique_ptr<HandleManager> handle_;
};
TEST_P(SpMVOpContractTest, PrecisionGuardsReuseAndDeterminism) {
    const auto p = GetParam();
    SpmvContractSession session(*handle_, env_->stream(), p, SpmvContractMatrix(p.pattern),
        p.pattern == "long_cancel" && p.type == ACL_FLOAT16 ? std::ldexp(1.0f, 30) :
            ((p.pattern == "midpoint" || p.pattern == "long_cancel") ? 1.0f : 0.75f),
        (p.pattern == "midpoint" || p.pattern == "long_cancel") ? 0.0f : -0.5f);
    auto first = session.Run(); session.CheckReference(first);
    if (p.pattern == "long_cancel" && p.type == ACL_FLOAT16) {
        uint16_t counterexampleOutput = 0;
        ASSERT_GE(first.size(), 2 * sizeof(uint16_t));
        ASSERT_EQ(memcpy_s(&counterexampleOutput, sizeof(counterexampleOutput),
            first.data() + sizeof(uint16_t), sizeof(counterexampleOutput)), EOK);
        EXPECT_EQ(counterexampleOutput, 0x0040) << "128-term original-Dot2 counterexample must retain 2^-18";
    }
    if (p.pattern == "tile_edges") session.CheckMulticoreHalfwords();
    const int repeats = p.pattern == "tile_edges" ? 31 : 5;
    for (int repeat = 0; repeat < repeats; ++repeat) EXPECT_EQ(session.Run(), first) << "repeat=" << repeat;
    if (p.alg != ACL_SPARSE_SPMVOP_ALG2) { session.UpdateValues(); session.CheckReference(session.Run()); }
}
INSTANTIATE_TEST_SUITE_P(Contract, SpMVOpContractTest, ::testing::ValuesIn(SpmvContractCases()),
    [](const ::testing::TestParamInfo<SpmvContractParam>& info) { return info.param.name; });

TEST(SpMVOpStorageTest, KnownRoundToNearestEvenAndSpecialValues) {
    EXPECT_EQ(SpmvAccurateSum({1.0L, std::ldexp(1.0L, -133), -1.0L}), std::ldexp(1.0L, -133));
    EXPECT_EQ(SpmvEncode16(0.9f, ACL_BF16), 0x3f66);
    EXPECT_EQ(SpmvEncode16(1.00048828125f, ACL_FLOAT16), 0x3c00);
    EXPECT_EQ(SpmvEncode16(1.99951171875f, ACL_FLOAT16), 0x4000);
    EXPECT_EQ(SpmvEncode16(-0.0f, ACL_FLOAT16), 0x8000);
    EXPECT_EQ(SpmvEncode16(-0.0f, ACL_BF16), 0x8000);
    EXPECT_EQ(SpmvEncode16(std::ldexp(1.0f, -24), ACL_FLOAT16), 1);
    EXPECT_EQ(SpmvEncode16(std::ldexp(1.0f, -25), ACL_FLOAT16), 0);
    EXPECT_TRUE(std::isinf(SpmvDecode16(0x7c00, ACL_FLOAT16)));
    EXPECT_TRUE(std::isnan(SpmvDecode16(0x7e00, ACL_FLOAT16)));
    for (uint32_t bits = 0; bits <= 65535; ++bits) {
        for (auto type : {ACL_FLOAT16, ACL_BF16}) {
            const float value = SpmvDecode16(static_cast<uint16_t>(bits), type);
            if (!std::isnan(value)) EXPECT_EQ(SpmvEncode16(value, type), bits);
        }
    }
}
TEST(SpMVOpContractErrors, RejectInvalidTypesSizesAndRequiredArguments) {
    AclEnvScope env; HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SpmvContractParam p; p.type = type;
        SpmvContractSession session(handle, env.stream(), p, SpmvContractMatrix("skew"));
        size_t bytes = 0;
        EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, session.Mat(), nullptr, nullptr,
            nullptr, ACL_FLOAT16, p.alg, &bytes), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_TRANSPOSE, session.Mat(), nullptr, nullptr,
            nullptr, ACL_FLOAT, p.alg, &bytes), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, session.Mat(), nullptr, nullptr,
            nullptr, ACL_FLOAT, static_cast<aclsparseSpMVOpAlg_t>(999), &bytes), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, session.Mat(), nullptr, nullptr,
            nullptr, ACL_FLOAT, p.alg, nullptr), ACL_SPARSE_STATUS_INVALID_VALUE);
        const auto otherType = type == ACL_FLOAT ? ACL_FLOAT16 : ACL_FLOAT;
        auto wrongType = DnVecManager::createConst(113, session.XData(), otherType);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), session.AlphaPtr(), session.BetaPtr(), wrongType.cget(),
            session.Y().cget(), session.Z().get()), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        auto wrongYType = DnVecManager::createConst(67, session.YPtr(), otherType);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), session.AlphaPtr(), session.BetaPtr(), session.X().cget(),
            wrongYType.cget(), session.Z().get()), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        auto wrongZType = DnVecManager::create(67, session.ZPtr(), otherType);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), session.AlphaPtr(), session.BetaPtr(), session.X().cget(),
            session.Y().cget(), wrongZType.get()), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        auto wrongSize = DnVecManager::createConst(112, session.XData(), type);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), session.AlphaPtr(), session.BetaPtr(), wrongSize.cget(),
            session.Y().cget(), session.Z().get()), ACL_SPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), nullptr, session.BetaPtr(), session.X().cget(),
            session.Y().cget(), session.Z().get()), ACL_SPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), session.Plan(), session.AlphaPtr(), session.BetaPtr(), session.X().cget(),
            nullptr, session.Z().get()), ACL_SPARSE_STATUS_INVALID_VALUE);
        aclsparseSpMVOpDescr_t descr = nullptr;
        EXPECT_EQ(aclsparseSpMVOp_createDescr(handle.get(), &descr, ACL_SPARSE_OP_NON_TRANSPOSE, session.Mat(),
            session.X().cget(), session.Y().cget(), session.Z().get(), ACL_FLOAT, ACL_SPARSE_SPMVOP_ALG2, nullptr),
            ACL_SPARSE_STATUS_INVALID_VALUE);
        auto unsupported = SpMatManager::createConstCsr(0, 0, 0, nullptr, nullptr, nullptr,
            ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, ACL_INT32);
        EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, unsupported.get(), nullptr, nullptr,
            nullptr, ACL_FLOAT, p.alg, &bytes), ACL_SPARSE_STATUS_NOT_SUPPORTED);
    }
}
TEST(SpMVOpBenchmark, EventSamples) {
    if (!std::getenv("SPMV_OP_BENCHMARK")) GTEST_SKIP() << "Set SPMV_OP_BENCHMARK=1 to collect timing samples";
    AclEnvScope env; HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (const auto& pattern : {"benchmark_short", "benchmark_skew"}) {
                SpmvContractParam p; p.type = type; p.alg = alg; p.pattern = pattern; p.device = true;
                const auto totalBegin = std::chrono::steady_clock::now();
                SpmvContractSession session(handle, env.stream(), p, SpmvContractMatrix(pattern));
                const auto first = session.Run();
                const double firstCallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - totalBegin).count();
                session.CheckReference(first);
                for (int warmup = 0; warmup < 5; ++warmup) session.Enqueue(false);
                SpmvCheckAcl(aclrtSynchronizeStream(env.stream()), "warmup sync");
                std::vector<float> samples;
                std::vector<double> wallSamples;
                for (int sample = 0; sample < 31; ++sample) {
                    EventGuard begin, end;
                    const auto wallBegin = std::chrono::steady_clock::now();
                    begin.record(env.stream()); session.Enqueue(false); end.record(env.stream());
                    SpmvCheckAcl(aclrtSynchronizeStream(env.stream()), "timing sync");
                    samples.push_back(EventGuard::elapsedMs(begin, end));
                    wallSamples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallBegin).count());
                    std::cout << "SPMV_OP_SAMPLE," << static_cast<int>(type) << ',' << static_cast<int>(alg) << ',' << pattern << ',' << sample << ',' << std::setprecision(9) << samples.back() << ',' << wallSamples.back() << '\n';
                }
                std::sort(samples.begin(), samples.end()); std::sort(wallSamples.begin(), wallSamples.end());
                const auto& csr = session.Csr();
                std::cout << "SPMV_OP_BENCH," << static_cast<int>(type) << ',' << static_cast<int>(alg) << ',' << pattern << ','
                    << csr.rows << ',' << csr.cols << ',' << csr.nnz << ",731,977,5,31," << session.PreprocessMs() << ','
                    << samples[15] << ',' << samples[3] << ',' << samples[27] << ',' << wallSamples[15] << ',' << firstCallMs << '\n';
                session.CheckReference(session.Run());
            }
        }
    }
}
} // namespace sparse_test
#endif
