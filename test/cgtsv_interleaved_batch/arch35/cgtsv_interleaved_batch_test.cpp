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

//
// API: aclsparseCgtsvInterleavedBatch(handle, algo, m, dl, d, du, x, batchCount, workspace)
//      aclsparseCgtsvInterleavedBatch_bufferSizeExt(handle, algo, m, dl, d, du, x, batchCount, bufferSizeInBytes)
//
// Data layout: row-major interleaved, element(row, batch) = row * batchCount + batch.
// algo: 0 = Thomas, 1 = LU with partial pivoting, 2 = QR (Givens).
//

#include "test_common.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../cgtsv_interleaved_batch_golden.h"
#include "../cgtsv_interleaved_batch_param.h"
#include "cgtsv_interleaved_batch_npu_wrapper.h"

namespace sparse_test {

constexpr const char *kSuccess = "ACL_SPARSE_STATUS_SUCCESS";
// complex128 reference residual of the reference itself
constexpr double kGoldenResidualLimit = 1e-12;
// float32 solution of a well-conditioned system: relative residual ceiling
constexpr double kSolutionResidualLimit = 1e-4;

class CgtsvInterleavedBatchTest : public ::testing::TestWithParam<CgtsvInterleavedBatchParam> {
public:
    static void SetUpTestSuite()
    {
        env_ = std::make_unique<AclEnvScope>();
        spHandle_ = std::make_unique<HandleManager>();
        spHandle_->setStream(env_->stream());
        goldenSelfTestOk_ = RunGoldenSelfTests();
        if (!goldenSelfTestOk_) {
            std::cerr << "[FATAL] complex128 golden self-test FAILED!\n";
        }
    }

    static void TearDownTestSuite()
    {
        spHandle_.reset();
        env_.reset();
    }

    // A known solution must be recovered from b = A * x (every algo gets the same reference).
    static bool RunGoldenSelfTests()
    {
        bool ok = true;
        const std::pair<int, int> shapes[] = {{1, 1}, {2, 3}, {3, 2}, {17, 5}, {257, 4}};
        for (const auto &shape : shapes) {
            const CgtsvBatch data = MakeKnownSolution(shape.first, shape.second, 42u + shape.first);
            const std::vector<double> golden = CgtsvGolden(data);
            const double residual = CgtsvMaxRelativeResidual(data, golden);
            if (!(residual < kGoldenResidualLimit)) {
                std::cerr << "[Golden self-test] FAIL: m=" << shape.first << " batch=" << shape.second
                          << " residual=" << residual << "\n";
                ok = false;
            }
        }
        return ok;
    }

protected:
    inline static std::unique_ptr<AclEnvScope> env_;
    inline static std::unique_ptr<HandleManager> spHandle_;
    inline static bool goldenSelfTestOk_ = false;
};

namespace {

// Task tolerance: the device output is float32 and the reference is complex128, so the anchor form of the
// mixed tolerance applies. FLOAT32 row of the standard: 2^-13 (atol and rtol), 99% matched, cap 1e-2.
void ApplyTaskTolerance(VerifyConfig &cfg)
{
    const MixedToleranceDefaults defaults = getMixedToleranceDefaults(ACL_FLOAT);
    applyMixedToleranceInternal(cfg, defaults);
    cfg.mixedMaxAbsErrorLimit = defaults.maxAbsErrorLimitFixed;
    cfg.mode = PrecisionMode::MIXED_TOLERANCE_ANCHOR;
}

// Batches [firstBatch, batchCount) of the inputs as a stand-alone batch, so the residual of a device
// solution for those batches is evaluated against their original right-hand side.
CgtsvBatch CgtsvBatchView(const CgtsvBatch &data, int firstBatch)
{
    CgtsvBatch view = data;
    view.batchCount = data.batchCount - firstBatch;
    const size_t total = static_cast<size_t>(data.m) * static_cast<size_t>(view.batchCount);
    view.dl.assign(total, C64{0.0f, 0.0f});
    view.d.assign(total, C64{0.0f, 0.0f});
    view.du.assign(total, C64{0.0f, 0.0f});
    view.x.assign(total, C64{0.0f, 0.0f});
    for (int b = 0; b < view.batchCount; ++b) {
        for (int row = 0; row < data.m; ++row) {
            view.dl[At(row, b, view.batchCount)] = data.dl[At(row, b + firstBatch, data.batchCount)];
            view.d[At(row, b, view.batchCount)] = data.d[At(row, b + firstBatch, data.batchCount)];
            view.du[At(row, b, view.batchCount)] = data.du[At(row, b + firstBatch, data.batchCount)];
            view.x[At(row, b, view.batchCount)] = data.x[At(row, b + firstBatch, data.batchCount)];
        }
    }
    return view;
}

std::vector<double> ToDouble(const std::vector<float> &values)
{
    return std::vector<double>(values.begin(), values.end());
}

// Interleaved components of a solution as doubles, ordered like CgtsvComponents.
std::vector<double> GoldenComponents(const CgtsvBatch &data, int firstBatch)
{
    return CgtsvGolden(data, firstBatch);
}

bool CoefficientsUntouched(const CgtsvBatch &data, const CgtsvRun &run)
{
    return CgtsvSameBits(run.dl, data.dl) && CgtsvSameBits(run.d, data.d) && CgtsvSameBits(run.du, data.du);
}

void VerifySolution(const CgtsvInterleavedBatchParam &p, const CgtsvBatch &data, const CgtsvRun &run, int firstBatch)
{
    const std::vector<float> actual = CgtsvComponents(run.x, p.m, p.batch_count, firstBatch);
    const std::vector<double> golden = GoldenComponents(data, firstBatch);
    ASSERT_EQ(actual.size(), golden.size()) << "[" << p.case_name << "] solution size mismatch";
    VerifyConfig cfg;
    ApplyTaskTolerance(cfg);
    EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, p.case_name))
        << "[" << p.case_name << "] precision verification FAILED";
    const double residual = CgtsvMaxRelativeResidual(data, golden, firstBatch);
    EXPECT_LT(residual, kGoldenResidualLimit) << "[" << p.case_name << "] reference residual too large";
    const double solutionResidual = CgtsvMaxRelativeResidual(CgtsvBatchView(data, firstBatch), ToDouble(actual), 0);
    EXPECT_LT(solutionResidual, kSolutionResidualLimit) << "[" << p.case_name << "] device solution residual";
    std::cout << "[" << p.case_name << "] reference relative residual = " << residual
              << ", device solution relative residual = " << solutionResidual << std::endl;
}

}  // namespace

// ============================================================================
// CSV-driven accuracy: build -> complex128 golden -> NPU -> mixed tolerance -> coefficients untouched
// ============================================================================
TEST_P(CgtsvInterleavedBatchTest, GenericSuccess)
{
    const CgtsvInterleavedBatchParam p = GetParam();
    std::cout << "\n==== " << p.case_name << " level=" << p.level << " m=" << p.m << " batch=" << p.batch_count
              << " algo=" << p.algo << " kind=" << p.kind << " ====\n";
    ASSERT_TRUE(goldenSelfTestOk_) << "complex128 golden self-test failed! Aborting.";
    ASSERT_EQ(p.expect_result, kSuccess);

    const CgtsvBatch data = MakeCgtsvBatch(p);
    const CgtsvRun run = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), p.algo, data);
    ASSERT_EQ(run.queryStatus, ACL_SPARSE_STATUS_SUCCESS) << "[" << p.case_name << "] bufferSizeExt failed";
    ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "[" << p.case_name << "] solve failed";
    EXPECT_TRUE(CoefficientsUntouched(data, run)) << "[" << p.case_name << "] dl/d/du were modified";
    EXPECT_GE(run.workspaceBytes, 128u);
    EXPECT_EQ(run.workspaceBytes % 128u, 0u);

    // batch 0 is only diagnosed for the poisoned kinds; the remaining batches are compared.
    const int firstBatch = IsDiagnosticKind(p.kind) ? 1 : 0;
    if (IsZeroPivotKind(p.kind) && p.algo == 0) {
        // Thomas has no pivot to fall back on: a zero leading pivot propagates Inf/NaN, by contract.
        EXPECT_TRUE(CgtsvAnyNonFinite(run.x))
            << "[" << p.case_name << "] Thomas must not hide a zero pivot";
        std::cout << "[" << p.case_name << "] zero pivot under algo=0 reported as non-finite output" << std::endl;
        return;
    }
    VerifySolution(p, data, run, firstBatch);
}

INSTANTIATE_TEST_SUITE_P(
    CgtsvInterleavedBatch,
    CgtsvInterleavedBatchTest,
    ::testing::ValuesIn(GetCasesFromCsv<CgtsvInterleavedBatchParam>(
        "cgtsv_interleaved_batch_test.csv")),
    [](const ::testing::TestParamInfo<CgtsvInterleavedBatchParam> &info) {
        return info.param.caseId();
    }
);

// ============================================================================
// Exception paths and contract checks (direct API calls, no golden)
// ============================================================================
class CgtsvInterleavedBatchContractTest : public ::testing::Test {
public:
    static void SetUpTestSuite()
    {
        env_ = std::make_unique<AclEnvScope>();
        spHandle_ = std::make_unique<HandleManager>();
        spHandle_->setStream(env_->stream());
    }
    static void TearDownTestSuite()
    {
        spHandle_.reset();
        env_.reset();
    }

protected:
    inline static std::unique_ptr<AclEnvScope> env_;
    inline static std::unique_ptr<HandleManager> spHandle_;

    // Four device arrays of |totalElems| complex64 values and an over-allocated workspace.
    struct Buffers {
        DeviceBuffer dl;
        DeviceBuffer d;
        DeviceBuffer du;
        DeviceBuffer x;
        DeviceBuffer workspace;
    };

    static Buffers MakeBuffers(int totalElems, size_t workspaceBytes)
    {
        Buffers bs;
        const std::vector<C64> value(static_cast<size_t>(totalElems > 0 ? totalElems : 1), C64{1.0f, 0.5f});
        const size_t bytes = value.size() * sizeof(C64);
        bs.dl = DeviceBuffer::copyFrom(value.data(), bytes);
        bs.d = DeviceBuffer::copyFrom(value.data(), bytes);
        bs.du = DeviceBuffer::copyFrom(value.data(), bytes);
        bs.x = DeviceBuffer::copyFrom(value.data(), bytes);
        bs.workspace = DeviceBuffer::alloc(workspaceBytes + 128);
        return bs;
    }

    static void *Workspace(const Buffers &bs, uintptr_t offset)
    {
        const uintptr_t aligned = (reinterpret_cast<uintptr_t>(bs.workspace.raw()) + 127u) & ~static_cast<uintptr_t>(127u);
        return reinterpret_cast<void *>(aligned + offset);
    }
};

TEST_F(CgtsvInterleavedBatchContractTest, NullHandleIsRejected)
{
    auto bs = MakeBuffers(16, 256);
    size_t bytes = 1;
    EXPECT_EQ(CgtsvQueryWorkspace(nullptr, 0, 4, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), bytes),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(CgtsvSolveRaw(nullptr, 0, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4, Workspace(bs, 0)),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CgtsvInterleavedBatchContractTest, InvalidAlgoIsRejectedNotSubstituted)
{
    auto bs = MakeBuffers(16, 256);
    size_t bytes = 12345;
    for (int algo : {-1, 3, 7, 2147483647}) {
        EXPECT_EQ(CgtsvQueryWorkspace(spHandle_->get(), algo, 4, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(),
                                      bytes),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "algo=" << algo;
        EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), algo, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4,
                                Workspace(bs, 0)),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "algo=" << algo;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, InvalidDimensionsAreRejected)
{
    auto bs = MakeBuffers(16, 256);
    size_t bytes = 0;
    for (int m : {0, -1}) {
        EXPECT_EQ(CgtsvQueryWorkspace(spHandle_->get(), 0, m, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(),
                                      bytes),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "m=" << m;
        EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, m, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4,
                                Workspace(bs, 0)),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "m=" << m;
    }
    for (int bc : {0, -5}) {
        EXPECT_EQ(CgtsvQueryWorkspace(spHandle_->get(), 0, 4, bc, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(),
                                      bytes),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "batchCount=" << bc;
        EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), bc,
                                Workspace(bs, 0)),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "batchCount=" << bc;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, UnrepresentableSizeIsRejected)
{
    auto bs = MakeBuffers(16, 256);
    const int big = std::numeric_limits<int>::max();
    size_t bytes = 0;
    EXPECT_EQ(aclsparseCgtsvInterleavedBatch_bufferSizeExt(spHandle_->get(), 0, big, static_cast<const C64 *>(bs.dl.get()),
        static_cast<const C64 *>(bs.d.get()), static_cast<const C64 *>(bs.du.get()), static_cast<const C64 *>(bs.x.get()),
        big, &bytes), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, big, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), big,
                            Workspace(bs, 0)),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgtsvInterleavedBatchContractTest, NullBufferSizePointerIsRejected)
{
    EXPECT_EQ(aclsparseCgtsvInterleavedBatch_bufferSizeExt(spHandle_->get(), 0, 4, nullptr, nullptr, nullptr, nullptr, 4,
        nullptr), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgtsvInterleavedBatchContractTest, QueryIgnoresDataPointers)
{
    size_t bytes = 0;
    EXPECT_EQ(CgtsvQueryWorkspace(spHandle_->get(), 1, 32, 4, nullptr, nullptr, nullptr, nullptr, bytes),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_GE(bytes, 128u);
    EXPECT_EQ(bytes % 128u, 0u);
}

TEST_F(CgtsvInterleavedBatchContractTest, NullDataPointerIsRejected)
{
    auto bs = MakeBuffers(16, 256);
    C64 *dl = static_cast<C64 *>(bs.dl.get());
    C64 *d = static_cast<C64 *>(bs.d.get());
    C64 *du = static_cast<C64 *>(bs.du.get());
    C64 *x = static_cast<C64 *>(bs.x.get());
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, nullptr, d, du, x, 4, Workspace(bs, 0)),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, dl, nullptr, du, x, 4, Workspace(bs, 0)),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, dl, d, nullptr, x, 4, Workspace(bs, 0)),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, dl, d, du, nullptr, 4, Workspace(bs, 0)),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgtsvInterleavedBatchContractTest, WorkspaceMustBeNonNullAndAligned)
{
    auto bs = MakeBuffers(16, 1024);
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    for (uintptr_t offset : {uintptr_t(1), uintptr_t(64), uintptr_t(127)}) {
        EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4,
                                Workspace(bs, offset)),
                  ACL_SPARSE_STATUS_INVALID_VALUE) << "offset=" << offset;
    }
    EXPECT_EQ(CgtsvSolveRaw(spHandle_->get(), 0, 4, bs.dl.get(), bs.d.get(), bs.du.get(), bs.x.get(), 4,
                            Workspace(bs, 128)),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);
}

TEST_F(CgtsvInterleavedBatchContractTest, WorkspaceBoundAtLargestAcceptanceScale)
{
    // The workspace stays within 8 MiB even for the largest batch (4096 x 4096): the caller's extra
    // memory is bounded regardless of batchCount.
    constexpr size_t bound = 8ull * 1024ull * 1024ull;
    for (int algo = 0; algo < 3; ++algo) {
        size_t bytes = 0;
        EXPECT_EQ(CgtsvQueryWorkspace(spHandle_->get(), algo, 4096, 4096, nullptr, nullptr, nullptr, nullptr, bytes),
                  ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
        EXPECT_LE(bytes, bound) << "algo=" << algo << " bytes=" << bytes;
        std::cout << "[workspace] algo=" << algo << " m=4096 batch=4096 -> " << bytes << " bytes" << std::endl;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, QueriedWorkspaceIsSufficient)
{
    // Exactly the queried byte count solves the system; the in-place buffer becomes the solution.
    const int m = 257;
    const int bc = 40;
    const CgtsvBatch data = MakeKnownSolution(m, bc, 7u);
    for (int algo = 0; algo < 3; ++algo) {
        const CgtsvRun queried = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
        ASSERT_EQ(queried.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
        VerifyConfig cfg;
        const std::vector<float> actual = CgtsvComponents(queried.x, m, bc, 0);
        const std::vector<double> golden = CgtsvGolden(data);
        ApplyTaskTolerance(cfg);
        EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, "workspace-query-algo" + std::to_string(algo)))
            << "algo=" << algo;
        std::cout << "[workspace] algo=" << algo << " m=" << m << " batch=" << bc << " -> " << queried.workspaceBytes
                  << " bytes" << std::endl;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, AlgoIsNeverSubstituted)
{
    // A zero leading pivot: Thomas (no pivoting) divides by zero and must report it through non-finite output,
    // while algo=1 and algo=2 recover the exact solution. A silent substitution would make algo=0 look valid.
    const int m = 33;
    const int bc = 4;
    CgtsvInterleavedBatchParam p{};
    p.m = m;
    p.batch_count = bc;
    p.kind = "zero_pivot";
    p.seed = 99u;
    const CgtsvBatch data = MakeCgtsvBatch(p);
    const CgtsvRun thomas = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), 0, data);
    ASSERT_EQ(thomas.solveStatus, ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_TRUE(CgtsvAnyNonFinite(thomas.x)) << "algo=0 must expose the zero pivot";
    const std::vector<double> golden = CgtsvGolden(data);
    for (int algo : {1, 2}) {
        const CgtsvRun run = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
        ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
        VerifyConfig cfg;
        const std::vector<float> actual = CgtsvComponents(run.x, m, bc, 0);
        ApplyTaskTolerance(cfg);
        EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, "algo-not-substituted-" + std::to_string(algo)))
            << "algo=" << algo;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, InterleavedOffsetHandCase)
{
    // Two 3x3 real systems laid out row-major interleaved; the known solution must come back.
    // batch 0: [[2,1,0],[1,3,1],[0,1,2]] with x = (1,2,3); batch 1: [[4,1,0],[1,4,2],[0,2,4]] with x = (-1,0.5,2).
    CgtsvBatch data;
    data.m = 3;
    data.batchCount = 2;
    std::vector<C64> solution(6, C64{0, 0});
    solution[At(0, 0, 2)] = C64{1, 0};
    solution[At(1, 0, 2)] = C64{2, 0};
    solution[At(2, 0, 2)] = C64{3, 0};
    solution[At(0, 1, 2)] = C64{-1, 0};
    solution[At(1, 1, 2)] = C64{0.5f, 0};
    solution[At(2, 1, 2)] = C64{2, 0};
    data.dl.assign(6, C64{0, 0});
    data.d.assign(6, C64{0, 0});
    data.du.assign(6, C64{0, 0});
    data.x.assign(6, C64{0, 0});
    data.d[At(0, 0, 2)] = C64{2, 0};
    data.d[At(1, 0, 2)] = C64{3, 0};
    data.d[At(2, 0, 2)] = C64{2, 0};
    data.du[At(0, 0, 2)] = C64{1, 0};
    data.du[At(1, 0, 2)] = C64{1, 0};
    data.dl[At(1, 0, 2)] = C64{1, 0};
    data.dl[At(2, 0, 2)] = C64{1, 0};
    data.d[At(0, 1, 2)] = C64{4, 0};
    data.d[At(1, 1, 2)] = C64{1, 0};
    data.d[At(2, 1, 2)] = C64{4, 0};
    data.du[At(0, 1, 2)] = C64{1, 0};
    data.du[At(1, 1, 2)] = C64{2, 0};
    data.dl[At(1, 1, 2)] = C64{1, 0};
    data.dl[At(2, 1, 2)] = C64{2, 0};
    MultiplyOut(data, solution, 0);
    MultiplyOut(data, solution, 1);
    // Batch-major component order, the same order as the actual device output.
    const std::vector<float> expectedComponents = CgtsvComponents(solution, 3, 2, 0);
    const std::vector<double> golden(expectedComponents.begin(), expectedComponents.end());
    for (int algo = 0; algo < 3; ++algo) {
        const CgtsvRun run = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
        ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
        VerifyConfig cfg;
        ApplyTaskTolerance(cfg);
        const std::vector<float> actual = CgtsvComponents(run.x, 3, 2, 0);
        EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, "interleaved-hand-case-algo" + std::to_string(algo)))
            << "algo=" << algo;
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, RepeatedCallsAreBitStable)
{
    const CgtsvBatch data = MakeKnownSolution(127, 17, 5u);
    for (int algo = 0; algo < 3; ++algo) {
        const CgtsvRun first = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
        ASSERT_EQ(first.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
        for (int repeat = 1; repeat < 4; ++repeat) {
            const CgtsvRun again = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
            ASSERT_EQ(again.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "algo=" << algo;
            EXPECT_TRUE(CgtsvSameBits(first.x, again.x)) << "algo=" << algo << " repeat=" << repeat;
        }
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, LargeBatchNeedsSeveralRounds)
{
    // More systems than the grid has threads (56 cores x 256 threads on the reference device): every thread
    // beyond the first round reuses its scratch slot. 14337 is the first batch count past a full grid.
    const int m = 3;
    for (int bc : {14337, 14345, 30000}) {
        for (int algo : {0, 1, 2}) {
            const CgtsvBatch data = MakeKnownSolution(m, bc, 11u);
            const CgtsvRun run = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, data);
            ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "batchCount=" << bc << " algo=" << algo;
            VerifyConfig cfg;
            ApplyTaskTolerance(cfg);
            const std::vector<float> actual = CgtsvComponents(run.x, m, bc, 0);
            const std::vector<double> golden = CgtsvGolden(data);
            EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg,
                "grid-rounds-b" + std::to_string(bc) + "-a" + std::to_string(algo)))
                << "batchCount=" << bc << " algo=" << algo;
            EXPECT_TRUE(CoefficientsUntouched(data, run)) << "batchCount=" << bc << " algo=" << algo;
        }
    }
}

TEST_F(CgtsvInterleavedBatchContractTest, OutOfBandCornersAreNotRead)
{
    // dl[0] and du[m-1] lie outside the tridiagonal band and are never referenced by the solvers, so
    // non-finite values there must not change the solution of any batch. The two sizes cover both parities
    // of the pivot construction, so the last elimination step runs with and without a row swap.
    VerifyConfig cfg;
    ApplyTaskTolerance(cfg);
    const C64 poison{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
    const int bc = 17;
    for (int m : {63, 64}) {
        const std::vector<CgtsvBatch> systems = {MakeKnownSolution(m, bc, 23u), MakePivot(m, bc, 23u)};
        for (size_t kind = 0; kind < systems.size(); ++kind) {
            const CgtsvBatch &data = systems[kind];
            CgtsvBatch poisoned = data;
            for (int b = 0; b < bc; ++b) {
                poisoned.dl[At(0, b, bc)] = poison;
                poisoned.du[At(m - 1, b, bc)] = poison;
            }
            const std::vector<double> golden = CgtsvGolden(data);
            for (int algo : {0, 1, 2}) {
                const CgtsvRun run = CgtsvRunOnNpu(spHandle_->get(), env_->stream(), algo, poisoned);
                ASSERT_EQ(run.solveStatus, ACL_SPARSE_STATUS_SUCCESS) << "m=" << m << " algo=" << algo;
                const std::vector<float> actual = CgtsvComponents(run.x, m, bc, 0);
                EXPECT_TRUE(Verifier::verifyVector(actual, golden, cfg, "out-of-band-corners-m" + std::to_string(m) +
                    "-k" + std::to_string(kind) + "-a" + std::to_string(algo))) << "m=" << m << " kind=" << kind <<
                    " algo=" << algo;
            }
        }
    }
}

}  // namespace sparse_test
