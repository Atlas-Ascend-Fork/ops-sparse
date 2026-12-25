/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//
// GTest + CSV tests for aclsparseCgpsvInterleavedBatch (arch35, SIMT QR/Givens).
//
// API: aclsparseCgpsvInterleavedBatch(handle, algo, m,
//          aclsparseComplex64* ds, dl, d, du, dw, x, int batchCount, void* pBuffer)
//
// Data layout: row-major interleaved, data[row * batchCount + batch]
// Boundary conditions: ds[0..1][*]=0, dl[0][*]=0, du[m-1][*]=0, dw[m-2..m-1][*]=0
// Precision: real and imaginary components use the FLOAT32 mixed tolerance
// (atol = rtol = 2^-13, matched ratio >= 0.99) against a complex128 golden.

#include "test_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ostream>
#include <type_traits>

#include "../cgpsv_interleaved_batch_golden.h"
#include "../cgpsv_interleaved_batch_param.h"
#include "cgpsv_interleaved_batch_npu_wrapper.h"

namespace sparse_test {
namespace {

// atol = rtol = 2^-13 for each FLOAT32 component of the complex64 solution.
constexpr double kTaskTolerance = 0x1p-13;
// Workspace formula: five complex64 R bands per (row, batch) of one launch.
constexpr int64_t kWorkspaceBytesPerElement = 5 * static_cast<int64_t>(sizeof(Complex64));
constexpr int64_t kWorkspaceAlignElements = 128 / static_cast<int64_t>(sizeof(Complex64));
constexpr int64_t kWorkspaceCapBytes = static_cast<int64_t>(104) << 20;

// Documented workspace formula: one launch solves B batches, each of its five R bands
// holds m * B elements rounded up to 128 bytes, and the ceiling is 104 MiB.
int64_t ExpectedBatchesPerTile(int m, int batchCount)
{
    int64_t batches = batchCount;
    if (m > 1) {
        constexpr int64_t kMaxUsedElements =
            kWorkspaceCapBytes / kWorkspaceBytesPerElement / kWorkspaceAlignElements * kWorkspaceAlignElements;
        batches = std::min<int64_t>(std::max<int64_t>(kMaxUsedElements / m, 1), batchCount);
    }
    return batches;
}

int64_t ExpectedWorkspaceBytes(int m, int batchCount)
{
    if (m <= 1) { return 0; }
    const int64_t batches = ExpectedBatchesPerTile(m, batchCount);
    const int64_t bandElements = (m * batches + kWorkspaceAlignElements - 1) / kWorkspaceAlignElements * kWorkspaceAlignElements;
    return bandElements * kWorkspaceBytesPerElement;
}

PentadiagMatrixC ExtractBatchC(const PentadiagMatrixC& a, int batch)
{
    PentadiagMatrixC one;
    one.m = a.m;
    one.batchCount = 1;
    std::vector<std::vector<Complex64>*> outputs = {&one.ds, &one.dl, &one.d, &one.du, &one.dw};
    const std::vector<Complex64>* inputs[] = {&a.ds, &a.dl, &a.d, &a.du, &a.dw};
    for (size_t k = 0; k < outputs.size(); ++k) {
        outputs[k]->assign(static_cast<size_t>(a.m), MakeComplex64(0.0f, 0.0f));
        for (int i = 0; i < a.m; ++i) {
            (*outputs[k])[static_cast<size_t>(i)] = (*inputs[k])[InterleavedIndex(i, batch, a.batchCount)];
        }
    }
    return one;
}

std::vector<Complex128> Widen(const std::vector<Complex64>& values)
{
    std::vector<Complex128> out(values.size());
    for (size_t i = 0; i < out.size(); ++i) { out[i] = ToComplex128(values[i]); }
    return out;
}

std::vector<Complex64> RandomKnownSolution(int m, int batchCount, uint32_t seed, double lo, double hi)
{
    std::mt19937 rng(seed);
    std::vector<Complex64> x(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    for (Complex64& value : x) {
        value = RandomComplex(rng, lo, hi);
    }
    return x;
}

class CgpsvTestEnv : public ::testing::Test {
public:
    static void SetUpTestSuite()
    {
        env_ = std::make_unique<AclEnvScope>();
        handle_ = std::make_unique<HandleManager>();
        handle_->setStream(env_->stream());
    }

    static void TearDownTestSuite()
    {
        handle_.reset();
        env_.reset();
    }

protected:
    inline static std::unique_ptr<AclEnvScope> env_;
    inline static std::unique_ptr<HandleManager> handle_;

    static VerifyConfig TaskTolerance()
    {
        VerifyConfig cfg;
        cfg.SetMode(PrecisionMode::MIXED_TOLERANCE_ANCHOR).SetMixedTol(kTaskTolerance, kTaskTolerance);
        return cfg;
    }

    // Real and imaginary components are compared separately against the complex128 golden.
    static void ExpectMatchesGolden(const std::string& caseId, const std::vector<Complex64>& actual,
                                    const std::vector<Complex128>& golden)
    {
        ASSERT_EQ(actual.size(), golden.size()) << caseId;
        std::vector<float> gotReal, gotImag;
        std::vector<double> refReal, refImag;
        gotReal.reserve(actual.size());
        gotImag.reserve(actual.size());
        refReal.reserve(actual.size());
        refImag.reserve(actual.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            gotReal.push_back(actual[i].real);
            gotImag.push_back(actual[i].imag);
            refReal.push_back(golden[i].real());
            refImag.push_back(golden[i].imag());
        }
        EXPECT_TRUE(Verifier::verifyVector(gotReal, refReal, TaskTolerance(), caseId + "/real"));
        EXPECT_TRUE(Verifier::verifyVector(gotImag, refImag, TaskTolerance(), caseId + "/imag"));
    }

    static void ExpectSuccessfulRun(const std::string& caseId, const CgpsvRun& run)
    {
        ASSERT_EQ(run.status, ACL_SPARSE_STATUS_SUCCESS) << caseId;
        EXPECT_EQ(run.syncStatus, ACL_SUCCESS) << caseId << " asynchronous execution failed";
        EXPECT_TRUE(run.coefficientsUnchanged) << caseId << " modified the coefficient arrays";
        EXPECT_TRUE(run.guardsIntact) << caseId << " wrote outside its buffers";
    }
};

// Device buffers for the exception-path tests, which call the API directly.
struct CgpsvBufSet {
    CgpsvGuardedBuffer ds, dl, d, du, dw, x;
    DeviceBuffer workspace;

    static CgpsvBufSet Make(int totalElems, Complex64 value = MakeComplex64(2.0f, 0.5f))
    {
        const int n = (totalElems > 0) ? totalElems : 1;
        const std::vector<Complex64> dummy(static_cast<size_t>(n), value);
        CgpsvBufSet bs;
        bs.ds = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.dl = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.d = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.du = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.dw = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.x = CgpsvGuardedBuffer(dummy.size() * sizeof(Complex64));
        bs.ds.Upload(dummy);
        bs.dl.Upload(dummy);
        bs.d.Upload(dummy);
        bs.du.Upload(dummy);
        bs.dw.Upload(dummy);
        bs.x.Upload(dummy);
        return bs;
    }

    CgpsvBufSet() = default;
    CgpsvBufSet(const CgpsvBufSet&) = delete;
    CgpsvBufSet& operator=(const CgpsvBufSet&) = delete;
    CgpsvBufSet(CgpsvBufSet&&) = default;
    CgpsvBufSet& operator=(CgpsvBufSet&&) = default;

    void AllocWorkspace(size_t bytes) { workspace = DeviceBuffer::alloc(bytes); }

    aclsparseStatus_t Call(aclsparseHandle_t h, int algo, int m, int batchCount, void* pBuffer) const
    {
        return aclsparseCgpsvInterleavedBatch(
            h, algo, m,
            static_cast<aclsparseComplex64*>(ds.data()), static_cast<aclsparseComplex64*>(dl.data()),
            static_cast<aclsparseComplex64*>(d.data()), static_cast<aclsparseComplex64*>(du.data()),
            static_cast<aclsparseComplex64*>(dw.data()), static_cast<aclsparseComplex64*>(x.data()),
            batchCount, pBuffer);
    }

    aclsparseStatus_t Call(aclsparseHandle_t h, int algo, int m, int batchCount) const
    {
        return Call(h, algo, m, batchCount, workspace.raw());
    }
};

}  // namespace

// ============================================================================
// Shared environment assertions
// ============================================================================
TEST_F(CgpsvTestEnv, Complex64AbiIsARealImaginaryFloatPair)
{
    // The byte layout itself is fixed by the static assertions in cgpsv_interleaved_batch_golden.h.
    const std::complex<float> source(1.5f, -2.5f);
    const Complex64 target{source.real(), source.imag()};
    EXPECT_FLOAT_EQ(target.real, source.real());
    EXPECT_FLOAT_EQ(target.imag, source.imag());

    // The legacy aclsparseComplex names the same two components x and y.
    const aclsparseComplex legacy{target.real, target.imag};
    EXPECT_FLOAT_EQ(legacy.x, source.real());
    EXPECT_FLOAT_EQ(legacy.y, source.imag());
}

// ============================================================================
// Parameterized test: CSV precision cases against the complex128 golden
// ============================================================================
class CgpsvInterleavedBatchTest : public CgpsvTestEnv,
                                  public ::testing::WithParamInterface<CgpsvInterleavedBatchParam> {
protected:
    static void SetUpTestSuite()
    {
        CgpsvTestEnv::SetUpTestSuite();
        goldenSelfTestOk_ = RunGoldenSelfTests();
    }

    static void TearDownTestSuite() { CgpsvTestEnv::TearDownTestSuite(); }

    inline static bool goldenSelfTestOk_ = false;

    static bool RunGoldenSelfTests()
    {
        bool ok = true;
        const struct { int m; int batch; uint32_t seed; } cases[] = {
            {1, 1, 100}, {2, 1, 101}, {3, 2, 42}, {5, 1, 43}, {10, 4, 44}, {16, 4, 45}, {33, 2, 46}};
        for (const auto& item : cases) {
            if (!PentadiagGoldenSelfTestC(item.m, item.batch, item.seed)) {
                std::cerr << "[Golden self-test] FAIL: m=" << item.m << " batch=" << item.batch << "\n";
                ok = false;
            }
        }
        return ok;
    }

    static PentadiagMatrixC GenerateMatrix(const CgpsvInterleavedBatchParam& p)
    {
        switch (p.is_diag_dominant) {
            case 1:
                return makePentadiagC(p.m, p.batch_count, p.seed, 1.0, 2.0, p.scale);
            case 2:
                return ScalePentadiagC(makeIdentityPentadiagC(p.m, p.batch_count), p.scale);
            default:
                return makeRandomPentadiagC(p.m, p.batch_count, p.seed, p.value_lo, p.value_hi);
        }
    }
};

TEST_P(CgpsvInterleavedBatchTest, GenericSuccess)
{
    const auto p = GetParam();
    const std::string caseId = p.case_name;
    ASSERT_TRUE(goldenSelfTestOk_) << "complex128 golden self-test failed";
    ASSERT_EQ(p.expect_result, "ACL_SPARSE_STATUS_SUCCESS");
    ASSERT_EQ(p.algo, 0) << "only algo=0 (QR) is supported";

    const PentadiagMatrixC a = GenerateMatrix(p);
    std::vector<Complex64> rhs;
    if (caseId.find("known_sol") != std::string::npos) {
        rhs = makeKnownSolutionRhsC(a, RandomKnownSolution(p.m, p.batch_count, p.seed + 2000, -5.0, 5.0));
    } else {
        rhs = makeRandomRhsC(p.m, p.batch_count, p.seed + 1000, p.scale);
    }

    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), p.algo, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun(caseId, run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden(caseId, run.x, golden));
}

INSTANTIATE_TEST_SUITE_P(
    CgpsvInterleavedBatch,
    CgpsvInterleavedBatchTest,
    ::testing::ValuesIn(GetCasesFromCsv<CgpsvInterleavedBatchParam>("cgpsv_interleaved_batch_test.csv")),
    [](const ::testing::TestParamInfo<CgpsvInterleavedBatchParam>& info) {
        return info.param.caseId();
    }
);

// ============================================================================
// Functional and contract tests
// ============================================================================
class CgpsvInterleavedBatchContractTest : public CgpsvTestEnv {
protected:
    static void SetUpTestSuite()
    {
        CgpsvTestEnv::SetUpTestSuite();
        ASSERT_TRUE(PentadiagGoldenSelfTestC(257, 4, 7)) << "complex128 golden self-test failed";
    }
    static void TearDownTestSuite() { CgpsvTestEnv::TearDownTestSuite(); }
};

// ACC-001: m=7, batchCount=3, every diagonal carries non-zero real and imaginary parts.
TEST_F(CgpsvInterleavedBatchContractTest, Acc001SmallNonsymmetric)
{
    const int m = 7, bc = 3;
    const PentadiagMatrixC a = makePentadiagC(m, bc, 11, 1.0, 2.0);
    const std::vector<Complex64> xTrue = RandomKnownSolution(m, bc, 12, -5.0, 5.0);
    const std::vector<Complex64> rhs = makeKnownSolutionRhsC(a, xTrue);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);

    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("ACC-001", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ACC-001", run.x, golden));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ACC-001/known_solution", run.x, Widen(xTrue)));
}

// ACC-002: m=1023, batchCount=16, strictly diagonally dominant, different coefficients per batch.
TEST_F(CgpsvInterleavedBatchContractTest, Acc002LongSystemsMultiBatch)
{
    const int m = 1023, bc = 16;
    const PentadiagMatrixC a = makePentadiagC(m, bc, 21, 1.0, 2.0);
    const std::vector<Complex64> rhs = makeKnownSolutionRhsC(a, RandomKnownSolution(m, bc, 22, -5.0, 5.0));
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);

    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("ACC-002", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ACC-002", run.x, golden));

    const ResidualC residual = PentadiagResidualC(a, rhs, Widen(run.x));
    EXPECT_LT(residual.backwardError, 1e-5) << "residual_inf=" << residual.residualInf;

    // Batches do not disturb each other: a batch solved alone reproduces its in-batch solution.
    for (int b : {0, 7, 15}) {
        const PentadiagMatrixC alone = ExtractBatchC(a, b);
        std::vector<Complex64> rhsAlone(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) { rhsAlone[static_cast<size_t>(i)] = rhs[InterleavedIndex(i, b, bc)]; }
        const CgpsvRun single = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, alone, rhsAlone);
        ASSERT_EQ(single.status, ACL_SPARSE_STATUS_SUCCESS);
        for (int i = 0; i < m; ++i) {
            const Complex64 inBatch = run.x[InterleavedIndex(i, b, bc)];
            const Complex64 solo = single.x[static_cast<size_t>(i)];
            EXPECT_TRUE(std::memcmp(&inBatch, &solo, sizeof(Complex64)) == 0) << "batch=" << b << " row=" << i;
        }
    }
}

// ACC-003: m=257, batchCount=64, mixed small/large off-diagonal scales, non-uniform known solution.
TEST_F(CgpsvInterleavedBatchContractTest, Acc003HighBatchMixedScales)
{
    const int m = 257, bc = 64;
    PentadiagMatrixC a = makePentadiagC(m, bc, 31, 1.0, 2.0);
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            if ((i + b) % 3 == 0) {
                const size_t idx = InterleavedIndex(i, b, bc);
                for (std::vector<Complex64>* band : {&a.ds, &a.dl, &a.du, &a.dw}) {
                    (*band)[idx] = ToComplex64(ToComplex128((*band)[idx]) * 1e-3);
                }
            }
        }
    }
    std::vector<Complex64> xTrue(static_cast<size_t>(m) * bc);
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            const double magnitude = std::pow(10.0, static_cast<double>((i + 3 * b) % 7) - 3.0);
            xTrue[InterleavedIndex(i, b, bc)] = ToComplex64(Complex128(magnitude, -0.5 * magnitude));
        }
    }
    const std::vector<Complex64> rhs = makeKnownSolutionRhsC(a, xTrue);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);

    CgpsvDeviceCase device(handle_->get(), env_->stream(), a, rhs);
    ASSERT_EQ(device.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    device.AllocWorkspace(device.workspaceBytes);
    ASSERT_EQ(device.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(device.Sync(), ACL_SUCCESS);
    const std::vector<Complex64> first = device.Solution();
    // The next call must not depend on the solution left in the RHS buffer.
    device.ResetRhs();
    ASSERT_EQ(device.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(device.Sync(), ACL_SUCCESS);
    const std::vector<Complex64> repeated = device.Solution();
    EXPECT_TRUE(device.CoefficientsUnchanged());
    EXPECT_TRUE(device.GuardsIntact());

    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ACC-003", first, golden));
    EXPECT_TRUE(std::memcmp(first.data(), repeated.data(), first.size() * sizeof(Complex64)) == 0)
        << "repeated calls after restoring the RHS must be bit-identical";
}

TEST_F(CgpsvInterleavedBatchContractTest, BoundaryM3Batch1)
{
    const int m = 3, bc = 1;
    const PentadiagMatrixC a = makePentadiagC(m, bc, 41, 1.0, 2.0);
    const std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 42);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("m3_b1", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("m3_b1", run.x, golden));
}

// Element (i, b) must be read from i * batchCount + b: a diagonal-only system with a
// batch-dependent diagonal exposes any stride mistake.
TEST_F(CgpsvInterleavedBatchContractTest, InterleavedAddressing)
{
    const int m = 5, bc = 4;
    PentadiagMatrixC a = makeIdentityPentadiagC(m, bc);
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            a.d[InterleavedIndex(i, b, bc)] = MakeComplex64(static_cast<float>(b + 1), 0.5f);
        }
    }
    const std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 43);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("interleaved", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("interleaved", run.x, golden));
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            const Complex128 expected = ToComplex128(rhs[InterleavedIndex(i, b, bc)]) /
                                         ToComplex128(a.d[InterleavedIndex(i, b, bc)]);
            EXPECT_NEAR(std::abs(ToComplex128(run.x[InterleavedIndex(i, b, bc)]) - expected), 0.0, 1e-6)
                << "batch=" << b << " row=" << i;
        }
    }
}

// NaN / Inf right-hand sides and a singular system stay inside their own batch.
TEST_F(CgpsvInterleavedBatchContractTest, SpecialValuesStayInTheirBatch)
{
    const int m = 257, bc = 8;
    for (int family = 0; family < 3; ++family) {
        SCOPED_TRACE(::testing::Message() << "family=" << family);
        const PentadiagMatrixC a = makePentadiagC(m, bc, 51, 1.0, 2.0);
        std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 52);
        const int row = m / 2;
        if (family == 0) {
            rhs[InterleavedIndex(row, 0, bc)] = MakeComplex64(std::numeric_limits<float>::quiet_NaN(), 0.0f);
        } else if (family == 1) {
            rhs[InterleavedIndex(row, 0, bc)] =
                MakeComplex64(std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity());
        }
        PentadiagMatrixC matrix = a;
        if (family == 2) {
            for (std::vector<Complex64>* band : {&matrix.ds, &matrix.dl, &matrix.d, &matrix.du, &matrix.dw}) {
                for (int i = 0; i < m; ++i) { (*band)[InterleavedIndex(i, 0, bc)] = MakeComplex64(0.0f, 0.0f); }
            }
            for (int i = 0; i < m; ++i) { rhs[InterleavedIndex(i, 0, bc)] = MakeComplex64(0.0f, 0.0f); }
        }
        const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, matrix, rhs);
        ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("special", run));
        bool exceptional = false;
        for (int i = 0; i < m; ++i) {
            const Complex64 value = run.x[InterleavedIndex(i, 0, bc)];
            exceptional = exceptional || std::isnan(value.real) || std::isnan(value.imag) ||
                          std::isinf(value.real) || std::isinf(value.imag);
        }
        EXPECT_TRUE(exceptional) << "the exceptional batch must not return a finite solution";

        std::vector<Complex128> goldenAll = QrPentadiagSolveGoldenC(matrix, rhs);
        std::vector<Complex128> goldenHealthy;
        for (int b = 1; b < bc; ++b) {
            for (int i = 0; i < m; ++i) { goldenHealthy.push_back(goldenAll[InterleavedIndex(i, b, bc)]); }
        }
        std::vector<Complex64> actualHealthy;
        for (int b = 1; b < bc; ++b) {
            for (int i = 0; i < m; ++i) { actualHealthy.push_back(run.x[InterleavedIndex(i, b, bc)]); }
        }
        ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("special/healthy_batches", actualHealthy, goldenHealthy));
    }
}

// Rows whose exact solution is -0 + 0i: the alternating zero pattern of the signed-zero family.
TEST_F(CgpsvInterleavedBatchContractTest, SignedZeroSolutionRows)
{
    const int m = 64, bc = 4;
    const PentadiagMatrixC a = makePentadiagC(m, bc, 61, 1.0, 2.0);
    std::vector<Complex64> xTrue(static_cast<size_t>(m) * bc, MakeComplex64(-0.0f, 0.0f));
    std::mt19937 rng(62);
    for (int b = 0; b < bc; ++b) {
        for (int i = 1; i < m; i += 2) {
            xTrue[InterleavedIndex(i, b, bc)] = RandomComplex(rng, -1.0, 1.0);
        }
    }
    const std::vector<Complex64> rhs = makeKnownSolutionRhsC(a, xTrue);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("signed_zero", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("signed_zero", run.x, golden));
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; i += 2) {
            const Complex64 value = run.x[InterleavedIndex(i, b, bc)];
            EXPECT_LE(std::abs(ToComplex128(value)), kTaskTolerance) << "batch=" << b << " row=" << i;
        }
    }
}

// Coefficients from 1e-20 to 1e30 keep the unscaled solution: exercises the
// power-of-two scaling of the QR norms and Smith division with extreme operands.
TEST_F(CgpsvInterleavedBatchContractTest, ScaledSystemsCoverHypotAndSmithRanges)
{
    const int m = 63, bc = 4;
    const PentadiagMatrixC base = makePentadiagC(m, bc, 71, 1.0, 2.0);
    const std::vector<Complex64> baseRhs = makeRandomRhsC(m, bc, 72);
    const CgpsvRun reference = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, base, baseRhs);
    ASSERT_EQ(reference.status, ACL_SPARSE_STATUS_SUCCESS);

    for (double scale : {1e-20, 1e-12, 1.0, 1e12, 1e20, 1e30}) {
        SCOPED_TRACE(::testing::Message() << "scale=" << scale);
        const PentadiagMatrixC a = ScalePentadiagC(base, scale);
        std::vector<Complex64> rhs(baseRhs.size());
        for (size_t i = 0; i < rhs.size(); ++i) { rhs[i] = ToComplex64(ToComplex128(baseRhs[i]) * scale); }
        const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
        const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
        ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("scaled", run));
        ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("scaled", run.x, golden));
        ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("scaled/unscaled_solution", run.x, Widen(reference.x)));
    }
}

// The back substitution numerator can overflow before division by the pivot.
TEST_F(CgpsvInterleavedBatchContractTest, BackSubstitutionHugeIntermediateStaysFinite)
{
    const float magnitude = std::ldexp(1.0f, 127);
    PentadiagMatrixC a = NewPentadiagC(2, 1);
    a.d[0] = MakeComplex64(2.0f, 0.0f);
    a.d[1] = MakeComplex64(1.0f, 0.0f);
    a.du[0] = MakeComplex64(2.0f, 0.0f);
    const std::vector<Complex64> rhs{MakeComplex64(0.0f, 0.0f), MakeComplex64(magnitude, 0.0f)};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("huge_back_substitution", run));
    ASSERT_EQ(run.x.size(), 2u);
    for (const auto& value : run.x) {
        ASSERT_TRUE(std::isfinite(value.real));
        ASSERT_TRUE(std::isfinite(value.imag));
    }
    EXPECT_NEAR(static_cast<double>(run.x[0].real) / magnitude, -1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[1].real) / magnitude, 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[0].imag) / magnitude, 0.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[1].imag) / magnitude, 0.0, 1e-5);
}

TEST_F(CgpsvInterleavedBatchContractTest, BackSubstitutionRetainsRhsResidual)
{
    constexpr float u = 0x1p-23f;
    PentadiagMatrixC a = NewPentadiagC(2, 1);
    a.d[0] = MakeComplex64(0x1p10f, 0.0f);
    a.d[1] = MakeComplex64(1.0f, 0.0f);
    a.du[0] = MakeComplex64(0x1p65f * (1.0f + u), 0x1p65f);
    const std::vector<Complex64> rhs{
        MakeComplex64(0x1p119f, 0.0f), MakeComplex64(0x1p65f * (1.0f - u), 0x1p65f * (1.0f - 0x1p-11f))};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("rhs_residual", run));
    ASSERT_EQ(run.x.size(), 2u);
    EXPECT_FLOAT_EQ(run.x[0].real, 0x1p74f);
    EXPECT_FLOAT_EQ(run.x[0].imag, -0x1.ffep120f);
}

// Coefficients and right-hand sides near the largest finite value make the rotated
// right-hand side overflow unless every equation is scaled before the rotations.
TEST_F(CgpsvInterleavedBatchContractTest, HugeOperandsAreScaledBeforeTheRotations)
{
    const int m = 2, bc = 1;
    const float s = std::ldexp(1.0f, 127);
    PentadiagMatrixC a = NewPentadiagC(m, bc);
    a.d[0] = MakeComplex64(s, 0.0f);
    a.d[1] = MakeComplex64(s, 0.0f);
    a.dl[1] = MakeComplex64(s, 0.0f);
    const std::vector<Complex64> rhs{MakeComplex64(1.5f * s, 0.0f), MakeComplex64(1.5f * s, 0.0f)};

    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("huge_operands", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("huge_operands", run.x, QrPentadiagSolveGoldenC(a, rhs)));
    // The exact solution is [1.5, 0].
    EXPECT_NEAR(run.x[0].real, 1.5f, 1e-6f);
    EXPECT_NEAR(run.x[0].imag, 0.0f, 1e-6f);
    EXPECT_NEAR(run.x[1].real, 0.0f, 1e-6f);
    EXPECT_NEAR(run.x[1].imag, 0.0f, 1e-6f);
}

// With a single huge equation the Smith division of the back substitution gets +Inf in
// both its numerator and denominator unless both operands are scaled.
TEST_F(CgpsvInterleavedBatchContractTest, SingleHugeEquationDividesExactly)
{
    const int m = 1, bc = 1;
    const float s = std::ldexp(1.0f, 127);
    PentadiagMatrixC a = NewPentadiagC(m, bc);
    a.d[0] = MakeComplex64(s, s);
    const std::vector<Complex64> rhs{MakeComplex64(s, s)};

    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("huge_single_equation", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("huge_single_equation", run.x, QrPentadiagSolveGoldenC(a, rhs)));
    EXPECT_NEAR(run.x[0].real, 1.0f, 1e-6f);
    EXPECT_NEAR(run.x[0].imag, 0.0f, 1e-6f);
}

// The true quotient is finite even though an unscaled Smith numerator overflows.
TEST_F(CgpsvInterleavedBatchContractTest, SingleRowHugeNumeratorStaysFinite)
{
    const float magnitude = std::ldexp(1.0f, 127);
    PentadiagMatrixC a = NewPentadiagC(1, 1);
    a.d[0] = MakeComplex64(1.0f, 1.0f);
    const std::vector<Complex64> rhs{MakeComplex64(magnitude, magnitude)};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("single_huge_numerator", run));
    ASSERT_EQ(run.x.size(), 1u);
    ASSERT_TRUE(std::isfinite(run.x[0].real));
    ASSERT_TRUE(std::isfinite(run.x[0].imag));
    EXPECT_NEAR(static_cast<double>(run.x[0].real) / magnitude, 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[0].imag) / magnitude, 0.0, 1e-5);
}

// Finite components whose sum real + imag overflows FP32 must still stay exact without
// mis-triggering the overflow slow path (e.g., A = I, rhs = [1, 1, 2^127 + 2^127i]).
TEST_F(CgpsvInterleavedBatchContractTest, IdentityHugeEqualComponentsStaysExact)
{
    const float magnitude = std::ldexp(1.0f, 127);
    const PentadiagMatrixC a = makeIdentityPentadiagC(3, 1);
    const std::vector<Complex64> rhs{MakeComplex64(1.0f, 0.0f), MakeComplex64(1.0f, 0.0f),
                                     MakeComplex64(magnitude, magnitude)};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("identity_huge_equal_components", run));
    ASSERT_EQ(run.x.size(), 3u);
    for (size_t i = 0; i < rhs.size(); ++i) {
        EXPECT_FLOAT_EQ(run.x[i].real, rhs[i].real) << "row=" << i;
        EXPECT_FLOAT_EQ(run.x[i].imag, rhs[i].imag) << "row=" << i;
    }
}

// Exercises the m >= 3 backward-substitution overflow recovery path on device:
// du[1] * x[2] = 2^20 * 2^120 = 2^140 overflows FP32 while x[1] = -2^40 is finite.
TEST_F(CgpsvInterleavedBatchContractTest, MultiRowBackwardSubOverflowStaysFinite)
{
    PentadiagMatrixC a = NewPentadiagC(3, 1);
    a.d[0] = MakeComplex64(1.0f, 0.0f);
    a.d[1] = MakeComplex64(std::ldexp(1.0f, 100), 0.0f);
    a.d[2] = MakeComplex64(std::ldexp(1.0f, -100), 0.0f);
    a.du[1] = MakeComplex64(std::ldexp(1.0f, 20), 0.0f);
    const std::vector<Complex64> rhs{MakeComplex64(3.0f, -2.0f), MakeComplex64(0.0f, 0.0f),
                                     MakeComplex64(std::ldexp(1.0f, 20), 0.0f)};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("multi_row_backsub_overflow", run));
    ASSERT_EQ(run.x.size(), 3u);
    EXPECT_NEAR(run.x[0].real, 3.0f, 1e-5f);
    EXPECT_NEAR(run.x[0].imag, -2.0f, 1e-5f);
    EXPECT_NEAR(static_cast<double>(run.x[1].real) / std::ldexp(1.0, 40), -1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[1].imag), 0.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[2].real) / std::ldexp(1.0, 120), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[2].imag), 0.0, 1e-5);
}

// Exercises Smith numerator overflow recovery in the m >= 3 backward-substitution path on device.
TEST_F(CgpsvInterleavedBatchContractTest, MultiRowSmithNumeratorOverflowStaysFinite)
{
    PentadiagMatrixC a = NewPentadiagC(3, 1);
    a.d[0] = MakeComplex64(1.0f, 0.0f);
    a.d[1] = MakeComplex64(2.0f, 2.0f);
    a.d[2] = MakeComplex64(std::ldexp(1.0f, -120), 0.0f);
    a.du[1] = MakeComplex64(1.0f, 0.0f);
    const std::vector<Complex64> rhs{MakeComplex64(5.0f, 1.0f), MakeComplex64(0.0f, 0.0f),
                                     MakeComplex64(-192.0f, -192.0f)};
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("multi_row_smith_overflow", run));
    ASSERT_EQ(run.x.size(), 3u);
    EXPECT_NEAR(run.x[0].real, 5.0f, 1e-5f);
    EXPECT_NEAR(run.x[0].imag, 1.0f, 1e-5f);
    EXPECT_NEAR(static_cast<double>(run.x[1].real) / std::ldexp(1.5, 126), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(run.x[1].imag) / std::ldexp(1.5, 126), 0.0, 1e-5);
}

// Multiplying every equation of a longer system by the same huge factor triggers the
// equation scaling on all rows and must leave the solution unchanged.
TEST_F(CgpsvInterleavedBatchContractTest, AllEquationsScaledByAHugeFactor)
{
    const int m = 257, bc = 4;
    const double factor = std::ldexp(1.0, 123);
    PentadiagMatrixC a = ScalePentadiagC(makePentadiagC(m, bc, 71, 1.0, 2.0), factor);
    std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 72, factor);

    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);
    const CgpsvRun run = RunCgpsvInterleavedBatch(handle_->get(), env_->stream(), 0, a, rhs);
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulRun("all_equations_scaled", run));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("all_equations_scaled", run.x, golden));
}

TEST_F(CgpsvInterleavedBatchContractTest, WorkspaceQueryFollowsTheDocumentedFormula)
{
    const auto query = [&](int m, int batchCount) {
        size_t bytes = 12345;
        EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                      handle_->get(), 0, m, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, batchCount, &bytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        return bytes;
    };
    EXPECT_EQ(query(1, 64), 0u) << "m == 1 needs no workspace";
    EXPECT_EQ(query(2, 3), static_cast<size_t>(ExpectedWorkspaceBytes(2, 3)));
    EXPECT_EQ(query(1024, 64), 5u * sizeof(Complex64) * 1024u * 64u);
    EXPECT_EQ(query(1024, 4096), static_cast<size_t>(ExpectedWorkspaceBytes(1024, 4096)));
    EXPECT_LE(query(1024, 4096), static_cast<size_t>(kWorkspaceCapBytes));
    EXPECT_GT(ExpectedBatchesPerTile(1024, 4096), 0);
    EXPECT_LT(ExpectedBatchesPerTile(1024, 4096), 4096) << "4096 batches of 1024 rows exceed the workspace ceiling";
    for (const size_t bytes : {query(2, 3), query(1024, 64), query(1024, 4096), query(16384, 8)}) {
        EXPECT_EQ(bytes % 128, 0u) << "workspace size must keep the 128-byte alignment";
    }
    // The largest int sizes neither wrap around nor overflow.
    const size_t huge = query(std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
    EXPECT_EQ(huge, 5u * sizeof(Complex64) * 2147483648ull);
}

// A batchCount whose R factor exceeds the workspace ceiling is solved by several
// launches that reuse the same workspace.
TEST_F(CgpsvInterleavedBatchContractTest, LargeBatchIsSolvedInTiles)
{
    const int m = 1024, bc = 3000;
    EXPECT_LT(ExpectedBatchesPerTile(m, bc), bc) << "case must exercise the tiled path";
    const PentadiagMatrixC a = makePentadiagC(m, bc, 81, 1.0, 2.0);
    const std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 82);
    const std::vector<Complex128> golden = QrPentadiagSolveGoldenC(a, rhs);

    CgpsvDeviceCase device(handle_->get(), env_->stream(), a, rhs);
    ASSERT_EQ(device.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_LE(device.workspaceBytes, static_cast<size_t>(kWorkspaceCapBytes));
    EXPECT_EQ(device.workspaceBytes, static_cast<size_t>(ExpectedWorkspaceBytes(m, bc)));
    device.AllocWorkspace(device.workspaceBytes);
    ASSERT_EQ(device.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(device.Sync(), ACL_SUCCESS);
    const std::vector<Complex64> x = device.Solution();
    EXPECT_TRUE(device.CoefficientsUnchanged());
    EXPECT_TRUE(device.GuardsIntact());
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("tiled", x, golden));
}

TEST_F(CgpsvInterleavedBatchContractTest, UndersizedWorkspaceIsNotDetectedByTheBarePointerApi)
{
    const int m = 64, bc = 64;
    const PentadiagMatrixC a = makePentadiagC(m, bc, 91, 1.0, 2.0);
    const std::vector<Complex64> rhs = makeRandomRhsC(m, bc, 92);
    CgpsvDeviceCase device(handle_->get(), env_->stream(), a, rhs);
    ASSERT_EQ(device.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    const size_t queried = device.workspaceBytes;
    const size_t provided = queried - 2048;
    device.AllocWorkspace(provided, 4096);
    // The API receives a pointer only, so a short buffer cannot be rejected.
    EXPECT_EQ(device.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(device.Sync(), ACL_SUCCESS);
    std::cout << "[workspace] queried=" << queried << " provided=" << provided
              << " buffer overrun observed=" << (!device.GuardsIntact()) << std::endl;
}

// Two streams with their own handles, buffers and workspaces solve concurrently.
TEST_F(CgpsvInterleavedBatchContractTest, ConcurrentStreamsAreIsolated)
{
    aclrtStream streams[2] = {nullptr, nullptr};
    ASSERT_EQ(aclrtCreateStream(&streams[0]), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateStream(&streams[1]), ACL_SUCCESS);
    HandleManager handles[2];
    handles[0].setStream(streams[0]);
    handles[1].setStream(streams[1]);

    const PentadiagMatrixC a0 = makePentadiagC(257, 64, 101, 1.0, 2.0);
    const PentadiagMatrixC a1 = makePentadiagC(511, 17, 102, 0.5, 3.0);
    const std::vector<Complex64> rhs0 = makeRandomRhsC(257, 64, 103);
    const std::vector<Complex64> rhs1 = makeRandomRhsC(511, 17, 104);
    const std::vector<Complex128> golden0 = QrPentadiagSolveGoldenC(a0, rhs0);
    const std::vector<Complex128> golden1 = QrPentadiagSolveGoldenC(a1, rhs1);

    CgpsvDeviceCase case0(handles[0].get(), streams[0], a0, rhs0);
    CgpsvDeviceCase case1(handles[1].get(), streams[1], a1, rhs1);
    ASSERT_EQ(case0.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case1.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    case0.AllocWorkspace(case0.workspaceBytes);
    case1.AllocWorkspace(case1.workspaceBytes);
    ASSERT_EQ(case0.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case1.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case0.Sync(), ACL_SUCCESS);
    ASSERT_EQ(case1.Sync(), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("stream0", case0.Solution(), golden0));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("stream1", case1.Solution(), golden1));
    EXPECT_TRUE(case0.CoefficientsUnchanged());
    EXPECT_TRUE(case1.CoefficientsUnchanged());
    EXPECT_TRUE(case0.GuardsIntact());
    EXPECT_TRUE(case1.GuardsIntact());
    EXPECT_EQ(aclrtDestroyStream(streams[0]), ACL_SUCCESS);
    EXPECT_EQ(aclrtDestroyStream(streams[1]), ACL_SUCCESS);
}

// Sequential launches on one stream may share one workspace.
TEST_F(CgpsvInterleavedBatchContractTest, SameStreamCallsShareAWorkspaceInOrder)
{
    const PentadiagMatrixC a0 = makePentadiagC(63, 8, 111, 1.0, 2.0);
    const PentadiagMatrixC a1 = makePentadiagC(127, 4, 112, 1.0, 2.0);
    const std::vector<Complex64> rhs0 = makeRandomRhsC(63, 8, 113);
    const std::vector<Complex64> rhs1 = makeRandomRhsC(127, 4, 114);
    const std::vector<Complex128> golden0 = QrPentadiagSolveGoldenC(a0, rhs0);
    const std::vector<Complex128> golden1 = QrPentadiagSolveGoldenC(a1, rhs1);

    CgpsvDeviceCase case0(handle_->get(), env_->stream(), a0, rhs0);
    CgpsvDeviceCase case1(handle_->get(), env_->stream(), a1, rhs1);
    ASSERT_EQ(case0.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case1.Query(0), ACL_SPARSE_STATUS_SUCCESS);
    case0.AllocWorkspace(std::max(case0.workspaceBytes, case1.workspaceBytes));
    ASSERT_EQ(case0.Solve(0), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case1.Solve(0, case0.workspaceData()), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(case0.Sync(), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ordered0", case0.Solution(), golden0));
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesGolden("ordered1", case1.Solution(), golden1));
}

// ============================================================================
// Exception paths: the status codes of invalid parameters
// ============================================================================
class CgpsvInterleavedBatchExceptionTest : public CgpsvTestEnv {};

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidM0)
{
    auto bs = CgpsvBufSet::Make(4);
    EXPECT_EQ(bs.Call(handle_->get(), 0, 0, 4), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidMNegative)
{
    auto bs = CgpsvBufSet::Make(4);
    EXPECT_EQ(bs.Call(handle_->get(), 0, -4, 4), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidBatchCount0)
{
    auto bs = CgpsvBufSet::Make(10);
    EXPECT_EQ(bs.Call(handle_->get(), 0, 10, 0), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidBatchCountNegative)
{
    auto bs = CgpsvBufSet::Make(10);
    EXPECT_EQ(bs.Call(handle_->get(), 0, 10, -1), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, UnsupportedAlgo1)
{
    auto bs = CgpsvBufSet::Make(40);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(handle_->get(), 1, 10, 4), ACL_SPARSE_STATUS_NOT_SUPPORTED);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, UnsupportedAlgo2)
{
    auto bs = CgpsvBufSet::Make(40);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(handle_->get(), 2, 10, 4), ACL_SPARSE_STATUS_NOT_SUPPORTED);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidAlgoNegative)
{
    auto bs = CgpsvBufSet::Make(40);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(handle_->get(), -1, 10, 4), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, InvalidAlgoAboveRange)
{
    auto bs = CgpsvBufSet::Make(40);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(handle_->get(), 3, 10, 4), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerDs)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, nullptr,
                  static_cast<aclsparseComplex64*>(bs.dl.data()), static_cast<aclsparseComplex64*>(bs.d.data()),
                  static_cast<aclsparseComplex64*>(bs.du.data()), static_cast<aclsparseComplex64*>(bs.dw.data()),
                  static_cast<aclsparseComplex64*>(bs.x.data()), 1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerDl)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, static_cast<aclsparseComplex64*>(bs.ds.data()), nullptr,
                  static_cast<aclsparseComplex64*>(bs.d.data()), static_cast<aclsparseComplex64*>(bs.du.data()),
                  static_cast<aclsparseComplex64*>(bs.dw.data()), static_cast<aclsparseComplex64*>(bs.x.data()),
                  1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerD)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, static_cast<aclsparseComplex64*>(bs.ds.data()),
                  static_cast<aclsparseComplex64*>(bs.dl.data()), nullptr,
                  static_cast<aclsparseComplex64*>(bs.du.data()), static_cast<aclsparseComplex64*>(bs.dw.data()),
                  static_cast<aclsparseComplex64*>(bs.x.data()), 1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerDu)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, static_cast<aclsparseComplex64*>(bs.ds.data()),
                  static_cast<aclsparseComplex64*>(bs.dl.data()), static_cast<aclsparseComplex64*>(bs.d.data()),
                  nullptr, static_cast<aclsparseComplex64*>(bs.dw.data()),
                  static_cast<aclsparseComplex64*>(bs.x.data()), 1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerDw)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, static_cast<aclsparseComplex64*>(bs.ds.data()),
                  static_cast<aclsparseComplex64*>(bs.dl.data()), static_cast<aclsparseComplex64*>(bs.d.data()),
                  static_cast<aclsparseComplex64*>(bs.du.data()), nullptr,
                  static_cast<aclsparseComplex64*>(bs.x.data()), 1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullPointerX)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch(
                  handle_->get(), 0, 4, static_cast<aclsparseComplex64*>(bs.ds.data()),
                  static_cast<aclsparseComplex64*>(bs.dl.data()), static_cast<aclsparseComplex64*>(bs.d.data()),
                  static_cast<aclsparseComplex64*>(bs.du.data()), static_cast<aclsparseComplex64*>(bs.dw.data()),
                  nullptr, 1, bs.workspace.raw()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullHandle)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(nullptr, 0, 4, 1), ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

// A non-null handle without the library signature is rejected before any launch.
TEST_F(CgpsvInterleavedBatchExceptionTest, HandleWithWrongSignature)
{
    // The library only reads the signature word (first 4 bytes) of a handle.
    alignas(8) unsigned char fake[64] = {};
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    EXPECT_EQ(bs.Call(reinterpret_cast<aclsparseHandle_t>(fake), 0, 4, 1), ACL_SPARSE_STATUS_INVALID_VALUE);
    size_t bytes = 0;
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  reinterpret_cast<aclsparseHandle_t>(fake), 0, 4, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, 1, &bytes),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, UnalignedWorkspace)
{
    auto bs = CgpsvBufSet::Make(4);
    bs.AllocWorkspace(4096);
    void* misaligned = static_cast<unsigned char*>(bs.workspace.raw()) + 1;
    EXPECT_EQ(bs.Call(handle_->get(), 0, 4, 1, misaligned), ACL_SPARSE_STATUS_INVALID_VALUE);
    misaligned = static_cast<unsigned char*>(bs.workspace.raw()) + 127;
    EXPECT_EQ(bs.Call(handle_->get(), 0, 4, 1, misaligned), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, AlignedWorkspaceIsAccepted)
{
    const int m = 4, bc = 1;
    auto bs = CgpsvBufSet::Make(m * bc);
    bs.AllocWorkspace(ExpectedWorkspaceBytes(m, bc));
    EXPECT_EQ(bs.Call(handle_->get(), 0, m, bc), ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, NullWorkspaceWhenRequired)
{
    auto bs = CgpsvBufSet::Make(8);
    EXPECT_EQ(bs.Call(handle_->get(), 0, 4, 2, nullptr), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, M1NeedsNoWorkspace)
{
    auto bs = CgpsvBufSet::Make(4);
    EXPECT_EQ(bs.Call(handle_->get(), 0, 1, 4, nullptr), ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, BufferSizeExtNullHandle)
{
    size_t bytes = 0;
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  nullptr, 0, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, &bytes),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, BufferSizeExtNullSizePointer)
{
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  handle_->get(), 0, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, BufferSizeExtInvalidAlgo)
{
    size_t bytes = 0;
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  handle_->get(), -1, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, &bytes),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  handle_->get(), 1, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, &bytes),
              ACL_SPARSE_STATUS_NOT_SUPPORTED);
}

TEST_F(CgpsvInterleavedBatchExceptionTest, BufferSizeExtInvalidSizes)
{
    size_t bytes = 0;
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  handle_->get(), 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, &bytes),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgpsvInterleavedBatch_bufferSizeExt(
                  handle_->get(), 0, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, &bytes),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}



}  // namespace sparse_test
