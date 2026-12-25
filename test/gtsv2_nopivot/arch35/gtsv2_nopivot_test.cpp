/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file gtsv2_nopivot_test.cpp
 * @brief GTest + CSV-driven test cases for aclsparseSgtsv2Nopivot (Legacy API).
 *
 * Tests the tridiagonal solver without pivoting: A * X = B
 * where A is a tridiagonal matrix defined by diagonals (dl, d, du).
 * B is an m x n dense matrix in column-major layout.
 * Solution X overwrites B in-place.
 *
 * Test structure:
 *   - TEST_P (Gtsv2NopivotTest)         : parameterized success-path tests from CSV
 *   - TEST_F (Gtsv2NopivotExceptionTest): null-pointer / invalid-param error tests
 *
 * Test parameters are loaded from gtsv2_nopivot_test.csv. Entry point is shared
 * via test/frame/test_main.cpp.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>

#include "test_common.h"

#include "../gtsv2_nopivot_golden.h"
#include "../gtsv2_nopivot_param.h"
#include "gtsv2_nopivot_npu_wrapper.h"

using namespace sparse_test;

// ============================================================================
// Diagonal matrix generation (参照 gtsv_interleaved_batch 模式)
// ============================================================================
static TridiagMatrix GenerateTridiagMatrix(const Gtsv2NopivotParam& p) {
    if (p.is_diag_dominant) {
        return makeDiagDominantTridiag(p.m, 1, p.seed);
    }
    double loRange = p.value_hi - p.value_lo;
    if (loRange < 1e-10) {
        float diagVal = static_cast<float>(p.value_lo);
        return makeConstantDiagTridiag(p.m, 1, diagVal);
    }
    return makeRandomTridiag(p.m, 1, p.value_lo, p.value_hi, p.seed);
}

// ============================================================================
// Helper: Print test case info
// ============================================================================
static void PrintCaseInfo(const Gtsv2NopivotParam& p) {
    std::cout << "==== " << p.case_name
              << " ==== m=" << p.m << " n=" << p.n << " ldb=" << p.ldb
              << " diag_dom=" << p.is_diag_dominant << " seed=" << p.seed << "\n";
}

// ============================================================================
// GTest parameterized fixture: Gtsv2NopivotTest
// ============================================================================
class Gtsv2NopivotTest : public testing::TestWithParam<Gtsv2NopivotParam> {
public:
    static void SetUpTestSuite() {
        env_ = std::make_unique<AclEnvScope>();
        spHandle_ = std::make_unique<HandleManager>();
        spHandle_->setStream(env_->stream());
    }

    static void TearDownTestSuite() {
        spHandle_.reset();
        env_.reset();
    }

protected:
    inline static std::unique_ptr<AclEnvScope> env_;
    inline static std::unique_ptr<HandleManager> spHandle_;

    Gtsv2NopivotParam param_;

    void SetUp() override {
        param_ = GetParam();
    }
};

// ============================================================================
// Test body: Success-path parameterized test
// ============================================================================
TEST_P(Gtsv2NopivotTest, Gtsv2NopivotSuccess) {
    const auto& p = param_;
    PrintCaseInfo(p);

    ASSERT_EQ(p.expect_result, "SUCCESS");

    int m = p.m;
    int n = p.n;
    int ldb = p.ldb;

    // 1. Generate tridiagonal matrix
    auto tri = GenerateTridiagMatrix(p);

    // 2. Generate RHS matrix B (column-major, ldb x n)
    //    Use RHS values in range -5.0 to 10.0
    auto B_host = makeFullColMajor(m, n, ldb, p.seed + 100, -5.0, 10.0);

    // 3. Golden reference: FP64 Thomas algorithm (in-place on B copy)
    auto B_golden = B_host;
    Gtsv2NopivotGolden(tri.dl, tri.d, tri.du, B_golden, m, n, ldb);

    // 4. NPU solve (in-place)
    auto npuResult = Gtsv2NopivotNpu(*spHandle_, env_->stream(),
                                      tri.dl, tri.d, tri.du,
                                      B_host, m, n, ldb);

    ASSERT_EQ(npuResult.bufferSizeRet, ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(npuResult.computeRet, ACL_SPARSE_STATUS_SUCCESS);

    // 5. Verify: compare NPU solution against golden
    VerifyConfig cfg;
    cfg.SetMode(PrecisionMode::MERE_MARE)
       .SetMERE(p.mere_threshold)
       .SetMARE(p.mare_multiplier);

    // Only compare the m x n valid region (within ldb stride)
    // Extract the valid portion from column-major layout
    std::vector<float> X_npu, X_golden;
    X_npu.reserve(m * n);
    X_golden.reserve(m * n);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            X_npu.push_back(npuResult.X[i + j * ldb]);
            X_golden.push_back(B_golden[i + j * ldb]);
        }
    }

    bool pass = Verifier::verifyVector(X_npu, X_golden, cfg, p.case_name);
    EXPECT_TRUE(pass);

    std::cout << "[" << p.case_name << "] PASSED\n";
}

// ============================================================================
// Parameterized test instantiation from CSV
// ============================================================================
INSTANTIATE_TEST_SUITE_P(
    Gtsv2NopivotCases,
    Gtsv2NopivotTest,
    testing::ValuesIn(GetCasesFromCsv<Gtsv2NopivotParam>("gtsv2_nopivot_test.csv")),
    [](const testing::TestParamInfo<Gtsv2NopivotParam>& info) {
        return info.param.case_name;
    }
);

// ============================================================================
// Exception test fixture: Gtsv2NopivotExceptionTest
// ============================================================================
class Gtsv2NopivotExceptionTest : public testing::Test {
public:
    static void SetUpTestSuite() {
        env_ = std::make_unique<AclEnvScope>();
    }

    static void TearDownTestSuite() {
        env_.reset();
    }

protected:
    inline static std::unique_ptr<AclEnvScope> env_;

    aclrtStream stream_ = nullptr;
    std::unique_ptr<HandleManager> handle_;
    std::vector<float> dl_, d_, du_, B_;
    int m_ = 4;
    int n_ = 1;
    int ldb_ = 4;

    void SetUp() override {
        stream_ = env_->stream();
        handle_ = std::make_unique<HandleManager>();
        handle_->setStream(stream_);

        // Default valid diagonals: diagonal-dominant 4x4
        auto tri = makeDiagDominantTridiag(m_, 1, 100);
        dl_ = tri.dl;
        d_  = tri.d;
        du_ = tri.du;

        // Default valid RHS
        B_ = makeFullColMajor(m_, n_, ldb_, 200, -5.0, 10.0);
    }

    void TearDown() override {
        handle_.reset();
    }

    // Helper: call compute API with specified parameters (some may be nullptr/invalid)
    aclsparseStatus_t CallCompute(aclsparseHandle_t handle,
                                  int m, int n,
                                  const float* dl,
                                  const float* d,
                                  const float* du,
                                  float* B,
                                  int ldb,
                                  void* pBuffer) {
        return aclsparseSgtsv2Nopivot(
            handle, m, n, dl, d, du, B, ldb, pBuffer);
    }

    // Helper: call bufferSizeExt API with specified parameters
    aclsparseStatus_t CallBufferSize(aclsparseHandle_t handle,
                                     int m, int n,
                                     const float* dl,
                                     const float* d,
                                     const float* du,
                                     const float* B,
                                     int ldb) {
        size_t bufSize = 0;
        return aclsparseSgtsv2Nopivot_bufferSizeExt(
            handle, m, n, dl, d, du, B, ldb, &bufSize);
    }
};

// ============================================================================
// Exception Tests: Null handle / invalid params via bufferSizeExt
// bufferSizeExt is used for validation since it is a pure host-side function
// and does not require device-side resources for parameter validation.
// ============================================================================

// E1: NULL handle -> ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR
TEST_F(Gtsv2NopivotExceptionTest, NullHandle) {
    EXPECT_EQ(CallBufferSize(nullptr, m_, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

// E2: m = 2 (< 3) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, MTooSmall_2) {
    EXPECT_EQ(CallBufferSize(handle_->get(), 2, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E3: m = 1 (< 3) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, MTooSmall_1) {
    EXPECT_EQ(CallBufferSize(handle_->get(), 1, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E4: m = 0 (< 3) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, MZero) {
    EXPECT_EQ(CallBufferSize(handle_->get(), 0, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E5: m = -1 (< 3) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, MNegative) {
    EXPECT_EQ(CallBufferSize(handle_->get(), -1, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E6: n = 0 (< 1) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NZero) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, 0,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E7: n = -1 (< 1) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NNegative) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, -1,
                              dl_.data(), d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E8: dl = nullptr -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NullDl) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, n_,
                              nullptr, d_.data(), du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E9: d = nullptr -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NullD) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, n_,
                              dl_.data(), nullptr, du_.data(), B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E10: du = nullptr -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NullDu) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, n_,
                              dl_.data(), d_.data(), nullptr, B_.data(), ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E11: B = nullptr -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, NullB) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, n_,
                              dl_.data(), d_.data(), du_.data(), nullptr, ldb_),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E12: ldb = 0 (< max(1, m)) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, LdbZero) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, n_,
                              dl_.data(), d_.data(), du_.data(), B_.data(), 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E13: ldb = m-1 (< max(1, m)) -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, LdbTooSmall) {
    EXPECT_EQ(CallBufferSize(handle_->get(), m_, m_ - 1,
                              dl_.data(), d_.data(), du_.data(), B_.data(), m_ - 1),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E14: pBuffer = nullptr (m > 1) -> ACL_SPARSE_STATUS_INVALID_VALUE
// This test requires the compute API (bufferSizeExt doesn't take pBuffer)
TEST_F(Gtsv2NopivotExceptionTest, NullPBuffer) {
    // Obtain valid workspace size first
    size_t bufSize = 0;
    auto ret = aclsparseSgtsv2Nopivot_bufferSizeExt(
        handle_->get(), m_, n_,
        dl_.data(), d_.data(), du_.data(), B_.data(), ldb_, &bufSize);
    ASSERT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);

    // Copy B to device for compute API call
    auto dB = DeviceBuffer::copyFrom(B_.data(), m_ * n_ * sizeof(float));
    auto dDl = DeviceBuffer::copyFrom(dl_.data(), m_ * sizeof(float));
    auto dD  = DeviceBuffer::copyFrom(d_.data(), m_ * sizeof(float));
    auto dDu = DeviceBuffer::copyFrom(du_.data(), m_ * sizeof(float));

    // Call compute with null pBuffer -> ACL_SPARSE_STATUS_INVALID_VALUE
    EXPECT_EQ(aclsparseSgtsv2Nopivot(
        handle_->get(), m_, n_,
        reinterpret_cast<const float*>(dDl.raw()),
        reinterpret_cast<const float*>(dD.raw()),
        reinterpret_cast<const float*>(dDu.raw()),
        reinterpret_cast<float*>(dB.get()),
        m_, nullptr),  // pBuffer = nullptr
        ACL_SPARSE_STATUS_INVALID_VALUE);
}

// E15: pBuffer not 128-byte aligned -> ACL_SPARSE_STATUS_INVALID_VALUE
TEST_F(Gtsv2NopivotExceptionTest, PBufferUnaligned) {
    // Obtain valid workspace size
    size_t bufSize = 0;
    auto ret = aclsparseSgtsv2Nopivot_bufferSizeExt(
        handle_->get(), m_, n_,
        dl_.data(), d_.data(), du_.data(), B_.data(), ldb_, &bufSize);
    ASSERT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);

    // Create an aligned buffer and offset by 4 bytes to break alignment
    if (bufSize == 0) bufSize = 256;
    auto alignedBuf = DeviceBuffer::alloc(bufSize + 128);

    // Copy B to device
    auto dB = DeviceBuffer::copyFrom(B_.data(), m_ * n_ * sizeof(float));
    auto dDl = DeviceBuffer::copyFrom(dl_.data(), m_ * sizeof(float));
    auto dD  = DeviceBuffer::copyFrom(d_.data(), m_ * sizeof(float));
    auto dDu = DeviceBuffer::copyFrom(du_.data(), m_ * sizeof(float));

    // Use pointer at offset 4 to break 128-byte alignment
    void* unaligned = reinterpret_cast<void*>(
        reinterpret_cast<uintptr_t>(alignedBuf.get()) + 4);

    EXPECT_EQ(aclsparseSgtsv2Nopivot(
        handle_->get(), m_, n_,
        reinterpret_cast<const float*>(dDl.raw()),
        reinterpret_cast<const float*>(dD.raw()),
        reinterpret_cast<const float*>(dDu.raw()),
        reinterpret_cast<float*>(dB.get()),
        m_, unaligned),  // unaligned pBuffer
        ACL_SPARSE_STATUS_INVALID_VALUE);
}

// ============================================================================
// aclsparseCgtsv2_nopivot (complex64, no-pivot) GTest UT/ST suite
// ============================================================================
namespace {

static_assert(sizeof(aclsparseComplex64) == 8U, "aclsparseComplex64 size must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0U, "aclsparseComplex64 real offset must be 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4U, "aclsparseComplex64 imag offset must be 4");

using C64 = std::complex<float>;
using C128 = std::complex<double>;

struct Cgtsv2Spec {
    int m;
    int nrhs;
    int ldb;
    const char* fam;
};

void FillConstantComplexTridiag(int m, C64 dlVal, C64 dVal, C64 duVal,
                                std::vector<C64>& dl, std::vector<C64>& d, std::vector<C64>& du) {
    for (int i = 0; i < m; ++i) {
        dl[i] = (i == 0) ? C64(0.0f, 0.0f) : dlVal;
        du[i] = (i + 1 == m) ? C64(0.0f, 0.0f) : duVal;
        d[i] = dVal;
    }
}

void BuildManufacturedComplexRhs(const std::vector<C64>& dl, const std::vector<C64>& d,
                                 const std::vector<C64>& du, std::vector<C64>& b,
                                 int m, int nrhs, int ldb) {
    for (int j = 0; j < nrhs; ++j) {
        const size_t colOff = static_cast<size_t>(j) * ldb;
        std::vector<C128> xcol(m);
        for (int i = 0; i < m; ++i) {
            xcol[i] = C128(b[colOff + i].real(), b[colOff + i].imag());
        }
        for (int i = 0; i < m; ++i) {
            C128 y = C128(d[i].real(), d[i].imag()) * xcol[i];
            if (i > 0) {
                y += C128(dl[i].real(), dl[i].imag()) * xcol[i - 1];
            }
            if (i + 1 < m) {
                y += C128(du[i].real(), du[i].imag()) * xcol[i + 1];
            }
            b[colOff + i] = C64(static_cast<float>(y.real()), static_cast<float>(y.imag()));
        }
    }
}

void GenComplexTridiagCase(int m, int nrhs, int ldb, const char* family, uint64_t seed,
                           std::vector<C64>& dl, std::vector<C64>& d,
                           std::vector<C64>& du, std::vector<C64>& b) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    dl.resize(m);
    d.resize(m);
    du.resize(m);
    b.resize(static_cast<size_t>(ldb) * nrhs);
    for (int i = 0; i < m; ++i) {
        dl[i] = C64(dist(rng), dist(rng));
        d[i] = C64(dist(rng), dist(rng));
        du[i] = C64(dist(rng), dist(rng));
    }
    for (auto& v : b) {
        v = C64(dist(rng), dist(rng));
    }
    dl[0] = C64(0.0f, 0.0f);
    du[m - 1] = C64(0.0f, 0.0f);

    const std::string fam(family);
    if (fam == "dominant" || fam == "manufactured") {
        for (int i = 0; i < m; ++i) {
            dl[i] /= 8.0f;
            du[i] /= 8.0f;
            d[i] = C64(std::abs(dl[i]) + std::abs(du[i]) + 1.0f, 0.125f * std::tanh(d[i].imag()));
        }
        if (fam == "manufactured") {
            BuildManufacturedComplexRhs(dl, d, du, b, m, nrhs, ldb);
        }
    } else if (fam == "diffusion") {
        FillConstantComplexTridiag(m, C64(-1.0f, 0.0f), C64(2.25f, 0.125f), C64(-1.0f, 0.0f), dl, d, du);
    } else {
        FillConstantComplexTridiag(m, C64(-0.5f, 0.125f), C64(1.5f, 0.5f), C64(-0.5f, -0.125f), dl, d, du);
    }
    for (int j = 0; j < nrhs; ++j) {
        for (int i = m; i < ldb; ++i) {
            b[static_cast<size_t>(j) * ldb + i] = C64(123.5f, -91.25f);
        }
    }
}

constexpr size_t kExpectedWsBytesPerRow = 16U;
constexpr size_t kExpectedWsAlignBytes = 128U;

void GoldenComplex128Thomas(const std::vector<C64>& dl, const std::vector<C64>& d,
                            const std::vector<C64>& du, const std::vector<C64>& b,
                            int m, int nrhs, int ldb, std::vector<C128>& out) {
    std::vector<C128> diag(m);
    std::vector<C128> w(m);
    diag[0] = C128(d[0].real(), d[0].imag());
    for (int i = 1; i < m; ++i) {
        w[i] = C128(dl[i].real(), dl[i].imag()) / diag[i - 1];
        diag[i] = C128(d[i].real(), d[i].imag()) - w[i] * C128(du[i - 1].real(), du[i - 1].imag());
    }
    out.resize(static_cast<size_t>(ldb) * nrhs);
    for (int j = 0; j < nrhs; ++j) {
        const size_t off = static_cast<size_t>(j) * ldb;
        out[off] = C128(b[off].real(), b[off].imag());
        for (int i = 1; i < m; ++i) {
            out[off + i] = C128(b[off + i].real(), b[off + i].imag()) - w[i] * out[off + i - 1];
        }
        out[off + m - 1] /= diag[m - 1];
        for (int i = m - 2; i >= 0; --i) {
            out[off + i] = (out[off + i] - C128(du[i].real(), du[i].imag()) * out[off + i + 1]) / diag[i];
        }
        for (int i = m; i < ldb; ++i) {
            out[off + i] = C128(b[off + i].real(), b[off + i].imag());
        }
    }
}

void AssertColumnMixedTolerance(const std::vector<C64>& got, const std::vector<C128>& ref,
                                int m, size_t off, int comp) {
    const double tol = std::ldexp(1.0, -13);
    size_t matched = 0;
    double maxErr = 0.0;
    double anchorVal = 0.0;
    for (int i = 0; i < m; ++i) {
        const double a = (comp == 0) ? got[off + i].real() : got[off + i].imag();
        const double e = (comp == 0) ? ref[off + i].real() : ref[off + i].imag();
        ASSERT_TRUE(std::isfinite(a));
        ASSERT_TRUE(std::isfinite(e));
        const double err = std::abs(a - e);
        if (err <= tol + tol * std::abs(e)) {
            ++matched;
        }
        if (err > maxErr) {
            maxErr = err;
            anchorVal = e;
        }
    }
    const double ratio = static_cast<double>(matched) / static_cast<double>(m);
    EXPECT_GE(ratio, 0.99);
    const float anchor = static_cast<float>(anchorVal);
    float neighbor = std::nextafter(anchor, INFINITY);
    if (!std::isfinite(neighbor)) {
        neighbor = std::nextafter(anchor, -INFINITY);
    }
    const double ulp = std::abs(static_cast<double>(neighbor) - static_cast<double>(anchor));
    EXPECT_LE(maxErr, std::max(1e-2, 32.0 * ulp));
}

void AssertMixedTolerance(const std::vector<C64>& got, const std::vector<C128>& ref,
                          int m, int nrhs, int ldb) {
    for (int j = 0; j < nrhs; ++j) {
        const size_t off = static_cast<size_t>(j) * ldb;
        AssertColumnMixedTolerance(got, ref, m, off, 0);
        AssertColumnMixedTolerance(got, ref, m, off, 1);
    }
}

void AssertPaddingAndCoeffsUnchanged(
    const std::vector<C64>& hDl, const std::vector<C64>& hDlChk,
    const std::vector<C64>& hD, const std::vector<C64>& hDChk,
    const std::vector<C64>& hDu, const std::vector<C64>& hDuChk,
    const std::vector<C64>& hB0, const std::vector<C64>& hOut,
    const Cgtsv2Spec& s) {
    const size_t coeffBytes = static_cast<size_t>(s.m) * sizeof(C64);
    EXPECT_EQ(std::memcmp(hDl.data(), hDlChk.data(), coeffBytes), 0);
    EXPECT_EQ(std::memcmp(hD.data(), hDChk.data(), coeffBytes), 0);
    EXPECT_EQ(std::memcmp(hDu.data(), hDuChk.data(), coeffBytes), 0);
    for (int j = 0; j < s.nrhs; ++j) {
        for (int i = s.m; i < s.ldb; ++i) {
            const size_t off = static_cast<size_t>(j) * s.ldb + i;
            EXPECT_EQ(std::memcmp(&hOut[off], &hB0[off], sizeof(C64)), 0);
        }
    }
}

void AssertDeterministicRerun(aclsparseHandle_t handle, aclrtStream stream,
                              const Cgtsv2Spec& s, const std::vector<C64>& hB0,
                              const std::vector<C64>& hOut1, const aclsparseComplex64* pDl,
                              const aclsparseComplex64* pD, const aclsparseComplex64* pDu,
                              DeviceBuffer& dB, DeviceBuffer& dWs) {
    const size_t bBytes = hB0.size() * sizeof(C64);
    auto* pB = reinterpret_cast<aclsparseComplex64*>(dB.get());
    ASSERT_EQ(aclrtMemcpy(dB.get(), bBytes, hB0.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    ASSERT_EQ(aclsparseCgtsv2_nopivot(handle, s.m, s.nrhs, pDl, pD, pDu, pB, s.ldb, dWs.get()),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    std::vector<C64> hOut2(hB0.size());
    ASSERT_EQ(aclrtMemcpy(hOut2.data(), bBytes, dB.raw(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(std::memcmp(hOut1.data(), hOut2.data(), bBytes), 0);
}

void VerifySingleCgtsv2Spec(aclsparseHandle_t handle, aclrtStream stream,
                            const Cgtsv2Spec& s, uint64_t seed) {
    std::vector<C64> hDl;
    std::vector<C64> hD;
    std::vector<C64> hDu;
    std::vector<C64> hB0;
    GenComplexTridiagCase(s.m, s.nrhs, s.ldb, s.fam, seed, hDl, hD, hDu, hB0);
    std::vector<C128> ref;
    GoldenComplex128Thomas(hDl, hD, hDu, hB0, s.m, s.nrhs, s.ldb, ref);

    const size_t coeffBytes = static_cast<size_t>(s.m) * sizeof(C64);
    const size_t bBytes = static_cast<size_t>(s.ldb) * s.nrhs * sizeof(C64);
    auto dDl = DeviceBuffer::copyFrom(hDl.data(), coeffBytes);
    auto dD = DeviceBuffer::copyFrom(hD.data(), coeffBytes);
    auto dDu = DeviceBuffer::copyFrom(hDu.data(), coeffBytes);
    auto dB = DeviceBuffer::copyFrom(hB0.data(), bBytes);
    auto* pDl = reinterpret_cast<const aclsparseComplex64*>(dDl.raw());
    auto* pD = reinterpret_cast<const aclsparseComplex64*>(dD.raw());
    auto* pDu = reinterpret_cast<const aclsparseComplex64*>(dDu.raw());
    auto* pB = reinterpret_cast<aclsparseComplex64*>(dB.get());

    size_t wsBytes = 0;
    ASSERT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(handle, s.m, s.nrhs, pDl, pD, pDu, pB, s.ldb, &wsBytes),
              ACL_SPARSE_STATUS_SUCCESS);
    const size_t expectedWsBytes =
        (static_cast<size_t>(s.m) * kExpectedWsBytesPerRow + (kExpectedWsAlignBytes - 1U)) &
        ~(kExpectedWsAlignBytes - 1U);
    EXPECT_EQ(wsBytes, expectedWsBytes);
    auto dWs = DeviceBuffer::alloc(wsBytes);

    ASSERT_EQ(aclsparseCgtsv2_nopivot(handle, s.m, s.nrhs, pDl, pD, pDu, pB, s.ldb, dWs.get()),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    std::vector<C64> hOut1(hB0.size());
    std::vector<C64> hDlChk(s.m);
    std::vector<C64> hDChk(s.m);
    std::vector<C64> hDuChk(s.m);
    ASSERT_EQ(aclrtMemcpy(hOut1.data(), bBytes, dB.raw(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(hDlChk.data(), coeffBytes, dDl.raw(), coeffBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(hDChk.data(), coeffBytes, dD.raw(), coeffBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(hDuChk.data(), coeffBytes, dDu.raw(), coeffBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    AssertMixedTolerance(hOut1, ref, s.m, s.nrhs, s.ldb);
    AssertPaddingAndCoeffsUnchanged(hDl, hDlChk, hD, hDChk, hDu, hDuChk, hB0, hOut1, s);
    AssertDeterministicRerun(handle, stream, s, hB0, hOut1, pDl, pD, pDu, dB, dWs);
}

void RunSimpleCgtsv2Call(aclsparseHandle_t handle, aclrtStream stream,
                         const std::vector<C64>& hDl, const std::vector<C64>& hD,
                         const std::vector<C64>& hDu, const std::vector<C64>& hB,
                         int m, int nrhs, std::vector<C64>& hOut, std::vector<C64>& hDChk) {
    const size_t coeffBytes = static_cast<size_t>(m) * sizeof(C64);
    const size_t bBytes = static_cast<size_t>(m) * nrhs * sizeof(C64);
    auto dDl = DeviceBuffer::copyFrom(hDl.data(), coeffBytes);
    auto dD = DeviceBuffer::copyFrom(hD.data(), coeffBytes);
    auto dDu = DeviceBuffer::copyFrom(hDu.data(), coeffBytes);
    auto dB = DeviceBuffer::copyFrom(hB.data(), bBytes);
    auto* pDl = reinterpret_cast<const aclsparseComplex64*>(dDl.raw());
    auto* pD = reinterpret_cast<const aclsparseComplex64*>(dD.raw());
    auto* pDu = reinterpret_cast<const aclsparseComplex64*>(dDu.raw());
    auto* pB = reinterpret_cast<aclsparseComplex64*>(dB.get());

    size_t wsBytes = 0;
    ASSERT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(handle, m, nrhs, pDl, pD, pDu, pB, m, &wsBytes),
              ACL_SPARSE_STATUS_SUCCESS);
    auto dWs = DeviceBuffer::alloc(wsBytes);
    ASSERT_EQ(aclsparseCgtsv2_nopivot(handle, m, nrhs, pDl, pD, pDu, pB, m, dWs.get()),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    hOut.resize(static_cast<size_t>(m) * nrhs);
    hDChk.resize(m);
    ASSERT_EQ(aclrtMemcpy(hOut.data(), bBytes, dB.raw(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(hDChk.data(), coeffBytes, dD.raw(), coeffBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
}

void VerifyNonFinitePropagation(aclsparseHandle_t handle, aclrtStream stream,
                                int m, bool injectZeroPivot, bool injectInf) {
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hD(m, C64(2.0f, 0.25f));
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(m, C64(1.0f, -0.5f));
    if (injectZeroPivot) {
        hD[0] = C64(0.0f, 0.0f);
        hDu[0] = C64(0.5f, 0.0f);
        hDl[1] = C64(0.5f, 0.0f);
    } else {
        const float val = injectInf ? std::numeric_limits<float>::infinity()
                                    : std::numeric_limits<float>::quiet_NaN();
        hB[0] = C64(val, 0.0f);
    }

    std::vector<C64> hOut;
    std::vector<C64> hDChk;
    ASSERT_NO_FATAL_FAILURE(RunSimpleCgtsv2Call(handle, stream, hDl, hD, hDu, hB, m, 1, hOut, hDChk));
    ASSERT_EQ(hOut.size(), static_cast<size_t>(m));
    EXPECT_EQ(std::memcmp(hD.data(), hDChk.data(), static_cast<size_t>(m) * sizeof(C64)), 0);
    bool hasNonFinite = false;
    for (const C64& v : hOut) {
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
            hasNonFinite = true;
            break;
        }
    }
    EXPECT_TRUE(hasNonFinite);
}

void VerifyHugeOperandDiagonalSolve(aclsparseHandle_t handle, aclrtStream stream,
                                    int m, int nrhs, C64 dVal, C64 bVal, C64 expected) {
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hD(m, dVal);
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(static_cast<size_t>(m) * nrhs, bVal);

    std::vector<C64> hOut;
    std::vector<C64> hDChk;
    ASSERT_NO_FATAL_FAILURE(RunSimpleCgtsv2Call(handle, stream, hDl, hD, hDu, hB, m, nrhs, hOut, hDChk));
    ASSERT_EQ(hOut.size(), static_cast<size_t>(m) * nrhs);
    EXPECT_EQ(std::memcmp(hD.data(), hDChk.data(), static_cast<size_t>(m) * sizeof(C64)), 0);
    const float tolReal = 1e-5f * std::max(1.0f, std::fabs(expected.real()));
    const float tolImag = 1e-5f * std::max(1.0f, std::fabs(expected.imag()));
    for (const C64& v : hOut) {
        ASSERT_TRUE(std::isfinite(v.real()));
        ASSERT_TRUE(std::isfinite(v.imag()));
        EXPECT_NEAR(v.real(), expected.real(), tolReal);
        EXPECT_NEAR(v.imag(), expected.imag(), tolImag);
    }
}

void VerifyExpectedColumns(aclsparseHandle_t handle, aclrtStream stream,
                           const std::vector<C64>& hDl, const std::vector<C64>& hD,
                           const std::vector<C64>& hDu, const std::vector<C64>& hB,
                           int m, int nrhs, const std::vector<C64>& expectedCol, bool exactFloat) {
    std::vector<C64> hOut;
    std::vector<C64> hDChk;
    ASSERT_NO_FATAL_FAILURE(RunSimpleCgtsv2Call(handle, stream, hDl, hD, hDu, hB, m, nrhs, hOut, hDChk));
    ASSERT_EQ(hOut.size(), static_cast<size_t>(m) * nrhs);
    EXPECT_EQ(std::memcmp(hD.data(), hDChk.data(), static_cast<size_t>(m) * sizeof(C64)), 0);
    for (int col = 0; col < nrhs; ++col) {
        for (int i = 0; i < m; ++i) {
            const C64 v = hOut[static_cast<size_t>(col) * m + i];
            const C64 exp = expectedCol[i];
            ASSERT_TRUE(std::isfinite(v.real()));
            ASSERT_TRUE(std::isfinite(v.imag()));
            if (exactFloat) {
                EXPECT_FLOAT_EQ(v.real(), exp.real());
                EXPECT_FLOAT_EQ(v.imag(), exp.imag());
            } else {
                EXPECT_NEAR(v.real(), exp.real(), 1e-4f * std::max(1.0f, std::fabs(exp.real())));
                EXPECT_NEAR(v.imag(), exp.imag(), 1e-4f * std::max(1.0f, std::fabs(exp.imag())));
            }
        }
    }
}

void VerifyHugeOffDiagSolve(aclsparseHandle_t handle, aclrtStream stream,
                            int m, int nrhs, C64 dlVal, C64 dVal, C64 duVal,
                            C64 bVal, const std::vector<C64>& expectedCol) {
    std::vector<C64> hDl(m, dlVal);
    std::vector<C64> hD(m, dVal);
    std::vector<C64> hDu(m, duVal);
    hDl[0] = C64(0.0f, 0.0f);
    hDu[m - 1] = C64(0.0f, 0.0f);
    std::vector<C64> hB(static_cast<size_t>(m) * nrhs, bVal);
    VerifyExpectedColumns(handle, stream, hDl, hD, hDu, hB, m, nrhs, expectedCol, false);
}

void VerifyMixedMagnitudeDiagonalSolve(aclsparseHandle_t handle, aclrtStream stream,
                                       int m, int nrhs,
                                       const std::vector<C64>& hD,
                                       const std::vector<C64>& hBCol,
                                       const std::vector<C64>& expectedCol) {
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(static_cast<size_t>(m) * nrhs);
    for (int col = 0; col < nrhs; ++col) {
        std::copy(hBCol.begin(), hBCol.end(), hB.begin() + static_cast<size_t>(col) * m);
    }
    VerifyExpectedColumns(handle, stream, hDl, hD, hDu, hB, m, nrhs, expectedCol, true);
}

void VerifyCustomTridiagSolve(aclsparseHandle_t handle, aclrtStream stream,
                              int m, int nrhs,
                              const std::vector<C64>& hDl,
                              const std::vector<C64>& hD,
                              const std::vector<C64>& hDu,
                              const std::vector<C64>& hBCol,
                              const std::vector<C64>& expectedCol,
                              bool exactFloat) {
    std::vector<C64> hB(static_cast<size_t>(m) * nrhs);
    for (int col = 0; col < nrhs; ++col) {
        std::copy(hBCol.begin(), hBCol.end(), hB.begin() + static_cast<size_t>(col) * m);
    }
    VerifyExpectedColumns(handle, stream, hDl, hD, hDu, hB, m, nrhs, expectedCol, exactFloat);
}

}  // namespace

class Cgtsv2NopivotTest : public testing::Test {
protected:
    static void SetUpTestSuite() {
        env_ = std::make_unique<AclEnvScope>();
        spHandle_ = std::make_unique<HandleManager>();
        spHandle_->setStream(env_->stream());
    }
    static void TearDownTestSuite() {
        spHandle_.reset();
        env_.reset();
    }
    inline static std::unique_ptr<AclEnvScope> env_;
    inline static std::unique_ptr<HandleManager> spHandle_;
};

TEST_F(Cgtsv2NopivotTest, AbiLayout) {
    EXPECT_EQ(sizeof(aclsparseComplex64), 8U);
    EXPECT_EQ(offsetof(aclsparseComplex64, real), 0U);
    EXPECT_EQ(offsetof(aclsparseComplex64, imag), 4U);
    const aclsparseComplex64 c{1.5f, -2.25f};
    const auto* rawFloats = reinterpret_cast<const float*>(&c);
    const C64 stdc(rawFloats[0], rawFloats[1]);
    EXPECT_FLOAT_EQ(stdc.real(), 1.5f);
    EXPECT_FLOAT_EQ(stdc.imag(), -2.25f);
}

TEST_F(Cgtsv2NopivotTest, AccuracyImmutabilityAndDeterminismAcrossAllPaths) {
    const std::vector<Cgtsv2Spec> specs = {
        {3, 1, 3, "dominant"},
        {7, 2, 23, "helmholtz"},
        {16, 1, 47, "diffusion"},
        {31, 32, 32, "manufactured"},
        {15, 100, 16, "dominant"},      // small-m many-rhs path
        {64, 1, 65, "dominant"},
        {127, 4, 143, "diffusion"},
        {256, 2, 256, "helmholtz"},
        {257, 64, 272, "manufactured"}, // ACC-003
        {511, 1, 512, "dominant"},
        {1023, 16, 1040, "helmholtz"},  // ACC-002
        {1024, 1, 1024, "diffusion"},
        {4096, 1, 4096, "diffusion"},   // ACC-001
        {4096, 8, 4127, "manufactured"},
        {8192, 4, 8208, "diffusion"},   // large-m path
    };
    for (size_t idx = 0; idx < specs.size(); ++idx) {
        VerifySingleCgtsv2Spec(spHandle_->get(), env_->stream(), specs[idx], 7000 + idx);
    }
}

TEST_F(Cgtsv2NopivotTest, InvalidParamsOverflowAlignmentAndAliasing) {
    auto dDl = DeviceBuffer::alloc(256);
    auto dD = DeviceBuffer::alloc(256);
    auto dDu = DeviceBuffer::alloc(256);
    auto dB = DeviceBuffer::alloc(256);
    auto dWs = DeviceBuffer::alloc(512);
    auto* pDl = reinterpret_cast<const aclsparseComplex64*>(dDl.raw());
    auto* pD = reinterpret_cast<const aclsparseComplex64*>(dD.raw());
    auto* pDu = reinterpret_cast<const aclsparseComplex64*>(dDu.raw());
    auto* pB = reinterpret_cast<aclsparseComplex64*>(dB.get());
    size_t ws = 0;

    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(nullptr, 4, 1, pDl, pD, pDu, pB, 4, &ws),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 4, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(spHandle_->get(), 2, 1, pDl, pD, pDu, pB, 4, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(spHandle_->get(), 4, 0, pDl, pD, pDu, pB, 4, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 3, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, nullptr, pD, pDu, pB, 4, dWs.get()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 4, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    void* unaligned = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dWs.get()) + 64U);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 4, unaligned),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    // Aliasing checks: B/coeff, coeff/coeff, pBuffer/B, pBuffer/coeff
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pD, pDu,
                                      const_cast<aclsparseComplex64*>(pDl), 4, dWs.get()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pDl, pDu, pB, 4, dWs.get()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 4, dB.get()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseCgtsv2_nopivot(spHandle_->get(), 4, 1, pDl, pD, pDu, pB, 4, dDl.get()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    // Overflow check (ldb * nrhs * 8 overflows)
    EXPECT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(
        spHandle_->get(), 4, std::numeric_limits<int>::max(), pDl, pD, pDu, pB,
        std::numeric_limits<int>::max(), &ws), ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(Cgtsv2NopivotTest, ZeroPivotAndNonFiniteAcrossPaths) {
    const std::vector<int> sizes = {16, 256, 257, 4097};
    for (int m : sizes) {
        VerifyNonFinitePropagation(spHandle_->get(), env_->stream(), m, true, false);
        VerifyNonFinitePropagation(spHandle_->get(), env_->stream(), m, false, true);
        VerifyNonFinitePropagation(spHandle_->get(), env_->stream(), m, false, false);
    }
}

TEST_F(Cgtsv2NopivotTest, HugeOperandDivisionNoOverflowAcrossPaths) {
    const float k2p127 = std::ldexp(1.0f, 127);
    const float k2p126 = std::ldexp(1.0f, 126);
    const C64 kHugeEq(k2p127, k2p127);
    const C64 kHugeImagDom(k2p126, k2p127);

    // Covers Path 0 (m=3), Path 1 (m=16, nrhs=64), Path 2 (m=64), Path 3 (m=257), Path 4 (m=4097).
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 3, 1, kHugeEq, kHugeEq, C64(1.0f, 0.0f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 16, 64, kHugeEq, kHugeEq, C64(1.0f, 0.0f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 64, 1, kHugeEq, kHugeEq, C64(1.0f, 0.0f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 257, 1, kHugeEq, kHugeEq, C64(1.0f, 0.0f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 4097, 1, kHugeEq, kHugeEq, C64(1.0f, 0.0f));

    // Covers |b.imag| > |b.real| branch and huge numerator with moderate denominator.
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 3, 1, kHugeImagDom, kHugeEq, C64(1.2f, -0.4f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 257, 1, kHugeImagDom, kHugeEq, C64(1.2f, -0.4f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 3, 1, C64(2.0f, 2.0f), kHugeEq, C64(k2p126, 0.0f));
    VerifyHugeOperandDiagonalSolve(spHandle_->get(), env_->stream(), 257, 1, C64(2.0f, 2.0f), kHugeEq, C64(k2p126, 0.0f));
}

TEST_F(Cgtsv2NopivotTest, HugeOperandNonZeroOffDiagNoOverflowAcrossPaths) {
    const float k2p127 = std::ldexp(1.0f, 127);
    const float k2p125 = std::ldexp(1.0f, 125);
    const C64 dVal(k2p127, 0.0f);
    const C64 offVal(-k2p125, 0.0f);
    const C64 bVal(1.75f * k2p127, 0.0f);

    // Exact 3-row counterexample: diag=2^127, offdiag=-2^125, b=1.75*2^127 => x=[2.5, 3.0, 2.5].
    const std::vector<C64> exp3 = {C64(2.5f, 0.0f), C64(3.0f, 0.0f), C64(2.5f, 0.0f)};
    VerifyHugeOffDiagSolve(spHandle_->get(), env_->stream(), 3, 1, offVal, dVal, offVal, bVal, exp3);

    // Also verify non-zero off-diagonal huge systems across Paths 1, 2, 3, and 4 via complex128 golden.
    const std::vector<std::pair<int, int>> shapes = {{16, 64}, {64, 1}, {257, 1}, {4097, 1}};
    for (const auto& sh : shapes) {
        const int m = sh.first;
        const int nrhs = sh.second;
        std::vector<C64> hDl(m, offVal);
        std::vector<C64> hD(m, dVal);
        std::vector<C64> hDu(m, offVal);
        hDl[0] = C64(0.0f, 0.0f);
        hDu[m - 1] = C64(0.0f, 0.0f);
        std::vector<C64> hB(m, bVal);
        std::vector<C128> ref;
        GoldenComplex128Thomas(hDl, hD, hDu, hB, m, 1, m, ref);
        std::vector<C64> expCol(m);
        for (int i = 0; i < m; ++i) {
            expCol[i] = C64(static_cast<float>(ref[i].real()), static_cast<float>(ref[i].imag()));
        }
        VerifyHugeOffDiagSolve(spHandle_->get(), env_->stream(), m, nrhs, offVal, dVal, offVal, bVal, expCol);
    }
}

TEST_F(Cgtsv2NopivotTest, MixedMagnitudePreScaleNoIntermediateOverflow) {
    const float k2p110 = std::ldexp(1.0f, 110);
    const float k2m110 = std::ldexp(1.0f, -110);
    const float k2m20 = std::ldexp(1.0f, -20);
    const float k2p20 = std::ldexp(1.0f, 20);
    const float k2p97 = std::ldexp(1.0f, 97);
    const float k2m97 = std::ldexp(1.0f, -97);
    const float k2p117 = std::ldexp(1.0f, 117);
    const float k2m117 = std::ldexp(1.0f, -117);

    // Exact A-only pre-scale counterexample across Warp PCR (m=3), UB PCR (m=64),
    // Small-M Many-RHS (m=16, nrhs=64), Substruct (m=257), and Large-M (m=4097).
    const std::vector<std::pair<int, int>> shapes = {{3, 1}, {64, 1}, {16, 64}, {257, 1}, {4097, 1}};
    for (const auto& sh : shapes) {
        const int m = sh.first;
        const int nrhs = sh.second;
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hB(m, C64(1.0f, 0.0f));
        std::vector<C64> expCol(m, C64(1.0f, 0.0f));
        hD[0] = C64(k2p110, 0.0f);
        hD[1] = C64(k2m20, 0.0f);
        hB[1] = C64(k2p97, 0.0f);
        expCol[0] = C64(k2m110, 0.0f);
        expCol[1] = C64(k2p117, 0.0f);
        VerifyMixedMagnitudeDiagonalSolve(spHandle_->get(), env_->stream(), m, nrhs, hD, hB, expCol);
    }

    // Reverse B-only pre-scale mixed-magnitude case across Warp PCR (m=3) and UB PCR (m=64).
    for (int m : {3, 64}) {
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hB(m, C64(1.0f, 0.0f));
        std::vector<C64> expCol(m, C64(1.0f, 0.0f));
        hD[1] = C64(k2p20, 0.0f);
        hB[0] = C64(k2p110, 0.0f);
        hB[1] = C64(k2m97, 0.0f);
        expCol[0] = C64(k2p110, 0.0f);
        expCol[1] = C64(k2m117, 0.0f);
        VerifyMixedMagnitudeDiagonalSolve(spHandle_->get(), env_->stream(), m, 1, hD, hB, expCol);
    }
}

TEST_F(Cgtsv2NopivotTest, MixedMagnitudeFactorOverflowAcrossPaths) {
    const float k2m100 = std::ldexp(1.0f, -100);
    const float k2p110 = std::ldexp(1.0f, 110);
    const float k2p108 = std::ldexp(1.0f, 108);
    const float k2p100 = std::ldexp(1.0f, 100);
    const std::vector<std::pair<int, int>> shapes = {{3, 1}, {64, 1}, {16, 64}, {257, 1}, {4097, 1}};

    // Factor-overflow counterexample: d=[2^-100,2^110,1], dl=[0,2^108,0], B=[2^-100,2^110,1] -> [1,0.75,1].
    for (const auto& sh : shapes) {
        const int m = sh.first;
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(1.0f, 0.0f));
        std::vector<C64> expCol(m, C64(1.0f, 0.0f));
        hD[0] = C64(k2m100, 0.0f);
        hD[1] = C64(k2p110, 0.0f);
        hDl[1] = C64(k2p108, 0.0f);
        hB[0] = C64(k2m100, 0.0f);
        hB[1] = C64(k2p110, 0.0f);
        expCol[1] = C64(0.75f, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, sh.second, hDl, hD, hDu, hB, expCol, true);
    }

    // Bidirectional 200-order coupling and near-overflow row-scale guard.
    VerifyCustomTridiagSolve(
        spHandle_->get(), env_->stream(), 3, 1,
        {C64(0.0f, 0.0f), C64(std::ldexp(1.0f, 98), 0.0f), C64(std::ldexp(1.0f, -102), 0.0f)},
        {C64(k2m100, 0.0f), C64(k2p100, 0.0f), C64(k2m100, 0.0f)},
        {C64(std::ldexp(1.0f, -102), 0.0f), C64(std::ldexp(1.0f, 98), 0.0f), C64(0.0f, 0.0f)},
        {C64(1.25f * k2m100, 0.0f), C64(1.5f * k2p100, 0.0f), C64(1.25f * k2m100, 0.0f)},
        {C64(1.0f, 0.0f), C64(1.0f, 0.0f), C64(1.0f, 0.0f)}, false);
    VerifyCustomTridiagSolve(
        spHandle_->get(), env_->stream(), 3, 1,
        {C64(0.0f, 0.0f), C64(0.0f, 0.0f), C64(0.0f, 0.0f)},
        {C64(1.5f * std::ldexp(1.0f, -120), 0.0f), C64(1.0f, 0.0f), C64(1.0f, 0.0f)},
        {C64(0.0f, 0.0f), C64(0.0f, 0.0f), C64(0.0f, 0.0f)},
        {C64(2.5f * std::ldexp(1.0f, 7), 0.0f), C64(1.0f, 0.0f), C64(1.0f, 0.0f)},
        {C64((2.5f / 1.5f) * std::ldexp(1.0f, 127), 0.0f), C64(1.0f, 0.0f), C64(1.0f, 0.0f)}, false);
}

TEST_F(Cgtsv2NopivotTest, MixedMagnitudeRhsUpdateOverflowAcrossPaths) {
    const float k2p30 = std::ldexp(1.0f, 30);
    const float k2p29 = std::ldexp(1.0f, 29);
    const float k2p98 = std::ldexp(1.0f, 98);
    const float k2p99 = std::ldexp(1.0f, 99);
    const float k2p100 = std::ldexp(1.0f, 100);
    const std::vector<std::pair<int, int>> shapes = {{3, 1}, {64, 1}, {16, 64}, {257, 1}, {4097, 1}};

    // RHS-update overflow counterexample: d=[2^30,1,1], du=[2^29,0,0], B=[0,2^99,1] -> [-2^98,2^99,1].
    for (const auto& sh : shapes) {
        const int m = sh.first;
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(1.0f, 0.0f));
        std::vector<C64> expCol(m, C64(1.0f, 0.0f));
        hD[0] = C64(k2p30, 0.0f);
        hDu[0] = C64(k2p29, 0.0f);
        hB[0] = C64(0.0f, 0.0f);
        hB[1] = C64(k2p99, 0.0f);
        expCol[0] = C64(-k2p98, 0.0f);
        expCol[1] = C64(k2p99, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, sh.second, hDl, hD, hDu, hB, expCol, true);
    }

    // Also verify B[1]=2^100 -> x[0]=-2^99.
    VerifyCustomTridiagSolve(
        spHandle_->get(), env_->stream(), 3, 1,
        {C64(0.0f, 0.0f), C64(0.0f, 0.0f), C64(0.0f, 0.0f)},
        {C64(k2p30, 0.0f), C64(1.0f, 0.0f), C64(1.0f, 0.0f)},
        {C64(k2p29, 0.0f), C64(0.0f, 0.0f), C64(0.0f, 0.0f)},
        {C64(0.0f, 0.0f), C64(k2p100, 0.0f), C64(1.0f, 0.0f)},
        {C64(-k2p99, 0.0f), C64(k2p100, 0.0f), C64(1.0f, 0.0f)}, true);
}

TEST_F(Cgtsv2NopivotTest, SubstructBackwardAndThomasBackSubNoPreDivideOverflow) {
    // Path 3 cross-chunk SubstructBackwardSweep overflow counterexample:
    // m=257, d[2]=0.5, du[1]=du[2]=0.25, B[1..3]=[3*2^124, 9*2^124, 3*2^126] -> x[1]=0, x[2]=x[3]=3*2^126.
    const float k2p124 = std::ldexp(1.0f, 124);
    const float k2p125 = std::ldexp(1.0f, 125);
    const float k2p126 = std::ldexp(1.0f, 126);
    for (int nrhs : {1, 8}) {
        const int m = 257;
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(0.0f, 0.0f));
        std::vector<C64> expCol(m, C64(0.0f, 0.0f));
        hD[2] = C64(0.5f, 0.0f);
        hDu[1] = C64(0.25f, 0.0f);
        hDu[2] = C64(0.25f, 0.0f);
        hB[1] = C64(3.0f * k2p124, 0.0f);
        hB[2] = C64(9.0f * k2p124, 0.0f);
        hB[3] = C64(3.0f * k2p126, 0.0f);
        expCol[1] = C64(0.0f, 0.0f);
        expCol[2] = C64(3.0f * k2p126, 0.0f);
        expCol[3] = C64(3.0f * k2p126, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, nrhs, hDl, hD, hDu, hB, expCol, true);
    }

    // Path 1 (m=16, nrhs=64) and Path 4 (m=4097, nrhs=1 & nrhs=64) Thomas back-sub overflow counterexample:
    // d[0]=16, du[0]=8, B[1]=2^125 -> x[0]=-2^124, x[1]=2^125.
    const std::vector<std::pair<int, int>> thomasShapes = {{4097, 1}, {4097, 64}, {16, 64}};
    for (const auto& sh : thomasShapes) {
        const int m = sh.first;
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(0.0f, 0.0f));
        std::vector<C64> expCol(m, C64(0.0f, 0.0f));
        hD[0] = C64(16.0f, 0.0f);
        hDu[0] = C64(8.0f, 0.0f);
        hB[1] = C64(k2p125, 0.0f);
        expCol[0] = C64(-k2p124, 0.0f);
        expCol[1] = C64(k2p125, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, sh.second, hDl, hD, hDu, hB, expCol, true);
    }
}

TEST_F(Cgtsv2NopivotTest, SubstructRetryPreservesTinyRhsMantissa) {
    // Regression for merged column-scale + row-norm shift in Path 3 retry:
    // m=ldb=512, nrhs=1, d=2^-120, B[0]=1 (triggers retry), B[2]=(1+2^-8)*2^-126 -> x[2]=0.01568603515625.
    const int m = 512;
    const float k2m120 = std::ldexp(1.0f, -120);
    const float kTinyB = (1.0f + std::ldexp(1.0f, -8)) * std::ldexp(1.0f, -126);
    const float kExpX0 = std::ldexp(1.0f, 120);
    const float kExpX2 = (1.0f + std::ldexp(1.0f, -8)) * std::ldexp(1.0f, -6);
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hD(m, C64(k2m120, 0.0f));
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(m, C64(0.0f, 0.0f));
    std::vector<C64> expCol(m, C64(0.0f, 0.0f));
    hB[0] = C64(1.0f, 0.0f);
    hB[2] = C64(kTinyB, 0.0f);
    expCol[0] = C64(kExpX0, 0.0f);
    expCol[2] = C64(kExpX2, 0.0f);
    VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, 1, hDl, hD, hDu, hB, expCol, true);
}

struct StreamHandlePair {
    aclrtStream stream = nullptr;
    aclsparseHandle_t handle = nullptr;
    StreamHandlePair() = default;
    StreamHandlePair(const StreamHandlePair&) = delete;
    StreamHandlePair& operator=(const StreamHandlePair&) = delete;
    ~StreamHandlePair() {
        if (handle != nullptr) {
            (void)aclsparseDestroy(handle);
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
    }
};

struct DeviceCoreLimitGuard {
    int32_t devId = 0;
    bool active = false;
    DeviceCoreLimitGuard(int32_t id, uint32_t limit) : devId(id) {
        if (aclrtSetDeviceResLimit(devId, ACL_RT_DEV_RES_VECTOR_CORE, limit) == ACL_SUCCESS) {
            active = true;
        } else {
            (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
    }
    DeviceCoreLimitGuard(const DeviceCoreLimitGuard&) = delete;
    DeviceCoreLimitGuard& operator=(const DeviceCoreLimitGuard&) = delete;
    ~DeviceCoreLimitGuard() {
        if (active) {
            (void)aclrtResetDeviceResLimit(devId);
        }
    }
};

uint32_t QueryAvailableVectorCores(int32_t devId, aclrtStream fallbackStream) {
    uint32_t avail = 0U;
    if (aclrtGetDeviceResLimit(devId, ACL_RT_DEV_RES_VECTOR_CORE, &avail) == ACL_SUCCESS && avail > 0U) {
        return avail;
    }
    if (aclrtGetStreamResLimit(fallbackStream, ACL_RT_DEV_RES_VECTOR_CORE, &avail) == ACL_SUCCESS && avail > 0U) {
        return avail;
    }
    return 0U;
}

void VerifyConcurrentLargeMStreams(int m, int nrhs, int streamCount,
                                   const aclsparseComplex64* pDl, const aclsparseComplex64* pD,
                                   const aclsparseComplex64* pDu, const std::vector<C64>& hB,
                                   const std::vector<C128>& refCol) {
    constexpr int32_t kSyncTimeoutMs = 15000;
    const size_t bBytes = hB.size() * sizeof(C64);
    std::vector<StreamHandlePair> ctx(static_cast<size_t>(streamCount));
    std::vector<DeviceBuffer> dBs;
    std::vector<DeviceBuffer> dWss;
    dBs.reserve(static_cast<size_t>(streamCount));
    dWss.reserve(static_cast<size_t>(streamCount));
    for (int s = 0; s < streamCount; ++s) {
        ASSERT_EQ(aclrtCreateStream(&ctx[s].stream), ACL_SUCCESS);
        ASSERT_EQ(aclsparseCreate(&ctx[s].handle), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclsparseSetStream(ctx[s].handle, ctx[s].stream), ACL_SPARSE_STATUS_SUCCESS);
        dBs.push_back(DeviceBuffer::copyFrom(hB.data(), bBytes));
        size_t wsBytes = 0;
        ASSERT_EQ(aclsparseCgtsv2_nopivot_bufferSizeExt(
                      ctx[s].handle, m, nrhs, pDl, pD, pDu,
                      reinterpret_cast<const aclsparseComplex64*>(dBs[s].raw()), m, &wsBytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        dWss.push_back(DeviceBuffer::alloc(wsBytes));
    }
    for (int s = 0; s < streamCount; ++s) {
        ASSERT_EQ(aclsparseCgtsv2_nopivot(
                      ctx[s].handle, m, nrhs, pDl, pD, pDu,
                      reinterpret_cast<aclsparseComplex64*>(dBs[s].get()), m, dWss[s].get()),
                  ACL_SPARSE_STATUS_SUCCESS);
    }
    std::vector<C64> hOut(hB.size());
    for (int s = 0; s < streamCount; ++s) {
        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(ctx[s].stream, kSyncTimeoutMs), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(hOut.data(), bBytes, dBs[s].raw(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        for (int col : {0, 256, nrhs - 1}) {
            std::vector<C64> gotCol(hOut.begin() + static_cast<size_t>(col) * m,
                                    hOut.begin() + static_cast<size_t>(col + 1) * m);
            AssertMixedTolerance(gotCol, refCol, m, 1, m);
        }
    }
}

TEST_F(Cgtsv2NopivotTest, LargeMMultiStreamConcurrentSyncAll) {
    // Limit device AIV cores so multi-stream Path 4 launches (>=2 blocks each) strictly
    // oversubscribe available cores, verifying __schedmode__(1) completes within bounded timeout.
    constexpr uint32_t kLimitedCores = 4U;
    constexpr uint32_t kLargeRhsThreads = 256U;
    constexpr int m = 4097;
    int32_t devId = 0;
    ASSERT_EQ(aclrtGetDevice(&devId), ACL_SUCCESS);
    DeviceCoreLimitGuard coreGuard(devId, kLimitedCores);
    const uint32_t availCores = QueryAvailableVectorCores(devId, env_->stream());
    if (availCores < 2U) {
        GTEST_SKIP() << "Requires at least 2 available AIV cores to exercise multi-block SyncAll";
    }
    const uint32_t blocksPerStream = (availCores <= 8U) ? std::min(availCores, 3U) : std::min(availCores, 16U);
    ASSERT_GE(blocksPerStream, 2U);
    const int nrhs = static_cast<int>((blocksPerStream - 1U) * kLargeRhsThreads + 1U);
    const int streamCount = std::max(4, static_cast<int>(availCores / blocksPerStream) + 2);
    ASSERT_GT(static_cast<uint32_t>(streamCount) * blocksPerStream, availCores);

    const size_t coeffBytes = static_cast<size_t>(m) * sizeof(C64);
    std::vector<C64> hDl(m, C64(-0.5f, 0.1f));
    std::vector<C64> hD(m, C64(4.0f, -0.2f));
    std::vector<C64> hDu(m, C64(-0.4f, -0.1f));
    hDl[0] = C64(0.0f, 0.0f);
    hDu[m - 1] = C64(0.0f, 0.0f);
    std::vector<C64> hBCol(m);
    for (int i = 0; i < m; ++i) {
        hBCol[i] = C64(1.0f + 0.01f * static_cast<float>(i % 17), -0.5f + 0.02f * static_cast<float>(i % 11));
    }
    std::vector<C128> refCol;
    GoldenComplex128Thomas(hDl, hD, hDu, hBCol, m, 1, m, refCol);

    std::vector<C64> hB(static_cast<size_t>(m) * nrhs);
    for (int c = 0; c < nrhs; ++c) {
        std::copy(hBCol.begin(), hBCol.end(), hB.begin() + static_cast<size_t>(c) * m);
    }
    auto dDl = DeviceBuffer::copyFrom(hDl.data(), coeffBytes);
    auto dD = DeviceBuffer::copyFrom(hD.data(), coeffBytes);
    auto dDu = DeviceBuffer::copyFrom(hDu.data(), coeffBytes);
    VerifyConcurrentLargeMStreams(
        m, nrhs, streamCount,
        reinterpret_cast<const aclsparseComplex64*>(dDl.raw()),
        reinterpret_cast<const aclsparseComplex64*>(dD.raw()),
        reinterpret_cast<const aclsparseComplex64*>(dDu.raw()),
        hB, refCol);
}

void VerifyPcrProductOverflowCase(aclsparseHandle_t handle, aclrtStream stream, int m, bool mirrorRight) {
    const float k2m32 = std::ldexp(1.0f, -32);
    const float k2p100 = std::ldexp(1.0f, 100);
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hD(m, C64(2.0f, 0.0f));
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(m, C64(0.0f, 0.0f));
    std::vector<C64> expCol(m, C64(0.0f, 0.0f));
    if (!mirrorRight) {
        hD[0] = C64(k2m32, 0.0f);
        hD[1] = C64(1.0f, 0.0f);
        hD[2] = C64(1.0f, 0.0f);
        hDl[1] = C64(1.0f, 0.0f);
        hDu[0] = C64(1.0f, 0.0f);
        hB[0] = C64(k2p100, 0.0f);
        hB[2] = C64(1.0f, 0.0f);
        expCol[0] = C64(-k2p100, 0.0f);
        expCol[1] = C64(k2p100, 0.0f);
        expCol[2] = C64(1.0f, 0.0f);
    } else {
        hD[0] = C64(1.0f, 0.0f);
        hD[1] = C64(1.0f, 0.0f);
        hD[2] = C64(k2m32, 0.0f);
        hDl[2] = C64(1.0f, 0.0f);
        hDu[1] = C64(1.0f, 0.0f);
        hB[0] = C64(1.0f, 0.0f);
        hB[2] = C64(k2p100, 0.0f);
        expCol[0] = C64(1.0f, 0.0f);
        expCol[1] = C64(k2p100, 0.0f);
        expCol[2] = C64(-k2p100, 0.0f);
    }
    for (int i = 3; i < m; ++i) {
        const float v = static_cast<float>(1 + (i % 13));
        hB[i] = C64(2.0f * v, 0.0f);
        expCol[i] = C64(v, 0.0f);
    }
    VerifyCustomTridiagSolve(handle, stream, m, 1, hDl, hD, hDu, hB, expCol, true);
}

TEST_F(Cgtsv2NopivotTest, PcrEliminationProductNoOverflow) {
    // Regression for Warp PCR (m=3) and UB PCR (m=33) left & right elimination product overflow:
    // d=[2^-32, 1, 1], dl=[0, 1, 0], du=[1, 0, 0], B=[2^100, 0, 1] -> x=[-2^100, 2^100, 1] and mirror.
    for (int m : {3, 33}) {
        VerifyPcrProductOverflowCase(spHandle_->get(), env_->stream(), m, false);
        VerifyPcrProductOverflowCase(spHandle_->get(), env_->stream(), m, true);
    }
}

TEST_F(Cgtsv2NopivotTest, KernelEnqueueFailurePreservesFirstError) {
    // Launch with a destroyed stream handle so Runtime rejects enqueue synchronously;
    // verify EXECUTION_FAILED is returned and OP_LOGE_WITHOUT_REPORT does not overwrite first error.
    constexpr int m = 4;
    const size_t bytes = static_cast<size_t>(m) * sizeof(C64);
    std::vector<C64> hDl(m, C64(0.0f, 0.0f));
    std::vector<C64> hD(m, C64(2.0f, 0.0f));
    std::vector<C64> hDu(m, C64(0.0f, 0.0f));
    std::vector<C64> hB(m, C64(4.0f, 0.0f));
    auto dDl = DeviceBuffer::copyFrom(hDl.data(), bytes);
    auto dD = DeviceBuffer::copyFrom(hD.data(), bytes);
    auto dDu = DeviceBuffer::copyFrom(hDu.data(), bytes);
    auto dB = DeviceBuffer::copyFrom(hB.data(), bytes);
    auto dWs = DeviceBuffer::alloc(128U);

    aclrtStream stale = nullptr;
    ASSERT_EQ(aclrtCreateStream(&stale), ACL_SUCCESS);
    ASSERT_EQ(aclrtDestroyStream(stale), ACL_SUCCESS);
    aclsparseHandle_t badHandle = nullptr;
    ASSERT_EQ(aclsparseCreate(&badHandle), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclsparseSetStream(badHandle, stale), ACL_SPARSE_STATUS_SUCCESS);

    (void)aclGetRecentErrMsg();
    const aclsparseStatus_t st = aclsparseCgtsv2_nopivot(
        badHandle, m, 1,
        reinterpret_cast<const aclsparseComplex64*>(dDl.raw()),
        reinterpret_cast<const aclsparseComplex64*>(dD.raw()),
        reinterpret_cast<const aclsparseComplex64*>(dDu.raw()),
        reinterpret_cast<aclsparseComplex64*>(dB.get()), m, dWs.get());
    const char* recentErr = aclGetRecentErrMsg();
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    (void)aclsparseDestroy(badHandle);

    EXPECT_EQ(st, ACL_SPARSE_STATUS_EXECUTION_FAILED);
    if (recentErr != nullptr) {
        EXPECT_EQ(std::string(recentErr).find("kernel enqueue failed"), std::string::npos);
    }
    EXPECT_EQ(aclsparseCgtsv2_nopivot(
                  spHandle_->get(), m, 1,
                  reinterpret_cast<const aclsparseComplex64*>(dDl.raw()),
                  reinterpret_cast<const aclsparseComplex64*>(dD.raw()),
                  reinterpret_cast<const aclsparseComplex64*>(dDu.raw()),
                  reinterpret_cast<aclsparseComplex64*>(dB.get()), m, dWs.get()),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(env_->stream()), ACL_SUCCESS);
}

TEST_F(Cgtsv2NopivotTest, PcrSmallDiagAndThomasPrefixNoUnderflow) {
    // Regression 1: PCR negative stepShift must not underflow tiny diagonal/RHS (d=2^-120, du=1, B=2^-120).
    const float k2m120 = std::ldexp(1.0f, -120);
    for (int m : {4, 33}) {
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(0.0f, 0.0f));
        std::vector<C64> expCol(m, C64(0.0f, 0.0f));
        hD[1] = C64(k2m120, 0.0f);
        hD[2] = C64(k2m120, 0.0f);
        hDu[1] = C64(1.0f, 0.0f);
        hDu[2] = C64(1.0f, 0.0f);
        hB[0] = C64(1.0f, 0.0f);
        hB[1] = C64(k2m120, 0.0f);
        expCol[0] = C64(1.0f, 0.0f);
        expCol[1] = C64(1.0f, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, 1, hDl, hD, hDu, hB, expCol, true);
    }

    // Regression 2: Thomas prefix rescale bounded by minPrefixExp preserves 2^-120 without underflow.
    const float k2p120 = std::ldexp(1.0f, 120);
    const float k2m20 = std::ldexp(1.0f, -20);
    const float k2p97 = std::ldexp(1.0f, 97);
    const float k2p117 = std::ldexp(1.0f, 117);
    const std::vector<std::pair<int, int>> shapes = {{16, 64}, {4097, 1}};
    for (const auto& sh : shapes) {
        const int m = sh.first;
        std::vector<C64> hDl(m, C64(0.0f, 0.0f));
        std::vector<C64> hD(m, C64(1.0f, 0.0f));
        std::vector<C64> hDu(m, C64(0.0f, 0.0f));
        std::vector<C64> hB(m, C64(1.0f, 0.0f));
        std::vector<C64> expCol(m, C64(1.0f, 0.0f));
        hD[0] = C64(k2p120, 0.0f);
        hD[1] = C64(k2m20, 0.0f);
        hB[1] = C64(k2p97, 0.0f);
        expCol[0] = C64(k2m120, 0.0f);
        expCol[1] = C64(k2p117, 0.0f);
        VerifyCustomTridiagSolve(spHandle_->get(), env_->stream(), m, sh.second, hDl, hD, hDu, hB, expCol, true);
    }
}
