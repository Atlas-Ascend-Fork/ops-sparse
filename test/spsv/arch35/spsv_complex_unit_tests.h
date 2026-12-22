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

#ifndef SPSV_COMPLEX_UNIT_TESTS_H_
#define SPSV_COMPLEX_UNIT_TESTS_H_

TEST_F(SpSVExceptionTest, ComplexUnitDiagonalPreservesCancellation)
{
    using Complex = std::complex<float>;
    using Reference = std::complex<double>;
    CsrMatrix matrix{};
    matrix.rows = 2;
    matrix.cols = 2;
    matrix.nnz = 0;
    matrix.rowOffsets = {0, 0, 0};
    // n * (n + 2) - (n + 1)^2 = -1. The second RHS rotates this cancellation
    // into the imaginary part. Keep both products exact until the final FP32 cast.
    for (float n : {4096.0f, 8192.0f, 16384.0f}) {
        SCOPED_TRACE(n);
        const Complex alpha{n, n + 1};
        const std::vector<Complex> rhs{{n + 2, n + 1}, {n + 1, -(n + 2)}};
        for (bool inPlace : {false, true}) {
            SCOPED_TRACE(inPlace);
            SpSVNpuConfig cfg{};
            cfg.unitDiag = true;
            cfg.inPlace = inPlace;
            const auto result = SpSVNpuWrapperComplex(spHandle_->get(), env_->stream(), matrix, {}, rhs, alpha, cfg);
            ASSERT_EQ(result.y.size(), rhs.size());
            for (size_t i = 0; i < rhs.size(); ++i) {
                const Complex expected{Reference{alpha} * Reference{rhs[i]}};
                EXPECT_EQ(result.y[i], expected);
            }
        }
    }
}

TEST_F(SpSVExceptionTest, ComplexUnitDiagonalUnevenSlices)
{
    using Complex = std::complex<float>;
    constexpr int32_t rows = 4099; // More than two thread blocks, with a partial tail.
    CsrMatrix matrix{};
    matrix.rows = rows;
    matrix.cols = rows;
    matrix.nnz = 0;
    matrix.rowOffsets.assign(rows + 1, 0);
    const Complex alpha{0.75f, 0.25f};
    std::vector<Complex> rhs(rows);
    for (int32_t i = 0; i < rows; ++i) {
        rhs[i] = Complex{static_cast<float>(i), 1.0f};
    }
    // Exercise the scaled path among ordinary values in the same launch.
    rhs.back() = Complex{0x1p80f, -0x1p80f};
    for (bool inPlace : {false, true}) {
        SCOPED_TRACE(inPlace);
        SpSVNpuConfig cfg{};
        cfg.unitDiag = true;
        cfg.inPlace = inPlace;
        const auto result = SpSVNpuWrapperComplex(spHandle_->get(), env_->stream(), matrix, {}, rhs, alpha, cfg);
        ASSERT_EQ(result.y.size(), rhs.size());
        for (size_t i = 0; i < rhs.size(); ++i) {
            ASSERT_EQ(result.y[i], alpha * rhs[i]) << "row " << i;
        }
    }
}


TEST_F(SpSVExceptionTest, ComplexUnitDiagonalDeviceAlpha)
{
    using cf = std::complex<float>;
    constexpr int64_t m = 65536;
    CsrMatrix csr{};
    csr.rows = m;
    csr.cols = m;
    csr.nnz = 0;
    csr.rowOffsets.assign(m + 1, 0);
    cf alpha(4096.0f, 4097.0f);
    std::vector<cf> xVec(m, cf(4098.0f, 4097.0f));
    auto handle = spHandle_->get();
    auto stream = env_->stream();
    SpSVNpuConfig cfg{};
    cfg.unitDiag = true;
    cfg.valueType = ACL_COMPLEX64;
    std::vector<cf> values;
    cfg.complexValues = &values;
    auto setup = SetupMatrixDescriptor(csr, cfg);
    aclsparseFillMode_t fillMode = cfg.lower ? ACL_SPARSE_FILL_MODE_LOWER : ACL_SPARSE_FILL_MODE_UPPER;
    aclsparseDiagType_t diagType = cfg.unitDiag ? ACL_SPARSE_DIAG_TYPE_UNIT : ACL_SPARSE_DIAG_TYPE_NON_UNIT;
    setup.matA.setAttribute(ACL_SPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode));
    setup.matA.setAttribute(ACL_SPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType));

    auto dX = DeviceBuffer::copyFrom(xVec.data(), xVec.size() * sizeof(cf));
    std::vector<cf> got(m);
    auto dY = DeviceBuffer::alloc(m * sizeof(cf));
    auto vecX = DnVecManager::createConst(m, dX.get(), ACL_COMPLEX64);
    auto vecY = DnVecManager::create(m, dY.get(), ACL_COMPLEX64);
    SpSVDescrManager spsvDescr;

    auto dWorkspace = RunAnalysisT(handle, cfg, alpha, setup.matA, vecX, vecY,
                                   spsvDescr, ACL_COMPLEX64);

    auto dAlpha = DeviceBuffer::copyFrom(&alpha, sizeof(alpha));
    const auto expected = static_cast<cf>(std::complex<double>(alpha) * std::complex<double>(xVec[0]));
    for (int64_t offset : {-1L, 0L, 1L, m / 2, m - 1}) {
        SCOPED_TRACE(offset);
        // The scalar can be a separate allocation or an element of Y.
        void* scalar = offset < 0 ? dAlpha.get() : static_cast<char*>(dY.get()) + offset * sizeof(cf);
        ASSERT_EQ(aclrtMemcpy(scalar, sizeof(cf), &alpha, sizeof(cf), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclsparseSetPointerMode(handle, ACL_SPARSE_POINTER_MODE_DEVICE), ACL_SPARSE_STATUS_SUCCESS);
        const auto status = aclsparseSpSV_solve(handle, cfg.opA, scalar, setup.matA.cget(), vecX.cget(),
            vecY.get(), ACL_COMPLEX64, ACL_SPARSE_SPSV_ALG_DEFAULT, spsvDescr.get());
        ASSERT_EQ(aclsparseSetPointerMode(handle, ACL_SPARSE_POINTER_MODE_HOST), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(status, ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        dY.copyToHost(got.data(), m * sizeof(cf));
        for (const auto& value : got) {
            ASSERT_EQ(value, expected);
        }
    }
}

#endif // SPSV_COMPLEX_UNIT_TESTS_H_
