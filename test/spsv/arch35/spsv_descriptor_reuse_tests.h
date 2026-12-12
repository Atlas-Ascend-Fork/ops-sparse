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

#ifndef SPSV_DESCRIPTOR_REUSE_TESTS_H_
#define SPSV_DESCRIPTOR_REUSE_TESTS_H_

static void BuildSingleLevelComplexInput(int32_t rows, CsrMatrix& matrix,
    std::vector<std::complex<float>>& rhs, std::vector<std::complex<float>>& expected)
{
    matrix.rows = matrix.cols = matrix.nnz = rows;
    matrix.rowOffsets.push_back(0);
    for (int32_t row = 0; row < rows; ++row) {
        matrix.colIndices.push_back(row);
        matrix.values.push_back(1.0f);
        matrix.rowOffsets.push_back(row + 1);
        const float value = static_cast<float>(row + 1);
        rhs.emplace_back(2.0f * value, 0.0f);
        expected.emplace_back(value, -value);
    }
}

static void CheckSingleLevelComplexAnalysis(DeviceBuffer& workspace, SpSVDescrManager& descr,
    int32_t rows, int32_t cacheState, uint8_t*& continuation)
{
    SpsvTilingData tiling{};
    ASSERT_EQ(aclrtMemcpy(&tiling, sizeof(tiling), workspace.get(), sizeof(tiling),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(tiling.numLevels, 1);
    ASSERT_EQ(descr.get()->cachedNumLevels, cacheState);
    const SpsvComplexWorkspaceGeometry geometry{static_cast<uint64_t>(rows)};
    // The non-transposed C64 solve arena occupies the aligned workspace tail.
    // Analysis publishes the level count, while the arena offset is host-only.
    constexpr size_t workspaceAlignment = 64;
    const size_t arenaBytes = ((geometry.arenaBytes + workspaceAlignment - 1) /
        workspaceAlignment) * workspaceAlignment;
    ASSERT_GE(workspace.size(), arenaBytes);
    continuation = static_cast<uint8_t*>(workspace.get()) + (workspace.size() - arenaBytes) +
        geometry.riskWord * sizeof(float);
}

static void RunSingleLevelComplexCase(aclsparseHandle_t handle, aclrtStream stream,
    int32_t rows, int32_t cacheState, bool inPlace)
{
    using Complex = std::complex<float>;
    SCOPED_TRACE(::testing::Message() << "rows=" << rows
        << " cacheState=" << cacheState << " inPlace=" << inPlace);
    CsrMatrix matrix;
    std::vector<Complex> rhs, expected;
    BuildSingleLevelComplexInput(rows, matrix, rhs, expected);
    std::vector<Complex> values(rows, Complex(1.0f, 1.0f));
    SpSVNpuConfig cfg;
    cfg.valueType = ACL_COMPLEX64;
    cfg.complexValues = &values;
    cfg.analysisCacheState = cacheState;
    auto setup = SetupMatrixDescriptor(matrix, cfg);
    auto dX = DeviceBuffer::copyFrom(rhs.data(), rhs.size() * sizeof(Complex));
    auto dY = DeviceBuffer::alloc(rhs.size() * sizeof(Complex));
    auto vecX = DnVecManager::createConst(rows, dX.get(), ACL_COMPLEX64);
    auto vecY = DnVecManager::create(rows, inPlace ? dX.get() : dY.get(), ACL_COMPLEX64);
    SpSVDescrManager descr;
    const Complex alpha(1.0f, 0.0f);
    auto workspace = RunAnalysisT(handle, cfg, alpha, setup.matA, vecX, vecY, descr, ACL_COMPLEX64);
    uint8_t* continuation = nullptr;
    ASSERT_NO_FATAL_FAILURE(CheckSingleLevelComplexAnalysis(workspace, descr, rows, cacheState, continuation));
    constexpr uint32_t sentinel = 0xa5a5a5a5U;
    ASSERT_EQ(aclrtMemcpy(continuation, sizeof(sentinel), &sentinel, sizeof(sentinel),
        ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    // With a pending host snapshot, recovery must return before scanning risks.
    std::vector<Complex> actual(rows);
    RunSolveT(handle, stream, cfg, alpha, setup.matA, vecX, vecY, descr,
        inPlace ? dX : dY, actual, ACL_COMPLEX64);
    EXPECT_EQ(actual, expected);
    uint32_t after = 0;
    ASSERT_EQ(aclrtMemcpy(&after, sizeof(after), continuation, sizeof(after),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(after, sentinel);
}

TEST_F(SpSVExceptionTest, ReviewComplexSingleLevelSkipsRecovery)
{
    for (const int32_t rows : {4, 64, 127}) {
        for (const int32_t cacheState : {0, 1}) {
            for (const bool inPlace : {false, true}) {
                ASSERT_NO_FATAL_FAILURE(RunSingleLevelComplexCase(
                    spHandle_->get(), env_->stream(), rows, cacheState, inPlace));
            }
        }
    }
}

static CsrMatrix MakeShallowTransposeMatrix(int32_t producers, bool sharedTerminal,
    bool lower = false, int32_t rows = 1024)
{
    CsrMatrix matrix;
    matrix.rows = matrix.cols = rows;
    matrix.rowOffsets.push_back(0);
    for (int32_t row = 0; row < rows; ++row) {
        if (lower && row >= rows - producers) {
            matrix.colIndices.push_back(sharedTerminal ? 0 : row - (rows - producers));
            matrix.values.push_back(0.25f);
        }
        matrix.colIndices.push_back(row);
        matrix.values.push_back(1.0f);
        if (!lower && row < producers) {
            matrix.colIndices.push_back(sharedTerminal ? rows - 1 : rows - producers + row);
            matrix.values.push_back(0.25f);
        }
        matrix.rowOffsets.push_back(static_cast<int32_t>(matrix.values.size()));
    }
    matrix.nnz = static_cast<int64_t>(matrix.values.size());
    return matrix;
}

static void CheckShallowTransposeAdmissionOutput(const std::vector<float>& actual,
    int32_t producers, bool sharedTerminal)
{
    for (int32_t row = 0; row < 1024; ++row) {
        const float expected = sharedTerminal && row == 1023 ? 1.0f - 0.25f * producers :
            (!sharedTerminal && row >= 1024 - producers ? 0.75f : 1.0f);
        ASSERT_EQ(actual[row], expected) << producers << ":" << sharedTerminal << ":" << row;
    }
}

static void RunShallowTransposeAdmissionCase(aclsparseHandle_t handle, aclrtStream stream,
    int32_t producers, bool sharedTerminal)
{
    auto matrix = MakeShallowTransposeMatrix(producers, sharedTerminal);
    SpSVNpuConfig cfg;
    cfg.lower = false;
    cfg.opA = ACL_SPARSE_OP_TRANSPOSE;
    auto setup = SetupMatrixDescriptor(matrix, cfg);
    const aclsparseFillMode_t fill = ACL_SPARSE_FILL_MODE_UPPER;
    setup.matA.setAttribute(ACL_SPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill));
    std::vector<float> rhs(1024, 1.0f);
    auto dX = DeviceBuffer::copyFrom(rhs.data(), rhs.size() * sizeof(float));
    auto dY = DeviceBuffer::alloc(rhs.size() * sizeof(float));
    auto vecX = DnVecManager::createConst(1024, dX.get(), ACL_FLOAT);
    auto vecY = DnVecManager::create(1024, dY.get(), ACL_FLOAT);
    SpSVDescrManager descr;
    const float alpha = 1.0f;
    auto workspace = RunAnalysis(handle, cfg, alpha, setup.matA, vecX, vecY, descr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    SpsvTilingData tiling{};
    ASSERT_EQ(aclrtMemcpy(&tiling, sizeof(tiling), workspace.get(), sizeof(tiling),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    const int32_t accepted = producers <= 32 && !sharedTerminal ? producers : 0;
    ASSERT_EQ(tiling.numLevels, 2);
    ASSERT_EQ(tiling.transposeProducers, accepted) << producers << ":" << sharedTerminal;
    std::vector<float> actual(1024);
    RunSolve(handle, stream, cfg, alpha, setup.matA, vecX, vecY, descr, dY, actual);
    EXPECT_EQ(descr.get()->cachedTransposeProducers, accepted);
    ASSERT_NO_FATAL_FAILURE(CheckShallowTransposeAdmissionOutput(actual, producers, sharedTerminal));
}

TEST_F(SpSVExceptionTest, ReviewShallowTransposePlanAdmission)
{
    // Distinct terminals exercise the producer count boundary. A shared terminal
    // with 32 predecessors instead exceeds the effective row's 32-entry limit.
    for (const int32_t producers : {1, 32, 33}) {
        ASSERT_NO_FATAL_FAILURE(RunShallowTransposeAdmissionCase(
            spHandle_->get(), env_->stream(), producers, false));
    }
    ASSERT_NO_FATAL_FAILURE(RunShallowTransposeAdmissionCase(spHandle_->get(), env_->stream(), 32, true));
}

struct ShallowTransposeRecoveryCase {
    static constexpr int32_t rows = 1025;
    static constexpr size_t guardBytes = 512;
    bool lower;
    bool unit;
    bool overflow;
    bool inPlace;
};

static void BuildShallowTransposeRecoveryInput(const ShallowTransposeRecoveryCase& input,
    CsrMatrix& matrix, std::vector<float>& rhs, std::vector<float>& expected)
{
    const int32_t producer = input.lower ? input.rows - 1 : 0;
    const int32_t terminal = input.lower ? 0 : input.rows - 1;
    const float maximum = std::numeric_limits<float>::max();
    matrix = MakeShallowTransposeMatrix(1, false, input.lower, input.rows);
    if (input.unit) {
        // Unit diagonal dispatch must ignore stored diagonal values.
        for (int32_t row = 0; row < input.rows; ++row) {
            const auto diagonal = matrix.rowOffsets[row] + (input.lower && row == producer ? 1 : 0);
            matrix.values[diagonal] = 7.0f;
        }
    }
    if (input.overflow && !input.unit) {
        const auto diagonal = matrix.rowOffsets[producer] + (input.lower ? 1 : 0);
        matrix.values[diagonal] = 0.5f;
    }
    const float alpha = input.overflow && input.unit ? 2.0f : 1.0f;
    rhs.assign(input.rows, 1.0f);
    expected.assign(input.rows, alpha);
    rhs[producer] = input.overflow ? maximum : 1.0f;
    rhs[terminal] = input.overflow ? maximum * (input.unit ? 0.25f : 0.5f) : 1.0f;
    expected[producer] = input.overflow ? std::numeric_limits<float>::infinity() : 1.0f;
    expected[terminal] = input.overflow ? 0.0f : 0.75f;
}

struct ShallowTransposeRecoveryState {
    SpSVNpuConfig cfg;
    float alpha = 1.0f;
    std::vector<float> rhs;
    std::vector<float> expected;
    SpSVDeviceSetup setup;
    DeviceBuffer dX;
    DeviceBuffer dY;
    DeviceBuffer guardedWorkspace;
    DnVecManager vecX;
    DnVecManager vecY;
    SpSVDescrManager descr;
    size_t workspaceBytes = 0;
    uint8_t* workspace = nullptr;
    const uint8_t* planAddress = nullptr;
};

static void PrepareShallowTransposeRecovery(const ShallowTransposeRecoveryCase& input,
    ShallowTransposeRecoveryState& state)
{
    CsrMatrix matrix;
    BuildShallowTransposeRecoveryInput(input, matrix, state.rhs, state.expected);
    state.cfg.lower = input.lower;
    state.cfg.unitDiag = input.unit;
    state.cfg.opA = ACL_SPARSE_OP_TRANSPOSE;
    state.alpha = input.overflow && input.unit ? 2.0f : 1.0f;
    state.setup = SetupMatrixDescriptor(matrix, state.cfg);
    const aclsparseFillMode_t fill = input.lower ? ACL_SPARSE_FILL_MODE_LOWER : ACL_SPARSE_FILL_MODE_UPPER;
    const aclsparseDiagType_t diag = input.unit ? ACL_SPARSE_DIAG_TYPE_UNIT : ACL_SPARSE_DIAG_TYPE_NON_UNIT;
    state.setup.matA.setAttribute(ACL_SPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill));
    state.setup.matA.setAttribute(ACL_SPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag));
    state.dX = DeviceBuffer::copyFrom(state.rhs.data(), state.rhs.size() * sizeof(float));
    state.dY = DeviceBuffer::alloc(state.rhs.size() * sizeof(float));
    state.vecX = DnVecManager::createConst(input.rows, state.dX.get(), ACL_FLOAT);
    state.vecY = DnVecManager::create(input.rows, input.inPlace ? state.dX.get() : state.dY.get(), ACL_FLOAT);
}

static void AnalyzeShallowTransposeRecovery(aclsparseHandle_t handle, aclrtStream stream,
    ShallowTransposeRecoveryState& state)
{
    constexpr size_t guardBytes = ShallowTransposeRecoveryCase::guardBytes;
    ASSERT_EQ(aclsparseSpSV_bufferSize(handle, state.cfg.opA, &state.alpha, state.setup.matA.cget(),
        state.vecX.cget(), state.vecY.get(), ACL_FLOAT, ACL_SPARSE_SPSV_ALG_DEFAULT, state.descr.get(),
        &state.workspaceBytes), ACL_SPARSE_STATUS_SUCCESS);
    state.guardedWorkspace = DeviceBuffer::alloc(state.workspaceBytes + 2 * guardBytes);
    state.workspace = static_cast<uint8_t*>(state.guardedWorkspace.get()) + guardBytes;
    ASSERT_EQ(aclrtMemset(state.guardedWorkspace.get(), state.guardedWorkspace.size(), 0xa5,
        state.guardedWorkspace.size()), ACL_SUCCESS);
    ASSERT_EQ(aclsparseSpSV_analysis(handle, state.cfg.opA, &state.alpha, state.setup.matA.cget(),
        state.vecX.cget(), state.vecY.get(), ACL_FLOAT, ACL_SPARSE_SPSV_ALG_DEFAULT,
        state.descr.get(), state.workspace), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    SpsvTilingData tiling{};
    ASSERT_EQ(aclrtMemcpy(&tiling, sizeof(tiling), state.workspace, sizeof(tiling),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(tiling.numLevels, 2);
    ASSERT_EQ(tiling.transposeProducers, 1);
    // Only runtime results are written into the device tiling header.
    // The host-appended plan and membership array occupy the workspace tail.
    constexpr size_t alignment = kSpsvTransposePlanUnitBytes;
    constexpr size_t planBytes = ((sizeof(SpsvTransposePlan) + ShallowTransposeRecoveryCase::rows +
        alignment - 1) / alignment) * alignment;
    ASSERT_GE(state.workspaceBytes, planBytes);
    state.planAddress = state.workspace + state.workspaceBytes - planBytes;
}

static void CheckShallowTransposeRecoveryGuards(ShallowTransposeRecoveryState& state)
{
    constexpr size_t guardBytes = ShallowTransposeRecoveryCase::guardBytes;
    const std::vector<uint8_t> expectedGuard(guardBytes, 0xa5);
    std::vector<uint8_t> prefix(guardBytes), suffix(guardBytes);
    ASSERT_EQ(aclrtMemcpy(prefix.data(), guardBytes, state.guardedWorkspace.get(), guardBytes,
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(suffix.data(), guardBytes, state.workspace + state.workspaceBytes, guardBytes,
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(prefix, expectedGuard);
    EXPECT_EQ(suffix, expectedGuard);
}

static void CheckShallowTransposeRecoveryPlan(const ShallowTransposeRecoveryCase& input,
    ShallowTransposeRecoveryState& state)
{
    ASSERT_EQ(state.descr.get()->cachedTransposeProducers, 1);
    SpsvTransposePlan plan{};
    ASSERT_EQ(aclrtMemcpy(&plan, sizeof(plan), state.planAddress, sizeof(plan),
        ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(plan.rejected != 0, input.overflow);
}

static void RepeatShallowTransposeRecovery(aclsparseHandle_t handle, aclrtStream stream,
    const ShallowTransposeRecoveryCase& input, ShallowTransposeRecoveryState& state)
{
    // Exercise the normal snapshot-to-launch path twice, then force the
    // generic dispatch for a comparison on the same analyzed matrix.
    std::vector<float> fast(input.rows), actual(input.rows);
    for (int32_t repeat = 0; repeat < 3; ++repeat) {
        SCOPED_TRACE(repeat);
        const size_t bytes = state.rhs.size() * sizeof(float);
        ASSERT_EQ(aclrtMemcpy(state.dX.get(), bytes, state.rhs.data(), bytes,
            ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        if (!input.inPlace) {
            ASSERT_EQ(aclrtMemset(state.dY.get(), bytes, 0xff, bytes), ACL_SUCCESS);
        }
        const bool generic = repeat == 2;
        if (generic) {
            ASSERT_FALSE(state.descr.get()->analysisSnapshotCurrent);
            state.descr.get()->cachedTransposeProducers = 0;
        }
        RunSolve(handle, stream, state.cfg, state.alpha, state.setup.matA, state.vecX, state.vecY,
            state.descr, input.inPlace ? state.dX : state.dY, actual);
        EXPECT_EQ(actual, state.expected);
        ASSERT_NO_FATAL_FAILURE(CheckShallowTransposeRecoveryGuards(state));
        if (repeat == 0) {
            fast = actual;
        } else {
            EXPECT_EQ(actual, fast);
        }
        if (!generic) {
            ASSERT_NO_FATAL_FAILURE(CheckShallowTransposeRecoveryPlan(input, state));
        }
    }
}

static void RunShallowTransposeRecoveryCase(aclsparseHandle_t handle, aclrtStream stream,
    const ShallowTransposeRecoveryCase& input)
{
    SCOPED_TRACE(::testing::Message() << "lower=" << input.lower << " unit=" << input.unit
        << " overflow=" << input.overflow << " inPlace=" << input.inPlace);
    ShallowTransposeRecoveryState state;
    PrepareShallowTransposeRecovery(input, state);
    ASSERT_NO_FATAL_FAILURE(AnalyzeShallowTransposeRecovery(handle, stream, state));
    ASSERT_NO_FATAL_FAILURE(RepeatShallowTransposeRecovery(handle, stream, input, state));
}

static void RunShallowTransposeRecoveryDirection(aclsparseHandle_t handle, aclrtStream stream,
    bool lower, bool unit)
{
    for (const bool overflow : {false, true}) {
        for (const bool inPlace : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(RunShallowTransposeRecoveryCase(
                handle, stream, {lower, unit, overflow, inPlace}));
        }
    }
}

TEST_F(SpSVExceptionTest, ReviewShallowTransposeInPlaceAndRecovery)
{
    for (const bool lower : {false, true}) {
        for (const bool unit : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(RunShallowTransposeRecoveryDirection(
                spHandle_->get(), env_->stream(), lower, unit));
        }
    }
}

TEST_F(SpSVExceptionTest, ReviewInPlaceDescriptorReuse) {
    // Cover chain, grouped and cross-block schedules. The widest case stays
    // above the single-block threshold and rotates predecessor ownership.
    for (const int32_t width : {1, 32, 256, 1024}) {
        const int32_t m = 5 * width;
        CsrMatrix a;
        a.rows = a.cols = m;
        a.rowOffsets.push_back(0);
        std::vector<float> x(m), expected(m), currentX(m);
        BuildDescriptorReuseMatrix(a, x, expected, width, m);
        a.nnz = static_cast<int64_t>(a.values.size());
        for (bool inplace : {false, true}) {
            SpSVNpuConfig cfg;
            auto setup = SetupMatrixDescriptor(a, cfg);
            auto dX = DeviceBuffer::copyFrom(x.data(), m * sizeof(float));
            auto dY = DeviceBuffer::alloc(m * sizeof(float));
            auto vecX = DnVecManager::createConst(m, dX.get(), ACL_FLOAT);
            auto vecY = DnVecManager::create(m, inplace ? dX.get() : dY.get(), ACL_FLOAT);
            SpSVDescrManager descr;
            float alpha = 1.0f;
            auto workspace = RunAnalysisT(spHandle_->get(), cfg, alpha, setup.matA,
                                          vecX, vecY, descr, ACL_FLOAT);
            // Keep analysis/descriptors alive, but change the RHS every call.
            // This also detects cached input or solution words from a prior solve.
            for (int repeat = 0; repeat < 100; ++repeat) {
                const float factor = (repeat % 2 == 0) ? 1.0f : -2.0f;
                std::transform(x.begin(), x.end(), currentX.begin(),
                    [factor](float value) { return factor * value; });
                ASSERT_EQ(aclrtMemcpy(dX.get(), m * sizeof(float), currentX.data(),
                                      m * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
                std::vector<float> y(m);
                RunSolveT(spHandle_->get(), env_->stream(), cfg, alpha, setup.matA,
                          vecX, vecY, descr, inplace ? dX : dY, y, ACL_FLOAT);
                for (int32_t row = 0; row < m; ++row) {
                    int32_t previous = row >= width
                        ? (row / width - 1) * width + (row + 127) % width : -1;
                    ASSERT_EQ(y[row], factor * expected[row])
                        << width << ":" << inplace << ":" << repeat << ":" << row
                        << " x=" << currentX[row] << " prev=" << previous
                        << " prevExpected=" << (previous >= 0 ? expected[previous] : 0.0f)
                        << " prevActual=" << (previous >= 0 ? y[previous] : 0.0f);
                }
            }
        }
    }
}

TEST_F(SpSVExceptionTest, L2_destroy_null) {
    // null 幂等契约：spsv_host.cpp destroyDescr 对 nullptr 无操作返回 SUCCESS，
    // 算子 README 约束说明同款口径；此前断言为恒真式（== SUCCESS || != SUCCESS
    // 恒成立），对任意返回值均通过，未起到回归防护作用，收紧为精确断言。
    auto ret = aclsparseSpSV_destroyDescr(nullptr);
    EXPECT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, L2_solve_before_analysis) {
    auto s = BasicSetup::Make(spHandle_->get());
    auto ret = aclsparseSpSV_solve(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &s.alpha, s.matA.cget(),
        s.vecX.cget(), s.vecY.get(), ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get());
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, L2_invalid_opA) {
    auto s = BasicSetup::Make(spHandle_->get());
    size_t bufSize = 0;
    auto ret = aclsparseSpSV_bufferSize(
        spHandle_->get(), static_cast<aclsparseOperation_t>(999), &s.alpha, s.matA.cget(),
        s.vecX.cget(), s.vecY.get(), ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get(), &bufSize);
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, WB_null_vecX_solve) {
    auto s = BasicSetup::Make(spHandle_->get());
    auto ret = RunSpSVPipeline(spHandle_->get(), s);
    ASSERT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);
    ret = aclsparseSpSV_solve(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &s.alpha, s.matA.cget(),
        nullptr, s.vecY.get(), ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get());
    EXPECT_EQ(ret, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(SpSVExceptionTest, WB_null_vecY_solve) {
    auto s = BasicSetup::Make(spHandle_->get());
    auto ret = RunSpSVPipeline(spHandle_->get(), s);
    ASSERT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);
    ret = aclsparseSpSV_solve(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &s.alpha, s.matA.cget(),
        s.vecX.cget(), nullptr, ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get());
    EXPECT_EQ(ret, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(SpSVExceptionTest, WB_null_externalBuffer_analysis) {
    auto s = BasicSetup::Make(spHandle_->get());
    auto ret = aclsparseSpSV_analysis(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &s.alpha, s.matA.cget(),
        s.vecX.cget(), s.vecY.get(), ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get(), nullptr);
    EXPECT_EQ(ret, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(SpSVExceptionTest, RejectedReanalysisPreservesPriorAnalysis) {
    auto handle = spHandle_->get();
    auto s = BasicSetup::Make(handle);
    SpSVNpuConfig cfg;
    auto workspace = RunAnalysis(handle, cfg, s.alpha, s.matA, s.vecX, s.vecY, s.spsvDescr);
    std::vector<float> expected(4), actual(4);
    RunSolve(handle, env_->stream(), cfg, s.alpha, s.matA, s.vecX, s.vecY, s.spsvDescr, s.dY, expected);

    ASSERT_EQ(aclsparseSpSV_analysis(handle, ACL_SPARSE_OP_TRANSPOSE, &s.alpha, s.matA.cget(),
        s.vecX.cget(), s.vecY.get(), ACL_FLOAT, ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get(), nullptr),
        ACL_SPARSE_STATUS_INVALID_VALUE);

    RunSolve(handle, env_->stream(), cfg, s.alpha, s.matA, s.vecX, s.vecY, s.spsvDescr, s.dY, actual);
    EXPECT_EQ(actual, expected);
}

TEST_F(SpSVExceptionTest, WB_non_square_matrix) {
    int64_t rows = 4, cols = 8;
    auto csr = makeSparseCsr(rows, cols, 0.5, 42);
    auto dRowOff = DeviceBuffer::copyFrom(csr.rowOffsets.data(),
                                           csr.rowOffsets.size() * sizeof(int32_t));
    auto dColIdx = DeviceBuffer::copyFrom(csr.colIndices.data(),
                                           csr.colIndices.size() * sizeof(int32_t));
    auto dVals = DeviceBuffer::copyFrom(csr.values.data(),
                                         csr.values.size() * sizeof(float));
    auto matA = SpMatManager::createCsr(rows, cols, csr.nnz,
        dRowOff.get(), dColIdx.get(), dVals.get());
    std::vector<float> x(rows, 1.0f), y(rows, 0.0f);
    auto dX = DeviceBuffer::copyFrom(x.data(), x.size() * sizeof(float));
    auto dY = DeviceBuffer::copyFrom(y.data(), y.size() * sizeof(float));
    auto vecX = DnVecManager::createConst(rows, dX.get(), ACL_FLOAT);
    auto vecY = DnVecManager::create(rows, dY.get(), ACL_FLOAT);
    SpSVDescrManager spsvDescr;
    float alpha = 1.0f;
    size_t bufSize = 0;
    auto ret = aclsparseSpSV_bufferSize(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &alpha, matA.cget(),
        vecX.cget(), vecY.get(), ACL_FLOAT,
        ACL_SPARSE_SPSV_ALG_DEFAULT, spsvDescr.get(), &bufSize);
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, WB_unsupported_computeType) {
    auto s = BasicSetup::Make(spHandle_->get());
    size_t bufSize = 0;
    auto ret = aclsparseSpSV_bufferSize(
        spHandle_->get(), ACL_SPARSE_OP_NON_TRANSPOSE, &s.alpha, s.matA.cget(),
        s.vecX.cget(), s.vecY.get(), ACL_FLOAT16,
        ACL_SPARSE_SPSV_ALG_DEFAULT, s.spsvDescr.get(), &bufSize);
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, WB_update_before_analysis) {
    auto s = BasicSetup::Make(spHandle_->get());
    std::vector<float> newVals(4, 1.0f);
    auto dNewVals = DeviceBuffer::copyFrom(newVals.data(), newVals.size() * sizeof(float));
    auto ret = aclsparseSpSV_updateMatrix(
        spHandle_->get(), s.spsvDescr.get(), dNewVals.get(),
        ACL_SPARSE_SPSV_UPDATE_GENERAL);
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(SpSVExceptionTest, WB_unsupported_updatePart) {
    auto s = BasicSetup::Make(spHandle_->get());
    auto ret = RunSpSVPipeline(spHandle_->get(), s);
    ASSERT_EQ(ret, ACL_SPARSE_STATUS_SUCCESS);
    std::vector<float> newVals(4, 1.0f);
    auto dNewVals = DeviceBuffer::copyFrom(newVals.data(), newVals.size() * sizeof(float));
    ret = aclsparseSpSV_updateMatrix(
        spHandle_->get(), s.spsvDescr.get(), dNewVals.get(),
        static_cast<aclsparseSpSVUpdate_t>(999));
    EXPECT_NE(ret, ACL_SPARSE_STATUS_SUCCESS);
}

}


#endif // SPSV_DESCRIPTOR_REUSE_TESTS_H_
