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
#ifndef TEST_SPMV_OP_REVIEW_TESTS_H_
#define TEST_SPMV_OP_REVIEW_TESTS_H_
#include "spmv_op_contract_session.h"
#include "spmv_op_acl_fixture.h"

namespace sparse_test {
class SpMVOpReview : public SpmvOpAclTest {};
inline void SpmvReviewCheckCreateRejected(HandleManager& handle, SpmvContractSession& s,
    aclsparseSpMVOpAlg_t alg, aclsparseStatus_t expected)
{
    size_t bytes = 0;
    EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, s.Mat(),
        s.X().cget(), s.Y().cget(), s.Z().get(), ACL_FLOAT, alg, &bytes), expected);
    auto workspace = DeviceBuffer::alloc(65536);
    aclsparseSpMVOpDescr_t descr = nullptr;
    EXPECT_EQ(aclsparseSpMVOp_createDescr(handle.get(), &descr, ACL_SPARSE_OP_NON_TRANSPOSE, s.Mat(),
        s.X().cget(), s.Y().cget(), s.Z().get(), ACL_FLOAT, alg, workspace.get()), expected);
    EXPECT_EQ(descr, nullptr);
    if (descr != nullptr) aclsparseSpMVOp_destroyDescr(descr);
}
inline void SpmvReviewCsrStrides(HandleManager& handle, aclrtStream stream, SpmvContractParam p)
{
    SpmvContractSession s(handle, stream, p, SpmvContractMatrix("skew"));
    const auto expected = s.Run();
    for (int part = 0; part < 3; ++part) {
        ASSERT_EQ(aclsparseCsrSetStrides(s.Mat(), part == 0 ? 2 : 1,
            part == 1 ? 2 : 1, part == 2 ? 2 : 1), ACL_SPARSE_STATUS_SUCCESS);
        SpmvReviewCheckCreateRejected(handle, s, p.alg, ACL_SPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(aclsparseCsrSetStrides(s.Mat(), 1, 1, 1), ACL_SPARSE_STATUS_SUCCESS);
    }
    EXPECT_EQ(s.Run(), expected);
}
inline void SpmvReviewVectorStrides(HandleManager& handle, aclrtStream stream, SpmvContractParam p)
{
    SpmvContractSession s(handle, stream, p, SpmvContractMatrix("skew"));
    const auto expected = s.Run();
    for (auto vec : {s.X().get(), s.Y().get(), s.Z().get()}) {
        ASSERT_EQ(aclsparseDnVecSetStride(vec, 2), ACL_SPARSE_STATUS_SUCCESS);
        SpmvReviewCheckCreateRejected(handle, s, p.alg, ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), s.Plan(), s.AlphaPtr(), s.BetaPtr(),
            s.X().cget(), s.Y().cget(), s.Z().get()), ACL_SPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(aclsparseDnVecSetStride(vec, 1), ACL_SPARSE_STATUS_SUCCESS);
    }
    EXPECT_EQ(s.Run(), expected);
}
TEST_F(SpMVOpReview, RejectNonUnitCsrAndVectorStrides)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG_DEFAULT, ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            SpmvContractParam p; p.type = type; p.alg = alg;
            SpmvReviewCsrStrides(handle, env.stream(), p);
            SpmvReviewVectorStrides(handle, env.stream(), p);
        }
    }
}
inline void SpmvReviewRebindAndExecute(HandleManager& handle, aclrtStream stream,
    SpmvContractSession& s, aclsparseSpMatDescr_t mat, void* workspace,
    aclsparseSpMVOpAlg_t alg, const std::vector<uint8_t>& expected)
{
    const auto* src = SpmvOpToMatInner(s.Mat());
    aclsparseSpMVOpDescr_t descr = nullptr;
    ASSERT_EQ(aclsparseCsrSetPointers(mat, src->ptrs, src->idxs, src->values), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclsparseSpMVOp_createDescr(handle.get(), &descr, ACL_SPARSE_OP_NON_TRANSPOSE,
        mat, s.X().cget(), s.Y().cget(), s.Z().get(), ACL_FLOAT, alg, workspace), ACL_SPARSE_STATUS_SUCCESS);
    SpMVOpDescrGuard rebound(descr);
    aclsparseSpMVOpPlan_t plan = nullptr;
    ASSERT_EQ(aclsparseSpMVOp_createPlan(handle.get(), descr, &plan, nullptr, 0), ACL_SPARSE_STATUS_SUCCESS);
    SpMVOpPlanGuard planGuard(plan);
    ASSERT_EQ(aclsparseSpMVOp(handle.get(), plan, s.AlphaPtr(), s.BetaPtr(), s.X().cget(),
        s.Y().cget(), s.Z().get()), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    std::vector<uint8_t> actual(expected.size());
    ASSERT_EQ(aclrtMemcpy(actual.data(), actual.size(), s.ZPtr(), actual.size(), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(actual, expected);
}
inline void SpmvReviewDelayedBinding(HandleManager& handle, aclrtStream stream,
    SpmvContractParam p, int missing)
{
    SpmvContractSession s(handle, stream, p, SpmvContractMatrix("skew"));
    const auto expected = s.Run();
    const auto* src = SpmvOpToMatInner(s.Mat());
    auto mat = SpMatManager::createCsr(src->rows, src->cols, src->nnz,
        missing == 0 ? nullptr : src->ptrs, missing == 1 ? nullptr : src->idxs,
        missing == 2 ? nullptr : src->values, src->ptrType, src->IdxType, src->baseType, src->valueType);
    size_t bytes = 0;
    ASSERT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE, mat.get(),
        nullptr, nullptr, nullptr, ACL_FLOAT, p.alg, &bytes), ACL_SPARSE_STATUS_SUCCESS);
    auto workspace = DeviceBuffer::alloc(bytes ? bytes : 1);
    aclsparseSpMVOpDescr_t descr = nullptr;
    const auto status = aclsparseSpMVOp_createDescr(handle.get(), &descr, ACL_SPARSE_OP_NON_TRANSPOSE,
        mat.get(), s.X().cget(), s.Y().cget(), s.Z().get(), ACL_FLOAT, p.alg, workspace.get());
    if (missing == 0 && p.alg == ACL_SPARSE_SPMVOP_ALG2) {
        EXPECT_EQ(status, ACL_SPARSE_STATUS_INVALID_VALUE);
        EXPECT_EQ(descr, nullptr);
    } else {
        ASSERT_EQ(status, ACL_SPARSE_STATUS_SUCCESS);
        SpMVOpDescrGuard guard(descr);
        aclsparseSpMVOpPlan_t plan = nullptr;
        ASSERT_EQ(aclsparseSpMVOp_createPlan(handle.get(), descr, &plan, nullptr, 0), ACL_SPARSE_STATUS_SUCCESS);
        SpMVOpPlanGuard planGuard(plan);
        EXPECT_EQ(aclsparseSpMVOp(handle.get(), plan, s.AlphaPtr(), s.BetaPtr(), s.X().cget(),
            s.Y().cget(), s.Z().get()), ACL_SPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    }
    SpmvReviewRebindAndExecute(handle, stream, s, mat.get(), workspace.get(), p.alg, expected);
}
TEST_F(SpMVOpReview, ValidateCsrPointersBeforeFirstDeviceRead)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            SpmvContractParam p; p.type = type; p.alg = alg;
            for (int missing = 0; missing < 3; ++missing) SpmvReviewDelayedBinding(handle, env.stream(), p, missing);
        }
    }
}
inline void SpmvReviewWindowCancellation(HandleManager& handle, aclrtStream stream, SpmvContractParam p)
{
    auto csr = SpmvContractMatrix("long_cancel"); csr.cols = 49153;
    const float alpha = p.type == ACL_FLOAT16 ? std::ldexp(1.0f, 30) : 1.0f;
    p.pattern = "window_cancel";
    SpmvContractSession control(handle, stream, p, csr, alpha, 0.0f);
    const auto expected = control.Run(); control.CheckReference(expected);
    p.pattern = "window_cancel_split";
    SpmvContractSession split(handle, stream, p, csr, alpha, 0.0f);
    const auto actual = split.Run(); split.CheckReference(actual);
    EXPECT_EQ(actual, expected) << "Only the X-window placement changed; CSR arithmetic order must not change";
    if (p.type == ACL_FLOAT16) {
        uint16_t residual = 0;
        ASSERT_EQ(memcpy_s(&residual, sizeof(residual), actual.data() + sizeof(uint16_t), sizeof(residual)), EOK);
        EXPECT_EQ(residual, 0x0040);
    }
    for (int repeat = 0; repeat < 3; ++repeat) EXPECT_EQ(split.Run(), actual);
}
TEST_F(SpMVOpReview, PreserveCancellationAcrossXWindows)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (auto rowType : {ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_64I}) {
                SpmvContractParam p; p.type = type; p.alg = alg; p.rowType = rowType;
                p.base = rowType == ACL_SPARSE_INDEX_64I ? 1 : 0; p.device = p.base != 0;
                SpmvReviewWindowCancellation(handle, env.stream(), p);
            }
        }
    }
}
TEST_F(SpMVOpReview, CompareTailsHaveExactStorageResults)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (int count : {127, 128, 129, 191, 192, 193, 2047, 2048, 2049, 4095, 4097}) {
                CsrMatrix csr; csr.rows = 1; csr.cols = count; csr.nnz = count;
                csr.rowOffsets = {0, count}; csr.values.assign(count, 1.0f / 128);
                for (int col = 0; col < count; ++col) csr.colIndices.push_back(col);
                SpmvContractParam p; p.type = type; p.alg = alg; p.pattern = "compare_tail";
                SpmvContractSession s(handle, env.stream(), p, csr, 1.0f, 0.0f);
                const auto actual = s.Run();
                EXPECT_EQ(actual, SpmvPack({count / 128.0f}, type)) << "count=" << count;
                s.CheckReference(actual);
            }
        }
    }
}
TEST_F(SpMVOpReview, WideNativeCacheBoundaries)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            // Adjacent widths straddle the 129 KiB native-X budget; include
            // an odd final DMA tail, unsorted columns and partial CSR tiles.
            for (int width : {66047, 66048, 66049, 131073}) {
                CsrMatrix csr; csr.rows = 3; csr.cols = width; csr.rowOffsets = {0};
                std::vector<float> expected;
                for (int count : {129, 2049, 4097}) {
                    for (int j = 0; j < count; ++j) {
                        csr.colIndices.push_back(j == 0 ? width - 1 : (j * 37) % width);
                        csr.values.push_back(1.0f / 128);
                    }
                    csr.rowOffsets.push_back(static_cast<int32_t>(csr.values.size()));
                    expected.push_back(count / 128.0f);
                }
                csr.nnz = static_cast<int64_t>(csr.values.size());
                SpmvContractParam p; p.type = type; p.alg = alg; p.pattern = "compare_tail";
                p.base = width % 2; p.device = p.base != 0;
                p.rowType = p.base ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I;
                SpmvContractSession session(handle, env.stream(), p, csr, 1.0f, 0.0f);
                const auto first = session.Run();
                EXPECT_EQ(first, SpmvPack(expected, type)) << "width=" << width;
                session.CheckReference(first);
                for (int repeat = 0; repeat < 3; ++repeat) EXPECT_EQ(session.Run(), first);
            }
        }
    }
}
TEST_F(SpMVOpReview, WideFp32ProductGuardEquivalence)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
        CsrMatrix csr; csr.rows = 6; csr.cols = 256; csr.rowOffsets = {0};
        const int powers[] = {59, 60, 61, 120, 127};
        for (int row = 0; row < 6; ++row) {
            for (int j = 0; j < 129; ++j) {
                float value = std::ldexp(1.0f, -149);
                if (row < 5) value = j == 128 || j % 4 == 3 ? 0.0f :
                    (j % 4 == 1 ? 1.0f : std::ldexp(j % 4 == 0 ? 1.0f : -1.0f, powers[row]));
                csr.colIndices.push_back((j * 37 + row * 17) % 256);
                csr.values.push_back(value);
            }
            csr.rowOffsets.push_back(static_cast<int32_t>(csr.values.size()));
        }
        csr.nnz = static_cast<int64_t>(csr.values.size());
        SpmvContractParam p; p.type = ACL_FLOAT; p.alg = alg; p.pattern = "compare_tail";
        p.rowType = ACL_SPARSE_INDEX_64I; p.base = 1; p.device = true;
        SpmvContractSession narrow(handle, env.stream(), p, csr, 1.0f, 0.0f);
        const auto control = narrow.Run(); narrow.CheckReference(control);
        csr.cols = 66049;
        SpmvContractSession wide(handle, env.stream(), p, csr, 1.0f, 0.0f);
        const auto actual = wide.Run(); wide.CheckReference(actual);
        EXPECT_EQ(actual, control) << "Guard hoisting must preserve the scalar arithmetic";
        const auto values = SpmvUnpack(actual, ACL_FLOAT);
        for (int row = 0; row < 5; ++row) EXPECT_EQ(values[row], 32.0f);
        for (int repeat = 0; repeat < 3; ++repeat) EXPECT_EQ(wide.Run(), actual);
    }
}
} // namespace sparse_test
#endif
