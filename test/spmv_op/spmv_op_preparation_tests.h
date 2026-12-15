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
#ifndef TEST_SPMV_OP_PREPARATION_TESTS_H_
#define TEST_SPMV_OP_PREPARATION_TESTS_H_
#include "spmv_op_contract_session.h"
#include "spmv_op_acl_fixture.h"

namespace sparse_test {
class SpMVOpReview4 : public SpmvOpAclTest {};
inline CsrMatrix SpmvPreparationMatrix()
{
    CsrMatrix c; c.rows = 3; c.cols = 5; c.nnz = 4;
    c.rowOffsets = {0, 2, 2, 4}; c.colIndices = {0, 4, 1, 3};
    c.values = {0.5f, -0.25f, 1.0f, 0.125f}; return c;
}
inline void SpmvPreparationMixedCase(HandleManager& handle, aclrtStream stream,
    SpmvContractSession& s, aclsparseSpMVOpAlg_t alg, aclDataType type, int slot)
{
    auto* original = SpmvOpToVecInner(slot == 0 ? s.X().cget() : slot == 1 ? s.Y().cget() : s.Z().cget());
    auto bad = DnVecManager::create(original->nums, original->values, type);
    auto x = slot == 0 ? bad.cget() : s.X().cget();
    auto y = slot == 1 ? bad.cget() : s.Y().cget();
    auto z = slot == 2 ? bad.get() : s.Z().get();
    size_t bytes = 0xBAD;
    EXPECT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE,
        s.Mat(), x, y, z, ACL_FLOAT, alg, &bytes), ACL_SPARSE_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(bytes, size_t{0xBAD});
    std::vector<uint8_t> canary(1024, 0xA5);
    auto workspace = DeviceBuffer::copyFrom(canary.data(), canary.size());
    aclsparseSpMVOpDescr_t descr = nullptr;
    const auto st = aclsparseSpMVOp_createDescr(handle.get(), &descr,
        ACL_SPARSE_OP_NON_TRANSPOSE, s.Mat(), x, y, z, ACL_FLOAT, alg, workspace.get());
    SpMVOpDescrGuard cleanup(descr);
    EXPECT_EQ(st, ACL_SPARSE_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(descr, nullptr);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    std::vector<uint8_t> actual(canary.size());
    workspace.copyToHost(actual.data(), actual.size());
    EXPECT_EQ(actual, canary) << "rejected preparation must not write ALG2 workspace";
}
inline void SpmvPreparationMixedTypes(HandleManager& handle, aclrtStream stream,
    aclDataType storage, aclsparseSpMVOpAlg_t alg)
{
    SpmvContractParam p; p.type = storage; p.alg = alg;
    SpmvContractSession s(handle, stream, p, SpmvPreparationMatrix());
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        if (type == storage) { continue; }
        for (int slot = 0; slot < 3; ++slot) {
            SpmvPreparationMixedCase(handle, stream, s, alg, type, slot);
        }
    }
}
TEST_F(SpMVOpReview4, PreparationRejectsMixedStorageBeforePreprocess)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG_DEFAULT, ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            SpmvPreparationMixedTypes(handle, env.stream(), type, alg);
        }
    }
}
inline void SpmvPreparationOptionalCase(HandleManager& handle, aclrtStream stream,
    SpmvContractSession& s, aclsparseSpMVOpAlg_t alg, aclDataType type, bool delayed)
{
    auto x = DnVecManager::create(5, delayed ? nullptr : SpmvOpToVecInner(s.X().cget())->values, type);
    auto y = DnVecManager::create(3, delayed ? nullptr : SpmvOpToVecInner(s.Y().cget())->values, type);
    auto z = DnVecManager::create(3, delayed ? nullptr : SpmvOpToVecInner(s.Z().cget())->values, type);
    size_t expected = 0;
    ASSERT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE,
        s.Mat(), nullptr, nullptr, nullptr, ACL_FLOAT, alg, &expected), ACL_SPARSE_STATUS_SUCCESS);
    for (int mask = 0; mask < 8; ++mask) {
        auto xx = mask & 1 ? x.cget() : nullptr;
        auto yy = mask & 2 ? y.cget() : nullptr;
        auto zz = mask & 4 ? z.get() : nullptr;
        size_t bytes = 0;
        ASSERT_EQ(aclsparseSpMVOp_bufferSize(handle.get(), ACL_SPARSE_OP_NON_TRANSPOSE,
            s.Mat(), xx, yy, zz, ACL_FLOAT, alg, &bytes), ACL_SPARSE_STATUS_SUCCESS);
        EXPECT_EQ(bytes, expected);
        auto workspace = DeviceBuffer::alloc(bytes ? bytes : 1);
        aclsparseSpMVOpDescr_t descr = nullptr;
        const auto st = aclsparseSpMVOp_createDescr(handle.get(), &descr,
            ACL_SPARSE_OP_NON_TRANSPOSE, s.Mat(), xx, yy, zz, ACL_FLOAT, alg, workspace.get());
        SpMVOpDescrGuard cleanup(descr);
        ASSERT_EQ(st, ACL_SPARSE_STATUS_SUCCESS); EXPECT_NE(descr, nullptr);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    }
}
inline void SpmvPreparationOptionalTypes(HandleManager& handle, aclrtStream stream,
    aclDataType type, aclsparseSpMVOpAlg_t alg)
{
    SpmvContractParam p; p.type = type; p.alg = alg;
    SpmvContractSession s(handle, stream, p, SpmvPreparationMatrix());
    for (bool delayed : {false, true}) SpmvPreparationOptionalCase(handle, stream, s, alg, type, delayed);
}
TEST_F(SpMVOpReview4, PreparationPreservesOptionalAndDelayedVectors)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG_DEFAULT, ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            SpmvPreparationOptionalTypes(handle, env.stream(), type, alg);
        }
    }
}
} // namespace sparse_test
#endif
