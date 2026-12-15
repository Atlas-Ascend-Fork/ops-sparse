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

#ifndef TEST_SPMV_OP_LOCALITY_TESTS_H_
#define TEST_SPMV_OP_LOCALITY_TESTS_H_
#include <gtest/gtest.h>
#include "spmv_op_contract_session.h"
#include "spmv_op_acl_fixture.h"
namespace sparse_test {
class SpMVOpReview3 : public SpmvOpAclTest {};
inline CsrMatrix SpmvReviewLocalityMatrix(int width, bool mixed)
{
    CsrMatrix csr; csr.rows = 6; csr.cols = width; csr.rowOffsets = {0};
    for (int count : {0, 63, 129, 2047, 2048, 2049}) {
        for (int j = 0; j < count; ++j) {
            csr.colIndices.push_back(mixed && j % 3 == 0 ? 0 : width - 1 - (j * 37) % 257);
            csr.values.push_back(1.0f / 128);
        }
        csr.rowOffsets.push_back(static_cast<int32_t>(csr.values.size()));
    }
    csr.nnz = static_cast<int64_t>(csr.values.size());
    return csr;
}
inline void SpmvReviewLocalityTails(HandleManager& handle, aclrtStream stream,
    SpmvContractParam p, int width, bool mixed)
{
    auto csr = SpmvReviewLocalityMatrix(width, mixed); p.pattern = "compare_tail";
    SpmvContractSession s(handle, stream, p, csr, 1.0f, 0.0f);
    std::vector<float> expected;
    for (int row = 0; row < csr.rows; ++row) {
        expected.push_back((csr.rowOffsets[row + 1] - csr.rowOffsets[row]) / 128.0f);
    }
    const auto first = s.Run(); s.CheckReference(first);
    EXPECT_EQ(first, SpmvPack(expected, p.type));
    for (int repeat = 0; repeat < 3; ++repeat) EXPECT_EQ(s.Run(), first);
}
inline void SpmvReviewLocalityCancellation(HandleManager& handle, aclrtStream stream, SpmvContractParam p)
{
    auto csr = SpmvContractMatrix("long_cancel"); p.pattern = "window_cancel";
    const float alpha = p.type == ACL_FLOAT16 ? std::ldexp(1.0f, 30) : 1.0f;
    SpmvContractSession narrow(handle, stream, p, csr, alpha, 0.0f);
    const auto expected = narrow.Run(); narrow.CheckReference(expected);
    csr.cols = 131073;
    SpmvContractSession wide(handle, stream, p, csr, alpha, 0.0f);
    const auto actual = wide.Run(); wide.CheckReference(actual); EXPECT_EQ(actual, expected);
    if (p.type == ACL_FLOAT16) {
        uint16_t residual = 0;
        ASSERT_EQ(memcpy_s(&residual, sizeof(residual), actual.data() + sizeof(uint16_t), sizeof(residual)), EOK);
        EXPECT_EQ(residual, 0x0040);
    }
}
TEST_F(SpMVOpReview3, SingleWindowLocalityAndTails)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
            for (int mode : {0, 1}) {
                SpmvContractParam p; p.type = type; p.alg = alg; p.base = mode; p.device = mode != 0;
                p.rowType = mode ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I;
                for (int width : {66049, 131073}) {
                    SpmvReviewLocalityTails(handle, env.stream(), p, width, false);
                    SpmvReviewLocalityTails(handle, env.stream(), p, width, true);
                }
                if (type != ACL_FLOAT) SpmvReviewLocalityCancellation(handle, env.stream(), p);
            }
        }
    }
}
inline CsrMatrix SpmvReviewPartitionMatrix(int width)
{
    // This fixture covers exactly the narrow and multi-window matrix widths.
    if (width != 8191 && width != 131073) {
        ADD_FAILURE() << "unsupported partition fixture width";
        return {};
    }
    CsrMatrix csr; csr.rows = 4097; csr.cols = width; csr.rowOffsets = {0};
    for (int row = 0; row < csr.rows; ++row) {
        const int count = row == 2051 ? 4097 : (row % 7 == 0 ? 0 : row % 9 + 1);
        for (int j = 0; j < count; ++j) {
            const int column = row * 17 + j * 37;
            csr.colIndices.push_back(width == 8191 ? column % 8191 : column % 131073);
            csr.values.push_back(1.0f / 128);
        }
        csr.rowOffsets.push_back(static_cast<int32_t>(csr.values.size()));
    }
    csr.nnz = static_cast<int64_t>(csr.values.size()); return csr;
}
inline void SpmvReviewPartitionCase(HandleManager& handle, aclrtStream stream,
    SpmvContractParam p, int width)
{
    auto csr = SpmvReviewPartitionMatrix(width); p.alg = ACL_SPARSE_SPMVOP_ALG1;
    SpmvContractSession control(handle, stream, p, csr);
    const auto expected = control.Run(); control.CheckReference(expected);
    p.alg = ACL_SPARSE_SPMVOP_ALG2;
    SpmvContractSession binned(handle, stream, p, csr);
    const auto actual = binned.Run(); binned.CheckReference(actual); EXPECT_EQ(actual, expected);
    if (p.type != ACL_FLOAT) binned.CheckMulticoreHalfwords();
    for (int repeat = 0; repeat < 5; ++repeat) EXPECT_EQ(binned.Run(), actual);
    binned.UpdateValues(); binned.CheckReference(binned.Run());
}
TEST_F(SpMVOpReview3, ContiguousRangeOwnershipAndAlias)
{
    auto& env = Env(); HandleManager handle; handle.setStream(env.stream());
    for (auto type : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        for (int mode : {0, 1}) {
            for (bool alias : {false, true}) {
                SpmvContractParam p; p.type = type; p.base = mode; p.device = mode != 0; p.alias = alias;
                p.rowType = mode ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I;
                SpmvReviewPartitionCase(handle, env.stream(), p, 8191);
                SpmvReviewPartitionCase(handle, env.stream(), p, 131073);
            }
        }
    }
}
} // namespace sparse_test
#endif
