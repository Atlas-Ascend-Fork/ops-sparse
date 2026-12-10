/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEST_SPMV_OP_EXCEPTIONAL_TESTS_H_
#define TEST_SPMV_OP_EXCEPTIONAL_TESTS_H_

#include <cmath>
#include <limits>
#include "../spmv_op_npu_wrapper.h"

namespace sparse_test {
struct SpmvOpExceptionalCase {
    const char *name;
    std::vector<float> values;
    std::vector<float> x;
    float expected;
    float alpha = 1.0f;
    float beta = 0.0f;
    float y = 0.0f;
};

inline std::vector<SpmvOpExceptionalCase> SpmvOpExceptionalCases()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float max = std::numeric_limits<float>::max();
    return {
        {"positive_product_overflow", {1e38f}, {10.0f}, inf},
        {"negative_product_overflow", {-1e38f}, {10.0f}, -inf},
        {"positive_input_infinity", {inf}, {1.0f}, inf},
        {"negative_input_infinity", {-inf}, {1.0f}, -inf},
        {"infinite_x", {2.0f}, {inf}, inf},
        {"negative_infinite_x", {-2.0f}, {inf}, -inf},
        {"nan_value", {nan}, {1.0f}, nan},
        {"nan_x", {1.0f}, {nan}, nan},
        {"zero_times_infinity", {0.0f}, {inf}, nan},
        {"same_infinities", {inf, inf}, {1.0f, 1.0f}, inf},
        {"opposite_infinities", {inf, -inf}, {1.0f, 1.0f}, nan},
        {"positive_sum_overflow", {max, max}, {1.0f, 1.0f}, inf},
        {"negative_sum_overflow", {-max, -max}, {1.0f, 1.0f}, -inf},
        {"overflow_before_cancellation", {max, max, -max}, {1.0f, 1.0f, 1.0f}, inf},
        {"cancellation_before_overflow", {max, -max, max}, {1.0f, 1.0f, 1.0f}, max},
        {"infinity_before_product_overflow", {-inf, 1e38f}, {1.0f, 10.0f}, nan},
        {"product_overflow_before_infinity", {1e38f, -inf}, {10.0f, 1.0f}, nan},
        {"finite_compensated_cancellation", {1e20f, 1.0f, -1e20f}, {1.0f, 1.0f, 1.0f}, 1.0f},
        {"finite_product_sum", {1.5f, -2.0f, 0.25f}, {2.0f, 3.0f, 4.0f}, -2.0f},
        {"finite_alpha_beta", {1.5f, -2.0f, 0.25f}, {2.0f, 3.0f, 4.0f}, 8.0f, 2.0f, 3.0f, 4.0f},
        {"negative_alpha_infinity", {inf}, {1.0f}, -inf, -2.0f}
    };
}

inline float SpmvOpRunExceptionalCase(HandleManager &handle, aclrtStream stream,
    const SpmvOpExceptionalCase &test, aclsparseSpMVOpAlg_t alg,
    aclsparseIndexType_t rowType, const std::string &mode)
{
    CsrMatrix csr;
    csr.rows = 1;
    csr.cols = static_cast<int64_t>(test.x.size());
    csr.nnz = static_cast<int64_t>(test.values.size());
    csr.rowOffsets = {0, static_cast<int32_t>(csr.nnz)};
    for (int32_t col = 0; col < csr.nnz; ++col) csr.colIndices.push_back(col);
    csr.values = test.values;
    return SpMVOpNpuWrapper(handle, stream, csr, test.x, {test.y}, test.alpha, test.beta,
        mode, rowType, alg, 0, test.name).at(0);
}

TEST(SpMVOpExceptional, Fp32NonFiniteAndOverflow)
{
    AclEnvScope env;
    HandleManager handle;
    handle.setStream(env.stream());
    for (auto alg : {ACL_SPARSE_SPMVOP_ALG1, ACL_SPARSE_SPMVOP_ALG2}) {
        for (auto rowType : {ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_64I}) {
            for (const std::string mode : {"HOST", "DEVICE"}) {
                for (const auto &test : SpmvOpExceptionalCases()) {
                    SCOPED_TRACE(::testing::Message() << test.name << " alg=" << alg
                        << " rowType=" << rowType << " mode=" << mode);
                    const float actual = SpmvOpRunExceptionalCase(handle, env.stream(), test, alg, rowType, mode);
                    if (std::isnan(test.expected)) {
                        EXPECT_TRUE(std::isnan(actual));
                    } else if (std::isinf(test.expected)) {
                        EXPECT_TRUE(std::isinf(actual));
                        EXPECT_EQ(std::signbit(actual), std::signbit(test.expected));
                    } else {
                        EXPECT_EQ(actual, test.expected);
                    }
                }
            }
        }
    }
}
} // namespace sparse_test
#endif
