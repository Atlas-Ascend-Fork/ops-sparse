/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEST_FRAME_ACL_TEST_FIXTURE_H_
#define TEST_FRAME_ACL_TEST_FIXTURE_H_

#include <gtest/gtest.h>
#include <memory>
#include "sparse_test.h"

namespace sparse_test {
// Each suite type owns its environment independently.
template<typename Suite>
class AclTestFixture : public ::testing::Test {
public:
#ifndef GTEST_REMOVE_LEGACY_TEST_CASEAPI_
    static void TearDownTestCase() { env_.reset(); }
#else
    static void TearDownTestSuite() { env_.reset(); }
#endif

protected:
    static AclEnvScope& Env()
    {
        if (!env_) env_ = std::make_unique<AclEnvScope>();
        return *env_;
    }

    void TearDown() override
    {
        if (env_) {
            const aclError status = aclrtSynchronizeStream(env_->stream());
            EXPECT_EQ(status, ACL_SUCCESS);
            if (status != ACL_SUCCESS) env_.reset();
        }
    }

private:
    inline static std::unique_ptr<AclEnvScope> env_;
};
} // namespace sparse_test
#endif
