# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# aclsparseScsrgeam2 GTest tests
ops_sparse_add_gtest_tests(csrgeam2 ${OPS_SPARSE} WARN_ON_MISSING_SRC EIGEN)

if(TARGET csrgeam2_test AND "arch35" IN_LIST SOC_ARCH_DIRS)
    target_sources(csrgeam2_test PRIVATE arch35/ccsrgeam2_test.cpp arch35/ccsrgeam2_short_row_test.cpp)
endif()
