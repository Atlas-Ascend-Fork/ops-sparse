# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------

# aclsparseCgtsvInterleavedBatch GTest tests
ops_sparse_add_gtest_tests(cgtsv_interleaved_batch ${OPS_SPARSE})

if(TARGET cgtsv_interleaved_batch_test AND "arch35" IN_LIST SOC_ARCH_DIRS)
    target_sources(cgtsv_interleaved_batch_test PRIVATE
        arch35/cgtsv_interleaved_batch_extreme_test.cpp)
endif()
