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

#include <cstddef>
#include "../../../sparse/spmv_op/spmv_op_tiling_data.h"
#include "../spmv_op_tests.h"
#include "spmv_op_preprocess_tests.h"
#include "spmv_op_exceptional_tests.h"

// SIMT device-mode scalar addresses must remain naturally aligned in tiling.
static_assert(offsetof(SpmvOpTilingData, alphaPtr) % alignof(uint64_t) == 0);
static_assert(offsetof(SpmvOpTilingData, betaPtr) % alignof(uint64_t) == 0);
