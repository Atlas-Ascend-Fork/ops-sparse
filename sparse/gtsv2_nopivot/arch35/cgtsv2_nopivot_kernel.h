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

/*!
 * \file cgtsv2_nopivot_kernel.h
 * \brief aclsparseCgtsv2_nopivot kernel launch interface (arch35 / Ascend 950).
 */

#ifndef CGTSV2_NOPIVOT_KERNEL_H_
#define CGTSV2_NOPIVOT_KERNEL_H_

#include <cstdint>

#include "cann_ops_sparse.h"
#include "cgtsv2_nopivot_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

aclsparseStatus_t cgtsv2_nopivot_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    GM_ADDR workspace,
    const Cgtsv2NopivotTilingData &tiling,
    void *stream);

#endif  // CGTSV2_NOPIVOT_KERNEL_H_
