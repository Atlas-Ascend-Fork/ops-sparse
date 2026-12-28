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
 * \file axpyi_kernel.h
 * \brief aclsparseAxpyi kernel_do 签名声明（arch35，Host / Kernel 共用）。
 */

#ifndef AXPYI_KERNEL_H_
#define AXPYI_KERNEL_H_

#include <cstdint>

#include <acl/acl_base.h>

#include "axpyi_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

void axpyi_kernel_do(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling, void *stream);

#endif  // AXPYI_KERNEL_H_
