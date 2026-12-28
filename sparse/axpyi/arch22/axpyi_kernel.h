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

#ifndef AXPYI_KERNEL_H_
#define AXPYI_KERNEL_H_

#include <cstdint>

#include <acl/acl_base.h>

#include "axpyi_tiling_data.h"

// CXX(host) TU 下 GM_ADDR 未定义，此处补齐，使 launch 声明可统一使用 GM_ADDR。
// ASC(kernel) TU 下编译器已定义 GM_ADDR，#ifndef 跳过重定义。
#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

//! \brief Host-side launcher for the axpyi kernel.
//!
//! Defined in axpyi_kernel.cpp, called from axpyi_host.cpp. Tiling is passed by
//! const reference; the <<<>>> launch copies it into kernel parameter space by
//! value. Argument order matches the kernel signature:
//! (xValues, xIndices, y, tiling).
void axpyi_kernel_do(GM_ADDR xValues, GM_ADDR xIndices, GM_ADDR y,
    const AxpyiTilingData &tiling, uint32_t blockNum, void *stream);

#endif // AXPYI_KERNEL_H_
