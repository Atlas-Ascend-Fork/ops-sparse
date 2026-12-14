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

/* CXX(host) TU 下 GM_ADDR 未定义，此处补齐，使 launch 声明可统一使用 GM_ADDR。
 * ASC(kernel) TU 下编译器已定义 GM_ADDR，#ifndef 跳过重定义。 */
#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

// Host 侧启动入口。定义在 axpyi_kernel.cpp，由 axpyi_host.cpp 调用。
// tiling 以 const 引用传递（host 侧不做拷贝），<<<>>> 下发时按值拷入 kernel 参数空间。
//
// alpha：Host 内存中标量的解引用值（cuSPARSE host pointer mode），按值传入 kernel
//        参数空间，device 侧不再回读 alpha 指针。axpyi 主力 dtype 均为实数
//        （fp32/fp16/bf16），故以 float 传递。
void axpyi_kernel_do(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
    const AxpyiTilingData &tiling, float alpha,
    uint32_t blockNum, aclDataType valueType, void *stream);

#endif // AXPYI_KERNEL_H_
