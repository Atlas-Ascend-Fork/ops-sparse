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

#ifndef GEBSR2GEBSC_KERNEL_H_
#define GEBSR2GEBSC_KERNEL_H_

#include "gebsr2gebsc_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

extern "C" void gebsr2gebsc_empty_kernel_do(
    GM_ADDR bscColPtr, int32_t nb, int32_t idxBase, uint32_t numBlocks, void *stream);

extern "C" void gebsr2gebsc_fused_kernel_do(
    GM_ADDR bsrRowPtrA, GM_ADDR bsrColIndA, GM_ADDR bsrValA, GM_ADDR bscColPtr,
    GM_ADDR bscRowInd, GM_ADDR bscVal, GM_ADDR workspace,
    const Gebsr2GebscFusedTilingData &tiling, uint32_t numBlocks, void *stream);

#endif  // GEBSR2GEBSC_KERNEL_H_
