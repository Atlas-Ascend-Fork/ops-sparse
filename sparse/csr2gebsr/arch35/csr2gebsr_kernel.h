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

#ifndef CSR2GEBSR_KERNEL_H_
#define CSR2GEBSR_KERNEL_H_

#include "csr2gebsr_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

extern "C" void csr2gebsr_nnz_fused_kernel_do(
    GM_ADDR csrRowPtrA, GM_ADDR csrColIndA, GM_ADDR bsrRowPtrC, GM_ADDR nnzbDev,
    GM_ADDR workspace, const Csr2gebsrNnzTilingData &tiling, uint32_t numBlocks, void *stream);

extern "C" void csr2gebsr_convert_fast_kernel_do(
    GM_ADDR csrValA, GM_ADDR csrRowPtrA, GM_ADDR csrColIndA, GM_ADDR bsrRowPtrC,
    GM_ADDR bsrColIndC, GM_ADDR bsrValC, GM_ADDR workspace,
    const Csr2gebsrConvertTilingData &tiling, uint32_t numBlocks, void *stream);

#endif  // CSR2GEBSR_KERNEL_H_
