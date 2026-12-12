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
 * \file cgtsv_interleaved_batch_kernel.h
 * \brief aclsparseCgtsvInterleavedBatch kernel_do 声明（Host / Kernel 共用）及 TilingData。
 */

#ifndef CGTSV_INTERLEAVED_BATCH_KERNEL_H_
#define CGTSV_INTERLEAVED_BATCH_KERNEL_H_

#include <cstdint>

#include "cgtsv_interleaved_batch_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

// SIMT block width upper bound shared by the host launcher and the VF launch hint.
// Must equal cgtsv_interleaved_batch::kMaxThreadsPerBlock (checked in the host): the VF stack budget
// shrinks with the block width.
static constexpr uint32_t kCgtsvInterleavedBatchMaxThreads = 256u;

void cgtsv_interleaved_batch_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x, GM_ADDR workspace,
    const CgtsvInterleavedBatchTilingData &tiling, void *stream);

// UB-resident path (tiling.resident == 1): no workspace is touched.
static constexpr uint32_t kCgtsvInterleavedBatchUbMaxThreads = 64u;

void cgtsv_interleaved_batch_ub_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x,
    const CgtsvInterleavedBatchTilingData &tiling, void *stream);

#endif // CGTSV_INTERLEAVED_BATCH_KERNEL_H_
