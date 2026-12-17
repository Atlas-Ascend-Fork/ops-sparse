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
 * \file scatter_reduce_kernel.h
 * \brief aclSparseScatterReduce_{amax,amin} kernel_do 签名声明（Host / Kernel 共用）。
 */

#pragma once

#include <cstdint>
#include "scatter_reduce_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

extern "C" {

void scatter_reduce_copy_kernel_do(GM_ADDR selfPtr, GM_ADDR outPtr, const ScatterReduceTilingData& tiling,
                                   void* stream);

void scatter_reduce_reset_hit_kernel_do(GM_ADDR idxPtr, GM_ADDR outPtr, const ScatterReduceTilingData& tiling,
                                        void* stream);

void scatter_reduce_fwd_kernel_do(GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr,
                                  const ScatterReduceTilingData& tiling, void* stream);

void scatter_reduce_bwd_ub_kernel_do(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                     GM_ADDR outPtr, GM_ADDR gradSelfPtr, GM_ADDR gradSrcPtr,
                                     const ScatterReduceBwdTilingData& tiling, void* stream);

void scatter_reduce_bwd_gm_init_kernel_do(GM_ADDR selfPtr, GM_ADDR outPtr, GM_ADDR countPtr, GM_ADDR hitPtr,
                                          const ScatterReduceBwdTilingData& tiling, void* stream);

void scatter_reduce_bwd_gm_accum_kernel_do(GM_ADDR idxPtr, GM_ADDR srcPtr, GM_ADDR outPtr, GM_ADDR countPtr,
                                           GM_ADDR hitPtr, const ScatterReduceBwdTilingData& tiling, void* stream);

void scatter_reduce_bwd_gm_write_kernel_do(GM_ADDR gradOutPtr, GM_ADDR selfPtr, GM_ADDR idxPtr, GM_ADDR srcPtr,
                                           GM_ADDR outPtr, GM_ADDR countPtr, GM_ADDR hitPtr, GM_ADDR gradSelfPtr,
                                           GM_ADDR gradSrcPtr, const ScatterReduceBwdTilingData& tiling, void* stream);

} // extern "C"
