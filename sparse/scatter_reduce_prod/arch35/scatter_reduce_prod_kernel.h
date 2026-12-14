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

#pragma once

#include <cstdint>
#include "scatter_reduce_prod_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

extern "C" {

// Forward kernel launchers
void scatter_reduce_prod_zero_or_copy_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_ub_direct_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_splitk_stage1_do(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_splitk_stage2_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_gm_init_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_gm_scan_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_gm_finalize_do(
    GM_ADDR selfGm, GM_ADDR outGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_block_slice_contigk_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR outGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

// Backward kernel launchers (prefix x suffix, strictly no out/in division)
void scatter_reduce_prod_bwd_zero_or_copy_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_ub_direct_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_splitk_stage1_do(
    GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_splitk_stage2_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_splitk_stage3_do(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_gm_init_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_gm_fwd_scan_do(
    GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_gm_rev_scan_do(
    GM_ADDR gradOutGm, GM_ADDR idxGm, GM_ADDR srcGm, GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_gm_finalize_do(
    GM_ADDR gradOutGm, GM_ADDR gradSelfGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

void scatter_reduce_prod_bwd_block_slice_contigk_do(
    GM_ADDR gradOutGm, GM_ADDR selfGm, GM_ADDR idxGm, GM_ADDR srcGm,
    GM_ADDR gradSelfGm, GM_ADDR gradSrcGm, GM_ADDR wsGm,
    const scatter_reduce_prod::ScatterReduceProdTilingData &tiling, void *stream);

}  // extern "C"
