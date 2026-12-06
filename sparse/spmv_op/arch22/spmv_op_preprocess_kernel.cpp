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

/**
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text.
 */
#include <cstdint>
#include "kernel_operator.h"
#include "../spmv_op_kernel.h"

namespace {
// Keep the existing workspace and identity row-map metadata. Partition the
// strictly increasing prefix nnz_before_row + row_count into contiguous ranges.
template <typename RowT>
class SpmvOpPreprocess {
public:
    __aicore__ inline void Run(GM_ADDR rows, GM_ADDR order, GM_ADDR temp, GM_ADDR bins,
        int32_t m, uint32_t blocks)
    {
        rows_.SetGlobalBuffer((__gm__ RowT *)rows);
        order_.SetGlobalBuffer((__gm__ int32_t *)order);
        (void)temp; // Existing temporary/scratch workspace remains reserved.
        bins_.SetGlobalBuffer((__gm__ int32_t *)bins);
        for (int32_t i = 0; i < m; ++i) { order_.SetValue(i, i); }
        rowBase_ = m == 0 ? 0 : static_cast<uint64_t>(rows_.GetValue(0));
        const uint32_t active = static_cast<uint32_t>(m) < blocks ? static_cast<uint32_t>(m) : blocks;
        bins_.SetValue(0, 0);
        int32_t first = 0;
        const uint64_t total = m == 0 ? 0 : Prefix(m);
        for (uint32_t bin = 1; bin < active; ++bin) {
            const uint64_t consumed = Prefix(first);
            const uint64_t remaining = total - consumed;
            const uint32_t owners = active - bin + 1;
            const uint64_t target = consumed + remaining / owners + (remaining % owners != 0);
            // Reserve at least one row for each remaining active owner. Rebalance
            // the residual prefix after each boundary so one huge row cannot
            // collapse all subsequent boundaries onto the same position.
            int32_t lo = first + 1;
            int32_t hi = m - static_cast<int32_t>(active - bin);
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo) / 2;
                if (Prefix(mid) < target) { lo = mid + 1; }
                else { hi = mid; }
            }
            first = lo;
            bins_.SetValue(bin, first);
        }
        for (uint32_t bin = active == 0 ? 1 : active; bin <= blocks; ++bin) {
            bins_.SetValue(bin, m);
        }
        // Scalar stores must be visible to the following AIV launch on all cores.
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(order_);
    }
private:
    __aicore__ inline uint64_t Prefix(int32_t row)
    {
        // A valid I64 CSR prefix plus INT32_MAX rows fits uint64_t even when
        // nnz + rows exceeds INT64_MAX. Keep all target arithmetic unsigned.
        return static_cast<uint64_t>(rows_.GetValue(row)) - rowBase_ + static_cast<uint32_t>(row);
    }
    uint64_t rowBase_ = 0;
    AscendC::GlobalTensor<RowT> rows_;
    AscendC::GlobalTensor<int32_t> order_, bins_;
};
} // namespace
extern "C" __global__ __aicore__ void spmv_op_preprocess_kernel(GM_ADDR rows,
    GM_ADDR order, GM_ADDR temp, GM_ADDR scratch, GM_ADDR tmpScratch, GM_ADDR bins,
    int32_t m, uint32_t blocks, int32_t rowType)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)scratch;
    (void)tmpScratch;
    if (rowType == SPMV_OP_IDX_RT_I32) {
        SpmvOpPreprocess<int32_t> op;
        op.Run(rows, order, temp, bins, m, blocks);
    } else {
        SpmvOpPreprocess<int64_t> op;
        op.Run(rows, order, temp, bins, m, blocks);
    }
}
extern "C" void spmv_op_preprocess_kernel_do(GM_ADDR rows, GM_ADDR order, GM_ADDR temp,
    GM_ADDR scratch, GM_ADDR tmpScratch, GM_ADDR bins, int32_t m, uint32_t blocks,
    int32_t rowType, void *stream)
{
    spmv_op_preprocess_kernel<<<1, nullptr, stream>>>(rows, order, temp, scratch,
        tmpScratch, bins, m, blocks, rowType);
}
