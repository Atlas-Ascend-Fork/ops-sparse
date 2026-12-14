// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "index_conversion_device.h"
#include "index_conversion_layout.h"

namespace {
using namespace index_conversion;

__simt_callee__ __aicore__ inline int64_t ReadOffset(__gm__ const uint8_t *offsets, int64_t row, CsrTiling tiling)
{
    return Read(offsets, row * tiling.offsetStride, tiling.wideOffsets);
}

__simt_callee__ __aicore__ inline void ValidateOffsets(__gm__ const uint8_t *offsets,
    __gm__ int32_t *status, int64_t first, int64_t step, CsrTiling tiling)
{
    for (int64_t row = first; row <= tiling.rows; row += step) {
        const int64_t offset = ReadOffset(offsets, row, tiling);
        if (offset < 0 || offset > tiling.nnz || (row == 0 && offset != 0) ||
            (row == tiling.rows && offset != tiling.nnz) ||
            (row > 0 && offset < ReadOffset(offsets, row - 1, tiling))) {
            MarkInvalid(status);
            break;
        }
    }
}

__simt_callee__ __aicore__ inline void StoreCoordinate(__gm__ const uint8_t *columns,
    __gm__ uint8_t *outputRows, __gm__ uint8_t *outputColumns, __gm__ int32_t *status,
    int64_t position, int64_t row, CsrTiling tiling)
{
    const int64_t col = Read(columns, position * tiling.columnStride, tiling.wideColumns);
    if (!tiling.wideOutput && (col < INT32_MIN || col > INT32_MAX)) {
        MarkInvalid(status);
    } else {
        const int64_t index = position * tiling.outputStride;
        Write(outputRows, index, row, tiling.wideOutput);
        Write(outputColumns, index, col, tiling.wideOutput);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kThreads) inline void CsrToCooStrided(
    __gm__ const uint8_t *offsets, __gm__ const uint8_t *columns,
    __gm__ uint8_t *outputRows, __gm__ uint8_t *outputColumns, __gm__ int32_t *status, CsrTiling tiling)
{
    const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(tiling.blocks) * blockDim.x;
    if (status != nullptr) {
        ValidateOffsets(offsets, status, first, step, tiling);
    }
    if (tiling.distributeByPosition) {
        // A position owns its output even if the offsets are malformed.
        // This is also the balanced path for a long row or many empty rows.
        for (int64_t position = first; position < tiling.nnz; position += step) {
            int64_t left = 0;
            int64_t right = tiling.rows - 1;
            while (left < right) {
                const int64_t mid = left + (right - left) / 2;
                if (ReadOffset(offsets, mid + 1, tiling) <= position) {
                    left = mid + 1;
                } else {
                    right = mid;
                }
            }
            StoreCoordinate(columns, outputRows, outputColumns, status, position, left, tiling);
        }
    } else {
        for (int64_t row = first; row < tiling.rows; row += step) {
            const int64_t start = ReadOffset(offsets, row, tiling);
            const int64_t end = ReadOffset(offsets, row + 1, tiling);
            if (start < 0 || end > tiling.nnz) {
                continue;
            }
            for (int64_t position = start; position < end; ++position) {
                StoreCoordinate(columns, outputRows, outputColumns, status, position, row, tiling);
            }
        }
    }
}
}

extern "C" __global__ __aicore__ void csr2coo_strided_kernel(GM_ADDR offsets, GM_ADDR columns,
    GM_ADDR outputRows, GM_ADDR outputColumns, GM_ADDR status, index_conversion::CsrTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<CsrToCooStrided>(dim3{index_conversion::kThreads},
        offsets, columns, outputRows, outputColumns, reinterpret_cast<__gm__ int32_t *>(status), tiling);
}

extern "C" void csr2coo_strided_kernel_do(GM_ADDR offsets, GM_ADDR columns, GM_ADDR outputRows,
    GM_ADDR outputColumns, GM_ADDR status, index_conversion::CsrTiling tiling, void *stream)
{
    csr2coo_strided_kernel<<<tiling.blocks, 0, stream>>>(
        offsets, columns, outputRows, outputColumns, status, tiling);
}
