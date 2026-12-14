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
#include "simt_api/device_warp_functions.h"
#include "index_conversion_device.h"
#include "index_conversion_layout.h"

namespace {
using namespace index_conversion;

__simt_callee__ __aicore__ inline int32_t LowerBound(__gm__ const int32_t *input, int32_t stride,
    int32_t row, int32_t left, int32_t right)
{
    while (left < right) {
        const int32_t mid = left + (right - left) / 2;
        const bool precedes = input[mid * stride] < row;
        left = precedes ? mid + 1 : left;
        right = precedes ? right : mid;
    }
    return left;
}

__simt_callee__ __aicore__ inline int32_t FindWarpBoundary(__gm__ const int32_t *input, int32_t stride,
    int32_t row, int32_t right)
{
    int32_t left = 0;
    while (right - left >= 32) {
        const int32_t step = (right - left) / 4;
        const int32_t p1 = left + step;
        const int32_t p2 = p1 + step;
        const int32_t p3 = p2 + step;
        // The three independent loads shorten the dependency chain of the
        // initial searches used to establish the warp's COO slice.
        const bool before1 = input[p1 * stride] < row;
        const bool before2 = input[p2 * stride] < row;
        const bool before3 = input[p3 * stride] < row;
        left = before2 ? (before3 ? p3 + 1 : p2 + 1) : (before1 ? p1 + 1 : left);
        right = before2 ? (before3 ? right : p3) : (before1 ? p2 : p1);
    }
    return LowerBound(input, stride, row, left, right);
}

__simt_callee__ __aicore__ inline int32_t SamplePosition(int32_t left, int32_t right, int32_t rank)
{
    const auto size = static_cast<uint32_t>(right - left);
    const auto sample = static_cast<uint32_t>(rank);
    return left + static_cast<int32_t>(((size >> 5) * sample) + (((size & 31u) * sample) >> 5));
}

struct CooSlice {
    int32_t left;
    int32_t right;
};

__simt_callee__ __aicore__ inline CooSlice FindWarpSlice(__gm__ const int32_t *input, int32_t inputStride,
    int32_t begin, int32_t end, int32_t rows, int32_t nnz, int32_t lane)
{
    int32_t left = 0;
    int32_t right = nnz;
    constexpr int32_t minProbeEntries = 1 << 16;
    constexpr int32_t maxProbeEntries = 1 << 24;
    if (inputStride == 1 && nnz >= minProbeEntries && nnz < maxProbeEntries) {
        // Both row boundaries share the same probes. Keep the two
        // outer buckets for the per-row search that follows.
#pragma unroll
        for (int32_t round = 0; round < 2; ++round) {
            const uint32_t size = static_cast<uint32_t>(right - left);
            const uint32_t offset = (size * static_cast<uint32_t>(lane + 1)) >> 5;
            const int32_t probe = offset != 0 ? input[left + static_cast<int32_t>(offset) - 1] : -1;
            const auto first = static_cast<uint32_t>(__builtin_ctz(~asc_ballot(probe < begin) | 0x80000000u));
            const auto last = static_cast<uint32_t>(__builtin_ctz(~asc_ballot(probe < end) | 0x80000000u)) + 1u;
            right = left + static_cast<int32_t>((size * last) >> 5);
            left += static_cast<int32_t>((size * first) >> 5);
        }
        return {left, right};
    }
    int32_t bound = 0;
    if (lane < 2) {
        const int32_t target = lane == 0 ? begin : end;
        bound = target == 0 ? 0 : (target >= rows ? nnz : FindWarpBoundary(input, inputStride, target, nnz));
    }
    return {asc_shfl(bound, 0u), asc_shfl(bound, 1u)};
}

__simt_vf__ __aicore__ __launch_bounds__(kLargeCooThreads) inline void CooToCsrInt32(
    __gm__ const int32_t *input, __gm__ int32_t *output, int32_t rows, int32_t nnz,
    int32_t inputStride, int32_t outputStride, int32_t workPerGroup)
{
    constexpr int32_t warpWidth = 32;
    const int32_t thread = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (rows < kCooWarpSearchRows) {
        const int32_t step = workPerGroup * static_cast<int32_t>(blockDim.x);
        for (int32_t row = thread; row <= rows; row += step) {
            output[row * outputStride] = LowerBound(input, inputStride, row, 0, nnz);
        }
        return;
    }
    // Each warp shares the two bounds of the COO slice for its output rows.
    const int32_t begin = thread / warpWidth * workPerGroup;
    const int32_t end = begin + workPerGroup < rows + 1 ? begin + workPerGroup : rows + 1;
    const int32_t lane = thread % warpWidth;
    const auto slice = FindWarpSlice(input, inputStride, begin, end, rows, nnz, lane);
    const int32_t left = slice.left;
    const int32_t right = slice.right;
    const int32_t samplePosition = SamplePosition(left, right, lane);
    const int32_t sampledRow = samplePosition < nnz ? input[samplePosition * inputStride] : rows;
    const int32_t lastSample = asc_shfl(sampledRow, 31u);
    for (int32_t base = begin; base < end; base += warpWidth) {
        const int32_t row = base + lane;
        // First locate the bucket among indices held in warp registers, then
        // perform the smaller search against GM. All lanes participate in
        // the register exchange, including those past the end of the tile.
        int32_t rank = 0;
#pragma unroll
        for (int32_t distance = 16; distance != 0; distance /= 2) {
            const auto candidate = static_cast<uint32_t>(rank + distance - 1);
            const int32_t value = asc_shfl(sampledRow, candidate);
            rank += value < row ? distance : 0;
        }
        rank += (rank == 31 && lastSample < row) ? 1 : 0;
        if (row < end) {
            const int32_t lower = SamplePosition(left, right, rank == 0 ? 0 : rank - 1);
            const int32_t upper = SamplePosition(left, right, rank);
            output[row * outputStride] = LowerBound(input, inputStride, row, lower, upper);
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kThreads) inline void CooToCsrStrided(
    __gm__ const uint8_t *input, __gm__ uint8_t *output, __gm__ int32_t *status, CooTiling tiling)
{
    const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(tiling.blocks) * blockDim.x;
    if (status != nullptr) {
        for (int64_t position = first; position < tiling.nnz; position += step) {
            const int64_t row = Read(input, position * tiling.rowStride, tiling.wideRows);
            if (row < 0 || row >= tiling.rows ||
                (position > 0 && row < Read(input, (position - 1) * tiling.rowStride, tiling.wideRows))) {
                MarkInvalid(status);
                break;
            }
        }
    }

    // The exclusive offset of row r is the first position whose input is >= r.
    // Each offset has a single writer, including holes and both endpoints.
    for (int64_t row = first; row <= tiling.rows; row += step) {
        int64_t left = 0;
        int64_t right = row == 0 ? 0 : tiling.nnz;
        if (row == tiling.rows && row != 0) {
            left = tiling.nnz;
        }
        while (left < right) {
            const int64_t mid = left + (right - left) / 2;
            if (Read(input, mid * tiling.rowStride, tiling.wideRows) < row) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        Write(output, row * tiling.offsetStride, left, tiling.wideOffsets);
    }
}
}

extern "C" __global__ __aicore__ void coo2csr_strided_kernel(
    GM_ADDR rows, GM_ADDR offsets, GM_ADDR status, index_conversion::CooTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.fastInt32) {
        const uint32_t threads = tiling.rows < index_conversion::kCooWarpSearchRows ?
            index_conversion::kFastCooThreads : index_conversion::kLargeCooThreads;
        asc_vf_call<CooToCsrInt32>(dim3{threads},
            reinterpret_cast<__gm__ const int32_t *>(rows), reinterpret_cast<__gm__ int32_t *>(offsets),
            static_cast<int32_t>(tiling.rows), static_cast<int32_t>(tiling.nnz),
            static_cast<int32_t>(tiling.rowStride), static_cast<int32_t>(tiling.offsetStride), tiling.workPerGroup);
    } else {
        asc_vf_call<CooToCsrStrided>(dim3{index_conversion::kThreads},
            rows, offsets, reinterpret_cast<__gm__ int32_t *>(status), tiling);
    }
}

extern "C" void coo2csr_strided_kernel_do(GM_ADDR rows, GM_ADDR offsets, GM_ADDR status,
    index_conversion::CooTiling tiling, void *stream)
{
    coo2csr_strided_kernel<<<tiling.blocks, 0, stream>>>(rows, offsets, status, tiling);
}
