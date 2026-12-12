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
 * \file ccsrgeam2_fast_checked_kernel.cpp
 * \brief aclsparseCcsrgeam2 单操作数校验与 UB-staged / w8 / w32 / sub8 快速校验融合 kernel（仅 arch35 可用）。
 */

#include "ccsrgeam2_kernel_common.h"
#include "ccsrgeam2_staged_general.h"
#include "ccsrgeam2_mixed_short.h"

namespace {

constexpr uint32_t kCsrgeam2SingleCheckThreads = 256;
constexpr uint32_t kCcsrgeam2StageColumns = 4096;
constexpr uint32_t kCcsrgeam2SingleStageRows = 8192;
constexpr uint32_t kCcsrgeam2StagedOverlapThreads = 512;
constexpr uint32_t kCcsrgeam2StagedOverlapWidth = kCsrgeam2WarpSize;
constexpr uint32_t kCcsrgeam2StagedOverlapHalf = kCcsrgeam2StagedOverlapWidth / 2;
constexpr uint32_t kCcsrgeam2StagedOverlapSpan = kCcsrgeam2StagedOverlapWidth + kCcsrgeam2StagedOverlapHalf;

__aicore__ inline void WaitForStagedScalarReads()
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void DmaCommitColumnsAndValues(
    __gm__ int32_t *colDst, __ubuf__ const int32_t *colSrc,
    __gm__ float *valDst, __ubuf__ const float *valSrc, uint32_t count)
{
    if ASCEND_IS_AIV {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm_align_v2(colDst, const_cast<__ubuf__ int32_t *>(colSrc),
                                 0, 1, count * sizeof(int32_t), 0, 0, 0);
        copy_ubuf_to_gm_align_v2(valDst, const_cast<__ubuf__ float *>(valSrc),
                                 0, 1, count * 2 * sizeof(float), 0, 0, 0);
    }
}

}  // namespace

// ===========================================================================
// Single-operand checked & fast-path kernels
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void Ccsrgeam2ScaleSingleEntries(
    __gm__ const int32_t *__restrict__ inCols, __gm__ const float *__restrict__ inVals,
    __gm__ int32_t *__restrict__ outCols, __gm__ float *__restrict__ outVals,
    uint32_t begin, uint32_t end, uint32_t lanes, int32_t baseDelta, float real, float imag)
{
    Ccsrgeam2ScaleEntriesLoop(inCols, inVals, outCols, outVals, begin, end, lanes, baseDelta, real, imag);
}

__aicore__ inline bool Ccsrgeam2SyncAndHasSingleError(__gm__ uint32_t *flags, uint32_t blocks)
{
    Ccsrgeam2SyncAllOrPipe(blocks);
    AscendC::GlobalTensor<uint32_t> memory;
    memory.SetGlobalBuffer(flags);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(memory);
    for (uint32_t i = 0; i < blocks; ++i) {
        if (flags[i]) {
            return true;
        }
    }
    return false;
}

template <bool Wide>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2SingleCheckThreads) inline void Ccsrgeam2CheckSingleBlock(
    __gm__ const int32_t *rows, __gm__ const int32_t *emptyRows, __gm__ const int32_t *cols,
    __gm__ const int32_t *outRows, __gm__ uint32_t *flags, int32_t m, int32_t n, int32_t nnz,
    int32_t base, int32_t emptyBase, int32_t outBase, uint32_t block, uint32_t blocks)
{
    constexpr uint32_t warps = kCsrgeam2SingleCheckThreads / kCsrgeam2WarpSize;
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    const bool valid = Csrgeam2SingleLaneValid<Wide>(rows, emptyRows, cols, outRows, m, n, nnz,
        base, emptyBase, outBase, block * warps + warp, lane, blocks * warps);
    const uint32_t invalid = asc_ballot(!valid);
    __ubuf__ uint32_t warpErrors[warps];
    if (lane == 0) {
        warpErrors[warp] = invalid;
    }
    asc_syncthreads();
    if (threadIdx.x == 0) {
        uint32_t anyError = 0;
        for (uint32_t i = 0; i < warps; ++i) {
            anyError |= warpErrors[i];
        }
        flags[block] = anyError;
    }
    asc_threadfence();
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_single_kernel(GM_ADDR rowAddr,
    GM_ADDR emptyRowAddr, GM_ADDR colAddr, GM_ADDR valAddr, GM_ADDR outRowAddr, GM_ADDR outColAddr,
    GM_ADDR outValAddr, GM_ADDR flagAddr, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    const auto *rows = (__gm__ const int32_t *)rowAddr;
    const auto *emptyRows = (__gm__ const int32_t *)emptyRowAddr;
    const auto *columns = (__gm__ const int32_t *)colAddr;
    const auto *outRows = (__gm__ const int32_t *)outRowAddr;
    auto *flags = (__gm__ uint32_t *)flagAddr;
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    if (t.nnz >= int64_t(t.m) * kCsrgeam2SingleWarpEntriesPerRow) {
        asc_vf_call<Ccsrgeam2CheckSingleBlock<true>>(dim3{kCsrgeam2SingleCheckThreads}, rows, emptyRows, columns,
            outRows, flags, t.m, t.n, t.nnz, t.base, t.emptyBase, t.outBase, block, blocks);
    } else {
        asc_vf_call<Ccsrgeam2CheckSingleBlock<false>>(dim3{kCsrgeam2SingleCheckThreads}, rows, emptyRows, columns,
            outRows, flags, t.m, t.n, t.nnz, t.base, t.emptyBase, t.outBase, block, blocks);
    }
    if (blocks == 0u || Ccsrgeam2SyncAndHasSingleError(flags, blocks)) {
        return;
    }
    const auto scalar = Ccsrgeam2ReadSingleScalar(t);
    const uint32_t nnz = static_cast<uint32_t>(t.nnz);
    const uint32_t span = (nnz + blocks - 1) / blocks;
    const uint32_t begin = block * span;
    const uint32_t end = begin + span < nnz ? begin + span : nnz;
    const uint32_t rounded = (span + kCsrgeam2WarpSize - 1) & ~(kCsrgeam2WarpSize - 1);
    const uint32_t lanes = rounded < kCsrgeam2WideThreadsPerBlock ? rounded : kCsrgeam2WideThreadsPerBlock;
    asc_vf_call<Ccsrgeam2ScaleSingleEntries>(dim3{lanes}, columns, (__gm__ const float *)valAddr,
        (__gm__ int32_t *)outColAddr, (__gm__ float *)outValAddr, begin, end, lanes, t.outBase - t.base,
        scalar.real, scalar.imag);
}

template <uint32_t Width>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2SingleCheckThreads) inline void Ccsrgeam2CheckPackedSingle(
    __gm__ const int32_t *rows, __gm__ const int32_t *empty, __gm__ const int32_t *cols,
    __gm__ const int32_t *output, __gm__ uint32_t *flags, Ccsrgeam2SingleTilingData t,
    uint32_t block, uint32_t blocks)
{
    constexpr uint32_t warps = kCsrgeam2SingleCheckThreads / kCsrgeam2WarpSize;
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    const auto *packs = reinterpret_cast<__gm__ const Ccsrgeam2Int4 *>(cols);
    const uint32_t tiles = (uint32_t(t.m) + kCcsrgeam2PackedTileRows - 1) / kCcsrgeam2PackedTileRows;
    bool valid = true;
    for (uint32_t tile = block * warps + warp; tile < tiles; tile += blocks * warps) {
        const uint32_t first = tile * kCcsrgeam2PackedTileRows;
        const uint32_t last = first + kCcsrgeam2PackedTileRows < uint32_t(t.m) ?
                              first + kCcsrgeam2PackedTileRows : uint32_t(t.m);
        const bool uniform = lane > last - first ||
            Ccsrgeam2UniformOffset<Width>(rows, empty, output, first + lane, t.base, t.emptyBase, t.outBase);
        if (asc_ballot(!uniform)) {
            valid &= Ccsrgeam2CheckIrregularSingle(rows, empty, cols, output, first, last, lane, t);
            continue;
        }
        const uint32_t count = (last - first) * (Width / 4);
        for (uint32_t j = 0; j < count; j += kCsrgeam2WarpSize) {
            const bool active = j + lane < count;
            Ccsrgeam2Int4 v{};
            if (active) {
                v = packs[first * (Width / 4) + j + lane];
            }
            const int32_t previous = asc_shfl_up(v[3], 1);
            valid &= !active || Ccsrgeam2PackedColumnsOrdered<Width>(v, previous, lane, t.base, t.n);
        }
    }
    const uint32_t invalid = asc_ballot(!valid);
    __ubuf__ uint32_t warpErrors[warps];
    if (!lane) {
        warpErrors[warp] = invalid;
    }
    asc_syncthreads();
    if (!threadIdx.x) {
        uint32_t error = 0;
        for (uint32_t i = 0; i < warps; ++i) {
            error |= warpErrors[i];
        }
        flags[block] = error;
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2SingleCheckThreads) inline void Ccsrgeam2ScalePacks(
    __gm__ const Ccsrgeam2Int4 *cols, __gm__ const Ccsrgeam2Float4 *values, __gm__ Ccsrgeam2Int4 *outCols,
    __gm__ Ccsrgeam2Float4 *outValues, uint32_t begin, uint32_t end, int32_t delta, float real, float imag)
{
    for (uint32_t i = begin + threadIdx.x; i < end; i += kCsrgeam2SingleCheckThreads) {
        const Ccsrgeam2Int4 rebias{delta, delta, delta, delta};
        outCols[i] = cols[i] + rebias;
        outValues[2 * i] = Ccsrgeam2ScaleTwo(values[2 * i], real, imag);
        outValues[2 * i + 1] = Ccsrgeam2ScaleTwo(values[2 * i + 1], real, imag);
    }
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_packed_single_kernel(GM_ADDR rowAddr,
    GM_ADDR emptyAddr, GM_ADDR colAddr, GM_ADDR valAddr, GM_ADDR outRowAddr, GM_ADDR outColAddr,
    GM_ADDR outValAddr, GM_ADDR flagAddr, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    const auto *rows = (__gm__ const int32_t *)rowAddr;
    const auto *empty = (__gm__ const int32_t *)emptyAddr;
    const auto *columns = (__gm__ const int32_t *)colAddr;
    const auto *outRows = (__gm__ const int32_t *)outRowAddr;
    auto *flags = (__gm__ uint32_t *)flagAddr;
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const dim3 threads{kCsrgeam2SingleCheckThreads};
    if (int64_t(t.m) * 32 == t.nnz) {
        asc_vf_call<Ccsrgeam2CheckPackedSingle<32>>(threads, rows, empty, columns, outRows, flags, t, block, blocks);
    } else {
        asc_vf_call<Ccsrgeam2CheckPackedSingle<128>>(threads, rows, empty, columns, outRows, flags, t, block, blocks);
    }
    if (blocks == 0u || Ccsrgeam2SyncAndHasSingleError(flags, blocks)) {
        return;
    }
    const auto scalar = Ccsrgeam2ReadSingleScalar(t);
    const uint32_t groups = uint32_t(t.nnz) / 4;
    const uint32_t span = (groups + blocks - 1) / blocks;
    const uint32_t begin = block * span;
    const uint32_t end = begin + span < groups ? begin + span : groups;
    asc_vf_call<Ccsrgeam2ScalePacks>(threads, (__gm__ const Ccsrgeam2Int4 *)colAddr,
        (__gm__ const Ccsrgeam2Float4 *)valAddr, (__gm__ Ccsrgeam2Int4 *)outColAddr,
        (__gm__ Ccsrgeam2Float4 *)outValAddr, begin, end, t.outBase - t.base, scalar.real, scalar.imag);
}

template <uint32_t Width, bool Stage>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageSingleCols(
    __gm__ const Ccsrgeam2Int4 *packs, __ubuf__ int32_t *storage,
    uint32_t baseRow, uint32_t first, uint32_t last, uint32_t lane, bool regular, Ccsrgeam2SingleTilingData t)
{
    constexpr uint32_t rowGroups = Width / 4;
    auto *stagedCols = reinterpret_cast<__ubuf__ Ccsrgeam2Int4 *>(storage);
    const uint32_t groups = (last - first) * rowGroups;
    bool valid = true;
    for (uint32_t j = 0; j < groups; j += kCsrgeam2WarpSize) {
        const bool active = j + lane < groups;
        const uint32_t global = first * rowGroups + j + lane;
        const Ccsrgeam2Int4 v = active ? packs[global] : Ccsrgeam2Int4{};
        if constexpr (Stage) {
            const int32_t delta = t.outBase - t.base;
            if (active) {
                stagedCols[global - baseRow * rowGroups] = v + Ccsrgeam2Int4{delta, delta, delta, delta};
            }
            if (!regular) {
                continue;
            }
        } else {
            const uint32_t leader = lane & ~(rowGroups - 1);
            const int32_t seed = asc_shfl(v[0], leader);
            const uint32_t low = uint32_t(seed) - uint32_t(t.base);
            const uint32_t expected = uint32_t(seed) + (lane - leader) * 8;
            const bool affine = low < uint32_t(t.n) && 2 * (Width - 1) < uint32_t(t.n) - low &&
                uint32_t(v[0]) == expected && uint32_t(v[1]) == expected + 2 &&
                uint32_t(v[2]) == expected + 4 && uint32_t(v[3]) == expected + 6;
            const uint32_t failures = asc_ballot(active && !affine);
            constexpr uint32_t rowMask = UINT32_MAX >> (kCsrgeam2WarpSize - rowGroups);
            if (active && lane == leader) {
                storage[global / rowGroups - baseRow] = (failures & (rowMask << leader)) ? -1 : seed;
            }
            if (!failures) {
                continue;
            }
        }
        const int32_t previous = asc_shfl_up(v[3], 1);
        valid &= !active || Ccsrgeam2PackedColumnsOrdered<Width>(v, previous, lane, t.base, t.n);
    }
    return valid;
}

template <uint32_t Width, bool Stage>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2SingleCheckThreads) inline void Ccsrgeam2StageSingle(
    __gm__ const int32_t *rows, __gm__ const int32_t *empty, __gm__ const int32_t *columns,
    __gm__ const int32_t *outRows, __gm__ const Ccsrgeam2Float4 *values, __gm__ uint32_t *flags,
    __ubuf__ int32_t *storage, __ubuf__ Ccsrgeam2Float4 *stagedValues,
    __ubuf__ uint32_t *warpErrors, Ccsrgeam2SingleTilingData t, uint32_t baseRow, uint32_t rowCount,
    uint32_t block, float sr, float si)
{
    constexpr uint32_t warps = kCsrgeam2SingleCheckThreads / kCsrgeam2WarpSize;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / kCsrgeam2WarpSize;
    const uint32_t lane = tid % kCsrgeam2WarpSize;
    const uint32_t first = baseRow + rowCount * warp / warps;
    const uint32_t last = baseRow + rowCount * (warp + 1) / warps;
    bool valid = true;
    if (first < last) {
        bool uniform = true;
        for (uint32_t r = first + lane; r <= last; r += kCsrgeam2WarpSize) {
            uniform &= Ccsrgeam2UniformOffset<Width>(rows, empty, outRows, r, t.base, t.emptyBase, t.outBase);
        }
        const bool regular = !asc_ballot(!uniform);
        if (!regular) {
            valid = Ccsrgeam2CheckIrregularSingle(rows, empty, columns, outRows, first, last, lane, t);
            if constexpr (!Stage) {
                for (uint32_t r = first + lane; r < last; r += kCsrgeam2WarpSize) {
                    storage[r - baseRow] = -1;
                }
            }
        }
        if (regular || Stage) {
            valid &= Ccsrgeam2StageSingleCols<Width, Stage>(
                reinterpret_cast<__gm__ const Ccsrgeam2Int4 *>(columns),
                storage, baseRow, first, last, lane, regular, t);
        }
    }
    const uint32_t errors = asc_ballot(!valid);
    if (!lane) {
        warpErrors[warp] = errors;
    }
    asc_syncthreads();
    if (!tid) {
        uint32_t any = 0;
        for (uint32_t i = 0; i < warps; ++i) {
            any |= warpErrors[i];
        }
        asc_stcg(flags + block, any);
        asc_threadfence();
    }
    if constexpr (Stage) {
        for (uint32_t j = tid; j < rowCount * (Width / 2); j += kCsrgeam2SingleCheckThreads) {
            stagedValues[j] = Ccsrgeam2ScaleTwo(values[baseRow * (Width / 2) + j], sr, si);
        }
    }
}

template <uint32_t Width, bool Stage>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2SingleCheckThreads) inline void Ccsrgeam2CommitSingle(
    __gm__ const Ccsrgeam2Int4 *cols, __gm__ const Ccsrgeam2Float4 *values, __gm__ Ccsrgeam2Int4 *outCols,
    __gm__ Ccsrgeam2Float4 *outValues, __gm__ uint32_t *flags, __ubuf__ const int32_t *storage,
    __ubuf__ const Ccsrgeam2Float4 *stagedValues, Ccsrgeam2SingleTilingData t,
    uint32_t baseRow, uint32_t rowCount, uint32_t blocks, float sr, float si)
{
    constexpr uint32_t rowGroups = Width / 4;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % kCsrgeam2WarpSize;
    uint32_t error = lane < blocks ? asc_ldcg(flags + lane) : 0;
    if (lane + kCsrgeam2WarpSize < blocks) {
        error |= asc_ldcg(flags + lane + kCsrgeam2WarpSize);
    }
    if (asc_ballot(error != 0)) {
        return;
    }
    const int32_t delta = t.outBase - t.base;
    const Ccsrgeam2Int4 bias{delta, delta, delta, delta};
    const auto *stagedCols = reinterpret_cast<__ubuf__ const Ccsrgeam2Int4 *>(storage);
    for (uint32_t j = tid; j < rowCount * rowGroups; j += kCsrgeam2SingleCheckThreads) {
        const uint32_t global = baseRow * rowGroups + j;
        Ccsrgeam2Int4 raw;
        if constexpr (Stage) {
            raw = stagedCols[j];
        } else {
            const int32_t seed = storage[j / rowGroups];
            if (seed >= 0) {
                const int32_t first = seed + int32_t((j % rowGroups) * 8);
                raw = Ccsrgeam2Int4{first, first + 2, first + 4, first + 6};
            } else {
                raw = cols[global];
            }
        }
        outCols[global] = raw + bias;
    }
    for (uint32_t j = tid; j < rowCount * (Width / 2); j += kCsrgeam2SingleCheckThreads) {
        const uint32_t global = baseRow * (Width / 2) + j;
        if constexpr (Stage) {
            outValues[global] = stagedValues[j];
        } else {
            outValues[global] = Ccsrgeam2ScaleTwo(values[global], sr, si);
        }
    }
}

template <uint32_t Width, bool Stage>
__aicore__ inline void Ccsrgeam2RunStagedSingle(GM_ADDR rowAddr, GM_ADDR emptyAddr, GM_ADDR colAddr,
    GM_ADDR valAddr, GM_ADDR outRowAddr, GM_ADDR outColAddr, GM_ADDR outValAddr, GM_ADDR flagAddr,
    const Ccsrgeam2SingleTilingData &t, __ubuf__ int32_t *storage, __ubuf__ Ccsrgeam2Float4 *values,
    __ubuf__ uint32_t *warpErrors)
{
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t span = (uint32_t(t.m) + blocks - 1) / blocks;
    const uint32_t first = block * span < uint32_t(t.m) ? block * span : uint32_t(t.m);
    const uint32_t rows = span < uint32_t(t.m) - first ? span : uint32_t(t.m) - first;
    const auto scale = Ccsrgeam2ReadSingleScalar(t);
    const dim3 threads{kCsrgeam2SingleCheckThreads};
    asc_vf_call<Ccsrgeam2StageSingle<Width, Stage>>(threads, (__gm__ const int32_t *)rowAddr,
        (__gm__ const int32_t *)emptyAddr, (__gm__ const int32_t *)colAddr, (__gm__ const int32_t *)outRowAddr,
        (__gm__ const Ccsrgeam2Float4 *)valAddr, (__gm__ uint32_t *)flagAddr, storage, values, warpErrors, t,
        first, rows, block, scale.real, scale.imag);
    Ccsrgeam2SyncAllOrPipe(blocks);
    if constexpr (Stage) {
        auto *flags = reinterpret_cast<__gm__ uint32_t *>(flagAddr);
        Ccsrgeam2InvalidateFlagLines(flags, blocks);
        uint32_t invalid = 0;
        for (uint32_t i = 0; i < blocks; ++i) {
            invalid |= flags[i];
        }
        if (invalid || !rows) {
            return;
        }
        const uint32_t offset = first * Width;
        DmaCommitColumnsAndValues((__gm__ int32_t *)outColAddr + offset, storage,
            (__gm__ float *)outValAddr + 2 * offset, reinterpret_cast<__ubuf__ const float *>(values), rows * Width);
        return;
    }
    asc_vf_call<Ccsrgeam2CommitSingle<Width, Stage>>(threads, (__gm__ const Ccsrgeam2Int4 *)colAddr,
        (__gm__ const Ccsrgeam2Float4 *)valAddr, (__gm__ Ccsrgeam2Int4 *)outColAddr,
        (__gm__ Ccsrgeam2Float4 *)outValAddr, (__gm__ uint32_t *)flagAddr, storage, values, t, first, rows, blocks,
        scale.real, scale.imag);
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_staged_single_kernel(GM_ADDR rows,
    GM_ADDR empty, GM_ADDR cols, GM_ADDR vals, GM_ADDR outRows, GM_ADDR outCols, GM_ADDR outVals,
    GM_ADDR flags, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    __ubuf__ uint32_t warpErrors[kCsrgeam2SingleCheckThreads / kCsrgeam2WarpSize];
    alignas(32) __ubuf__ Ccsrgeam2Int4 columns[kCcsrgeam2StageColumns / 4];
    alignas(32) __ubuf__ Ccsrgeam2Float4 values[kCcsrgeam2StageColumns / 2];
    auto *storage = reinterpret_cast<__ubuf__ int32_t *>(columns);
    if (int64_t(t.m) * 32 == t.nnz) {
        Ccsrgeam2RunStagedSingle<32, true>(rows, empty, cols, vals, outRows, outCols, outVals,
                                           flags, t, storage, values, warpErrors);
    } else {
        Ccsrgeam2RunStagedSingle<128, true>(rows, empty, cols, vals, outRows, outCols, outVals,
                                            flags, t, storage, values, warpErrors);
    }
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_seeded_single_kernel(GM_ADDR rows,
    GM_ADDR empty, GM_ADDR cols, GM_ADDR vals, GM_ADDR outRows, GM_ADDR outCols, GM_ADDR outVals,
    GM_ADDR flags, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    __ubuf__ uint32_t warpErrors[kCsrgeam2SingleCheckThreads / kCsrgeam2WarpSize];
    __ubuf__ int32_t seeds[kCcsrgeam2SingleStageRows];
    if (int64_t(t.m) * 32 == t.nnz) {
        Ccsrgeam2RunStagedSingle<32, false>(rows, empty, cols, vals, outRows, outCols, outVals,
                                            flags, t, seeds, nullptr, warpErrors);
    } else {
        Ccsrgeam2RunStagedSingle<128, false>(rows, empty, cols, vals, outRows, outCols, outVals,
                                             flags, t, seeds, nullptr, warpErrors);
    }
}

extern "C" void ccsrgeam2_checked_single_kernel_do(GM_ADDR rows, GM_ADDR emptyRows, GM_ADDR cols, GM_ADDR values,
    GM_ADDR outRows, GM_ADDR outCols, GM_ADDR outValues, GM_ADDR flags, const Ccsrgeam2SingleTilingData &tiling,
    uint32_t blocks, void *stream)
{
    if (blocks == 0u) {
        return;
    }
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(cols) | reinterpret_cast<uintptr_t>(values) |
                              reinterpret_cast<uintptr_t>(outCols) | reinterpret_cast<uintptr_t>(outValues);
    if (Ccsrgeam2CanPackSingle(tiling.m, tiling.nnz, aligned)) {
        const uint32_t span = (uint32_t(tiling.m) + blocks - 1) / blocks;
        const uint32_t width = tiling.nnz / tiling.m;
        if (span <= kCcsrgeam2StageColumns / width) {
            ccsrgeam2_staged_single_kernel<<<blocks, nullptr, stream>>>(
                rows, emptyRows, cols, values, outRows, outCols, outValues, flags, tiling);
            return;
        }
        if (span <= kCcsrgeam2SingleStageRows) {
            ccsrgeam2_seeded_single_kernel<<<blocks, nullptr, stream>>>(
                rows, emptyRows, cols, values, outRows, outCols, outValues, flags, tiling);
            return;
        }
        ccsrgeam2_checked_packed_single_kernel<<<blocks, nullptr, stream>>>(
            rows, emptyRows, cols, values, outRows, outCols, outValues, flags, tiling);
        return;
    }
    ccsrgeam2_checked_single_kernel<<<blocks, nullptr, stream>>>(
        rows, emptyRows, cols, values, outRows, outCols, outValues, flags, tiling);
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void Ccsrgeam2CheckSingleW32(
    __gm__ const int32_t *__restrict__ rows, __gm__ const int32_t *__restrict__ empty,
    __gm__ const int32_t *__restrict__ cols, __gm__ const int32_t *__restrict__ outRows,
    __gm__ uint32_t *__restrict__ flags,
    int32_t n, int32_t base, int32_t emptyBase, int32_t outBase,
    uint32_t first, uint32_t end, uint32_t block)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    constexpr uint32_t groupsPerRow = width / 4;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    bool bad = rows[0] != base || empty[0] != emptyBase || outRows[0] != outBase;
    for (uint32_t edge = first + tid; edge <= end; edge += 256u) {
        const uint32_t off = edge * width;
        bad |= uint32_t(rows[edge]) != off + uint32_t(base) ||
               empty[edge] != emptyBase ||
               uint32_t(outRows[edge]) != off + uint32_t(outBase);
    }
    const auto *inCols4 = reinterpret_cast<__gm__ const Ccsrgeam2Int4 *>(cols);
    const uint32_t totalGroups = (end - first) * groupsPerRow;
    const uint32_t loopGroups = (totalGroups + width - 1u) & ~(width - 1u);
    const uint32_t un = uint32_t(n);
    const uint32_t ub = uint32_t(base);
    for (uint32_t g = tid; g < loopGroups; g += 256u) {
        const bool active = g < totalGroups;
        uint32_t c0 = 0;
        uint32_t c1 = 0;
        uint32_t c2 = 0;
        uint32_t c3 = 0;
        if (active) {
            const Ccsrgeam2Int4 raw = inCols4[first * groupsPerRow + g];
            c0 = uint32_t(raw[0]) - ub;
            c1 = uint32_t(raw[1]) - ub;
            c2 = uint32_t(raw[2]) - ub;
            c3 = uint32_t(raw[3]) - ub;
        }
        const uint32_t prev = asc_shfl_up(c3, 1);
        const bool firstInRow = (lane & (groupsPerRow - 1u)) == 0u;
        if (active) {
            bad |= (c0 >= un) | (c1 >= un) | (c2 >= un) | (c3 >= un) |
                   (c0 >= c1) | (c1 >= c2) | (c2 >= c3) | (!firstInRow & (c0 <= prev));
        }
    }
    const uint32_t mask = asc_ballot(bad);
    if (!lane) {
        flags[block * 8u + (tid >> 5)] = mask ? 1u : 0u;
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_check_single_w32_kernel(
    GM_ADDR rows, GM_ADDR empty, GM_ADDR cols, GM_ADDR outRows, GM_ADDR flagAddr, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t m = uint32_t(t.m);
    const uint32_t span = (m + blocks - 1u) / blocks;
    const uint32_t first = block * span < m ? block * span : m;
    const uint32_t end = first + span < m ? first + span : m;
    asc_vf_call<Ccsrgeam2CheckSingleW32>(dim3{256}, (__gm__ const int32_t *)rows,
        (__gm__ const int32_t *)empty, (__gm__ const int32_t *)cols, (__gm__ const int32_t *)outRows,
        (__gm__ uint32_t *)flagAddr, t.n, t.base, t.emptyBase, t.outBase, first, end, block);
}

extern "C" void ccsrgeam2_check_single_w32_kernel_do(GM_ADDR rows, GM_ADDR emptyRows, GM_ADDR cols, GM_ADDR outRows,
    GM_ADDR flags, const Ccsrgeam2SingleTilingData &tiling, uint32_t blocks, void *stream)
{
    ccsrgeam2_check_single_w32_kernel<<<blocks, nullptr, stream>>>(rows, emptyRows, cols, outRows, flags, tiling);
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2ScalePairsFused(
    __gm__ const int32_t *__restrict__ inCols, __gm__ const float *__restrict__ inVals,
    __gm__ int32_t *__restrict__ outCols, __gm__ float *__restrict__ outVals,
    uint32_t begin2, uint32_t end2, int32_t baseDelta, uint64_t scalarPtr, float real, float imag)
{
    if (scalarPtr) {
        const auto s = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(scalarPtr);
        real = s[0];
        imag = s[1];
    }
    const Ccsrgeam2PackedCols bias{baseDelta, baseDelta};
    const auto *ic2 = reinterpret_cast<__gm__ const Ccsrgeam2PackedCols *>(inCols);
    auto *oc2 = reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(outCols);
    const auto *iv4 = reinterpret_cast<__gm__ const Ccsrgeam2Float4 *>(inVals);
    auto *ov4 = reinterpret_cast<__gm__ Ccsrgeam2Float4 *>(outVals);
    for (uint32_t p = begin2 + threadIdx.x; p < end2; p += 512u) {
        oc2[p] = ic2[p] + bias;
        ov4[p] = Ccsrgeam2ScaleTwo(iv4[p], real, imag);
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_scale_single_w32_kernel(
    GM_ADDR cols, GM_ADDR vals, GM_ADDR outCols, GM_ADDR outVals, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t total2 = uint32_t(t.nnz) >> 1;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t span2 = (total2 + blocks - 1u) / blocks;
    const uint32_t b2 = block * span2 < total2 ? block * span2 : total2;
    const uint32_t e2 = b2 + span2 < total2 ? b2 + span2 : total2;
    if (b2 >= e2) {
        return;
    }
    asc_vf_call<Ccsrgeam2ScalePairsFused>(dim3{512}, (__gm__ const int32_t *)cols, (__gm__ const float *)vals,
        (__gm__ int32_t *)outCols, (__gm__ float *)outVals, b2, e2, t.outBase - t.base,
        t.scalarPtr, t.scalar.real, t.scalar.imag);
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2CheckSingleSmall(
    __gm__ const int32_t *__restrict__ rows, __gm__ const int32_t *__restrict__ emptyRows,
    __gm__ const int32_t *__restrict__ cols, __gm__ const int32_t *__restrict__ outRows,
    __gm__ uint32_t *__restrict__ flags, int32_t m, int32_t n, int32_t nnz,
    int32_t base, int32_t emptyBase, int32_t outBase, uint32_t block, uint32_t blocks)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    bool bad = false;
    if (block == 0u && tid == 0u) {
        bad |= (rows[0] != base) | (int64_t(rows[m]) - base != nnz) |
               (emptyRows[0] != emptyBase) | (emptyRows[m] != emptyBase) |
               (outRows[0] != outBase) | (int64_t(outRows[m]) - outBase != nnz);
    }
    for (uint32_t r = block * 512u + tid; r < uint32_t(m); r += blocks * 512u) {
        const int64_t a0 = int64_t(rows[r]) - base;
        const int64_t a1 = int64_t(rows[r + 1u]) - base;
        const int64_t c0 = int64_t(outRows[r]) - outBase;
        const int64_t c1 = int64_t(outRows[r + 1u]) - outBase;
        const bool rowBad = (a0 < 0) | (a1 < a0) | (a1 > nnz) |
                            (emptyRows[r] != emptyBase) | (emptyRows[r + 1u] != emptyBase) |
                            (c0 != a0) | (c1 != a1);
        bad |= rowBad;
        if (!rowBad && a0 < a1) {
            uint32_t prev = uint32_t(cols[a0]) - uint32_t(base);
            bad |= prev >= uint32_t(n);
            for (int64_t j = a0 + 1; j < a1; ++j) {
                const uint32_t cur = uint32_t(cols[j]) - uint32_t(base);
                bad |= (cur >= uint32_t(n)) | (cur <= prev);
                prev = cur;
            }
        }
    }
    const uint32_t mask = asc_ballot(bad);
    if (!lane) {
        flags[block * 16u + (tid >> 5)] = mask;
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_check_single_small_kernel(
    GM_ADDR rows, GM_ADDR emptyRows, GM_ADDR cols, GM_ADDR outRows, GM_ADDR flags, Ccsrgeam2SingleTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Ccsrgeam2CheckSingleSmall>(dim3{512}, (__gm__ const int32_t *)rows,
        (__gm__ const int32_t *)emptyRows, (__gm__ const int32_t *)cols, (__gm__ const int32_t *)outRows,
        (__gm__ uint32_t *)flags, t.m, t.n, t.nnz, t.base, t.emptyBase, t.outBase,
        AscendC::GetBlockIdx(), AscendC::GetBlockNum());
}

extern "C" void ccsrgeam2_check_single_small_kernel_do(GM_ADDR rows, GM_ADDR emptyRows, GM_ADDR cols, GM_ADDR outRows,
    GM_ADDR flags, const Ccsrgeam2SingleTilingData &tiling, uint32_t blocks, void *stream)
{
    ccsrgeam2_check_single_small_kernel<<<blocks, nullptr, stream>>>(rows, emptyRows, cols, outRows, flags, tiling);
}

extern "C" void ccsrgeam2_scale_single_w32_kernel_do(GM_ADDR cols, GM_ADDR values, GM_ADDR outCols, GM_ADDR outValues,
    const Ccsrgeam2SingleTilingData &tiling, uint32_t blocks, void *stream)
{
    ccsrgeam2_scale_single_w32_kernel<<<blocks, nullptr, stream>>>(cols, values, outCols, outValues, tiling);
}

// ===========================================================================
// UB-staged overlap / general / small / sub8_1b / mixed_med / w8 / w32 kernels
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(64) inline void Ccsrgeam2ReadAllFlags(
    __gm__ uint32_t *__restrict__ flags, __ubuf__ uint32_t *__restrict__ outBad, uint32_t blocks)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t bad = tid < blocks ? asc_ldcg(flags + tid) : 0u;
    const uint32_t any = asc_ballot(bad != 0u);
    if (tid == 0) {
        outBad[0] = any;
    } else if (tid == 32) {
        outBad[1] = any;
    }
}

__aicore__ inline bool Ccsrgeam2AnyWordFlag(__gm__ uint32_t *flags, uint32_t blocks, __ubuf__ uint32_t *scratch)
{
    if (blocks <= 64u) {
        asc_vf_call<Ccsrgeam2ReadAllFlags>(dim3{64}, flags, scratch, blocks);
        WaitForStagedScalarReads();
        return (scratch[0] | scratch[1]) != 0u;
    }
    Ccsrgeam2InvalidateFlagLines(flags, blocks);
    uint64_t invalid = 0;
    const auto *f64 = reinterpret_cast<__gm__ const uint64_t *>(flags);
    const uint32_t pairs = blocks >> 1;
    for (uint32_t i = 0; i < pairs; ++i) {
        invalid |= f64[i];
    }
    if (blocks & 1u) {
        invalid |= flags[blocks - 1];
    }
    return invalid != 0;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageOverlapEntry(
    uint32_t local, uint32_t pos, uint32_t lane, uint32_t n,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB, __gm__ const float *valB,
    __ubuf__ int32_t *outCols, __ubuf__ float *outValues, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    constexpr uint32_t width = kCcsrgeam2StagedOverlapWidth;
    constexpr uint32_t half = kCcsrgeam2StagedOverlapHalf;
    constexpr uint32_t span = kCcsrgeam2StagedOverlapSpan;
    const uint32_t a = uint32_t(colA[pos]);
    const uint32_t b = uint32_t(colB[pos]);
    const bool reverse = b < a;
    const uint32_t low = reverse ? b : a;
    const uint32_t high = reverse ? a : b;
    const uint32_t previous = asc_shfl_up(high, 1);
    const bool bad = (high >= n) | ((lane < half) != (a == b)) | ((lane != 0) & (low <= previous));
    const auto va = Ccsrgeam2ScaleAligned(alpha, valA, int32_t(pos));
    const auto vb = Ccsrgeam2ScaleAligned(beta, valB, int32_t(pos));
    const uint32_t out = (local / width) * span;
    if (lane < half) {
        outCols[out + lane] = int32_t(a);
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedValue *>(outValues)[out + lane] = va + vb;
    } else {
        const uint32_t pair = out / 2 + lane - half / 2;
        const auto lower = reverse ? vb : va;
        const auto upper = reverse ? va : vb;
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedCols *>(outCols)[pair] = {int32_t(low), int32_t(high)};
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedValues *>(outValues)[pair] = {lower[0], lower[1], upper[0], upper[1]};
    }
    return bad;
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2StagedOverlapThreads) inline void Ccsrgeam2StageOverlap(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ const int32_t *rowC, __gm__ uint32_t *flags, __ubuf__ int32_t *outCols, __ubuf__ float *outValues,
    __ubuf__ uint32_t *errors, uint32_t first, uint32_t end, uint32_t n, uint32_t outputLimit, uint32_t block,
    float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCcsrgeam2StagedOverlapWidth;
    constexpr uint32_t span = kCcsrgeam2StagedOverlapSpan;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    const uint32_t edge = first + tid;
    bool retry = end * span > outputLimit;
    if (edge <= end) {
        const uint32_t input = edge * width;
        const uint32_t output = edge * span;
        retry |= ((uint32_t(rowA[edge]) ^ input) | (uint32_t(rowB[edge]) ^ input) |
                  (uint32_t(rowC[edge]) ^ output)) != 0;
    }
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2StagedOverlapThreads) {
        retry |= Ccsrgeam2StageOverlapEntry(local, first * width + local, lane, n,
                                            colA, valA, colB, valB, outCols, outValues, alpha, beta);
    }
    const uint32_t failures = asc_ballot(retry);
    if (!lane) {
        errors[tid / width] = failures;
    }
    asc_syncthreads();
    if (!tid) {
        uint32_t any = 0;
        for (uint32_t i = 0; i < kCcsrgeam2StagedOverlapThreads / width; ++i) {
            any |= errors[i];
        }
        flags[block] = any ? kCcsrgeam2NeedsGeneralValidation : 0;
    }
    asc_threadfence();
}

struct Ccsrgeam2CheckedBlockRange {
    uint32_t block;
    uint32_t blocks;
    uint32_t m;
    uint32_t first;
    uint32_t end;
    __gm__ uint32_t *flags;
};

__aicore__ inline Ccsrgeam2CheckedBlockRange Ccsrgeam2PrepareCheckedRange(
    const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check)
{
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t m = uint32_t(t.m);
    const uint32_t offset = block * t.itemsPerBlock;
    const uint32_t first = offset < m ? offset : m;
    const uint32_t end = first + t.itemsPerBlock < m ? first + t.itemsPerBlock : m;
    return {block, blocks, m, first, end, reinterpret_cast<__gm__ uint32_t *>(check.workspace)};
}

__aicore__ inline bool Ccsrgeam2FinishCheckAndReadScalars(
    const Ccsrgeam2CheckedBlockRange &range, __ubuf__ uint32_t *warpErrors,
    const Ccsrgeam2TilingData &t, Ccsrgeam2Coefficient &alpha, Ccsrgeam2Coefficient &beta)
{
    Ccsrgeam2SyncAllOrPipe(range.blocks);
    if (Ccsrgeam2AnyWordFlag(range.flags, range.blocks, warpErrors) || range.first == range.end) {
        return false;
    }
    Ccsrgeam2ReadScalars(t, alpha, beta);
    return true;
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_staged_overlap_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    constexpr uint32_t entries = kCcsrgeam2StageRows * kCcsrgeam2StagedOverlapSpan;
    alignas(32) __ubuf__ int32_t stagedCols[entries];
    alignas(32) __ubuf__ float stagedValues[2 * entries];
    alignas(32) __ubuf__ uint32_t warpErrors[kCcsrgeam2StagedOverlapThreads / kCsrgeam2WarpSize];
    const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    asc_vf_call<Ccsrgeam2StageOverlap>(dim3{kCcsrgeam2StagedOverlapThreads}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const float *)valA, (__gm__ const int32_t *)rowB,
        (__gm__ const int32_t *)colB, (__gm__ const float *)valB, (__gm__ const int32_t *)rowC, range.flags,
        stagedCols, stagedValues, warpErrors, range.first, range.end, uint32_t(check.n), check.disjointOutputLimit,
        range.block, alpha.real, alpha.imag, beta.real, beta.imag);
    Ccsrgeam2SyncAllOrPipe(range.blocks);
    Ccsrgeam2InvalidateFlagLines(range.flags, range.blocks);
    uint32_t retry = 0;
    for (uint32_t i = 0; i < range.blocks; ++i) {
        retry |= range.flags[i];
    }
    if (retry || range.first == range.end) {
        return;
    }
    const uint32_t output = range.first * kCcsrgeam2StagedOverlapSpan;
    DmaCommitColumnsAndValues((__gm__ int32_t *)colC + output, stagedCols,
                              (__gm__ float *)valC + 2 * output, stagedValues,
                              (range.end - range.first) * kCcsrgeam2StagedOverlapSpan);
}

extern "C" void ccsrgeam2_checked_staged_overlap_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    ccsrgeam2_checked_staged_overlap_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_staged_general_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    alignas(32) __ubuf__ int32_t stagedCols[kCcsrgeam2GeneralStageCap];
    alignas(32) __ubuf__ float stagedVals[2 * kCcsrgeam2GeneralStageCap];
    alignas(32) __ubuf__ uint32_t outMeta[8];
    alignas(32) __ubuf__ uint32_t warpErrors[kCcsrgeam2GeneralThreads / kCsrgeam2WarpSize];
    using Params = Ccsrgeam2StageGeneralParams;
    alignas(Params::kUbAlignment) __ubuf__ uint32_t params[Params::kStorageWords];
    // Keep the static UB within the arch35 space left after reserves and minimum Data Cache.
    constexpr uint32_t staticUbLimit = (256 - 8 - 32) * 1024;
    static_assert(sizeof(stagedCols) + sizeof(stagedVals) + sizeof(outMeta) + sizeof(warpErrors) +
        sizeof(params) <= staticUbLimit);
    const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    params[Params::First] = range.first;
    params[Params::End] = range.end;
    params[Params::Rows] = static_cast<uint32_t>(t.m);
    params[Params::Columns] = static_cast<uint32_t>(check.n);
    params[Params::NnzA] = static_cast<uint32_t>(t.nnzA);
    params[Params::NnzB] = static_cast<uint32_t>(t.nnzB);
    params[Params::BaseA] = static_cast<uint32_t>(t.baseA);
    params[Params::BaseB] = static_cast<uint32_t>(t.baseB);
    params[Params::BaseC] = static_cast<uint32_t>(t.baseC);
    params[Params::OutputLimit] = check.disjointOutputLimit;
    params[Params::Block] = range.block;
    params[Params::AlphaReal] = __builtin_bit_cast(uint32_t, alpha.real);
    params[Params::AlphaImag] = __builtin_bit_cast(uint32_t, alpha.imag);
    params[Params::BetaReal] = __builtin_bit_cast(uint32_t, beta.real);
    params[Params::BetaImag] = __builtin_bit_cast(uint32_t, beta.imag);
    // Publish the scalar stores before SIMT threads read the UB parameters.
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    // Thirteen pointers use the 104 B available in the SIMT parameter registers.
    asc_vf_call<Ccsrgeam2StageGeneral>(dim3{kCcsrgeam2GeneralThreads},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, range.flags, stagedCols, stagedVals, outMeta, warpErrors, params);
    if (range.blocks > 1) {
        // All blocks must publish their flags before any block can commit output.
        AscendC::SyncAll<true>();
    } else {
        WaitForStagedScalarReads();
    }
    const uint32_t outStart = outMeta[0];
    const uint32_t outCount = outMeta[1];
    if (Ccsrgeam2AnyWordFlag(range.flags, range.blocks, warpErrors) || !outCount) {
        return;
    }
    DmaCommitColumnsAndValues((__gm__ int32_t *)colC + outStart, stagedCols,
                              (__gm__ float *)valC + 2 * outStart, stagedVals, outCount);
}

extern "C" void ccsrgeam2_checked_staged_general_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    ccsrgeam2_checked_staged_general_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

extern "C" __global__ __aicore__ void ccsrgeam2_checked_small_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    alignas(32) __ubuf__ int32_t stagedCols[kCcsrgeam2SmallStageCap];
    alignas(32) __ubuf__ float stagedVals[2 * kCcsrgeam2SmallStageCap];
    alignas(32) __ubuf__ uint32_t outMeta[8];
    alignas(32) __ubuf__ uint32_t warpErrors[8];
    auto *flags = reinterpret_cast<__gm__ uint32_t *>(check.workspace);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    asc_vf_call<Ccsrgeam2StageSmall>(dim3{256},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, flags, stagedCols, stagedVals, outMeta, warpErrors,
        t.m, check.n, t.nnzA, t.nnzB, t.baseA, t.baseB, t.baseC, check.disjointOutputLimit,
        alpha.real, alpha.imag, beta.real, beta.imag);
    WaitForStagedScalarReads();
    const uint32_t ok = outMeta[0];
    const uint32_t outCount = outMeta[1];
    if (!ok || !outCount) {
        return;
    }
    DmaCommitColumnsAndValues((__gm__ int32_t *)colC, stagedCols,
                              (__gm__ float *)valC, stagedVals, outCount);
}

extern "C" void ccsrgeam2_checked_small_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, void *stream)
{
    ccsrgeam2_checked_small_kernel<<<1, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Ccsrgeam2CountSub8Matches(
    bool aValid, uint32_t ua, uint32_t ub, uint32_t wB, uint32_t baseLane)
{
    uint32_t matched = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < wB) {
            const uint32_t bj = asc_shfl(ub, baseLane + j);
            if ((asc_ballot(aValid && ua == bj) >> baseLane) & 0xFFu) {
                ++matched;
            }
        }
    }
    return matched;
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2ValidateSub8Uniform(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    uint32_t m, uint32_t n, uint32_t wA, uint32_t wB,
    uint32_t baseA, uint32_t baseB, uint32_t baseC, uint32_t outputLimit, uint32_t block)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t sub = lane >> 3;
    const uint32_t k = lane & 7u;
    const uint32_t baseLane = sub << 3;
    const uint32_t r = block * 64u + warp * 4u + sub;
    const bool active = r < m;
    const uint32_t ua = (active && k < wA) ? (uint32_t(colA[r * wA + k]) - baseA) : uint32_t(INT32_MAX);
    const uint32_t ub = (active && k < wB) ? (uint32_t(colB[r * wB + k]) - baseB) : uint32_t(INT32_MAX);
    const int64_t cTotal64 = int64_t(rowC[m]) - int64_t(baseC);
    bool bad = (rowA[0] != int32_t(baseA)) | (rowB[0] != int32_t(baseB)) | (rowC[0] != int32_t(baseC)) |
               (cTotal64 <= 0) | (cTotal64 > int64_t(outputLimit));
    int64_t c0 = 0;
    int64_t c1 = 0;
    if (active) {
        bad |= (uint32_t(rowA[r]) != r * wA + baseA) | (uint32_t(rowA[r + 1u]) != (r + 1u) * wA + baseA) |
               (uint32_t(rowB[r]) != r * wB + baseB) | (uint32_t(rowB[r + 1u]) != (r + 1u) * wB + baseB);
        c0 = int64_t(rowC[r]) - int64_t(baseC);
        c1 = int64_t(rowC[r + 1u]) - int64_t(baseC);
        bad |= (c0 < 0) | (c1 < c0);
    }
    const uint32_t prevA = asc_shfl_up(ua, 1);
    const uint32_t prevB = asc_shfl_up(ub, 1);
    if (active) {
        if (k < wA) {
            bad |= (ua >= n) | (k > 0 && ua <= prevA);
        }
        if (k < wB) {
            bad |= (ub >= n) | (k > 0 && ub <= prevB);
        }
    }
    const uint32_t matched = Ccsrgeam2CountSub8Matches(active && k < wA, ua, ub, wB, baseLane);
    if (active && k == 0) {
        bad |= (c1 - c0 != int64_t(wA + wB - matched));
    }
    const uint32_t any = asc_ballot(bad);
    if (!lane) {
        flags[block * 16u + warp] = any ? 1u : 0u;
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_checked_sub8_1b_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    (void)valA;
    (void)valB;
    (void)colC;
    (void)valC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t wA = uint32_t(t.nnzA / t.m);
    const uint32_t wB = uint32_t(t.nnzB / t.m);
    asc_vf_call<Ccsrgeam2ValidateSub8Uniform>(dim3{512},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, reinterpret_cast<__gm__ uint32_t *>(check.workspace),
        uint32_t(t.m), uint32_t(check.n), wA, wB, uint32_t(t.baseA), uint32_t(t.baseB),
        uint32_t(t.baseC), check.disjointOutputLimit, AscendC::GetBlockIdx());
}

extern "C" void ccsrgeam2_checked_sub8_1b_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    ccsrgeam2_checked_sub8_1b_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

template<bool disjoint>
__aicore__ inline void Ccsrgeam2RunMixed(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, __ubuf__ uint32_t *stagedCols, __ubuf__ float *stagedValues,
    __ubuf__ uint32_t *warpErrors, const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check)
{
    const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
    constexpr uint32_t outputWidth = disjoint ? 2 * kCsrgeam2WarpSize : kCsrgeam2WarpSize;
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    asc_vf_call<Ccsrgeam2StageMixed<disjoint>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const float *)valA, (__gm__ const int32_t *)rowB,
        (__gm__ const int32_t *)colB, (__gm__ const float *)valB, (__gm__ const int32_t *)rowC, range.flags,
        stagedCols, stagedValues, warpErrors, range.first, range.end, range.m, uint32_t(check.n), uint32_t(t.baseA),
        uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, range.block,
        alpha.real, alpha.imag, beta.real, beta.imag);
    Ccsrgeam2SyncAllOrPipe(range.blocks);
    if (Ccsrgeam2AnyWordFlag(range.flags, range.blocks, warpErrors) || range.first == range.end) {
        return;
    }
    const uint32_t offsetC = range.first * outputWidth;
    DmaCommitColumnsAndValues((__gm__ int32_t *)colC + offsetC,
                              reinterpret_cast<__ubuf__ const int32_t *>(stagedCols),
                              (__gm__ float *)valC + 2 * offsetC, stagedValues,
                              (range.end - range.first) * outputWidth);
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2StageOverlapAnyBase(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ uint32_t *__restrict__ outCols, __ubuf__ float *__restrict__ outValues,
    __ubuf__ uint32_t *__restrict__ errors,
    uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputLimit, uint32_t block, float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCcsrgeam2StagedOverlapWidth;
    constexpr uint32_t half = kCcsrgeam2StagedOverlapHalf;
    constexpr uint32_t span = kCcsrgeam2StagedOverlapSpan;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    const uint32_t edge = first + tid;
    bool bad = m * span > outputLimit || rowA[0] != int32_t(baseA) ||
               rowB[0] != int32_t(baseB) || rowC[0] != int32_t(baseC);
    if (edge <= end) {
        const uint32_t input = edge * width;
        const uint32_t output = edge * span;
        bad |= ((uint32_t(rowA[edge]) - baseA) != input) | ((uint32_t(rowB[edge]) - baseB) != input) |
               ((uint32_t(rowC[edge]) - baseC) != output);
    }
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t a = uint32_t(colA[pos]) - baseA;
        const uint32_t b = uint32_t(colB[pos]) - baseB;
        const bool reverse = b < a;
        const uint32_t low = reverse ? b : a;
        const uint32_t high = reverse ? a : b;
        const uint32_t previous = asc_shfl_up(high, 1);
        bad |= (high >= n) | ((lane < half) != (a == b)) | ((lane != 0) & (low <= previous));
        const auto va = Ccsrgeam2ScaleAligned({ar, ai}, valA, int32_t(pos));
        const auto vb = Ccsrgeam2ScaleAligned({br, bi}, valB, int32_t(pos));
        const uint32_t out = (local / width) * span;
        if (lane < half) {
            outCols[out + lane] = a + baseC;
            reinterpret_cast<__ubuf__ Ccsrgeam2PackedValue *>(outValues)[out + lane] = va + vb;
        } else {
            const uint32_t pair = out / 2 + lane - half / 2;
            const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
            const auto lower = reverse ? vb : va;
            const auto upper = reverse ? va : vb;
            const Ccsrgeam2PackedValues values = {lower[0], lower[1], upper[0], upper[1]};
            reinterpret_cast<__ubuf__ Ccsrgeam2PackedCols *>(outCols)[pair] = cols;
            reinterpret_cast<__ubuf__ Ccsrgeam2PackedValues *>(outValues)[pair] = values;
        }
    }
    Ccsrgeam2CommitMixedFlag(bad, tid, lane, errors, flags, block);
}

__aicore__ inline void Ccsrgeam2RunMixedOverlap(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, __ubuf__ uint32_t *stagedCols, __ubuf__ float *stagedValues,
    __ubuf__ uint32_t *warpErrors, const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check)
{
    const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    asc_vf_call<Ccsrgeam2StageOverlapAnyBase>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const float *)valA, (__gm__ const int32_t *)rowB,
        (__gm__ const int32_t *)colB, (__gm__ const float *)valB, (__gm__ const int32_t *)rowC, range.flags,
        stagedCols, stagedValues, warpErrors, range.first, range.end, range.m, uint32_t(check.n), uint32_t(t.baseA),
        uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, range.block,
        alpha.real, alpha.imag, beta.real, beta.imag);
    Ccsrgeam2SyncAllOrPipe(range.blocks);
    if (Ccsrgeam2AnyWordFlag(range.flags, range.blocks, warpErrors) || range.first == range.end) {
        return;
    }
    const uint32_t offsetC = range.first * kCcsrgeam2StagedOverlapSpan;
    DmaCommitColumnsAndValues((__gm__ int32_t *)colC + offsetC, reinterpret_cast<__ubuf__ const int32_t *>(stagedCols),
                              (__gm__ float *)valC + 2 * offsetC, stagedValues,
                              (range.end - range.first) * kCcsrgeam2StagedOverlapSpan);
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_mixed_med_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t maxEntries = 16384;
    alignas(32) __ubuf__ uint32_t stagedCols[maxEntries];
    alignas(32) __ubuf__ float stagedValues[2 * maxEntries];
    alignas(32) __ubuf__ uint32_t warpErrors[kCcsrgeam2MixedThreads / kCsrgeam2WarpSize];
    const uint32_t totalC = uint32_t(reinterpret_cast<__gm__ const int32_t *>(rowC)[t.m]) - uint32_t(t.baseC);
    if (totalC == uint32_t(t.m) * kCcsrgeam2StagedOverlapSpan &&
        t.itemsPerBlock * kCcsrgeam2StagedOverlapSpan <= maxEntries) {
        Ccsrgeam2RunMixedOverlap(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                 stagedCols, stagedValues, warpErrors, t, check);
    } else if (totalC == uint32_t(t.m) * kCsrgeam2WarpSize && t.itemsPerBlock * kCsrgeam2WarpSize <= maxEntries) {
        Ccsrgeam2RunMixed<false>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                 stagedCols, stagedValues, warpErrors, t, check);
    } else if (totalC == uint32_t(t.m) * (2 * kCsrgeam2WarpSize)) {
        const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
        asc_vf_call<Ccsrgeam2CheckDisjointW32>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, range.flags, warpErrors, range.first, range.end, range.m, uint32_t(check.n),
            uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, range.block);
        Ccsrgeam2Coefficient alpha{};
        Ccsrgeam2Coefficient beta{};
        if (!Ccsrgeam2FinishCheckAndReadScalars(range, warpErrors, t, alpha, beta)) {
            return;
        }
        asc_vf_call<Ccsrgeam2WriteDisjointW32>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)colA,
            (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, range.first, range.end, uint32_t(t.baseA), uint32_t(t.baseB),
            uint32_t(t.baseC), alpha.real, alpha.imag, beta.real, beta.imag);
    } else {
        Ccsrgeam2RunMixed<false>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                 stagedCols, stagedValues, warpErrors, t, check);
    }
}

extern "C" void ccsrgeam2_checked_mixed_med_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    ccsrgeam2_checked_mixed_med_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

template<uint32_t Mode>
__aicore__ inline void Ccsrgeam2RunW8(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, __ubuf__ uint32_t *warpErrors,
    const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check)
{
    const auto range = Ccsrgeam2PrepareCheckedRange(t, check);
    asc_vf_call<Ccsrgeam2CheckW8<Mode>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, range.flags, warpErrors, range.first, range.end, range.m, uint32_t(check.n),
        uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, range.block);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    if (!Ccsrgeam2FinishCheckAndReadScalars(range, warpErrors, t, alpha, beta)) {
        return;
    }
    asc_vf_call<Ccsrgeam2WriteW8<Mode>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)colA,
        (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ int32_t *)colC, (__gm__ float *)valC, range.first, range.end, uint32_t(t.baseA), uint32_t(t.baseB),
        uint32_t(t.baseC), alpha.real, alpha.imag, beta.real, beta.imag);
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_w8_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    alignas(32) __ubuf__ uint32_t warpErrors[kCcsrgeam2MixedThreads / kCsrgeam2WarpSize];
    AscendC::GlobalTensor<int32_t> rows;
    rows.SetGlobalBuffer((__gm__ int32_t *)rowC);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(rows[t.m]);
    const uint32_t totalC = uint32_t(rows.GetValue(t.m)) - uint32_t(t.baseC);
    if (totalC == uint32_t(t.m) * 16u) {
        Ccsrgeam2RunW8<2>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, warpErrors, t, check);
    } else if (totalC == uint32_t(t.m) * 12u) {
        Ccsrgeam2RunW8<1>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, warpErrors, t, check);
    } else {
        Ccsrgeam2RunW8<0>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, warpErrors, t, check);
    }
}

extern "C" void ccsrgeam2_checked_w8_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    ccsrgeam2_checked_w8_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
}

template<uint32_t Mode>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2CheckW32Group(
    bool active, bool firstInRow, uint32_t sub, uint32_t n,
    const uint32_t (&a)[4], const uint32_t (&b)[4])
{
    uint32_t low[4];
    uint32_t high[4];
    const bool useEqual = (Mode == 1) || (Mode == 2 && sub < 4u);
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        low[i] = useEqual ? a[i] : (b[i] < a[i] ? b[i] : a[i]);
        high[i] = useEqual ? a[i] : (b[i] > a[i] ? b[i] : a[i]);
    }
    const uint32_t prev = asc_shfl_up(high[3], 1);
    if (!active) {
        return false;
    }
    bool eqBad = false;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        eqBad |= useEqual ? (a[i] != b[i]) : (a[i] == b[i]);
    }
    return eqBad || high[3] >= n || high[0] >= low[1] || high[1] >= low[2] || high[2] >= low[3] ||
           (!firstInRow && low[0] <= prev);
}

template<uint32_t Mode>
__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2CheckW32Only(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputLimit, uint32_t block)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    constexpr uint32_t groupsPerRow = width / 4;
    constexpr uint32_t outWidth = Mode == 3 ? 64u : (Mode == 2 ? 48u : 32u);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    bool bad = m * outWidth > outputLimit || rowA[0] != int32_t(baseA) ||
               rowB[0] != int32_t(baseB) || rowC[0] != int32_t(baseC);
    for (uint32_t edge = first + tid; edge <= end; edge += 512u) {
        bad |= uint32_t(rowA[edge]) != edge * width + baseA ||
               uint32_t(rowB[edge]) != edge * width + baseB ||
               uint32_t(rowC[edge]) != edge * outWidth + baseC;
    }
    const auto *ca4 = reinterpret_cast<__gm__ const Ccsrgeam2Int4 *>(colA);
    const auto *cb4 = reinterpret_cast<__gm__ const Ccsrgeam2Int4 *>(colB);
    const uint32_t totalGroups = (end - first) * groupsPerRow;
    const uint32_t loopGroups = (totalGroups + width - 1u) & ~(width - 1u);
    const uint32_t sub = lane & (groupsPerRow - 1u);
    for (uint32_t g = tid; g < loopGroups; g += 512u) {
        const bool active = g < totalGroups;
        uint32_t a[4]{0, 0, 0, 0};
        uint32_t b[4]{0, 0, 0, 0};
        if (active) {
            const uint32_t idx4 = first * groupsPerRow + g;
            const Ccsrgeam2Int4 ra = ca4[idx4];
            const Ccsrgeam2Int4 rb = cb4[idx4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                a[i] = uint32_t(ra[i]) - baseA;
                b[i] = uint32_t(rb[i]) - baseB;
            }
        }
        bad |= Ccsrgeam2CheckW32Group<Mode>(active, sub == 0u, sub, n, a, b);
    }
    const uint32_t mask = asc_ballot(bad);
    if (!lane) {
        flags[block * 16u + (tid >> 5)] = mask ? 0u : Mode;
    }
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2WriteW32Pair(
    uint32_t pair, uint32_t x, uint32_t y, uint32_t baseC,
    Ccsrgeam2PackedValue va, Ccsrgeam2PackedValue vb,
    __gm__ int32_t *__restrict__ colC, __gm__ float *__restrict__ valC)
{
    const bool swap = y < x;
    const uint32_t low = swap ? y : x;
    const uint32_t high = swap ? x : y;
    const auto vl = swap ? vb : va;
    const auto vh = swap ? va : vb;
    const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
    const Ccsrgeam2PackedValues vals = {vl[0], vl[1], vh[0], vh[1]};
    reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC)[pair] = cols;
    reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC)[pair] = vals;
}

template<uint32_t Mode>
__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2WriteW32Only(
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ int32_t *__restrict__ colC, __gm__ float *__restrict__ valC,
    uint32_t first, uint32_t end, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint64_t alphaPtr, uint64_t betaPtr, float ar, float ai, float br, float bi)
{
    if (alphaPtr) {
        const auto a = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(alphaPtr);
        const auto b = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(betaPtr);
        ar = a[0];
        ai = a[1];
        br = b[0];
        bi = b[1];
    }
    constexpr uint32_t width = kCsrgeam2WarpSize;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    if constexpr (Mode == 1) {
        const uint32_t b2 = first * (width / 2);
        const uint32_t e2 = end * (width / 2);
        const int32_t delta = int32_t(baseC) - int32_t(baseA);
        const Ccsrgeam2PackedCols bias{delta, delta};
        const auto *ca2 = reinterpret_cast<__gm__ const Ccsrgeam2PackedCols *>(colA);
        auto *cc2 = reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC);
        const auto *va4 = reinterpret_cast<__gm__ const Ccsrgeam2Float4 *>(valA);
        const auto *vb4 = reinterpret_cast<__gm__ const Ccsrgeam2Float4 *>(valB);
        auto *vc4 = reinterpret_cast<__gm__ Ccsrgeam2Float4 *>(valC);
        for (uint32_t p = b2 + tid; p < e2; p += kCcsrgeam2MixedThreads) {
            cc2[p] = ca2[p] + bias;
            vc4[p] = Ccsrgeam2ScaleTwo(va4[p], ar, ai) + Ccsrgeam2ScaleTwo(vb4[p], br, bi);
        }
        return;
    }
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t x = uint32_t(colA[pos]) - baseA;
        const uint32_t y = uint32_t(colB[pos]) - baseB;
        const auto va = Ccsrgeam2ScaleAligned({ar, ai}, valA, int32_t(pos));
        const auto vb = Ccsrgeam2ScaleAligned({br, bi}, valB, int32_t(pos));
        if constexpr (Mode == 3) {
            Ccsrgeam2WriteW32Pair(pos, x, y, baseC, va, vb, colC, valC);
        } else if (lane < 16u) {
            const uint32_t out = (pos >> 5) * 48u + lane;
            colC[out] = int32_t(x + baseC);
            reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC)[out] = va + vb;
        } else {
            Ccsrgeam2WriteW32Pair((pos >> 5) * 24u + lane - 8u, x, y, baseC, va, vb, colC, valC);
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WarpSize) inline void Ccsrgeam2StoreFlag(
    __gm__ uint32_t *__restrict__ flags, uint32_t block, uint32_t value)
{
    if (threadIdx.x < 16u) {
        flags[block * 16u + threadIdx.x] = value;
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_check_w32_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR flagAddr,
    Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t totalC = uint32_t(reinterpret_cast<__gm__ const int32_t *>(rowC)[t.m]) - uint32_t(t.baseC);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t m = uint32_t(t.m);
    const uint32_t span = (m + blocks - 1u) / blocks;
    const uint32_t first = block * span < m ? block * span : m;
    const uint32_t end = first + span < m ? first + span : m;
    auto *flags = reinterpret_cast<__gm__ uint32_t *>(flagAddr);
    if (totalC == m * 64u) {
        asc_vf_call<Ccsrgeam2CheckW32Only<3>>(dim3{512}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, flags, first, end, m, uint32_t(check.n),
            uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, block);
    } else if (totalC == m * 48u) {
        asc_vf_call<Ccsrgeam2CheckW32Only<2>>(dim3{512}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, flags, first, end, m, uint32_t(check.n),
            uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, block);
    } else if (totalC == m * 32u) {
        asc_vf_call<Ccsrgeam2CheckW32Only<1>>(dim3{512}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, flags, first, end, m, uint32_t(check.n),
            uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC), check.disjointOutputLimit, block);
    } else {
        asc_vf_call<Ccsrgeam2StoreFlag>(dim3{kCsrgeam2WarpSize}, flags, block, 0u);
    }
}

extern "C" void ccsrgeam2_check_w32_kernel_do(GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC,
    GM_ADDR flags, const Ccsrgeam2TilingData &tiling, const Ccsrgeam2CheckedTiles &check,
    uint32_t blocks, void *stream)
{
    ccsrgeam2_check_w32_kernel<<<blocks, nullptr, stream>>>(rowA, colA, rowB, colB, rowC, flags, tiling, check);
}

extern "C" __global__ __aicore__ void ccsrgeam2_write_w32_kernel(
    GM_ADDR colA, GM_ADDR valA, GM_ADDR colB, GM_ADDR valB, GM_ADDR colC, GM_ADDR valC,
    Ccsrgeam2TilingData t, uint32_t mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t m = uint32_t(t.m);
    const uint32_t span = (m + blocks - 1u) / blocks;
    const uint32_t first = block * span < m ? block * span : m;
    const uint32_t end = first + span < m ? first + span : m;
    if (first >= end) {
        return;
    }
    if (mode == 3u) {
        asc_vf_call<Ccsrgeam2WriteW32Only<3>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)colA,
            (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, first, end, uint32_t(t.baseA), uint32_t(t.baseB),
            uint32_t(t.baseC), t.alphaPtr, t.betaPtr, t.alpha.real, t.alpha.imag, t.beta.real, t.beta.imag);
    } else if (mode == 2u) {
        asc_vf_call<Ccsrgeam2WriteW32Only<2>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)colA,
            (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, first, end, uint32_t(t.baseA), uint32_t(t.baseB),
            uint32_t(t.baseC), t.alphaPtr, t.betaPtr, t.alpha.real, t.alpha.imag, t.beta.real, t.beta.imag);
    } else {
        asc_vf_call<Ccsrgeam2WriteW32Only<1>>(dim3{kCcsrgeam2MixedThreads}, (__gm__ const int32_t *)colA,
            (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, first, end, uint32_t(t.baseA), uint32_t(t.baseB),
            uint32_t(t.baseC), t.alphaPtr, t.betaPtr, t.alpha.real, t.alpha.imag, t.beta.real, t.beta.imag);
    }
}

extern "C" void ccsrgeam2_write_w32_kernel_do(GM_ADDR colA, GM_ADDR valA, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &tiling, uint32_t mode,
    uint32_t blocks, void *stream)
{
    ccsrgeam2_write_w32_kernel<<<blocks, nullptr, stream>>>(colA, valA, colB, valB, colC, valC, tiling, mode);
}
