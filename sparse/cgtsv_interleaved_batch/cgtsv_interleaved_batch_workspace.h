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
 * \file cgtsv_interleaved_batch_workspace.h
 * \brief aclsparseCgtsvInterleavedBatch workspace layout and launch geometry, shared by the
 *        workspace query and the solve entry points.
 */

#ifndef CGTSV_INTERLEAVED_BATCH_WORKSPACE_H_
#define CGTSV_INTERLEAVED_BATCH_WORKSPACE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cgtsv_interleaved_batch {
constexpr size_t kWorkspaceAlignment = 128;
constexpr size_t kComplexBytes = 8;
// Performance hint only: one core's in-flight scratch is sized to stay inside its 128 KB data cache.
constexpr size_t kPerCoreScratchBytes = 128u * 1024u;
// Upper bound of the workspace. 8 MiB keeps the caller's extra memory small for every batch size (the
// workspace does not grow with batchCount) and lets the whole workspace stay resident in the on-chip L2.
constexpr size_t kMaxWorkspaceBytes = 8ull * 1024ull * 1024ull;
// SIMT VF stack budget is (248 KB - 128 KB) / threads per block: 256 threads leave ~480 B per thread,
// 512 would leave 240 B and the LU/QR frames do not fit (second-round systems came back wrong).
constexpr uint32_t kMaxThreadsPerBlock = 256u;
constexpr int kAlgoMin = 0;
constexpr int kAlgoMax = 2;

inline bool CheckedMultiply(size_t a, size_t b, size_t &out)
{
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

// Scratch one system needs for its whole row range: Thomas keeps q, LU and QR keep q plus two bands.
inline bool ScratchBytesPerSystem(int algo, int m, size_t &bytes)
{
    const size_t arrays = algo == 0 ? 1u : 3u;
    return algo >= kAlgoMin && algo <= kAlgoMax && m >= 1 &&
        CheckedMultiply(arrays * kComplexBytes, static_cast<size_t>(m), bytes);
}

// In-flight systems = active threads. Every system fits at once while the batch is small enough;
// otherwise the count is the largest value that keeps the load balanced across cores and the
// workspace within its bound.
inline uint32_t PlanActiveThreads(size_t scratchPerSystem, int batchCount, uint32_t cores)
{
    const uint64_t batch = static_cast<uint64_t>(batchCount);
    const uint64_t coreCount = cores;
    if (scratchPerSystem == 0) {
        // Not reachable through ScratchBytesPerSystem (m >= 1 gives at least 8 bytes): one system per thread.
        return static_cast<uint32_t>(std::min(batch, coreCount * kMaxThreadsPerBlock));
    }
    const uint64_t heuristicPerCore = std::max<uint64_t>(1u, kPerCoreScratchBytes / scratchPerSystem);
    if (batch <= coreCount * heuristicPerCore) {
        return static_cast<uint32_t>(batch);
    }
    const uint64_t boundSlots = (kMaxWorkspaceBytes - kWorkspaceAlignment) / scratchPerSystem;
    if (boundSlots < coreCount) {
        // One system already exceeds the bound: one system per core, the workspace may exceed it.
        return static_cast<uint32_t>(std::min(batch, coreCount));
    }
    const uint64_t rounds = (batch + boundSlots - 1) / boundSlots;
    const uint64_t balancedPerCore = (batch + coreCount * rounds - 1) / (coreCount * rounds);
    const uint64_t perCore = std::max(heuristicPerCore, balancedPerCore);
    const uint64_t active = std::min(std::min(batch, boundSlots), coreCount * perCore);
    return static_cast<uint32_t>(std::min(active, coreCount * kMaxThreadsPerBlock));
}

// Grid for the planned in-flight systems. The slot count can only shrink here: when the block width
// hits its bound the grid has fewer threads than planned slots, and the systems beyond blocks * threads
// are covered by the grid-stride loop of a later round instead of a slot of their own.
inline void PlanGrid(uint32_t &activeThreads, uint32_t cores, uint32_t &blocks, uint32_t &threads)
{
    uint32_t gridBlocks = std::min(cores, (activeThreads + 31u) / 32u);
    if (gridBlocks == 0u) {
        // cores == 0 or nothing in flight: one block is still launched.
        gridBlocks = 1u;
    }
    const uint32_t perBlock = (activeThreads + gridBlocks - 1u) / gridBlocks;
    uint32_t blockThreads = ((perBlock + 31u) / 32u) * 32u;
    blockThreads = std::max(std::min(blockThreads, kMaxThreadsPerBlock), 32u);
    blocks = gridBlocks;
    threads = blockThreads;
    activeThreads = std::min(activeThreads, gridBlocks * blockThreads);
}

// UB-resident path: whole systems are staged in a static on-chip arena, so nothing on the per-row
// path touches GM. The arena holds 7 planes (4 inputs + 3 intermediate) of m x systemsPerBlock values.
// The path is taken only when every group of systems gets a block of its own (groups <= cores): a block
// that has to run two groups serially is slower than the GM path, which spreads the batch over all threads.
constexpr size_t kUbArenaBytes = 120u * 1024u;
constexpr uint32_t kUbPlanes = 7u;
constexpr uint32_t kUbMaxSystemsPerBlock = 64u;

// Returns true and fills systemsPerBlock / groups when the on-chip path applies.
inline bool PlanResident(int m, int batchCount, uint32_t cores, uint32_t &systemsPerBlock, uint32_t &groups)
{
    systemsPerBlock = 0;
    groups = 0;
    const size_t perSystem = kUbPlanes * kComplexBytes * static_cast<size_t>(m);
    if (perSystem > kUbArenaBytes) {
        return false;
    }
    uint32_t width = static_cast<uint32_t>(kUbArenaBytes / perSystem);
    if (width > kUbMaxSystemsPerBlock) {
        width = kUbMaxSystemsPerBlock;
    }
    uint32_t power = 1u;
    while (power * 2u <= width) {
        power *= 2u;
    }
    const uint32_t count = (static_cast<uint32_t>(batchCount) + power - 1u) / power;
    if (count > cores) {
        return false;
    }
    systemsPerBlock = power;
    groups = count;
    return true;
}

// Single source for the workspace query and the solve call: the same algo, m and batchCount
// always give the same byte count.
inline bool WorkspaceBytes(int algo, int m, int batchCount, uint32_t cores, size_t &bytes, uint32_t &activeThreads)
{
    bytes = 0;
    activeThreads = 0;
    size_t scratchPerSystem = 0;
    if (cores == 0 || batchCount < 1 || !ScratchBytesPerSystem(algo, m, scratchPerSystem)) {
        return false;
    }
    activeThreads = PlanActiveThreads(scratchPerSystem, batchCount, cores);
    uint32_t blocks = 0;
    uint32_t threads = 0;
    PlanGrid(activeThreads, cores, blocks, threads);
    size_t rawBytes = 0;
    if (!CheckedMultiply(scratchPerSystem, activeThreads, rawBytes)) {
        return false;
    }
    bytes = ((rawBytes + kWorkspaceAlignment - 1u) / kWorkspaceAlignment) * kWorkspaceAlignment;
    return true;
}
}  // namespace cgtsv_interleaved_batch

#endif  // CGTSV_INTERLEAVED_BATCH_WORKSPACE_H_
