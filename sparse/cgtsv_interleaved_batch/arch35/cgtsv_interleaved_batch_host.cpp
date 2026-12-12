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
 * \file cgtsv_interleaved_batch_host.cpp
 * \brief aclsparseCgtsvInterleavedBatch arch35 后端：在飞系统规划、tiling 与 kernel 下发（SIMT 模型）。
 *
 * workspace 查询与求解共用同一个布局函数（同 algo / m / batchCount → 同字节数）：
 * 在飞系统数 = 活跃线程数 = scratch 槽数；超出部分由线程以 grid-stride 方式分轮处理。
 */

#include <algorithm>
#include <cstdint>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "../cgtsv_interleaved_batch_backend.h"
#include "../cgtsv_interleaved_batch_workspace.h"
#include "cgtsv_interleaved_batch_kernel.h"

namespace {
constexpr const char *kApiTag = "aclsparseCgtsvInterleavedBatch";
static_assert(kCgtsvInterleavedBatchMaxThreads == cgtsv_interleaved_batch::kMaxThreadsPerBlock,
    "the launch hint and the grid planner must agree on the block width bound");
static_assert(kCgtsvInterleavedBatchUbMaxThreads == cgtsv_interleaved_batch::kUbMaxSystemsPerBlock,
    "the UB launch hint and the resident planner must agree on the block width bound");

// Shared by the workspace query and the dispatch: same inputs give the same byte count.
aclsparseStatus_t BuildLayout(int algo, int m, int batchCount, size_t &bytes, CgtsvInterleavedBatchTilingData &tiling)
{
    const uint32_t cores = GetAivCoreCount();
    uint32_t activeThreads = 0;
    if (cores == 0) {
        OP_LOGE(kApiTag, "failed to query available AIV core count");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    if (!cgtsv_interleaved_batch::WorkspaceBytes(algo, m, batchCount, cores, bytes, activeThreads)) {
        OP_LOGE(kApiTag, "workspace layout failed: algo=%d m=%d batchCount=%d cores=%u", algo, m, batchCount, cores);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    tiling = CgtsvInterleavedBatchTilingData{};
    tiling.algo = algo;
    tiling.m = m;
    tiling.batchCount = batchCount;
    tiling.activeThreads = static_cast<int32_t>(activeThreads);
    uint32_t systemsPerBlock = 0;
    uint32_t groups = 0;
    if (cgtsv_interleaved_batch::PlanResident(m, batchCount, cores, systemsPerBlock, groups)) {
        // On-chip path: one block per group of systems, groups dealt round-robin to the cores.
        tiling.resident = 1;
        tiling.systemsPerBlock = static_cast<int32_t>(systemsPerBlock);
        tiling.groups = static_cast<int32_t>(groups);
        tiling.blocks = std::min(cores, groups);
        tiling.threads = systemsPerBlock;
        return ACL_SPARSE_STATUS_SUCCESS;
    }
    uint32_t blocks = 0;
    uint32_t threads = 0;
    cgtsv_interleaved_batch::PlanGrid(activeThreads, cores, blocks, threads);
    tiling.blocks = blocks;
    tiling.threads = threads;
    // The scratch slot count must never exceed the threads the grid actually provides.
    tiling.activeThreads = static_cast<int32_t>(std::min<uint32_t>(tiling.activeThreads, blocks * threads));
    return ACL_SPARSE_STATUS_SUCCESS;
}
}  // namespace

aclsparseStatus_t CgtsvInterleavedBatchWorkspaceBytes(int algo, int m, int batchCount, size_t &bytes)
{
    CgtsvInterleavedBatchTilingData tiling{};
    return BuildLayout(algo, m, batchCount, bytes, tiling);
}

aclsparseStatus_t CgtsvInterleavedBatchDispatch(aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace)
{
    aclrtStream stream = nullptr;
    aclsparseStatus_t status = aclsparseGetStream(handle, &stream);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kApiTag, "aclsparseGetStream failed: status=%d", static_cast<int>(status));
        return status;
    }
    size_t bytes = 0;
    CgtsvInterleavedBatchTilingData tiling{};
    status = BuildLayout(algo, m, batchCount, bytes, tiling);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    OP_LOGI(kApiTag, "launch: algo=%d, m=%d, batchCount=%d, workspace=%zu bytes, path=%s, blocks=%u, threads=%u, activeThreads=%d",
        algo, m, batchCount, bytes, tiling.resident != 0 ? "ub" : "gm", tiling.blocks, tiling.threads, tiling.activeThreads);

    // Clear -> launch -> peek: a sticky earlier error must not be attributed to this launch.
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (tiling.resident != 0) {
        cgtsv_interleaved_batch_ub_kernel_do(reinterpret_cast<GM_ADDR>(dl), reinterpret_cast<GM_ADDR>(d),
            reinterpret_cast<GM_ADDR>(du), reinterpret_cast<GM_ADDR>(x), tiling, stream);
    } else {
        cgtsv_interleaved_batch_kernel_do(reinterpret_cast<GM_ADDR>(dl), reinterpret_cast<GM_ADDR>(d),
            reinterpret_cast<GM_ADDR>(du), reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(workspace), tiling,
            stream);
    }
    const aclError enqueueStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (enqueueStatus != ACL_SUCCESS) {
        OP_LOGE(kApiTag, "kernel enqueue failed: %d", static_cast<int>(enqueueStatus));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}
