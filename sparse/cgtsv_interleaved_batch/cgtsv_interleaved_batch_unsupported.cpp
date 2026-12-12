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
 * \file cgtsv_interleaved_batch_unsupported.cpp
 * \brief 非目标架构的后端兜底：workspace 布局沿用与架构无关的公式，下发返回 NOT_SUPPORTED。
 */

#include "cgtsv_interleaved_batch_backend.h"
#include "cgtsv_interleaved_batch_workspace.h"

#if !defined(OPS_SPARSE_CGTSV_INTERLEAVED_BATCH_ARCH35)
aclsparseStatus_t CgtsvInterleavedBatchWorkspaceBytes(int algo, int m, int batchCount, size_t &bytes)
{
    // No AI Vector core count is meaningful here; the layout only depends on the core count
    // through the in-flight slot bound, which the unsupported build never launches.
    uint32_t activeThreads = 0;
    if (!cgtsv_interleaved_batch::WorkspaceBytes(algo, m, batchCount, 1u, bytes, activeThreads)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t CgtsvInterleavedBatchDispatch(aclsparseHandle_t, int, int,
    aclsparseComplex64 *, aclsparseComplex64 *, aclsparseComplex64 *, aclsparseComplex64 *, int, void *)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}
#endif
