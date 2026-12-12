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
 * \file cgtsv_interleaved_batch_backend.h
 * \brief aclsparseCgtsvInterleavedBatch 架构后端约定：公共 Host 仅持有两个 C 入口，
 *        被选中的架构提供 workspace 布局与 kernel 下发。
 */

#ifndef ACLSPARSE_CGTSV_INTERLEAVED_BATCH_BACKEND_H_
#define ACLSPARSE_CGTSV_INTERLEAVED_BATCH_BACKEND_H_

#include <cstddef>

#include "cann_ops_sparse.h"

aclsparseStatus_t CgtsvInterleavedBatchWorkspaceBytes(int algo, int m, int batchCount, size_t &bytes);

aclsparseStatus_t CgtsvInterleavedBatchDispatch(aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace);

#endif  // ACLSPARSE_CGTSV_INTERLEAVED_BATCH_BACKEND_H_
