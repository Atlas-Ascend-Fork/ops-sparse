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

#include "cann_ops_sparse.h"

#ifndef OPS_SPARSE_SCATTER_REDUCE_ARCH35
extern "C" {
aclsparseStatus_t aclSparseScatterReduceGetWorkspaceSize(
    aclsparseHandle_t, const aclsparseScatterReduceTensor*, int64_t,
    const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*,
    bool, bool, const aclsparseScatterReduceTensor*, size_t*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterReduceSetDeterministic(aclsparseHandle_t, bool)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterReduce_sum(
    aclsparseHandle_t, const aclsparseScatterReduceTensor*, int64_t,
    const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*,
    bool, const aclsparseScatterReduceTensor*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterReduce_mean(
    aclsparseHandle_t, const aclsparseScatterReduceTensor*, int64_t,
    const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*,
    bool, const aclsparseScatterReduceTensor*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterGather(aclsparseHandle_t, const aclsparseScatterReduceTensor*,
    int64_t, const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterZero(aclsparseHandle_t, const aclsparseScatterReduceTensor*,
    int64_t, const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}

aclsparseStatus_t aclSparseScatterReduceBackward(aclsparseHandle_t, const aclsparseScatterReduceTensor*,
    int64_t, const aclsparseScatterReduceTensor*, bool, bool,
    const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*)
{
    return ACL_SPARSE_STATUS_NOT_SUPPORTED;
}
}  // extern "C"
#endif
