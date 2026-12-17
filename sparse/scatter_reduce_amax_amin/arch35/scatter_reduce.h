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
 * \file scatter_reduce.h
 * \brief aclSparseScatterReduce_{amax,amin} Host 侧辅助函数与描述符转换。
 */

#pragma once

#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"
#include "aclsparse_tensor_descr_internal.h"

inline struct aclsparseContext* ScatterReduceToInternalHandle(aclsparseHandle_t handle)
{
    return reinterpret_cast<struct aclsparseContext*>(handle);
}

inline const struct aclSparseTensorDescr* ScatterReduceToConstTensor(aclSparseConstTensorDescr_t desc)
{
    return reinterpret_cast<const struct aclSparseTensorDescr*>(desc);
}

inline struct aclSparseTensorDescr* ScatterReduceToTensor(aclSparseTensorDescr_t desc)
{
    return reinterpret_cast<struct aclSparseTensorDescr*>(desc);
}
