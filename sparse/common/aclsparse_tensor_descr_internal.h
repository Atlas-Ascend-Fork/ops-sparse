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
 * \file aclsparse_tensor_descr_internal.h
 * \brief 通用 N 维 Strided Tensor 描述符内部结构定义。
 */

#pragma once

#include <cstdint>
#include <acl/acl.h>
#include "cann_ops_sparse.h"

constexpr uint32_t kTensorDescrSignature = 0x54454E53U; // ASCII "TENS"，表示通用 Strided Tensor 描述符。
constexpr int32_t kAclSparseMaxTensorRank = 16;

// 通用 N 维 Strided Tensor 描述符内部结构。
struct aclSparseTensorDescr {
    uint32_t signature = kTensorDescrSignature;
    int32_t ndim = 0;
    int64_t shape[kAclSparseMaxTensorRank] = {};
    int64_t stride[kAclSparseMaxTensorRank] = {};
    aclDataType dataType = ACL_FLOAT;
    void* data = nullptr;
    int64_t storageOffset = 0;
    int32_t deviceId = 0;
    int64_t numel = 1;
};
