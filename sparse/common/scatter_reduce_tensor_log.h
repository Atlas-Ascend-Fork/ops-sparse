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
#pragma once

#include <sstream>
#include <string>
#include "log/log.h"
#include "scatter_reduce_tensor.h"

namespace scatter_reduce_common {
inline std::string TensorViewValues(const aclsparseScatterReduceTensor& view)
{
    std::ostringstream values;
    values << "rank=" << view.rank << ",device=" << view.device
           << ",dtype=" << static_cast<int>(view.dtype) << ",storage_bytes=" << view.storage_bytes;
    return values.str();
}

inline bool InitTensorMetaWithLog(TensorMeta& meta, const aclsparseScatterReduceTensor* view,
                                  int32_t maxRank, const char* entityName, const char* paramName)
{
    const char* error = "invalid tensor view";
    int64_t invalidDim = -1;
    int64_t invalidValue = 0;
    if (meta.Init(view, maxRank, &error, &invalidDim, &invalidValue)) {
        return true;
    }
    if (view == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(entityName, paramName);
        return false;
    }
    std::string values = TensorViewValues(*view);
    if (invalidDim >= 0) {
        values += ",dim=" + std::to_string(invalidDim) + ",value=" + std::to_string(invalidValue);
    }
    const std::string reason = std::string(error) +
        "; require rank in [0," + std::to_string(maxRank) +
        "], device/shape/strides >= 0, int64 element count and offset, valid nonempty storage";
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(entityName, paramName, values.c_str(), reason.c_str());
    return false;
}
} // namespace scatter_reduce_common
