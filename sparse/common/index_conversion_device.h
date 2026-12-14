// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#ifndef OPS_SPARSE_INDEX_CONVERSION_DEVICE_H
#define OPS_SPARSE_INDEX_CONVERSION_DEVICE_H

#include "simt_api/device_atomic_functions.h"

namespace index_conversion {
__simt_callee__ __aicore__ inline int64_t Read(__gm__ const uint8_t *data, int64_t index, bool wide)
{
    if (wide) {
        return reinterpret_cast<__gm__ const int64_t *>(data)[index];
    }
    return reinterpret_cast<__gm__ const int32_t *>(data)[index];
}

__simt_callee__ __aicore__ inline void Write(__gm__ uint8_t *data, int64_t index, int64_t value, bool wide)
{
    if (wide) {
        reinterpret_cast<__gm__ int64_t *>(data)[index] = value;
    } else {
        reinterpret_cast<__gm__ int32_t *>(data)[index] = static_cast<int32_t>(value);
    }
}

__simt_callee__ __aicore__ inline void MarkInvalid(__gm__ int32_t *status)
{
    if (status != nullptr) {
        (void)asc_atomic_exch(status, 1);
    }
}
}

#endif
