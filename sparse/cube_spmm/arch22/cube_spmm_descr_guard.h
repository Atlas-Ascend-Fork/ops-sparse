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

#ifndef CUBE_SPMM_DESCR_GUARD_H_
#define CUBE_SPMM_DESCR_GUARD_H_

#include <memory>
#include <mutex>
#include "cann_ops_sparse.h"

namespace cube_spmm {

struct DescriptorState;

// Lookup never dereferences an unregistered pointer. Hold the per-object lock
// through each API call so destruction cannot race with a consuming operation.
class DescriptorGuard {
public:
    explicit DescriptorGuard(aclsparseConstCubeSpmmMatDescr_t descr);
    bool IsValid() const;
    void Retire(aclsparseConstCubeSpmmMatDescr_t descr);

private:
    std::shared_ptr<DescriptorState> state_;
    std::unique_lock<std::mutex> lock_;
};

aclsparseStatus_t RegisterDescriptor(aclsparseConstCubeSpmmMatDescr_t descr);

}  // namespace cube_spmm
#endif  // CUBE_SPMM_DESCR_GUARD_H_
