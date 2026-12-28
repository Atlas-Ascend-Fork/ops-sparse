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

#ifndef AXPYI_H_
#define AXPYI_H_

#include <stdint.h>

#include "cann_ops_sparse.h"
#include "aclsparse_descr_internal.h"

//! \brief 将 const SpVec 描述符转为内部结构体指针（解除 const，仅读用途）。
//!
//! vecX 按 aclsparseConstSpVecDescr_t 声明（const），const 解除统一在此完成，
//! 禁止在业务代码中直接 const_cast。
inline struct aclsparseSpVecDescr *AxpyiToSpVecInner(aclsparseConstSpVecDescr_t desc)
{
    return const_cast<struct aclsparseSpVecDescr *>(
        reinterpret_cast<const struct aclsparseSpVecDescr *>(desc));
}

#endif // AXPYI_H_
