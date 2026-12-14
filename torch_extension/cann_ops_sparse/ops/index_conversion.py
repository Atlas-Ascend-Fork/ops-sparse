# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import torch
from torch._C import _dispatch_has_kernel_for_dispatch_key as has_dispatch_kernel


def register(name, default, out):
    """Register the two overloads only where the native library supplies them."""
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        return None
    library = torch.library.Library("aten", "IMPL", "PrivateUse1")
    for schema, implementation in ((name, default), (name + ".out", out)):
        if not has_dispatch_kernel("aten::" + schema, "PrivateUse1"):
            library.impl(schema, implementation)
    return library
