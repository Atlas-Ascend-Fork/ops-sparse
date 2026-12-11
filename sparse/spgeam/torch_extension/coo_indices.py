# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Device-side COO row compression for sparse compressed tensor backward."""

import torch


def coo_to_csr(rows, size, *, out_int32=False, out=None):
    if rows.ndim > 1 or rows.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("COO row indices must be an integer vector or scalar")
    if size < 0:
        raise RuntimeError("CSR row count must be non-negative")
    dtype = torch.int32 if out_int32 else torch.int64
    if out is not None and (out.dtype != dtype or out.device != rows.device):
        raise RuntimeError("CSR row pointer has incompatible output dtype or device")
    if rows.numel() == 0:
        if out is None:
            return torch.zeros(size + 1, device=rows.device, dtype=dtype)
        return out.resize_(size + 1).zero_()
    # Count entries at the next row boundary. The inclusive prefix sum is
    # the CSR row pointer, including gaps before, between and after entries.
    indices = rows.reshape(-1).to(torch.int64)
    valid = (indices >= 0) & (indices < size)
    counts = torch.zeros(size + 1, dtype=torch.int64, device=rows.device)
    counts.scatter_add_(0, torch.where(valid, indices + 1, torch.zeros_like(indices)), valid.to(torch.int64))
    result = counts.cumsum(0, dtype=dtype)
    if out is None:
        return result
    return out.resize_(result.shape).copy_(result)


def register_coo_index_conversion(library):
    has_kernel = getattr(getattr(torch, "_C"), "_dispatch_has_kernel_for_dispatch_key")
    for schema in ("_convert_indices_from_coo_to_csr", "_convert_indices_from_coo_to_csr.out"):
        if not has_kernel("aten::" + schema, "PrivateUse1"):
            library.impl(schema, coo_to_csr, "PrivateUse1")
