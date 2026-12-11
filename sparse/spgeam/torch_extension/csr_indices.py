# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Device-side CSR index expansion used by sparse compressed tensor backward."""

import torch


def csr_to_coo(crow_indices, col_indices, *, out_int32=False, transpose=False, out=None):
    dtype = torch.int32 if out_int32 else torch.int64
    device = crow_indices.device
    if crow_indices.dtype not in (torch.int32, torch.int64) or col_indices.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("CSR indices must have int32 or int64 dtype")
    if crow_indices.ndim == 0 or col_indices.ndim == 0 or crow_indices.shape[:-1] != col_indices.shape[:-1]:
        raise RuntimeError("CSR row and column indices must have matching batch dimensions")
    if col_indices.device != device:
        raise RuntimeError("CSR index conversion has incompatible output dtype or device")
    if out is not None and (out.device != device or out.dtype != dtype):
        raise RuntimeError("CSR index conversion has incompatible output dtype or device")

    batch = col_indices.shape[:-1]
    nnz = col_indices.shape[-1]
    if col_indices.numel() == 0:
        shape = (len(batch) + 2, 0)
        return torch.empty(shape, dtype=dtype, device=device) if out is None else out.resize_(shape)

    # At each stored entry, the count of preceding row ends is its row.
    # Repeated ends account for empty rows without filling the dense matrix.
    ends = crow_indices[..., 1:].to(torch.int64)
    counts = torch.zeros((*batch, nnz + 1), dtype=torch.int64, device=device)
    counts.scatter_add_(-1, ends, torch.ones_like(ends))
    rows = counts.cumsum(-1, dtype=dtype)[..., :nnz].reshape(-1)
    columns = col_indices.to(dtype).reshape(-1)
    coords = []
    for axis, size in enumerate(batch):
        view = [1] * col_indices.ndim
        view[axis] = size
        component = torch.arange(size, dtype=dtype, device=device)
        coords.append(component.reshape(view).expand(col_indices.shape).reshape(-1))
    coords.extend((columns, rows) if transpose else (rows, columns))
    return torch.stack(coords, out=out)


def register_csr_index_conversion(library):
    # Preserve a vendor implementation when the installed torch_npu supplies it.
    has_kernel = getattr(getattr(torch, "_C"), "_dispatch_has_kernel_for_dispatch_key")
    for schema in ("_convert_indices_from_csr_to_coo", "_convert_indices_from_csr_to_coo.out"):
        if not has_kernel("aten::" + schema, "PrivateUse1"):
            library.impl(schema, csr_to_coo, "PrivateUse1")
