# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Validate compressed sparse index invariants on the input device."""

import torch


def _check_index_limits(dtype, is_crow, cdim, dim, nnz):
    limit = torch.iinfo(dtype).max
    rows, cols = (cdim, dim) if is_crow else (dim, cdim)
    for name, value in (("row dimension", rows), ("column dimension", cols), ("nnz", nnz)):
        if value > limit:
            raise RuntimeError(f"{name} = {value} exceeds {dtype} index limit {limit}")


def validate_compressed_indices(is_crow, compressed_idx, plain_idx, cdim, dim, nnz):
    if min(cdim, dim, nnz) < 0 or compressed_idx.ndim == 0 or plain_idx.ndim == 0:
        raise RuntimeError("Compressed sparse index shapes do not match the matrix metadata")
    if (compressed_idx.shape[:-1] != plain_idx.shape[:-1]
            or compressed_idx.shape[-1] != cdim + 1 or plain_idx.shape[-1] != nnz):
        raise RuntimeError("Compressed sparse index shapes do not match the matrix metadata")
    if (compressed_idx.device != plain_idx.device or compressed_idx.dtype != plain_idx.dtype
            or compressed_idx.dtype not in (torch.int32, torch.int64)):
        raise RuntimeError("Compressed sparse indices require a common device and integer index dtype")
    _check_index_limits(compressed_idx.dtype, is_crow, cdim, dim, nnz)
    if compressed_idx.numel() == 0:  # Empty batch
        return
    if nnz == 0:
        valid = (compressed_idx == 0).all()
    else:
        start = compressed_idx[..., :-1]
        end = compressed_idx[..., 1:]
        valid = ((compressed_idx[..., 0] == 0).all() & (compressed_idx[..., -1] == nnz).all()
                 & (end >= start).all() & (plain_idx >= 0).all() & (plain_idx < dim).all())
        if nnz > 1:
            # An entry may restart its column ordering only at a row boundary.
            # Clamp malformed ends for the scatter, while the pointer checks above
            # retain their invalid result and cause the required error below.
            ends = end.clamp(0, nnz).to(torch.int64)
            boundaries = torch.zeros((*plain_idx.shape[:-1], nnz + 1), device=plain_idx.device, dtype=torch.int64)
            boundaries.scatter_add_(-1, ends, torch.ones_like(ends))
            ordered = (boundaries[..., 1:nnz] != 0) | (plain_idx[..., 1:] > plain_idx[..., :-1])
            valid = valid & ordered.all()
    # The host reads the single validation result required to raise a Python error.
    if not valid.item():
        layout = "CSR" if is_crow else "CSC"
        raise RuntimeError(f"Invalid {layout} compressed pointers or unsorted, duplicate, or out-of-range indices")


def register_sparse_validation(library):
    schema = "_validate_compressed_sparse_indices"
    has_kernel = getattr(getattr(torch, "_C"), "_dispatch_has_kernel_for_dispatch_key")
    if not has_kernel("aten::" + schema, "PrivateUse1"):
        library.impl(schema, validate_compressed_indices, "PrivateUse1")
