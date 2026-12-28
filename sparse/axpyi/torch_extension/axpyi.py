# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Register ``torch_npu.sparse.aclsparse_axpyi`` on top of ``aclsparseAxpyi``.

    out = y; out[x_ind[k]] += alpha * x_val[k]        (k in [0, nnz))

``y`` is never written: the operator returns a new dense vector that starts as a
copy of ``y``. Non-contiguous inputs are made contiguous first; a non-contiguous
``y`` is turned into an independent buffer by ``.contiguous()``, so that buffer
is used directly and the full-length copy is skipped.

Every supported dtype (FP32/FP16/BF16) runs in a single kernel launch with
O(nnz) work: arch35 uses the SIMT kernel and arch22 uses either the FP32 atomic
path (FP32) or the native 2-byte gather/add/store path, with no full-length
FP32 working-buffer casts.
"""

from __future__ import annotations

__all__ = ["aclsparse_axpyi"]

import weakref

import torch

from cann_ops_sparse.op_builder import OpBuilder

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_INDEX_DTYPES = (torch.int32, torch.int64)


class AxpyiOpBuilder(OpBuilder):
    """JIT builder for the aclsparseAxpyi C++ wrapper."""

    def __init__(self) -> None:
        super().__init__("axpyi", category="sparse")

    def sources(self) -> list[str]:
        return ["csrc/sparse/axpyi/axpyi.cpp"]


_AXPYI_OP_BUILDER = AxpyiOpBuilder()


def _check_inputs(alpha: float, x_val: torch.Tensor, x_ind: torch.Tensor, y: torch.Tensor) -> None:
    """Reject every input the kernel cannot honour, before any device work."""
    if isinstance(alpha, torch.Tensor) or not isinstance(alpha, (int, float)):
        raise ValueError(f"aclsparse_axpyi expects a Python scalar alpha, got {type(alpha).__name__}")
    for name, tensor in (("x_val", x_val), ("x_ind", x_ind), ("y", y)):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"aclsparse_axpyi expects a torch.Tensor for {name}")
        if tensor.dim() != 1:
            raise ValueError(f"aclsparse_axpyi expects 1-D {name}, got {tensor.dim()} dimensions")
    if not (x_val.device == x_ind.device == y.device):
        raise RuntimeError(
            "aclsparse_axpyi requires x_val, x_ind and y on the same device, got "
            f"{x_val.device}, {x_ind.device}, {y.device}"
        )
    if y.device.type != "npu":
        raise RuntimeError(f"aclsparse_axpyi requires NPU tensors, got {y.device}")
    if x_val.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            "aclsparse_axpyi supports float32/float16/bfloat16 values, got "
            f"{x_val.dtype}"
        )
    if y.dtype != x_val.dtype:
        raise RuntimeError(
            f"aclsparse_axpyi requires y.dtype == x_val.dtype, got {y.dtype} and {x_val.dtype}"
        )
    if x_ind.dtype not in _INDEX_DTYPES:
        raise RuntimeError(
            f"aclsparse_axpyi supports int32/int64 indices, got {x_ind.dtype}"
        )
    if x_val.numel() != x_ind.numel():
        raise RuntimeError(
            f"aclsparse_axpyi requires nnz(x_val) == nnz(x_ind), got "
            f"{x_val.numel()} and {x_ind.numel()}"
        )
    if x_val.requires_grad or y.requires_grad:
        raise RuntimeError(
            "aclsparse_axpyi is forward-only and does not register autograd; "
            "detach the inputs first (e.g. x_val.detach(), y.detach()) or pass "
            "tensors with requires_grad=False"
        )


_INDEX_CHECK_CACHE = {}
_INDEX_CHECK_SERIAL = 0


def _check_index_range(x_ind: torch.Tensor, size: int) -> None:
    """Reject out-of-range indices; the verdict is cached per live tensor state.

    A range check needs one device-to-host sync on the first call; repeated
    calls with the same unmodified index tensor reuse the cached verdict so the
    steady-state path stays free of extra launches or synchronisation. The cache
    entry holds only a weak reference plus the tensor's data pointer, version
    and size, and is keyed by a monotonic serial so a dead tensor's callback can
    never evict a newer tensor that reuses the same Python id.
    """
    global _INDEX_CHECK_SERIAL
    if x_ind.numel() == 0:
        return
    try:
        version = getattr(x_ind, "_version")
    except RuntimeError:  # inference tensors have no version counter
        version = None
    data_ptr = x_ind.data_ptr()
    slot = id(x_ind)
    old = _INDEX_CHECK_CACHE.get(slot)
    cache_hit = False
    if old is not None and version is not None and old[0]() is x_ind:
        cache_hit = old[1] == version and old[2] == size
        cache_hit = cache_hit and old[3] == data_ptr
    if cache_hit:
        return
    if bool(((x_ind < 0) | (x_ind >= size)).any().item()):
        lowest = int(x_ind.min().item())
        highest = int(x_ind.max().item())
        raise RuntimeError(
            f"aclsparse_axpyi index out of range [0, {size}): min={lowest}, max={highest}"
        )
    if version is not None:
        if len(_INDEX_CHECK_CACHE) > 8192:
            _INDEX_CHECK_CACHE.clear()
        _INDEX_CHECK_SERIAL += 1
        serial = _INDEX_CHECK_SERIAL

        def _drop(ref, _slot=slot, _serial=serial):
            entry = _INDEX_CHECK_CACHE.get(_slot)
            if entry is not None and entry[4] == _serial:
                _INDEX_CHECK_CACHE.pop(_slot, None)

        _INDEX_CHECK_CACHE[slot] = (weakref.ref(x_ind, _drop), version, size, data_ptr, serial)


def aclsparse_axpyi(
    alpha: float,
    x_val: torch.Tensor,
    x_ind: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Return ``y`` with ``alpha * x_val[k]`` added at ``x_ind[k]`` for every k."""
    _check_inputs(alpha, x_val, x_ind, y)
    alpha = float(alpha)
    _check_index_range(x_ind, y.numel())

    # A non-contiguous y becomes an independent buffer here, which is exactly the
    # buffer the operator may write into; a contiguous y still needs one copy
    # because the caller's tensor must not be modified.
    base = y if y.is_contiguous() else y.contiguous()
    if x_val.numel() == 0 or alpha == 0.0:
        # alpha = 0 must be bit-exact (no +0/-0 flip); skipping the kernel also
        # saves a launch on this common degenerate case.
        return base.clone() if base is y else base

    values = x_val if x_val.is_contiguous() else x_val.contiguous()
    indices = x_ind if x_ind.is_contiguous() else x_ind.contiguous()

    # One launch, O(nnz) work for every dtype: arch35 handles 2-byte types in
    # the SIMT kernel; arch22 uses the FP32 atomic path for FP32 and the native
    # 2-byte gather/add/store path (FP32 add, single final rounding) for
    # FP16/BF16. No full-length cast kernels are needed.
    out = base.clone() if base is y else base
    _AXPYI_OP_BUILDER.load().axpyi(alpha, values, indices, out, 0)
    return out


TORCH_NPU_SPARSE_FACADE_APIS = {"aclsparse_axpyi": aclsparse_axpyi}
