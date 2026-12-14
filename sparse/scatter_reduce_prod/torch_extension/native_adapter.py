# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""DECEMBER_NPU_ADAPTER implementation calling exported aclSparseScatterReduce_prod."""

import torch
from scatter_reduce_prod import load_extension

import torch_npu  # noqa: F401


def _move_strided(tensor: torch.Tensor, device: str) -> torch.Tensor:
    moved = tensor.to(device)
    if moved.stride() != tensor.stride():
        out = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=device)
        out.copy_(tensor)
        return out
    return moved


def _view_like(values: torch.Tensor, shape, strided: bool) -> torch.Tensor:
    values = values.reshape(shape)
    if not strided or not shape:
        return values.clone()
    padded_shape = list(shape)
    padded_shape[-1] *= 2
    storage = torch.full(padded_shape, 19, dtype=values.dtype, device=values.device)
    view = storage[..., ::2]
    view.copy_(values)
    return view


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    dtype_map = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    bit_dtype = dtype_map.get(left.element_size())
    if bit_dtype is None:
        return False
    return torch.equal(left.detach().cpu().view(bit_dtype), right.detach().cpu().view(bit_dtype))


def execute(name, spec, data, device_id):
    """Execute native aclSparseScatterReduce_prod on target NPU device."""
    del name
    if spec.get("symbol") != "aclSparseScatterReduce_prod":
        raise RuntimeError(f"Unsupported symbol for scatter_prod adapter: {spec.get('symbol')}")
    ext = load_extension()
    device = f"npu:{device_id}"
    with torch.npu.device(device_id):
        initial = _move_strided(data.get("self"), device)
        src = _move_strided(data.get("src"), device)
        index = _move_strided(data.get("index"), device)

        before_self = initial.detach().clone()
        before_src = src.detach().clone()
        before_index = index.detach().clone()

        dim = len(spec.get("src_shape", ())) + 2 if spec.get("invalid") == "dim" else spec.get("dim")
        include_self = bool(spec.get("include_self"))
        entry = spec.get("entry")

        if entry == "inplace":
            result = ext.native_scatter_reduce_prod(initial, dim, index, src, include_self, None, True)
            if result.data_ptr() != initial.data_ptr():
                raise AssertionError("native inplace entry did not update self in-place")
        elif entry == "out":
            out = _view_like(torch.zeros_like(initial), list(initial.shape), spec.get("layout") == "strided")
            result = ext.native_scatter_reduce_prod(initial, dim, index, src, include_self, out, False)
            if result.data_ptr() != out.data_ptr():
                raise AssertionError("native out entry did not write to supplied out tensor")
        else:
            result = ext.native_scatter_reduce_prod(initial, dim, index, src, include_self, None, False)

        torch.npu.synchronize(device_id)
        if entry != "inplace" and not _same_bits(initial, before_self):
            raise AssertionError("native functional/out entry mutated self")
        if not _same_bits(src, before_src) or not _same_bits(index, before_index):
            raise AssertionError("native scatter_reduce mutated read-only src or index")
        return (result,)


def _make_forward_fn(ext, state, cfg):
    entry, dim, index, src, include_self, out = cfg

    def forward():
        cur_self = state.get("self")
        if entry == "inplace":
            state["result"] = ext.native_scatter_reduce_prod(cur_self, dim, index, src, include_self, None, True)
        elif entry == "out":
            state["result"] = ext.native_scatter_reduce_prod(cur_self, dim, index, src, include_self, out, False)
        else:
            state["result"] = ext.native_scatter_reduce_prod(cur_self, dim, index, src, include_self, None, False)

    return forward


def prepare(name, spec, data, device_id):
    """Return harness.Operation for native aclSparseScatterReduce_prod benchmarking."""
    del name
    from harness import Operation

    ext = load_extension()
    device = f"npu:{device_id}"
    initial_orig = _move_strided(data.get("self"), device)
    src = _move_strided(data.get("src"), device)
    index = _move_strided(data.get("index"), device)
    dim = int(spec.get("dim", 0))
    include_self = bool(spec.get("include_self"))
    entry = spec.get("entry")
    is_strided = spec.get("layout") == "strided"
    out = _view_like(torch.zeros_like(initial_orig), list(initial_orig.shape), is_strided) if entry == "out" else None
    state = {}

    def reset(phase):
        del phase
        state.clear()
        state["self"] = (
            _view_like(initial_orig, list(initial_orig.shape), is_strided) if entry == "inplace" else initial_orig
        )

    io_bytes = (
        initial_orig.untyped_storage().nbytes() + src.untyped_storage().nbytes() + index.untyped_storage().nbytes()
    )
    if entry != "inplace":
        io_bytes += initial_orig.numel() * initial_orig.element_size()
    reset("forward")
    meta = {
        "symbol": "aclSparseScatterReduce_prod", "surface": "native", "reduce": "prod",
        "entry": entry, "dtype": spec.get("dtype"), "include_self": include_self, "index_dtype": "int64",
    }
    forward = _make_forward_fn(ext, state, (entry, dim, index, src, include_self, out))
    return Operation(phases={"forward": forward}, reset=reset, io_bytes=io_bytes, metadata=meta, close=state.clear)
