# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Selectively route aten::scatter_reduce.{two,two_out} and aten::scatter_reduce_.two amax/amin on NPU."""

import torch
from torch.library import Library

from cann_ops_sparse.op_builder import OpBuilder

_HANDLED_REDUCE_MODES = ("amax", "amin")
_SUM_MEAN_REDUCE_MODES = ("sum", "mean")
_ROUTER_MARKER_OP = "ops_sparse::scatter_reduce_autograd_router_installed"
_AMAX_TWO_OP = "ops_sparse::scatter_reduce_amax_amin_two"
_AMAX_INPLACE_OP = "ops_sparse::scatter_reduce_amax_amin_inplace_two"
_AMAX_OUT_OP = "ops_sparse::scatter_reduce_amax_amin_two_out"
_SUM_TWO_OP = "ops_sparse::scatter_reduce_sum_mean_two"
_SUM_INPLACE_OP = "ops_sparse::scatter_reduce_sum_mean_inplace_two"


class ScatterReduceOpBuilder(OpBuilder):
    """On-demand JIT builder for the aclSparseScatterReduce_{amax,amin} C++ wrapper."""

    def __init__(self):
        super().__init__("scatter_reduce_amax_amin", category="sparse")

    def sources(self):
        return ["csrc/sparse/scatter_reduce_amax_amin/scatter_reduce.cpp"]


_SCATTER_REDUCE_OP_BUILDER = ScatterReduceOpBuilder()
_SCATTER_REDUCE_EXT = None


def _get_ext():
    global _SCATTER_REDUCE_EXT
    if _SCATTER_REDUCE_EXT is None:
        _SCATTER_REDUCE_EXT = _SCATTER_REDUCE_OP_BUILDER.load()
    return _SCATTER_REDUCE_EXT


def _is_handled_reduce(reduce: str) -> bool:
    return reduce in _HANDLED_REDUCE_MODES


def _has_dispatch_kernel(schema: str, dispatch_key: str) -> bool:
    c_mod = getattr(torch, "_C")
    has_kernel = getattr(c_mod, "_dispatch_has_kernel_for_dispatch_key")
    try:
        return bool(has_kernel(schema, dispatch_key))
    except RuntimeError:
        return False


def _has_composite_op(op_name: str) -> bool:
    return _has_dispatch_kernel(op_name, "CompositeImplicitAutograd")


def _redispatch_autograd(op, keyset, *args, **kwargs):
    fallback = keyset.remove(torch.DispatchKey.AutogradPrivateUse1)
    fallback = fallback.add(torch.DispatchKey.AutogradOther)
    return op.redispatch(fallback, *args, **kwargs)


def _redispatch_privateuse1(op, keyset, *args, **kwargs):
    return op.redispatch(keyset.remove(torch.DispatchKey.PrivateUse1), *args, **kwargs)


def _validate_out_requires_grad(self, src, out):
    any_requires_grad = self.requires_grad or src.requires_grad or out.requires_grad
    if torch.is_grad_enabled() and any_requires_grad:
        raise RuntimeError(
            "scatter_reduce(): functions with out=... arguments don't support automatic differentiation"
        )


def _autograd_view_base(tensor):
    # PyTorch exposes no public API to retrieve the autograd base of a view.
    return getattr(tensor, "_base", None)


def _check_inplace_autograd_legal(self):
    check_fn = getattr(_get_ext(), "check_inplace_autograd", None)
    if callable(check_fn):
        check_fn(self)
        return
    base = _autograd_view_base(self)
    if base is not None and self.requires_grad:
        if self.grad_fn is None and base.requires_grad:
            raise RuntimeError(
                "A view was created in no_grad mode and is being modified inplace with grad mode enabled."
            )
        if base.is_leaf:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if self.is_leaf and self.requires_grad:
        raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")


def _validate_autograd_preconditions(self, index, src, is_inplace, needs_grad):
    if not needs_grad:
        return
    if is_inplace and self.is_leaf and self.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if not self.is_floating_point():
        raise RuntimeError(
            f"scatter_reduce backward only supports floating-point dtypes, got {self.dtype}"
        )
    if src.shape != index.shape:
        raise RuntimeError(
            f"scatter_reduce backward requires src.shape == index.shape, "
            f"got {tuple(src.shape)} vs {tuple(index.shape)}"
        )


def _tensor_byte_span(tensor: torch.Tensor):
    base = tensor.data_ptr()
    itemsize = tensor.element_size()
    min_off = 0
    max_off = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size <= 1:
            continue
        delta = (size - 1) * stride
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    return base + min_off * itemsize, base + (max_off + 1) * itemsize


def _may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.layout != torch.strided or b.layout != torch.strided:
        return False
    if a.device != b.device:
        return False
    storage_a = a.untyped_storage().data_ptr()
    if storage_a == 0 or storage_a != b.untyped_storage().data_ptr():
        return False
    a_lo, a_hi = _tensor_byte_span(a)
    b_lo, b_hi = _tensor_byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


class _ScatterReduceAutogradFn(torch.autograd.Function):
    """Fused NPU first-order autograd matching PyTorch 2.10 FunctionsManual.cpp:6754-6772."""

    @staticmethod
    def forward(ctx, self, dim, index, src, reduce, include_self, is_inplace, logical_shape=None):
        dirty_self = self
        if logical_shape is not None:
            self = self.view(logical_shape)
        ctx.logical_shape = logical_shape
        needs_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[3])
        _validate_autograd_preconditions(dirty_self, index, src, is_inplace, needs_grad)
        ext = _get_ext()
        if is_inplace:
            self_saved = ext.clone_strided(self.detach()) if needs_grad else None
            src_saved = ext.clone_strided(src.detach()) if (needs_grad and _may_overlap(self, src)) else src
            idx_saved = ext.clone_strided(index.detach()) if (needs_grad and _may_overlap(self, index)) else index
            ext.scatter_reduce_inplace_two(self, dim, idx_saved, src_saved, reduce, include_self, False)
            ctx.mark_dirty(dirty_self)
            out = self
        else:
            self_saved = self if needs_grad else None
            src_saved = src
            idx_saved = index
            out = ext.scatter_reduce_two(self, dim, index, src, reduce, include_self)

        ctx.dim = dim
        ctx.reduce = reduce
        ctx.include_self = include_self
        if needs_grad:
            ctx.save_for_backward(self_saved, idx_saved, src_saved,
                                  dirty_self if logical_shape is not None else out)
        return dirty_self if logical_shape is not None else out

    @staticmethod
    def backward(ctx, grad_output):
        self_saved, index, src, out = ctx.saved_tensors
        if ctx.logical_shape is not None:
            grad_output = grad_output.view(ctx.logical_shape)
            out = out.detach().view(ctx.logical_shape)
        need_self = bool(ctx.needs_input_grad[0])
        need_src = bool(ctx.needs_input_grad[3])
        grad_self, grad_src = _get_ext().scatter_reduce_backward(
            grad_output,
            self_saved,
            ctx.dim,
            index,
            src,
            out,
            ctx.reduce,
            ctx.include_self,
            need_self,
            need_src,
        )
        grads = (
            (grad_self.view(-1) if ctx.logical_shape is not None else grad_self) if need_self else None,
            None,
            None,
            grad_src if need_src else None,
            None,
            None,
            None,
        )
        return grads + (None,) if len(ctx.needs_input_grad) == 8 else grads


def _flatten_high_rank_view(self):
    if self.dim() <= 8 or _autograd_view_base(self) is None:
        return None
    try:
        return self.view(-1)
    except RuntimeError:
        return None


def _dispatch_autograd(self, dim, index, src, reduce, include_self, is_inplace):
    if torch.is_grad_enabled() and (self.requires_grad or src.requires_grad):
        if is_inplace:
            _check_inplace_autograd_legal(self)
            flat_self = _flatten_high_rank_view(self)
            if flat_self is not None:
                _ScatterReduceAutogradFn.apply(
                    flat_self, dim, index, src, reduce, include_self, True, tuple(self.shape)
                )
                return self
        return _ScatterReduceAutogradFn.apply(self, dim, index, src, reduce, include_self, is_inplace)
    if is_inplace:
        _get_ext().scatter_reduce_inplace_two(self, dim, index, src, reduce, include_self)
        return self
    return _get_ext().scatter_reduce_two(self, dim, index, src, reduce, include_self)


def _run_two_out_ext(self, dim, index, src, reduce, include_self, out):
    _validate_out_requires_grad(self, src, out)
    _get_ext().scatter_reduce_two_out(self, dim, index, src, reduce, include_self, out)
    return out


def _scatter_reduce_two_privateuse1(keyset, self, dim, index, src, reduce, include_self=True):
    if not _is_handled_reduce(reduce):
        return _redispatch_privateuse1(
            torch.ops.aten.scatter_reduce.two, keyset, self, dim, index, src, reduce, include_self=include_self
        )
    return _get_ext().scatter_reduce_two(self, dim, index, src, reduce, include_self)


def _scatter_reduce_two_out_privateuse1(keyset, self, dim, index, src, reduce, include_self=True, out=None):
    if not _is_handled_reduce(reduce):
        return _redispatch_privateuse1(
            torch.ops.aten.scatter_reduce.two_out,
            keyset, self, dim, index, src, reduce, include_self=include_self, out=out,
        )
    return _run_two_out_ext(self, dim, index, src, reduce, include_self, out)


def _scatter_reduce_inplace_two_privateuse1(keyset, self, dim, index, src, reduce, include_self=True):
    if not _is_handled_reduce(reduce):
        return _redispatch_privateuse1(
            torch.ops.aten.scatter_reduce_.two, keyset, self, dim, index, src, reduce, include_self=include_self
        )
    _get_ext().scatter_reduce_inplace_two(self, dim, index, src, reduce, include_self)
    return self


def _amax_amin_two_entry(self, dim, index, src, reduce, include_self):
    return _dispatch_autograd(self, dim, index, src, reduce, include_self, False)


def _amax_amin_inplace_two_entry(self, dim, index, src, reduce, include_self):
    return _dispatch_autograd(self, dim, index, src, reduce, include_self, True)


def _amax_amin_two_out_entry(self, dim, index, src, reduce, include_self, out):
    return _run_two_out_ext(self, dim, index, src, reduce, include_self, out)


def _scatter_reduce_two_autograd(keyset, self, dim, index, src, reduce, include_self=True):
    if _is_handled_reduce(reduce) and _has_composite_op(_AMAX_TWO_OP):
        return torch.ops.ops_sparse.scatter_reduce_amax_amin_two(self, dim, index, src, reduce, include_self)
    if reduce in _SUM_MEAN_REDUCE_MODES and _has_composite_op(_SUM_TWO_OP):
        res = torch.ops.ops_sparse.scatter_reduce_sum_mean_two(self, dim, index, src, reduce, include_self)
        if res is not None:
            return res
    return _redispatch_autograd(
        torch.ops.aten.scatter_reduce.two, keyset, self, dim, index, src, reduce, include_self=include_self
    )


def _scatter_reduce_two_out_autograd(keyset, self, dim, index, src, reduce, include_self=True, out=None):
    if _is_handled_reduce(reduce) and _has_composite_op(_AMAX_OUT_OP):
        return torch.ops.ops_sparse.scatter_reduce_amax_amin_two_out(self, dim, index, src, reduce, include_self, out)
    return _redispatch_autograd(
        torch.ops.aten.scatter_reduce.two_out,
        keyset, self, dim, index, src, reduce, include_self=include_self, out=out,
    )


def _scatter_reduce_inplace_two_autograd(keyset, self, dim, index, src, reduce, include_self=True):
    if _is_handled_reduce(reduce) and _has_composite_op(_AMAX_INPLACE_OP):
        return torch.ops.ops_sparse.scatter_reduce_amax_amin_inplace_two(self, dim, index, src, reduce, include_self)
    if reduce in _SUM_MEAN_REDUCE_MODES and _has_composite_op(_SUM_INPLACE_OP):
        if torch.ops.ops_sparse.scatter_reduce_sum_mean_inplace_two(self, dim, index, src, reduce, include_self):
            return self
    return _redispatch_autograd(
        torch.ops.aten.scatter_reduce_.two, keyset, self, dim, index, src, reduce, include_self=include_self
    )


def _register_amax_amin_mode_ops():
    ops_lib = Library("ops_sparse", "FRAGMENT")
    if not _has_composite_op(_AMAX_TWO_OP):
        ops_lib.define(
            "scatter_reduce_amax_amin_two(Tensor self, int dim, Tensor index, Tensor src, "
            "str reduce, bool include_self) -> Tensor"
        )
        ops_lib.impl("scatter_reduce_amax_amin_two", _amax_amin_two_entry, "CompositeImplicitAutograd")
    if not _has_composite_op(_AMAX_INPLACE_OP):
        ops_lib.define(
            "scatter_reduce_amax_amin_inplace_two(Tensor(a!) self, int dim, Tensor index, Tensor src, "
            "str reduce, bool include_self) -> Tensor(a!)"
        )
        ops_lib.impl("scatter_reduce_amax_amin_inplace_two", _amax_amin_inplace_two_entry, "CompositeImplicitAutograd")
    if not _has_composite_op(_AMAX_OUT_OP):
        ops_lib.define(
            "scatter_reduce_amax_amin_two_out(Tensor self, int dim, Tensor index, Tensor src, "
            "str reduce, bool include_self, Tensor(a!) out) -> Tensor(a!)"
        )
        ops_lib.impl("scatter_reduce_amax_amin_two_out", _amax_amin_two_out_entry, "CompositeImplicitAutograd")
    return ops_lib


def _register_scatter_reduce():
    """Install mode-specific handlers and share one AutogradPrivateUse1 router across scatter_reduce modes."""
    ops_lib = _register_amax_amin_mode_ops()
    autograd_lib = None
    if not _has_composite_op(_ROUTER_MARKER_OP):
        ops_lib.define("scatter_reduce_autograd_router_installed() -> bool")
        ops_lib.impl("scatter_reduce_autograd_router_installed", lambda: True, "CompositeImplicitAutograd")
        autograd_lib = Library("aten", "IMPL", "AutogradPrivateUse1")
        autograd_lib.impl("scatter_reduce.two", _scatter_reduce_two_autograd, with_keyset=True)
        autograd_lib.impl("scatter_reduce.two_out", _scatter_reduce_two_out_autograd, with_keyset=True)
        autograd_lib.impl("scatter_reduce_.two", _scatter_reduce_inplace_two_autograd, with_keyset=True)

    privateuse1_schemas = (
        ("scatter_reduce.two", _scatter_reduce_two_privateuse1),
        ("scatter_reduce.two_out", _scatter_reduce_two_out_privateuse1),
        ("scatter_reduce_.two", _scatter_reduce_inplace_two_privateuse1),
    )
    privateuse1_lib = None
    for schema, fn in privateuse1_schemas:
        if not _has_dispatch_kernel("aten::" + schema, "PrivateUse1"):
            if privateuse1_lib is None:
                privateuse1_lib = Library("aten", "IMPL", "PrivateUse1")
            privateuse1_lib.impl(schema, fn, with_keyset=True)
    return ops_lib, autograd_lib, privateuse1_lib


_OPS_LIB, _AUTOGRAD_LIB, _PRIVATEUSE1_LIB = _register_scatter_reduce()
