# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""First-order VJP for the CSR-dense SpMM route."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Tuple
from weakref import finalize, ref

import torch
from torch._C import _jit_get_operation as get_aten_operation
from torch.multiprocessing.reductions import StorageWeakRef

from ...matmul.dispatch import (
    COO_TO_CSR_SCHEMA, coalesce_spmm, coo_to_csr_indices, index_conversion_available,
)


_COO_INDICES, _ = get_aten_operation("aten::_indices")
_CSR_TO_COO_SCHEMA = "_convert_indices_from_csr_to_coo"
_CSR_TO_COO_INDICES, _ = get_aten_operation("aten::" + _CSR_TO_COO_SCHEMA)


@dataclass
class _TransposeEntry:
    owner: object
    index_identity: tuple
    index_snapshot: torch.Tensor
    offsets: torch.Tensor
    columns: torch.Tensor
    permutation: torch.Tensor
    stream: object
    ready: object
    scratch: object = None


_TRANSPOSE_CACHE = {}
_TRANSPOSE_LOCK = RLock()


class _TransposeWorkspace:
    def __init__(self):
        self.limit = 128 * 1024 * 1024
        self.used = 0
        self.pending = {}
        self.retired = {}
        self.reclaim_lock = RLock()

    def release(self, size, device=None, storage=None):
        with _TRANSPOSE_LOCK:
            self.used -= size
            if size and device is not None and device.type in ("npu", "privateuseone"):
                self.pending[device] = self.pending.get(device, 0) + size
                if storage is not None:
                    retired = self.retired.setdefault(device, [])
                    retired.append((size, storage))

    def reclaim(self, device, count, storages):
        # Check native storage lifetimes outside the global accounting lock.
        # Tensor finalizers can run while another alias still owns the storage.
        alive = [(size, storage) for size, storage in storages if not storage.expired()]
        count -= sum(size for size, storage in alive)
        if count == 0:
            return
        torch.npu.synchronize(device)
        with _TRANSPOSE_LOCK:
            self.pending[device] -= count
            self.retired[device] = alive + self.retired.get(device, [])[len(storages):]

    def reserve(self, size):
        with _TRANSPOSE_LOCK:
            if self.used + size > self.limit:
                return False
            # Small CSR comparisons must not accumulate millions of weak handles.
            if (self.used + sum(self.pending.values()) + size <= self.limit
                    and all(len(items) < 4096 for items in self.retired.values())):
                self.used += size
                return True
        # Finalization can precede asynchronous allocator release. Serialize
        # reclamation, and never make its bytes available before synchronization.
        with self.reclaim_lock:
            with _TRANSPOSE_LOCK:
                if (self.used + sum(self.pending.values()) + size <= self.limit
                        and all(len(items) < 4096 for items in self.retired.values())):
                    self.used += size
                    return True
                pending = [(device, count, list(self.retired.get(device, [])))
                           for device, count in self.pending.items() if count]
            for device, count, storages in pending:
                self.reclaim(device, count, storages)
            with _TRANSPOSE_LOCK:
                if self.used + sum(self.pending.values()) + size > self.limit:
                    return False
                self.used += size
                return True

    def allocate(self, size, factory, device=None):
        if not self.reserve(size):
            return None
        completed = False
        storage = None
        try:
            tensor = factory()
            device = tensor.device
            if device.type in ("npu", "privateuseone"):
                storage = StorageWeakRef(tensor.untyped_storage())
            finalize(tensor, self.release, size, device, storage)
            completed = True
            return tensor
        finally:
            if not completed:
                self.release(size, device, storage)


_TRANSPOSE_WORKSPACE = _TransposeWorkspace()


def _forget_transpose(key, owner):
    with _TRANSPOSE_LOCK:
        entry = _TRANSPOSE_CACHE.get(key)
        if entry is not None and entry.owner is owner:
            del _TRANSPOSE_CACHE[key]


def _narrow_transpose_index(index, name):
    if index.dtype == torch.int32:
        return index
    # Reserve both conversions together; leave native validation in charge
    # when the optional int32 optimization cannot fit the workspace budget.
    size = index.numel() * (4 + index.element_size())
    reservation = _TRANSPOSE_WORKSPACE.allocate(size, lambda: index.to(torch.int32), index.device)
    if reservation is None:
        return index
    # The reservation covers the int64 round trip until this function exits.
    restored = reservation.to(index.dtype)
    if not torch.equal(index, restored):
        raise RuntimeError(f"aclsparseSpMM NPU adapter: CSR {name} values must fit signed int32")
    return reservation


def _transpose_indices(tensor):
    if not index_conversion_available(tensor, COO_TO_CSR_SCHEMA):
        return None
    if tensor.layout == torch.sparse_coo and tensor.sparse_dim() == 2 and tensor.is_coalesced():
        indices = (tensor.indices(),)
    elif (tensor.layout == torch.sparse_csr and
          index_conversion_available(tensor, _CSR_TO_COO_SCHEMA)):
        indices = (tensor.crow_indices(), tensor.col_indices())
    else:
        return None
    if any(torch.is_inference(index) for index in indices):
        return None
    return indices


def _transpose_snapshot(indices):
    size = sum(index.numel() for index in indices) * max(index.element_size() for index in indices)
    try:
        return _TRANSPOSE_WORKSPACE.allocate(
            size, lambda: indices[0].clone() if len(indices) == 1 else torch.cat(indices),
            indices[0].device,
        )
    except torch.OutOfMemoryError:
        return None


def _transpose_comparison(indices, entry, stream):
    scratch = None
    if entry is not None and stream == entry.stream:
        with _TRANSPOSE_LOCK:
            scratch, entry.scratch = entry.scratch, None
    if scratch is None:
        return _transpose_snapshot(indices)
    compatible = (scratch.shape == (sum(index.numel() for index in indices),)
                  and all(index.dtype == scratch.dtype and index.device == scratch.device for index in indices))
    if not compatible:
        scratch = None
        return _transpose_snapshot(indices)
    try:
        return torch.cat(indices, out=scratch)
    except torch.OutOfMemoryError:
        return None


def _keep_transpose_scratch(key, entry, snapshot, stream):
    if snapshot is None or stream != entry.stream:
        return
    # equal() has completed the copy before this buffer becomes reusable.
    with _TRANSPOSE_LOCK:
        if _TRANSPOSE_CACHE.get(key) is entry and entry.scratch is None:
            entry.scratch = snapshot


def _narrow_transpose_indices(offsets, columns):
    narrowed_offsets = _narrow_transpose_index(offsets, "row-offset")
    narrowed_columns = _narrow_transpose_index(columns, "column-index")
    if narrowed_offsets.dtype != narrowed_columns.dtype:
        return offsets, columns
    return narrowed_offsets, narrowed_columns


def _transpose_matches(indices, current, snapshot):
    if current is not None:
        return torch.equal(current, snapshot)
    sizes = [index.numel() for index in indices]
    if sum(sizes) != snapshot.numel():
        return False
    offsets, columns = snapshot.split(sizes)
    return torch.equal(indices[0], offsets) and torch.equal(indices[1], columns)


def _build_transpose(tensor, indices, identity, stream, snapshot):
    if len(indices) == 1:
        rows, columns = indices[0].unbind(0)
    else:
        rows, columns = _CSR_TO_COO_INDICES(*indices).unbind(0)
    # Stable sorting preserves ascending original rows within transpose rows.
    sort_keys = columns.float() if tensor.size(1) <= 1 << 24 else columns
    permutation = torch.argsort(sort_keys, stable=True)
    ordered_columns = rows.index_select(0, permutation)
    offsets = coo_to_csr_indices(columns.index_select(0, permutation), tensor.size(1))
    offsets, ordered_columns = _narrow_transpose_indices(offsets, ordered_columns)
    ready = torch.npu.Event()
    ready.record(stream)
    key = id(tensor)
    return _TransposeEntry(
        ref(tensor, lambda owner: _forget_transpose(key, owner)),
        identity, snapshot, offsets, ordered_columns, permutation, stream, ready,
    )


def _lookup_transpose(tensor, identity, stream):
    with _TRANSPOSE_LOCK:
        entry = _TRANSPOSE_CACHE.get(id(tensor))
    if entry is None or entry.owner() is not tensor or entry.index_identity != identity:
        return None
    if stream != entry.stream:
        stream.wait_event(entry.ready)
        for cached in (entry.index_snapshot, entry.offsets, entry.columns, entry.permutation):
            cached.record_stream(stream)
    return entry


def _transpose_csr(tensor):
    indices = _transpose_indices(tensor)
    if indices is None:
        return None
    identity = (tensor.device, tuple(tensor.shape), tensor.layout, *(index.dtype for index in indices))
    stream = torch.npu.current_stream(tensor.device)
    key = id(tensor)
    entry = _lookup_transpose(tensor, identity, stream)
    # CSR concatenation is both the comparison temporary and the next snapshot.
    snapshot = _transpose_comparison(indices, entry, stream) if len(indices) != 1 else None
    current = indices[0] if len(indices) == 1 else snapshot
    if entry is None or not _transpose_matches(indices, current, entry.index_snapshot):
        if len(indices) == 1:
            snapshot = _transpose_snapshot(indices)
        with _TRANSPOSE_LOCK:
            if _TRANSPOSE_CACHE.get(key) is entry:
                _TRANSPOSE_CACHE.pop(key, None)
        entry = _build_transpose(tensor, indices, identity, stream, snapshot)
        if snapshot is not None:
            with _TRANSPOSE_LOCK:
                _TRANSPOSE_CACHE[key] = entry
    else:
        _keep_transpose_scratch(key, entry, snapshot, stream)
    values = tensor.values().index_select(0, entry.permutation)
    result = torch.sparse_csr_tensor(
        entry.offsets, entry.columns, values.conj(), size=(tensor.size(1), tensor.size(0)),
    )
    # CSR construction shares index storage. Keep its charged tensor owners
    # alive even for uncached results until the returned CSR is released.
    finalize(result, lambda retained: None, entry)
    return result


def _scalar_conjugate(value, dtype):
    value = value.conjugate() if hasattr(value, "conjugate") else value
    return value if dtype.is_complex or not isinstance(value, complex) else value.real


def _scales(request):
    """Return the conjugated scalar multipliers for the matrix-product VJP.

    For ``Y = beta*self + alpha*(A@B)`` the complex Wirtinger gradient uses
    conj(beta) and conj(alpha); the real-valued dtypes are unaffected.
    """
    conjugated_alpha = _scalar_conjugate(request.alpha, request.mat1.dtype)
    return (_scalar_conjugate(request.beta, request.mat1.dtype),
            conjugated_alpha, conjugated_alpha)


def _as_csr(tensor):
    if tensor.layout == torch.sparse_csr:
        return tensor
    if tensor.layout == torch.sparse_coo:
        tensor = coalesce_spmm(tensor)
    return tensor.to_sparse_csr()


def _coordinates(tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return one row/column coordinate for every stored sparse value."""
    if tensor.layout == torch.sparse_csr:
        offsets = tensor.crow_indices()
        counts = (offsets[1:] - offsets[:-1]).to(torch.int64)
        rows = torch.arange(tensor.size(0), device=tensor.device, dtype=torch.int64)
        rows = torch.repeat_interleave(rows, counts)
        return rows, tensor.col_indices().to(torch.int64)
    if tensor.layout == torch.sparse_csc:
        offsets = tensor.ccol_indices()
        counts = (offsets[1:] - offsets[:-1]).to(torch.int64)
        cols = torch.arange(tensor.size(1), device=tensor.device, dtype=torch.int64)
        cols = torch.repeat_interleave(cols, counts)
        return tensor.row_indices().to(torch.int64), cols
    if tensor.layout == torch.sparse_coo:
        indices = tensor.indices() if tensor.is_coalesced() else _COO_INDICES(tensor)
        return indices[0].to(torch.int64), indices[1].to(torch.int64)
    raise RuntimeError("SpMM backward requires a sparse matrix input")


def _complex_planes(tensor):
    """Materialize complex logical views once as float32 real/imag planes."""
    if not tensor.is_complex():
        return tensor
    logical = tensor.resolve_conj().resolve_neg()
    return torch.view_as_real(logical)


def _sample_rows(tensor, rows, is_complex):
    if is_complex:
        # Indexing the float plane avoids the unsupported complex64 2-D Gather
        # path while preserving logical conjugate/negative view semantics.
        return torch.view_as_complex(tensor[rows].contiguous())
    return tensor[rows]


def _sampled_values(left, right, rows, cols, dtype, scale=1):
    """Evaluate selected entries of ``left @ right`` without dense matmul."""
    count = rows.numel()
    values = torch.empty(count, dtype=dtype, device=left.device)
    if count == 0:
        return values

    # Keep temporary indexed rows bounded for graph-shaped inputs with many
    # nonzeros. Accumulation is promoted for the low-precision value types.
    inner = max(1, left.size(1))
    chunk = max(1, (1 << 20) // inner)
    left_complex = left.is_complex()
    right_complex = right.is_complex()
    left = _complex_planes(left)
    right_transposed = _complex_planes(right.transpose(0, 1))
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        lhs = _sample_rows(left, rows[start:end], left_complex)
        rhs = _sample_rows(right_transposed, cols[start:end], right_complex)
        if lhs.dtype in (torch.float16, torch.bfloat16):
            lhs = lhs.float()
            rhs = rhs.float()
        product = lhs * rhs
        # Apply the VJP scalar while the promoted accumulator is still available.
        values[start:end] = (product.sum(dim=1) * scale).to(dtype)
    return values


def _sampled_product(left, right, pattern, scale):
    rows, cols = _coordinates(pattern)
    return _sampled_values(left, right, rows, cols, pattern.dtype, scale)


def _dense_product(left, right, scale):
    """Evaluate a dense product with index-select and vector reduction.

    The A2/A3 torch_npu runtime used by this adapter does not provide dense
    complex64 ``mm``. This path keeps the calculation on NPU while using the
    same vector operations as the sparse-value projection.
    """
    rows_count, cols_count = left.size(0), right.size(1)
    output = torch.empty((rows_count, cols_count), dtype=left.dtype, device=left.device)
    if rows_count == 0 or cols_count == 0:
        return output
    rows_per_chunk = max(1, (1 << 20) // max(1, cols_count))
    columns = torch.arange(cols_count, device=left.device, dtype=torch.int64)
    for start in range(0, rows_count, rows_per_chunk):
        end = min(start + rows_per_chunk, rows_count)
        rows = torch.arange(start, end, device=left.device, dtype=torch.int64)
        rows = rows.repeat_interleave(cols_count)
        cols = columns.repeat(end - start)
        values = _sampled_values(left, right, rows, cols, left.dtype, scale)
        output[start:end] = values.reshape(end - start, cols_count)
    return output


def _rebuild_sparse(pattern, values):
    if pattern.layout == torch.sparse_csr:
        return torch.sparse_csr_tensor(
            pattern.crow_indices(), pattern.col_indices(), values,
            size=pattern.shape, device=pattern.device,
        )
    if pattern.layout == torch.sparse_csc:
        return torch.sparse_csc_tensor(
            pattern.ccol_indices(), pattern.row_indices(), values,
            size=pattern.shape, device=pattern.device,
        )
    indices = pattern.indices() if pattern.is_coalesced() else _COO_INDICES(pattern)
    return torch.sparse_coo_tensor(
        indices, values, pattern.shape, device=pattern.device,
        is_coalesced=pattern.is_coalesced(),
    )


def _sparse_left_gradient(request, gradient, scale):
    sparse = request.mat1.detach()
    # 前向把未 coalesce 的 COO 先 coalesce 再转 CSR，Autograd 却保留原始 COO；反向若不
    # 先 coalesce，会为每个重复坐标计算同一梯度并重建带重复项的稀疏梯度，后续累加会
    # 重复求和。这里先 coalesce，让梯度在唯一坐标上计算并返回正确的稀疏结构。
    if sparse.layout == torch.sparse_coo and not sparse.is_coalesced():
        sparse = coalesce_spmm(sparse)
    dense = request.mat2.detach()
    if request.schema == "aten::_sparse_addmm":
        values = _sampled_product(gradient, dense.mH, sparse, scale)
        return _rebuild_sparse(sparse, values)
    return _dense_product(gradient, dense.mH, scale)


def _sparse_right_gradient(request, gradient, scale):
    dense = request.mat1.detach()
    sparse = request.mat2.detach()
    if sparse.layout == torch.sparse_coo and not sparse.is_coalesced():
        sparse = coalesce_spmm(sparse)
    if request.schema == "aten::_sparse_addmm":
        values = _sampled_product(dense.mH, gradient, sparse, scale)
        return _rebuild_sparse(sparse, values)
    return _dense_product(dense.mH, gradient, scale)


def _dense_operand_gradient(sparse, gradient, scale, *, sparse_right=False):
    """Scale the FP32 accumulator before storing a low-precision dense gradient."""
    dense = gradient.mH if sparse_right else gradient
    if dense.dtype in (torch.float16, torch.bfloat16) and scale != 1:
        product = torch.addmm(dense.new_zeros((sparse.size(0), dense.size(1))), sparse, dense, beta=0, alpha=scale)
        return product.mH if sparse_right else product
    product = torch.mm(sparse, dense)
    return (product.mH if sparse_right else product) * scale


@torch.no_grad()
def spmm_backward(request, grad_output):
    """Return ``(grad_self, grad_mat1, grad_mat2)`` for SpMM."""
    gradient = grad_output if grad_output.layout == torch.strided else grad_output.to_dense()
    beta, mat1_scale, mat2_scale = _scales(request)
    grad_self = None
    grad_mat1 = None
    grad_mat2 = None

    if request.self is not None and request.self.requires_grad:
        grad_self = (gradient * beta).sum_to_size(request.self.shape)

    mat1_sparse = request.mat1.layout != torch.strided
    mat2_sparse = request.mat2.layout != torch.strided
    if mat1_sparse == mat2_sparse:
        raise RuntimeError("SpMM backward requires exactly one sparse matrix operand")

    if request.mat1.requires_grad:
        if mat1_sparse:
            grad_mat1 = _sparse_left_gradient(request, gradient, mat1_scale)
        else:
            sparse = _as_csr(request.mat2.detach())
            grad_mat1 = _dense_operand_gradient(sparse, gradient, mat1_scale, sparse_right=True)

    if request.mat2.requires_grad:
        if mat2_sparse:
            grad_mat2 = _sparse_right_gradient(request, gradient, mat2_scale)
        else:
            transpose = _transpose_csr(request.mat1)
            if transpose is None:
                transpose = _as_csr(request.mat1.detach()).mH
            grad_mat2 = _dense_operand_gradient(transpose, gradient, mat2_scale)

    return grad_self, grad_mat1, grad_mat2
