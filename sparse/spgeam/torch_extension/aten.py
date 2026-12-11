# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CSR add.Tensor/add.out/add_.Tensor backend using the generated ATen AddBackward formula."""

import json
import numbers
import os
from pathlib import Path
from threading import Lock

import torch

from .adapter import _builder
from .coo_indices import register_coo_index_conversion
from .csr_indices import register_csr_index_conversion
from .csr_validate import register_sparse_validation


_library = None
_register_lock = Lock()


def _require(condition, message):
    if not condition:
        raise RuntimeError("SPGEAM_ATEN_INVALID_PARAMETER: " + message)


def _arrays(tensor):
    _require(tensor.layout == torch.sparse_csr and tensor.dim() == 2, "expected a two-dimensional CSR tensor")
    row, col, value = tensor.crow_indices(), tensor.col_indices(), tensor.values()
    _require(row.dtype in (torch.int32, torch.int64) and row.dtype == col.dtype, "invalid CSR index types")
    _require(row.shape == (tensor.shape[0] + 1,) and col.ndim == 1 and value.shape == col.shape,
             "invalid CSR storage shapes")
    _require(all(t.is_contiguous() and t.device == tensor.device for t in (row, col, value)),
             "CSR arrays must be contiguous and on the matrix device")
    return row, col, value


def _allocated_storage_ptrs(arrays):
    # A zero-length CSR member can still be a view of an allocated input or out buffer.
    storages = (tensor.untyped_storage() for tensor in arrays)
    return {storage.data_ptr() for storage in storages if storage.nbytes() > 0}


def _prepare_scalars_and_rhs(dtype, alpha, bb):
    """Narrow alpha to the operand dtype and preserve zero-scaled B coordinates."""
    scalars = torch.tensor([1, alpha], dtype=dtype, device="cpu")
    narrowed_alpha = scalars[1].item()
    if narrowed_alpha == 0:
        # Torch keeps B-only coordinates for gamma=0. Scale the nnz-sized
        # values on-device with the narrowed zero and use an active unit coefficient.
        bb = (bb[0], bb[1], bb[2] * narrowed_alpha)
        scalars[1] = 1
    return scalars, bb


def _add(a, b, alpha, out=None):
    _require(a.device.type == "npu" and a.device == b.device and a.shape == b.shape, "CSR shape or device differs")
    _require(a.dtype in (torch.float32, torch.complex64) and b.dtype == a.dtype, "unsupported value dtype")
    _require(isinstance(alpha, numbers.Number), "alpha must be a Host Scalar")
    if a.dtype == torch.float32 and isinstance(alpha, complex):
        _require(alpha.imag == 0, "non-real alpha for float32 inputs")
        alpha = alpha.real
    if torch.is_grad_enabled():
        wants_grad = a.requires_grad or b.requires_grad
        if out is not None and (wants_grad or out.requires_grad):
            raise RuntimeError("torch.add(out=...) does not support autograd")
        _require(not (wants_grad and a.dtype == torch.complex64), "complex64 backward is unsupported")
    aa, bb = _arrays(a), _arrays(b)
    _require(aa[0].dtype == bb[0].dtype, "mixed input index types")
    if out is not None:
        _require(out.device == a.device and out.dtype == a.dtype, "out has incompatible device or dtype")
        oc = _arrays(out)
        _require(oc[0].dtype == aa[0].dtype, "out has incompatible index type")
        _require(out is not a and out is not b and
                 _allocated_storage_ptrs(aa + bb).isdisjoint(_allocated_storage_ptrs(oc)),
                 "out aliases an input")
    with torch.npu.device(a.device), torch.no_grad():
        scalars, bb = _prepare_scalars_and_rhs(a.dtype, alpha, bb)
        ext = _builder.load()
        row, col, values = ext.spgeam_add(
            a.shape[0],
            a.shape[1],
            aa[0],
            aa[1],
            aa[2],
            bb[0],
            bb[1],
            bb[2],
            scalars[0:1],
            scalars[1:2],
        )
        if out is not None:
            ext.set_output(out, row, col, values, list(a.shape))
            return out
        return torch.sparse_csr_tensor(row, col, values, size=a.shape, check_invariants=False)


def _add_tensor(self, other, *, alpha=1):
    return _add(self, other, alpha)


def spgeam_add_inplace(self, other, *, alpha=1):
    # AccumulateGrad updates an existing sparse leaf gradient through add_.
    # Compute the full union before replacing any of its CSR arrays.
    result = _add(self, other, alpha)
    _builder.load().set_output(self, *_arrays(result), list(result.shape))
    return self


_add_inplace = spgeam_add_inplace


def spgeam_add_out(self, other, *, alpha=1, out):
    return _add(self, other, alpha, out)


def _has_matmul_capabilities():
    try:
        from .... import ops
    except ImportError:
        return False
    return bool(getattr(ops, "_has_matmul_capabilities", False))


def register_aten_spgeam():
    """Idempotently register SpGEAM ATen implementations without triggering JIT compilation."""
    global _library
    with _register_lock:
        if _library is not None:
            return
        library = torch.library.Library("aten", "IMPL")
        register_csr_index_conversion(library)
        register_coo_index_conversion(library)
        register_sparse_validation(library)
        library.impl("add.Tensor", _add_tensor, "SparseCsrPrivateUse1")
        # In wheels with matmul providers, the shared registration installs
        # dtype/layout-aware wrappers for add.out and add_.Tensor.
        if not _has_matmul_capabilities():
            library.impl("add.out", spgeam_add_out, "SparseCsrPrivateUse1")
            library.impl("add_.Tensor", spgeam_add_inplace, "SparseCsrPrivateUse1")
        _library = library


def aten_spgeam_dispatch_evidence():
    names = ("aclsparseSpGEAM_bufferSize", "aclsparseSpGEAM_nnz", "aclsparseSpGEAM")
    env_file = os.environ.get("SPGEAM_ENVIRONMENT_FILE")
    manifest = json.loads(Path(env_file).read_text(encoding="utf-8")) if env_file else {}
    return dict(c_api_calls=dict(zip(names, _builder.load().call_counts())),
                implementation_commit=manifest.get("adapter_commit"), cpu_fallback=False)
