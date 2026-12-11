# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""The single owner of matrix-product ATen backend registrations."""

import torch

from .dispatch import BACKWARD_HELPER_KEYS, MatmulRequest
from .autograd import register_autograd
from .sparse_helpers import sparse_add_inplace, sparse_add_out


TORCH_NPU_SPARSE_FACADE_APIS = {"mm": torch.sparse.mm, "addmm": torch.sparse.addmm}

COMMON_BACKWARD_HELPERS = {
    "add.out": sparse_add_out,
    "add_.Tensor": sparse_add_inplace,
}

_SPGEAM_DTYPES = (torch.float32, torch.complex64)
_SPGEAM_INDEX_DTYPES = (torch.int32, torch.int64)


def _csr_allocated_storage_ptrs(tensor):
    members = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
    return {
        member.untyped_storage().data_ptr()
        for member in members
        if member.untyped_storage().nbytes() > 0
    }


def _is_valid_spgeam_csr(tensor, device, dtype, index_dtype):
    if tensor.layout != torch.sparse_csr or tensor.dim() != 2:
        return False
    if tensor.device != device or tensor.dtype != dtype:
        return False
    row, col, value = tensor.crow_indices(), tensor.col_indices(), tensor.values()
    if row.dtype != index_dtype or col.dtype != index_dtype:
        return False
    return all(member.is_contiguous() and member.device == device for member in (row, col, value))


def _can_use_spgeam_add(self, other, out=None):
    """Return True when operands match SpGEAM's 2D CSR FP32/C64 NPU contract."""
    if self.layout != torch.sparse_csr or self.dim() != 2:
        return False
    if self.device.type != "npu" or self.dtype not in _SPGEAM_DTYPES:
        return False
    if self.shape != other.shape:
        return False
    index_dtype = self.crow_indices().dtype
    if index_dtype not in _SPGEAM_INDEX_DTYPES:
        return False
    if not _is_valid_spgeam_csr(self, self.device, self.dtype, index_dtype):
        return False
    if not _is_valid_spgeam_csr(other, self.device, self.dtype, index_dtype):
        return False
    if out is None:
        return True
    if not _is_valid_spgeam_csr(out, self.device, self.dtype, index_dtype):
        return False
    if out is self or out is other:
        return False
    input_ptrs = _csr_allocated_storage_ptrs(self) | _csr_allocated_storage_ptrs(other)
    return input_ptrs.isdisjoint(_csr_allocated_storage_ptrs(out))


def _wrap_csr_add_out(csr_add_out):
    def csr_or_compressed_add(self, other, *, alpha=1, out):
        if _can_use_spgeam_add(self, other, out=out):
            return csr_add_out(self, other, alpha=alpha, out=out)
        return sparse_add_out(self, other, alpha=alpha, out=out)

    return csr_or_compressed_add


def _wrap_csr_add_inplace(csr_add_inplace):
    def csr_or_compressed_add_inplace(self, other, *, alpha=1):
        if _can_use_spgeam_add(self, other):
            return csr_add_inplace(self, other, alpha=alpha)
        return sparse_add_inplace(self, other, alpha=alpha)

    return csr_or_compressed_add_inplace


def _select_backward_helper(dispatch_key, schema, implementation, csr_add_out, csr_add_inplace):
    if dispatch_key != "SparseCsrPrivateUse1":
        return implementation
    if schema == "add.out" and csr_add_out is not None:
        return _wrap_csr_add_out(csr_add_out)
    if schema == "add_.Tensor" and csr_add_inplace is not None:
        return _wrap_csr_add_inplace(csr_add_inplace)
    return implementation


def register_aten(registry, csr_add_out=None, csr_add_inplace=None):
    """Return the Library guard; its lifetime must span all registered kernels."""
    library = torch.library.Library("aten", "IMPL")
    overlap = set(COMMON_BACKWARD_HELPERS).intersection(registry.backward_helpers)
    if overlap:
        raise RuntimeError("backward helpers are owned by the shared matmul layer: "
                           + ", ".join(sorted(overlap)))
    backward_helpers = {**COMMON_BACKWARD_HELPERS, **registry.backward_helpers}

    def mm(mat1, mat2):
        return registry.dispatch(MatmulRequest("mm", mat1, mat2, schema="aten::mm"))

    def sparse_sparse_mm(mat1, mat2):
        if mat1.layout == torch.strided or mat2.layout == torch.strided:
            raise RuntimeError("_sparse_sparse_matmul requires two sparse operands")
        return registry.dispatch(MatmulRequest("mm", mat1, mat2,
                                                schema="aten::_sparse_sparse_matmul"))

    def addmm(self, mat1, mat2, *, beta=1, alpha=1):
        return registry.dispatch(MatmulRequest("addmm", mat1, mat2, self, beta, alpha,
                                                schema="aten::addmm"))

    def addmm_out(self, mat1, mat2, *, beta=1, alpha=1, out):
        return registry.dispatch(MatmulRequest("addmm", mat1, mat2, self, beta, alpha, out,
                                                schema="aten::addmm.out"))

    def mm_out(mat1, mat2, *, out):
        return registry.dispatch(MatmulRequest("mm", mat1, mat2, out=out, schema="aten::mm.out"))

    def sparse_addmm(self, mat1, mat2, *, beta=1, alpha=1):
        return registry.dispatch(MatmulRequest("addmm", mat1, mat2, self, beta, alpha,
                                                schema="aten::_sparse_addmm"))

    implementations = {
        "mm": mm,
        "mm.out": mm_out,
        "addmm": addmm,
        "addmm.out": addmm_out,
        "_sparse_addmm": sparse_addmm,
        "_sparse_sparse_matmul": sparse_sparse_mm,
    }
    for dispatch_key in ("SparsePrivateUse1", "SparseCsrPrivateUse1"):
        for schema, implementation in implementations.items():
            library.impl(schema, implementation, dispatch_key)
        for schema, implementation in backward_helpers.items():
            if dispatch_key in BACKWARD_HELPER_KEYS[schema]:
                selected = _select_backward_helper(
                    dispatch_key, schema, implementation, csr_add_out, csr_add_inplace
                )
                library.impl(schema, selected, dispatch_key)
    if any(capability.backward is not None for capability in registry.capabilities.values()):
        register_autograd(library, registry)
    return library
