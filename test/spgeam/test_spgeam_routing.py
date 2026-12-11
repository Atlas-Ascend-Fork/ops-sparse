# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CPU contract tests for SpGEAM ATen routing, alpha narrowing, and lazy JIT registration."""

import importlib.util
import math
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_registration_module():
    pkg_name = "_spgeam_test_matmul"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / "torch_extension/cann_ops_sparse/ops/matmul")]
        sys.modules[pkg_name] = pkg
    for mod in ("dispatch", "autograd", "sparse_helpers", "registration"):
        full_name = f"{pkg_name}.{mod}"
        if full_name not in sys.modules:
            path = _REPO_ROOT / "torch_extension/cann_ops_sparse/ops/matmul" / f"{mod}.py"
            spec = importlib.util.spec_from_file_location(full_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{pkg_name}.registration"]


def _load_spgeam_aten_module():
    pkg_name = "_spgeam_test_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / "sparse/spgeam/torch_extension")]
        sys.modules[pkg_name] = pkg
    op_builder_mod = types.ModuleType("_spgeam_test_op_builder")

    class _StubOpBuilder:
        def __init__(self, name, category=None):
            self.name = name
            self.category = category
            self.load_calls = 0

        def load(self):
            self.load_calls += 1
            raise AssertionError("JIT load must not be triggered during import or registration")

    op_builder_mod.OpBuilder = _StubOpBuilder
    for mod_name in ("coo_indices", "csr_indices", "csr_validate"):
        full_name = f"{pkg_name}.{mod_name}"
        if full_name not in sys.modules:
            path = _REPO_ROOT / "sparse/spgeam/torch_extension" / f"{mod_name}.py"
            spec = importlib.util.spec_from_file_location(full_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            spec.loader.exec_module(module)
    adapter_name = f"{pkg_name}.adapter"
    if adapter_name not in sys.modules:
        adapter_mod = types.ModuleType(adapter_name)
        setattr(adapter_mod, "_builder", _StubOpBuilder("spgeam", category="sparse"))
        sys.modules[adapter_name] = adapter_mod
    aten_name = f"{pkg_name}.aten"
    if aten_name not in sys.modules:
        path = _REPO_ROOT / "sparse/spgeam/torch_extension/aten.py"
        spec = importlib.util.spec_from_file_location(aten_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[aten_name] = module
        spec.loader.exec_module(module)
    return sys.modules[aten_name], getattr(sys.modules[adapter_name], "_builder")


class _FakeStorage:
    def __init__(self, ptr, nbytes):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self):
        return self._ptr

    def nbytes(self):
        return self._nbytes


class _FakeMember:
    def __init__(self, dtype, device, ptr, nbytes=16, contiguous=True):
        self.dtype = dtype
        self.device = device
        self._storage = _FakeStorage(ptr, nbytes)
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous

    def untyped_storage(self):
        return self._storage


class _FakeDevice:
    def __init__(self, device_type="npu", index=0):
        self.type = device_type
        self.index = index

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and (self.type, self.index) == (other.type, other.index)


class _FakeSparseTensor:
    def __init__(
        self,
        *,
        layout=torch.sparse_csr,
        shape=(2, 2),
        dtype=torch.float32,
        index_dtype=torch.int32,
        col_index_dtype=None,
        device=None,
        ptrs=(100, 200, 300),
        nbytes=(16, 16, 16),
        contiguous=(True, True, True),
    ):
        self.layout = layout
        self.shape = shape
        self.dtype = dtype
        self.device = device if device is not None else _FakeDevice("npu", 0)
        col_dt = index_dtype if col_index_dtype is None else col_index_dtype
        self._row = _FakeMember(index_dtype, self.device, ptrs[0], nbytes[0], contiguous[0])
        self._col = _FakeMember(col_dt, self.device, ptrs[1], nbytes[1], contiguous[1])
        self._val = _FakeMember(dtype, self.device, ptrs[2], nbytes[2], contiguous[2])

    def dim(self):
        return len(self.shape)

    def crow_indices(self):
        return self._row

    def col_indices(self):
        return self._col

    def values(self):
        return self._val


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_routing_selects_spgeam_for_valid_2d_csr_npu(dtype, index_dtype):
    reg = _load_registration_module()
    can_use = getattr(reg, "_can_use_spgeam_add")
    wrap_out = getattr(reg, "_wrap_csr_add_out")
    wrap_inplace = getattr(reg, "_wrap_csr_add_inplace")
    a = _FakeSparseTensor(dtype=dtype, index_dtype=index_dtype, ptrs=(1, 2, 3))
    b = _FakeSparseTensor(dtype=dtype, index_dtype=index_dtype, ptrs=(4, 5, 6))
    out = _FakeSparseTensor(dtype=dtype, index_dtype=index_dtype, ptrs=(7, 8, 9))

    assert can_use(a, b, out=out) is True
    assert can_use(a, b) is True

    spgeam_out = MagicMock(return_value=out)
    spgeam_inplace = MagicMock(return_value=a)
    with patch.object(reg, "sparse_add_out") as fallback_out, patch.object(reg, "sparse_add_inplace") as fallback_in:
        assert wrap_out(spgeam_out)(a, b, alpha=2.0, out=out) is out
        spgeam_out.assert_called_once_with(a, b, alpha=2.0, out=out)
        fallback_out.assert_not_called()

        assert wrap_inplace(spgeam_inplace)(a, b, alpha=2.0) is a
        spgeam_inplace.assert_called_once_with(a, b, alpha=2.0)
        fallback_in.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64, torch.complex128])
def test_routing_preserves_fallback_for_non_spgeam_dtypes(dtype):
    reg = _load_registration_module()
    can_use = getattr(reg, "_can_use_spgeam_add")
    wrap_out = getattr(reg, "_wrap_csr_add_out")
    wrap_inplace = getattr(reg, "_wrap_csr_add_inplace")
    a = _FakeSparseTensor(dtype=dtype, ptrs=(1, 2, 3))
    b = _FakeSparseTensor(dtype=dtype, ptrs=(4, 5, 6))
    out = _FakeSparseTensor(dtype=dtype, ptrs=(7, 8, 9))

    assert can_use(a, b, out=out) is False
    assert can_use(a, b) is False

    spgeam_out = MagicMock(side_effect=AssertionError("must not route unsupported dtype to spgeam"))
    spgeam_inplace = MagicMock(side_effect=AssertionError("must not route unsupported dtype to spgeam"))
    with patch.object(reg, "sparse_add_out", return_value=out) as fallback_out, \
         patch.object(reg, "sparse_add_inplace", return_value=a) as fallback_in:
        assert wrap_out(spgeam_out)(a, b, alpha=1, out=out) is out
        fallback_out.assert_called_once_with(a, b, alpha=1, out=out)
        assert wrap_inplace(spgeam_inplace)(a, b, alpha=1) is a
        fallback_in.assert_called_once_with(a, b, alpha=1)


@pytest.mark.parametrize("layout", [torch.sparse_csc, torch.sparse_bsr, torch.sparse_coo, torch.strided])
def test_routing_preserves_fallback_for_non_csr_layouts(layout):
    reg = _load_registration_module()
    can_use = getattr(reg, "_can_use_spgeam_add")
    a = _FakeSparseTensor(layout=layout, ptrs=(1, 2, 3))
    b = _FakeSparseTensor(layout=layout, ptrs=(4, 5, 6))
    out = _FakeSparseTensor(layout=layout, ptrs=(7, 8, 9))

    assert can_use(a, b, out=out) is False
    assert can_use(a, b) is False


def test_routing_rejects_aliased_out_non_2d_cross_device_and_non_contiguous():
    reg = _load_registration_module()
    can_use = getattr(reg, "_can_use_spgeam_add")
    a = _FakeSparseTensor(ptrs=(1, 2, 3))
    b = _FakeSparseTensor(ptrs=(4, 5, 6))
    # Direct object alias and shared-storage alias must fall back to sparse_add_out.
    assert can_use(a, b, out=a) is False
    assert can_use(a, b, out=b) is False
    shared_out = _FakeSparseTensor(ptrs=(7, 2, 9))
    assert can_use(a, b, out=shared_out) is False
    # 3D batched CSR must fall back.
    a3d = _FakeSparseTensor(shape=(2, 2, 2), ptrs=(1, 2, 3))
    b3d = _FakeSparseTensor(shape=(2, 2, 2), ptrs=(4, 5, 6))
    assert can_use(a3d, b3d) is False
    # Different NPU devices or CPU device must fall back.
    other_dev = _FakeSparseTensor(device=_FakeDevice("npu", 1), ptrs=(4, 5, 6))
    cpu_dev = _FakeSparseTensor(device=_FakeDevice("cpu", 0), ptrs=(1, 2, 3))
    assert can_use(a, other_dev) is False
    assert can_use(cpu_dev, cpu_dev) is False
    # Non-contiguous CSR arrays or mixed index dtypes must fall back.
    non_contig = _FakeSparseTensor(ptrs=(4, 5, 6), contiguous=(True, False, True))
    mixed_idx = _FakeSparseTensor(index_dtype=torch.int64, ptrs=(4, 5, 6))
    assert can_use(a, non_contig) is False
    assert can_use(a, mixed_idx) is False


def test_tiny_alpha_narrowing_uses_narrowed_scalar_consistently():
    aten, _ = _load_spgeam_aten_module()
    prepare = getattr(aten, "_prepare_scalars_and_rhs")
    row = torch.tensor([0, 2], dtype=torch.int32)
    col = torch.tensor([0, 1], dtype=torch.int32)
    val_fp32 = torch.tensor([1e38, float("inf")], dtype=torch.float32)

    # 1e-46 is non-zero in float64 but narrows to +0.0 in float32.
    scalars, bb = prepare(torch.float32, 1e-46, (row, col, val_fp32))
    assert scalars.tolist() == [1.0, 1.0]
    assert bb[2][0].item() == 0.0
    assert math.copysign(1.0, bb[2][0].item()) == 1.0
    assert math.isnan(bb[2][1].item())

    # -1e-46 narrows to -0.0 in float32; sign of zero is preserved.
    scalars_neg, bb_neg = prepare(torch.float32, -1e-46, (row, col, val_fp32))
    assert scalars_neg.tolist() == [1.0, 1.0]
    assert bb_neg[2][0].item() == 0.0
    assert math.copysign(1.0, bb_neg[2][0].item()) == -1.0
    assert math.isnan(bb_neg[2][1].item())

    # complex64 tiny alpha narrows to 0j and sets active unit coefficient.
    val_c64 = torch.tensor([1e38 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64)
    scalars_c, bb_c = prepare(torch.complex64, 1e-46 + 1e-46j, (row, col, val_c64))
    assert scalars_c[1].item() == 1.0 + 0.0j
    torch.testing.assert_close(bb_c[2], torch.zeros(2, dtype=torch.complex64), rtol=0, atol=0)

    # Non-zero alpha keeps bb untouched.
    scalars_nz, bb_nz = prepare(torch.float32, 2.5, (row, col, val_fp32))
    assert scalars_nz[1].item() == 2.5
    assert bb_nz[2] is val_fp32


def test_register_aten_spgeam_is_idempotent_and_lazy():
    aten, builder = _load_spgeam_aten_module()
    fake_lib = MagicMock()
    old_lib = getattr(aten, "_library")
    setattr(aten, "_library", None)
    try:
        with patch.object(torch.library, "Library", return_value=fake_lib) as lib_ctor:
            aten.register_aten_spgeam()
            aten.register_aten_spgeam()
            assert lib_ctor.call_count == 1
            assert builder.load_calls == 0
            registered = {(call.args[0], call.args[2]) for call in fake_lib.impl.call_args_list}
            assert ("add.Tensor", "SparseCsrPrivateUse1") in registered
            assert ("add.out", "SparseCsrPrivateUse1") in registered
            assert ("add_.Tensor", "SparseCsrPrivateUse1") in registered
    finally:
        setattr(aten, "_library", old_lib)
