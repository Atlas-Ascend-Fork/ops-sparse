# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CPU contract tests for SparseToDense input validation before empty-tensor shortcuts."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import torch


def _load_sparse2dense():
    root = Path(__file__).resolve().parents[3]
    builder_spec = importlib.util.spec_from_file_location(
        "cann_ops_sparse.op_builder.builder",
        root / "torch_extension/cann_ops_sparse/op_builder/builder.py",
    )
    builder_mod = importlib.util.module_from_spec(builder_spec)

    s2d_name = "cann_ops_sparse.ops.sparse.sparse2dense.sparse2dense"
    s2d_spec = importlib.util.spec_from_file_location(
        s2d_name,
        root / "sparse/sparse2dense/torch_extension/sparse2dense.py",
    )
    s2d_mod = importlib.util.module_from_spec(s2d_spec)

    stubs = {
        "cann_ops_sparse": ModuleType("cann_ops_sparse"),
        "cann_ops_sparse.op_builder": ModuleType("cann_ops_sparse.op_builder"),
        "cann_ops_sparse.op_builder.builder": builder_mod,
        "cann_ops_sparse.ops": ModuleType("cann_ops_sparse.ops"),
        "cann_ops_sparse.ops.sparse": ModuleType("cann_ops_sparse.ops.sparse"),
        "cann_ops_sparse.ops.sparse.sparse2dense": ModuleType("cann_ops_sparse.ops.sparse.sparse2dense"),
        s2d_name: s2d_mod,
    }
    with patch.dict(sys.modules, stubs):
        builder_spec.loader.exec_module(builder_mod)
        s2d_spec.loader.exec_module(s2d_mod)
    return s2d_mod


sparse2dense = _load_sparse2dense()
sparse_to_dense = getattr(sparse2dense, "_sparse_to_dense")
op_builder = getattr(sparse2dense, "_sparse2dense_op_builder")


@pytest.mark.parametrize("native_csc_coo", (True, False))
@pytest.mark.parametrize("nnz", (0, 1))
def test_rejects_1d_coo_with_runtime_error(monkeypatch, native_csc_coo, nnz):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    monkeypatch.setattr(
        op_builder,
        "load",
        lambda: pytest.fail("JIT loader must not run on invalid input"),
    )
    indices = torch.zeros((1, nnz), dtype=torch.int64)
    values = torch.ones((nnz,), dtype=torch.float32)
    tensor = torch.sparse_coo_tensor(indices, values, size=(4,))
    with pytest.raises(RuntimeError, match="2-D matrices"):
        sparse_to_dense(tensor, None)


@pytest.mark.parametrize("native_csc_coo", (True, False))
def test_rejects_3d_empty_coo(monkeypatch, native_csc_coo):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    monkeypatch.setattr(
        op_builder,
        "load",
        lambda: pytest.fail("JIT loader must not run on 3-D tensor"),
    )
    indices = torch.zeros((3, 0), dtype=torch.int64)
    values = torch.zeros((0,), dtype=torch.float32)
    tensor = torch.sparse_coo_tensor(indices, values, size=(2, 3, 4))
    with pytest.raises(RuntimeError, match="2-D matrices"):
        sparse_to_dense(tensor, None)


@pytest.mark.parametrize("native_csc_coo", (True, False))
def test_rejects_hybrid_2d_empty_coo(monkeypatch, native_csc_coo):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    monkeypatch.setattr(
        op_builder,
        "load",
        lambda: pytest.fail("JIT loader must not run on hybrid COO"),
    )
    indices = torch.zeros((1, 0), dtype=torch.int64)
    values = torch.zeros((0, 3), dtype=torch.float32)
    tensor = torch.sparse_coo_tensor(indices, values, size=(2, 3))
    with pytest.raises(RuntimeError, match="plain 2-D sparse"):
        sparse_to_dense(tensor, None)


@pytest.mark.parametrize("native_csc_coo", (True, False))
@pytest.mark.parametrize("bad_dtype", (torch.float64, torch.int64, torch.bool))
@pytest.mark.parametrize("layout", (torch.sparse_csr, torch.sparse_csc, torch.sparse_coo))
def test_rejects_unsupported_dtype_even_when_empty(monkeypatch, native_csc_coo, bad_dtype, layout):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    monkeypatch.setattr(
        op_builder,
        "load",
        lambda: pytest.fail("JIT loader must not run on unsupported dtype"),
    )
    if layout == torch.sparse_coo:
        tensor = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((0,), dtype=bad_dtype),
            size=(2, 3),
        )
    elif layout == torch.sparse_csr:
        tensor = torch.sparse_csr_tensor(
            torch.zeros((3,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=bad_dtype),
            size=(2, 3),
        )
    else:
        tensor = torch.sparse_csc_tensor(
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=bad_dtype),
            size=(2, 3),
        )
    with pytest.raises(RuntimeError, match="SparseToDense supports"):
        sparse_to_dense(tensor, None)


@pytest.mark.parametrize("native_csc_coo", (True, False))
def test_rejects_oversized_empty_dimensions(monkeypatch, native_csc_coo):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    tensor = torch.sparse_csr_tensor(
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((0,), dtype=torch.int32),
        torch.zeros((0,), dtype=torch.float32),
        size=(0, (1 << 31)),
    )
    with pytest.raises(RuntimeError, match="exceeds the int32 limit"):
        sparse_to_dense(tensor, None)


@pytest.mark.parametrize("native_csc_coo", (True, False))
@pytest.mark.parametrize(
    "src_dtype",
    (
        torch.int8,
        torch.int32,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.complex64,
    ),
)
@pytest.mark.parametrize("layout", (torch.sparse_csr, torch.sparse_csc, torch.sparse_coo))
def test_valid_empty_sparse_returns_zeros_without_jit(monkeypatch, native_csc_coo, src_dtype, layout):
    monkeypatch.setattr(sparse2dense, "_soc_supports_native_csc_coo", lambda t: native_csc_coo)
    monkeypatch.setattr(
        op_builder,
        "load",
        lambda: pytest.fail("empty sparse shortcut should not invoke JIT build"),
    )
    if layout == torch.sparse_coo:
        tensor = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((0,), dtype=src_dtype),
            size=(2, 3),
        )
    elif layout == torch.sparse_csr:
        tensor = torch.sparse_csr_tensor(
            torch.zeros((3,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=src_dtype),
            size=(2, 3),
        )
    else:
        tensor = torch.sparse_csc_tensor(
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=src_dtype),
            size=(2, 3),
        )
    out = sparse_to_dense(tensor, None)
    assert out.shape == (2, 3)
    assert out.dtype == src_dtype
    assert torch.equal(out, torch.zeros((2, 3), dtype=src_dtype))
