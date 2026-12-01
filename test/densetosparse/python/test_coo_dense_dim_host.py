# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU registration-layer checks; these do not qualify a native/NPU backend.

Import the complete production module with only the NPU metadata guard, lazy
builder and registration decorators isolated. All conversion computations and
reference sparse tensors use real CPU Torch. No torch_npu import is attempted.
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "sparse/densetosparse/torch_extension/dense_to_sparse.py"
DTYPES = (torch.int8, torch.float16, torch.bfloat16, torch.float32, torch.complex64)


def cpu_coo(tensor):
    sparse = tensor.to_sparse().coalesce()
    return sparse.values(), sparse.indices()[0], sparse.indices()[1]


@pytest.fixture
def registration(monkeypatch):
    prefix = "_coo_dense_dim_host"

    class Builder:
        def __init__(self, *args, **kwargs):
            self.backend = types.SimpleNamespace(to_coo=Mock(side_effect=cpu_coo))

        def load(self):
            return self.backend

    for suffix in ("", ".ops", ".ops.sparse", ".ops.sparse.densetosparse", ".op_builder"):
        package = types.ModuleType(prefix + suffix)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, prefix + suffix, package)
    builder = types.ModuleType(prefix + ".op_builder.builder")
    builder.OpBuilder = Builder
    monkeypatch.setitem(sys.modules, builder.__name__, builder)
    name = prefix + ".ops.sparse.densetosparse.registration"
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    module = importlib.util.module_from_spec(spec)
    implementations = {}

    def capture_implementation(operation, *args, **kwargs):
        def register(function):
            implementations[operation] = function
            return function
        return register

    with monkeypatch.context() as scope:
        scope.setattr(torch.library, "impl", capture_implementation)
        spec.loader.exec_module(module)
    # Only admit CPU fixtures past the production NPU-only metadata check.
    monkeypatch.setattr(module, "_check_dense", lambda tensor, dim=2: None)
    return types.SimpleNamespace(
        dispatch=implementations["aten::_to_sparse"],
        backend=module.dense_to_sparse_op_builder.backend,
    )


def dense_input(dtype, case):
    if case == "empty_rows":
        return torch.empty((0, 3), dtype=dtype)
    if case == "empty_columns":
        return torch.empty((3, 0), dtype=dtype)
    values = torch.tensor([[0, 2, 0], [0, 0, 0], [3, 0, -1]], dtype=torch.float32)
    return values.to(dtype)


@pytest.mark.parametrize("layout", (None, torch.sparse_coo))
@pytest.mark.parametrize("dense_dim", (None, 0, 1))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", ("nonzero", "empty_rows", "empty_columns"))
def test_layout_dispatch_preserves_coo_dimensions(registration, layout, dense_dim, dtype, case):
    source = dense_input(dtype, case)
    actual = registration.dispatch(source, layout=layout, dense_dim=dense_dim)
    expected = source.to_sparse(layout=layout, dense_dim=dense_dim).coalesce()
    assert actual.layout == expected.layout
    assert actual.shape == expected.shape
    assert actual.sparse_dim() == expected.sparse_dim()
    assert actual.dense_dim() == expected.dense_dim()
    assert torch.equal(actual.indices(), expected.indices())
    assert torch.equal(actual.values(), expected.values())
    assert torch.equal(actual.to_dense(), source)
    if dense_dim == 1:
        registration.backend.to_coo.assert_not_called()


@pytest.mark.parametrize("layout", (None, torch.sparse_coo))
@pytest.mark.parametrize("dense_dim", (-1, 2, 3))
def test_unsupported_dimensions_fail_before_native_loading(registration, layout, dense_dim):
    with pytest.raises(RuntimeError, match="unsupported sparse_dim/dense_dim"):
        registration.dispatch(torch.ones(2, 3), layout=layout, dense_dim=dense_dim)
    registration.backend.to_coo.assert_not_called()


@pytest.mark.parametrize("layout", (None, torch.sparse_coo))
def test_coo_rejects_blocksize_before_native_loading(registration, layout):
    with pytest.raises(RuntimeError, match="blocksize requires a BSR"):
        registration.dispatch(torch.ones(2, 3), layout=layout, blocksize=(1, 1))
    registration.backend.to_coo.assert_not_called()
