# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise the production Python SpMM VJP with native CPU Torch tensors."""

import gc
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_matmul_dispatch import router

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "cann_ops_sparse.ops.sparse.spmm.spmm_backward", ROOT / "sparse/spmm/torch_extension/spmm_backward.py")
backward = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {SPEC.name: backward, "cann_ops_sparse.ops.matmul.dispatch": router}):
    SPEC.loader.exec_module(backward)
    from cann_ops_sparse.ops.sparse.spmm.spmm_backward import (
        _TRANSPOSE_CACHE as transpose_cache,
        _TRANSPOSE_WORKSPACE as transpose_workspace,
        _TransposeWorkspace as TransposeWorkspace,
        _narrow_transpose_index as narrow_transpose_index,
        _transpose_csr as transpose_csr,
    )


@pytest.mark.parametrize("layout", (torch.sparse_coo, torch.sparse_csr))
@pytest.mark.parametrize("sparse_left,schema", (
    (True, "aten::_sparse_addmm"), (True, "aten::addmm"), (False, "aten::addmm")))
@pytest.mark.parametrize("dense_value,grad_value,alpha", (
    (400.0, 400.0, 0.125), (400.0, 400.0, -0.125),
    (2.0 ** -12, 2.0 ** -13, 1024.0), (400.0, 400.0, 0.0), (4.0, 5.0, 0.125)))
def test_scale_before_fp16_rounding(layout, sparse_left, schema, dense_value, grad_value, alpha):
    sparse = torch.ones((1, 1), dtype=torch.float16).to_sparse(layout=layout).requires_grad_()
    dense = torch.tensor([[dense_value]], dtype=torch.float16)
    gradient = torch.tensor([[grad_value]], dtype=torch.float16)
    left, right = (sparse, dense) if sparse_left else (dense, sparse)
    request = router.MatmulRequest("addmm", left, right, torch.zeros_like(dense),
                                   alpha=alpha, beta=0, schema=schema)
    actual = backward.spmm_backward(request, gradient)[1 if sparse_left else 2].to_dense()
    # Independent FP64 native autograd; input numbers are exactly the original FP16 values.
    a = left.detach().to_dense().double().requires_grad_(sparse_left)
    b = right.detach().to_dense().double().requires_grad_(not sparse_left)
    torch.addmm(torch.zeros_like(a), a, b, alpha=alpha, beta=0).backward(gradient.double())
    expected = (a.grad if sparse_left else b.grad).half()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", (torch.float32, torch.complex64))
def test_existing_scaling_and_conjugation(dtype):
    a = torch.tensor([[1, 0], [0, 2]], dtype=dtype).to_sparse_coo().requires_grad_()
    b = torch.tensor([[1, 2], [3, 4]], dtype=dtype)
    g = torch.tensor([[2, 3], [4, 5]], dtype=dtype)
    alpha = 0.5 if dtype == torch.float32 else 1 + 2j
    request = router.MatmulRequest("addmm", a, b, torch.zeros_like(b), alpha=alpha,
                                   beta=0, schema="aten::_sparse_addmm")
    actual = backward.spmm_backward(request, g)[1].to_dense()
    oracle_a = a.detach().to_dense().to(torch.complex128 if dtype.is_complex else torch.float64)
    oracle_a.requires_grad_()
    torch.addmm(torch.zeros_like(oracle_a), oracle_a, b.to(oracle_a.dtype), alpha=alpha,
                beta=0).backward(g.to(oracle_a.dtype))
    expected = torch.diag(torch.diag(oracle_a.grad)).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_sparse_gradient_preserves_shape_and_dtype():
    a = torch.zeros((2, 2), dtype=torch.float16).to_sparse_coo().requires_grad_()
    b = torch.ones((2, 2), dtype=torch.float16)
    request = router.MatmulRequest("addmm", a, b, torch.zeros_like(b), alpha=1024,
                                   beta=0, schema="aten::_sparse_addmm")
    result = backward.spmm_backward(request, b)[1]
    assert result.shape == a.shape
    assert result.dtype == a.dtype
    assert result.coalesce().values().numel() == 0


@pytest.fixture
def transpose_on_cpu(monkeypatch):
    stream = object()

    def event():
        return SimpleNamespace(record=lambda current: None)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda device: stream, Event=event), raising=False)
    monkeypatch.setattr(backward, "index_conversion_available", lambda tensor, name: True)
    transpose_cache.clear()
    yield
    transpose_cache.clear()


@pytest.mark.parametrize("layout", ("coo", "csr_columns", "csr_offsets", "shared_coo", "shared_csr"))
def test_transpose_invalidates_constructor_index_alias(transpose_on_cpu, layout):
    rows = torch.tensor([0, 1, 2])
    columns = torch.tensor([0, 1])
    indices = torch.tensor([[0, 1], [0, 1]])
    values = torch.ones(2)
    sparse = (torch.sparse_coo_tensor(indices, values, (2, 2), is_coalesced=True)
              if layout in ("coo", "shared_coo") else torch.sparse_csr_tensor(rows, columns, values, size=(2, 2)))
    first = transpose_csr(sparse)
    old_entry = transpose_cache[id(sparse)]
    if layout == "shared_coo":
        other = torch.sparse_coo_tensor(indices, values, (2, 2), is_coalesced=True)
        other.indices()[1].copy_(torch.tensor([1, 0]))
    elif layout == "shared_csr":
        other = torch.sparse_csr_tensor(rows, columns, values, size=(2, 2))
        other.col_indices().copy_(torch.tensor([1, 0]))
    elif layout == "coo":
        indices[1].copy_(torch.tensor([1, 0]))
    elif layout == "csr_columns":
        columns.copy_(torch.tensor([1, 0]))
    else:
        rows.copy_(torch.tensor([0, 0, 2]))
    actual = transpose_csr(sparse)
    assert actual.crow_indices().dtype == torch.int32
    assert actual.col_indices().dtype == torch.int32
    torch.testing.assert_close(first.to_dense(), torch.eye(2))
    torch.testing.assert_close(actual.to_dense(), sparse.to_dense().mT)
    assert transpose_cache[id(sparse)] is not old_entry


@pytest.mark.parametrize("layout", (torch.sparse_coo, torch.sparse_csr))
def test_transpose_reuses_topology_after_value_update(transpose_on_cpu, layout):
    values = torch.ones(2)
    sparse = (torch.sparse_coo_tensor(torch.tensor([[0, 1], [0, 1]]), values,
                                     (2, 2), is_coalesced=True)
              if layout == torch.sparse_coo else torch.sparse_csr_tensor(
                  torch.tensor([0, 1, 2]), torch.tensor([0, 1]), values, size=(2, 2)))
    transpose_csr(sparse)
    old_entry = transpose_cache[id(sparse)]
    sparse.values().mul_(2)
    actual = transpose_csr(sparse)
    torch.testing.assert_close(actual.to_dense(), 2 * torch.eye(2))
    assert transpose_cache[id(sparse)] is old_entry


def test_transpose_rejects_unrepresentable_column(transpose_on_cpu):
    sparse = torch.sparse_coo_tensor(
        torch.tensor([[2 ** 31], [0]]), torch.ones(1), (2 ** 31 + 1, 1), is_coalesced=True)
    with pytest.raises(RuntimeError, match="column-index values must fit signed int32"):
        transpose_csr(sparse)
    assert id(sparse) not in transpose_cache


@pytest.mark.parametrize("value", (-2 ** 31, 2 ** 31 - 1))
def test_transpose_narrowing_preserves_int32_limits(value):
    original = torch.tensor([value], dtype=torch.int64)
    actual = narrow_transpose_index(original, "column-index")
    assert actual.dtype == torch.int32
    torch.testing.assert_close(actual.to(torch.int64), original)


def test_transpose_waits_for_snapshot_on_another_stream(transpose_on_cpu, monkeypatch):
    sparse = torch.eye(2).to_sparse_csr()
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    events, recorded = [], []
    stream = SimpleNamespace(wait_event=events.append)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: recorded.append((id(t), s)))
    transpose_csr(sparse)
    assert events == [entry.ready]
    for tensor in (entry.index_snapshot, entry.offsets, entry.columns, entry.permutation):
        assert (id(tensor), stream) in recorded

    recorded.clear()
    update_stream = SimpleNamespace(wait_event=events.append, name="update")
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: update_stream)
    sparse.col_indices().copy_(torch.tensor([1, 0]))
    actual = transpose_csr(sparse)
    rebuilt = transpose_cache[id(sparse)]
    assert events == [entry.ready, entry.ready]
    assert rebuilt is not entry
    assert rebuilt.stream is update_stream
    for tensor in (entry.index_snapshot, entry.offsets, entry.columns, entry.permutation):
        assert (id(tensor), update_stream) in recorded
    torch.testing.assert_close(actual.to_dense(), sparse.to_dense().mT)


@pytest.mark.parametrize("layout", (torch.sparse_coo, torch.sparse_csr))
@pytest.mark.parametrize("limit", (0, 31, 32, 39, 40, 128))
def test_transpose_workspace_boundaries(transpose_on_cpu, monkeypatch, layout, limit):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", limit)
    sparse = torch.eye(2).to_sparse(layout=layout)
    actual = transpose_csr(sparse)
    assert transpose_workspace.used <= limit
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))
    assert (id(sparse) in transpose_cache) == (limit >= (32 if layout == torch.sparse_coo else 40))


def test_transpose_workspace_multiple_owners_and_recovery(transpose_on_cpu, monkeypatch):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", 64)
    first = torch.eye(2).to_sparse_coo()
    second = torch.eye(2).to_sparse_coo()
    first_result = transpose_csr(first)
    second_result = transpose_csr(second)
    assert transpose_workspace.used == 64
    assert id(first) in transpose_cache
    assert id(second) in transpose_cache
    first.indices()[1].copy_(torch.tensor([1, 0]))
    updated = transpose_csr(first)
    assert id(first) not in transpose_cache
    assert transpose_workspace.used == 64
    torch.testing.assert_close(updated.to_dense(), first.to_dense().mT)
    del first_result, second_result, second, updated
    gc.collect()
    assert transpose_workspace.used == 0
    transpose_csr(first)
    assert id(first) in transpose_cache
    assert transpose_workspace.used == 32


def test_transpose_workspace_allocation_failure_rolls_back(transpose_on_cpu, monkeypatch):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", 40)
    sparse = torch.eye(2).to_sparse_csr()
    with patch.object(torch, "cat", side_effect=RuntimeError("allocation failed")):
        with pytest.raises(RuntimeError, match="allocation failed"):
            transpose_csr(sparse)
    gc.collect()
    assert transpose_workspace.used == 0
    assert id(sparse) not in transpose_cache
    torch.testing.assert_close(transpose_csr(sparse).to_dense(), torch.eye(2))


def test_transpose_workspace_coo_hit_does_not_clone(transpose_on_cpu, monkeypatch):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", 32)
    sparse = torch.eye(2).to_sparse_coo()
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    with patch.object(torch.Tensor, "clone", side_effect=AssertionError("unexpected snapshot")):
        actual = transpose_csr(sparse)
    assert transpose_cache[id(sparse)] is entry
    assert transpose_workspace.used == 32
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))


def test_transpose_workspace_narrowing_reserves_round_trip(transpose_on_cpu, monkeypatch):
    gc.collect()
    index = torch.tensor([0, 1], dtype=torch.int64)
    monkeypatch.setattr(transpose_workspace, "limit", 23)
    assert narrow_transpose_index(index, "column-index") is index
    assert transpose_workspace.used == 0
    monkeypatch.setattr(transpose_workspace, "limit", 24)
    narrowed = narrow_transpose_index(index, "column-index")
    assert narrowed.dtype == torch.int32
    assert transpose_workspace.used == 24
    del narrowed
    gc.collect()
    assert transpose_workspace.used == 0


def test_transpose_workspace_concurrent_reservations(transpose_on_cpu, monkeypatch):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", 8)

    def allocate(_):
        return transpose_workspace.allocate(4, lambda: torch.zeros(1))

    with ThreadPoolExecutor(max_workers=4) as executor:
        tensors = list(executor.map(allocate, range(8)))
    assert sum(tensor is not None for tensor in tensors) == 2
    assert transpose_workspace.used == 8
    del tensors
    gc.collect()
    assert transpose_workspace.used == 0


def test_transpose_workspace_csr_hit_when_full(transpose_on_cpu, monkeypatch):
    gc.collect()
    monkeypatch.setattr(transpose_workspace, "limit", 40)
    sparse = torch.eye(2).to_sparse_csr()
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    with patch.object(torch, "cat", side_effect=AssertionError("workspace is full")):
        actual = transpose_csr(sparse)
        assert transpose_cache[id(sparse)] is entry
        sparse.col_indices().copy_(torch.tensor([1, 0]))
        updated = transpose_csr(sparse)
    assert id(sparse) not in transpose_cache
    assert transpose_workspace.used == 40
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))
    torch.testing.assert_close(updated.to_dense(), sparse.to_dense().mT)


def test_transpose_workspace_pending_reclaims_under_pressure(transpose_on_cpu, monkeypatch):
    workspace = TransposeWorkspace()
    workspace.limit = 8
    device = torch.device("privateuseone:0")
    synchronized = []

    def synchronize(current):
        synchronized.append(current)
        # Bytes finalized during synchronization need a later reclamation.
        workspace.used += 2
        workspace.release(2, device)

    monkeypatch.setattr(torch.npu, "synchronize", synchronize, raising=False)
    workspace.used = 4
    workspace.release(4, device)
    tensor = workspace.allocate(4, lambda: torch.zeros(1))
    assert synchronized == []
    assert workspace.used == 4
    assert workspace.pending[device] == 4
    second = workspace.allocate(4, lambda: torch.zeros(1))
    assert second is None
    assert synchronized == [device]
    assert workspace.pending[device] == 2
    del tensor
    gc.collect()
    recovered = workspace.allocate(4, lambda: torch.zeros(1))
    assert recovered is not None
    assert synchronized == [device]


def test_transpose_workspace_pending_sync_failure_preserves_budget(transpose_on_cpu, monkeypatch):
    workspace = TransposeWorkspace()
    workspace.limit = 4
    device = torch.device("privateuseone:0")
    workspace.used = 4
    workspace.release(4, device)
    with patch.object(torch.npu, "synchronize", side_effect=RuntimeError("sync failed"), create=True):
        with pytest.raises(RuntimeError, match="sync failed"):
            workspace.allocate(4, lambda: torch.zeros(1))
    assert workspace.used == 0
    assert workspace.pending[device] == 4
    synchronized = []
    monkeypatch.setattr(torch.npu, "synchronize", synchronized.append, raising=False)
    with ThreadPoolExecutor(max_workers=2) as executor:
        tensors = list(executor.map(lambda _: workspace.allocate(4, lambda: torch.zeros(1)), range(2)))
    assert sum(tensor is not None for tensor in tensors) == 1
    assert synchronized == [device]
    assert workspace.pending[device] == 0


def test_transpose_workspace_storage_alias_delays_reclamation(transpose_on_cpu, monkeypatch):
    workspace = TransposeWorkspace()
    workspace.limit = 4
    device = torch.device("privateuseone:0")
    synchronized = []
    monkeypatch.setattr(torch.npu, "synchronize", synchronized.append, raising=False)

    class DeviceTensor:
        def __init__(self):
            self.device = device
            self.tensor = torch.zeros(1)

        def untyped_storage(self):
            return self.tensor.untyped_storage()

    tensor = workspace.allocate(4, DeviceTensor)
    alias = tensor.untyped_storage()
    del tensor
    gc.collect()
    assert workspace.used == 0
    assert workspace.pending[device] == 4
    assert workspace.allocate(4, lambda: torch.zeros(1)) is None
    assert synchronized == []
    assert len(workspace.retired[device]) == 1
    del alias
    gc.collect()
    recovered = workspace.allocate(4, lambda: torch.zeros(1))
    assert recovered is not None
    assert synchronized == [device]
    assert workspace.pending[device] == 0
    assert workspace.retired[device] == []


def test_transpose_csr_reuses_comparison_scratch_and_promotes_on_change(transpose_on_cpu):
    sparse = torch.eye(2).to_sparse_csr()
    transpose_csr(sparse)
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    scratch = entry.scratch
    assert scratch is not None
    with patch.object(transpose_workspace, "allocate", side_effect=AssertionError("unexpected allocation")):
        actual = transpose_csr(sparse)
    assert entry.scratch is scratch
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))
    sparse.col_indices().copy_(torch.tensor([1, 0]))
    updated = transpose_csr(sparse)
    rebuilt = transpose_cache[id(sparse)]
    assert rebuilt is not entry
    assert rebuilt.index_snapshot is scratch
    assert entry.scratch is None
    assert rebuilt.scratch is None
    torch.testing.assert_close(updated.to_dense(), sparse.to_dense().mT)


def test_transpose_csr_cross_stream_preserves_original_scratch(transpose_on_cpu, monkeypatch):
    sparse = torch.eye(2).to_sparse_csr()
    transpose_csr(sparse)
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    scratch = entry.scratch
    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, current: None)
    actual = transpose_csr(sparse)
    assert entry.scratch is scratch
    assert transpose_cache[id(sparse)] is entry
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))


def test_transpose_csr_scratch_oom_uses_segmented_comparison(transpose_on_cpu):
    sparse = torch.eye(2).to_sparse_csr()
    transpose_csr(sparse)
    transpose_csr(sparse)
    entry = transpose_cache[id(sparse)]
    with patch.object(torch, "cat", side_effect=torch.OutOfMemoryError("scratch unavailable")):
        actual = transpose_csr(sparse)
    assert transpose_cache[id(sparse)] is entry
    assert entry.scratch is None
    torch.testing.assert_close(actual.to_dense(), torch.eye(2))
