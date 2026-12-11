# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""NPU ATen add.out / add_.Tensor regression tests for CSR SpGEAM."""

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("SpGEAM ATen dispatch requires an NPU")
    import cann_ops_sparse  # noqa: F401
    from cann_ops_sparse.ops.sparse.spgeam import register_aten_spgeam

    register_aten_spgeam()
    return torch.device("npu", torch.npu.current_device())


def csr(col, values):
    return torch.sparse_csr_tensor(col.new_tensor([0, col.numel()]), col, values,
                                   size=(1, 3), check_invariants=True)


def snapshot(matrix):
    return tuple(x.detach().cpu().view(torch.uint8).clone()
                 for x in (matrix.crow_indices(), matrix.col_indices(), matrix.values()))


@pytest.mark.parametrize("shared_member", ["col", "values"])
@pytest.mark.parametrize("empty_input", [False, True], ids=["empty_out", "empty_input"])
def test_out_rejects_shared_storage_of_empty_view(device, shared_member, empty_input):
    from cann_ops_sparse import ops
    from cann_ops_sparse.ops.sparse.spgeam import spgeam_add_out

    col = torch.tensor([1], dtype=torch.int32, device=device)
    values = torch.tensor([-3.0], dtype=torch.float32, device=device)
    full = csr(col, values)
    empty = csr(col[:0] if shared_member == "col" else col.new_empty(0),
                values[:0] if shared_member == "values" else values.new_empty(0))
    other = csr(col.new_tensor([2]), values.new_tensor([4.0]))
    a, b, out = (empty, other, full) if empty_input else (other, full, empty)
    before = tuple(snapshot(matrix) for matrix in (a, b, out))

    with pytest.raises(RuntimeError, match="SPGEAM_ATEN_INVALID_PARAMETER: out aliases an input"):
        spgeam_add_out(a, b, alpha=0, out=out)
    if not getattr(ops, "_has_matmul_capabilities", False):
        with pytest.raises(RuntimeError, match="SPGEAM_ATEN_INVALID_PARAMETER: out aliases an input"):
            torch.add(a, b, alpha=0, out=out)
    torch.testing.assert_close(tuple(snapshot(matrix) for matrix in (a, b, out)), before)


def test_independent_empty_out_keeps_zero_scaled_columns(device):
    col = torch.tensor([0, 2], dtype=torch.int32, device=device)
    values = torch.tensor([7.0, 0.0], dtype=torch.float32, device=device)
    a = csr(col.new_empty(0), values.new_empty(0))
    b = csr(col, values)
    out = csr(col.new_empty(0), values.new_empty(0))
    before = (snapshot(a), snapshot(b))

    assert torch.add(a, b, alpha=0, out=out) is out
    assert out.layout == torch.sparse_csr and out.shape == b.shape
    assert getattr(out, "_nnz")() == 2
    torch.testing.assert_close(out.crow_indices(), col.new_tensor([0, 2]))
    torch.testing.assert_close(out.col_indices(), col)
    torch.testing.assert_close(out.values(), values.new_zeros(2), rtol=0, atol=0)
    torch.testing.assert_close((snapshot(a), snapshot(b)), before)


def test_inplace_add_updates_union_on_device(device):
    a = csr(torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([1.5], dtype=torch.float32, device=device))
    b = csr(torch.tensor([2], dtype=torch.int32, device=device),
            torch.tensor([3.0], dtype=torch.float32, device=device))
    assert a.add_(b, alpha=2.0) is a
    torch.testing.assert_close(a.crow_indices(), torch.tensor([0, 2], dtype=torch.int32, device=device))
    torch.testing.assert_close(a.col_indices(), torch.tensor([0, 2], dtype=torch.int32, device=device))
    torch.testing.assert_close(a.values(), torch.tensor([1.5, 6.0], dtype=torch.float32, device=device))
