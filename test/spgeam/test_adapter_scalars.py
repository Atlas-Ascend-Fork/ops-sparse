# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""NPU adapter tests verifying Host scalar copies for the native SpGEAM C API."""

import pytest
import torch


@pytest.fixture
def npu_bridge():
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("SpGEAM scalar transfer requires an NPU")
    from cann_ops_sparse.ops.sparse.spgeam import prepare_spgeam

    return torch.device("npu", torch.npu.current_device()), prepare_spgeam


@pytest.mark.parametrize("on_device", [False, True], ids=["host_coefficients", "device_coefficients"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_native_plan_uses_independent_host_coefficients(npu_bridge, on_device, dtype):
    device, prepare = npu_bridge
    scalar_device = device if on_device else torch.device("cpu")
    vals = dict(m=1, n=2, base=0, alg="DEFAULT")
    for side, col, value in (("a", 0, 4), ("b", 1, -3)):
        vals[f"row_{side}"] = torch.tensor([0, 1], dtype=torch.int32, device=device)
        vals[f"col_{side}"] = torch.tensor([col], dtype=torch.int32, device=device)
        vals[f"val_{side}"] = torch.tensor([value], dtype=dtype, device=device)
    factor = 2 + 3j if dtype == torch.complex64 else 2
    vals["alpha"] = torch.tensor([factor], dtype=dtype, device=scalar_device)
    vals["beta"] = torch.zeros(1, dtype=dtype, device=scalar_device)
    op = prepare(backend="npu", values=vals, device_id=device.index)
    try:
        # Caller owns incoming tensors. Changes after preparation must not affect the plan.
        vals["alpha"].zero_()
        vals["beta"].fill_(1)
        op.reset()
        count, row, col, values = op.run_combined()
        op.synchronize()
        assert all(x.device.type == "cpu" for x in op.scalars)
        assert count.tolist() == [1]
        torch.testing.assert_close(row.cpu(), torch.tensor([0, 1], dtype=torch.int32))
        torch.testing.assert_close(col.cpu(), torch.tensor([0], dtype=torch.int32))
        torch.testing.assert_close(values.cpu(), torch.tensor([4 * factor], dtype=dtype))
        op.assert_inputs_unchanged()
    finally:
        op.close()
