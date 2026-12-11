# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""NPU adapter tests verifying peak memory accounting lifecycle."""

from unittest.mock import patch

import pytest
import torch


@pytest.fixture
def prepare():
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("SpGEAM memory accounting requires an NPU")
    from cann_ops_sparse.ops.sparse.spgeam import prepare_spgeam

    return prepare_spgeam


def test_prepare_preserves_allocator_peak_until_sampling(prepare):
    values = dict(m=1, n=1, base=0, alg="DEFAULT", alpha=torch.ones(1), beta=torch.ones(1))
    for side in ("a", "b"):
        values[f"row_{side}"] = torch.tensor([0, 1], dtype=torch.int32)
        values[f"col_{side}"] = torch.tensor([0], dtype=torch.int32)
        values[f"val_{side}"] = torch.ones(1)

    with patch.object(torch.npu, "reset_peak_memory_stats", wraps=torch.npu.reset_peak_memory_stats) as reset:
        operation = prepare(backend="npu", values=values, device_id=torch.npu.current_device())
        try:
            # The collector reads the preparation peak before clearing it for each sampling scope.
            reset.assert_not_called()
            operation.reset_memory_peak()
            reset.assert_called_once_with(operation.device)
        finally:
            operation.close()
