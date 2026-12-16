# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native adapter for the ScatterReduce sum and mean ATK task package."""

import os

import torch
import torch_npu  # noqa: F401


torch.ops.load_library(os.environ["OPS_SPARSE_SCATTER_TORCH_LIBRARY"])


def execute(name, spec, data, device_id):
    if name != "scatter_sum_mean":
        raise ValueError(f"Unsupported task {name}")

    def move(tensor):
        device = torch.device(f"npu:{device_id}")
        result = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=device)
        return result.copy_(tensor)

    self = move(data["self"])
    index = move(data["index"])
    src = move(data["src"])
    dim = self.ndim + 2 if spec.get("invalid") == "dim" else spec["dim"]
    if spec["entry"] == "inplace":
        out = self
    elif spec["entry"] == "out":
        out = torch.empty_strided(self.shape, self.stride(), device=self.device, dtype=self.dtype)
    else:
        out = torch.empty_like(self, memory_format=torch.contiguous_format)
    result = torch.ops.ops_sparse.scatter_reduce_out(
        self, dim, index, src, spec["reduce"] == "mean", spec["include_self"], out,
    )
    torch.npu.synchronize(device_id)
    return (result,)
