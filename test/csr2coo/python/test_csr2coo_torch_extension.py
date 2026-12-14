# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import pytest
import torch
from torch._C import _jit_get_operation as get_aten_operation

pytest.importorskip("torch_npu")
pytest.importorskip("cann_ops_sparse")

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0),
    reason="Requires an Ascend 950 NPU",
)

convert, _ = get_aten_operation("aten::_convert_indices_from_csr_to_coo")


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("out_int32", [False, True])
def test_strided_transposed_default_and_out(input_dtype, out_int32):
    offsets = torch.tensor([0, 1, 1, 3, 3], device="npu", dtype=input_dtype)
    columns = torch.tensor([3, -1, 6, -1, 4, -1], device="npu", dtype=input_dtype)[::2]
    dtype = torch.int32 if out_int32 else torch.int64
    expected = torch.tensor([[0, 2, 2], [3, 6, 4]], dtype=dtype)
    storage = torch.full((2, 6), -1, device="npu", dtype=dtype)
    out = storage[:, ::2]
    torch.testing.assert_close(convert(offsets, columns, out_int32=out_int32).cpu(), expected)
    assert convert(offsets, columns, out_int32=out_int32, transpose=True, out=out) is out
    torch.testing.assert_close(out.cpu(), expected.flip(0))
    assert storage[:, 1::2].cpu().tolist() == [[-1] * 3] * 2


def test_batch_empty_and_large_column():
    offsets = torch.tensor([[0, 1, 2], [0, 0, 2]], device="npu", dtype=torch.int64)
    columns = torch.tensor([[3, 6], [2, 2]], device="npu", dtype=torch.int64)
    expected = torch.tensor([[0, 0, 1, 1], [3, 6, 2, 2], [0, 1, 1, 1]])
    torch.testing.assert_close(convert(offsets, columns, transpose=True).cpu(), expected)
    empty = convert(torch.zeros(1, dtype=torch.int32, device="npu"), columns.new_empty((0,)))
    assert empty.shape == (2, 0) and empty.dtype == torch.int64
    offsets = torch.tensor([0, 1], device="npu", dtype=torch.int64)
    columns = torch.tensor([2**32], device="npu", dtype=torch.int64)
    assert convert(offsets, columns).cpu().tolist() == [[0], [2**32]]
    with pytest.raises(RuntimeError, match="out of range"):
        convert(offsets, columns, out_int32=True)
