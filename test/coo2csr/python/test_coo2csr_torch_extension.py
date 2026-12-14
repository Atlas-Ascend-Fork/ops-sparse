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

convert, _ = get_aten_operation("aten::_convert_indices_from_coo_to_csr")


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("out_int32", [False, True])
def test_strided_default_and_out(input_dtype, out_int32):
    source = torch.tensor([0, -1, 2, -1, 2, -1], device="npu", dtype=input_dtype)[::2]
    dtype = torch.int32 if out_int32 else torch.int64
    expected = torch.tensor([0, 1, 1, 3, 3], dtype=dtype)
    storage = torch.full((10,), -1, device="npu", dtype=dtype)
    out = storage[::2]
    torch.testing.assert_close(convert(source, 4, out_int32=out_int32).cpu(), expected)
    assert convert(source, 4, out_int32=out_int32, out=out) is out
    torch.testing.assert_close(out.cpu(), expected)
    assert storage[1::2].cpu().tolist() == [-1] * 5


def test_empty_scalar_and_narrowing():
    assert convert(torch.empty(0, device="npu", dtype=torch.int32), 0).cpu().tolist() == [0]
    assert convert(torch.tensor(2, device="npu", dtype=torch.int64), 4).cpu().tolist() == [0, 0, 0, 1, 1]
    invalid = torch.tensor([2**32], device="npu", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="out of range"):
        convert(invalid, 1, out_int32=True)
