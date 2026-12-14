# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import torch

from ....op_builder.builder import OpBuilder
from ...index_conversion import register


class CsrToCooBuilder(OpBuilder):
    def __init__(self):
        super().__init__("csr2coo", category="sparse")

    def sources(self):
        return ["csrc/sparse/csr2coo/csr2coo.cpp"]


_BUILDER = CsrToCooBuilder()


def _out(crow_indices, col_indices, *, out_int32=False, transpose=False, out):
    _BUILDER.load().convert(crow_indices, col_indices, out_int32, transpose, out)
    return out


def _default(crow_indices, col_indices, *, out_int32=False, transpose=False):
    out = crow_indices.new_empty((0,), dtype=torch.int32 if out_int32 else torch.int64)
    return _out(crow_indices, col_indices, out_int32=out_int32, transpose=transpose, out=out)


_LIBRARY = register("_convert_indices_from_csr_to_coo", _default, _out)
