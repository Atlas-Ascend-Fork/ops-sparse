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


class CooToCsrBuilder(OpBuilder):
    def __init__(self):
        super().__init__("coo2csr", category="sparse")

    def sources(self):
        return ["csrc/sparse/coo2csr/coo2csr.cpp"]


_BUILDER = CooToCsrBuilder()


def _out(self, size, *, out_int32=False, out):
    _BUILDER.load().convert(self, size, out_int32, out)
    return out


def _default(self, size, *, out_int32=False):
    out = self.new_empty((0,), dtype=torch.int32 if out_int32 else torch.int64)
    return _out(self, size, out_int32=out_int32, out=out)


_LIBRARY = register("_convert_indices_from_coo_to_csr", _default, _out)
