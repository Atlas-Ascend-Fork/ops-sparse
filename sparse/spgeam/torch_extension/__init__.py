# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

__all__ = [
    "prepare_spgeam",
    "register_aten_spgeam",
    "aten_spgeam_dispatch_evidence",
    "spgeam_add_out",
    "spgeam_add_inplace",
]

from .adapter import prepare_spgeam
from .aten import (
    aten_spgeam_dispatch_evidence,
    register_aten_spgeam,
    spgeam_add_inplace,
    spgeam_add_out,
)
