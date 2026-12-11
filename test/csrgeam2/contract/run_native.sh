#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
headers=${ACL_INCLUDE_DIR:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/include}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"${CXX:-c++}" -std=c++17 -O1 -g -fno-strict-aliasing -ffunction-sections -fdata-sections \
  -I"$here/standins" -I"$headers" -I"$repo/include" -I"$repo/sparse/common" -I"$repo/sparse/csrgeam2/arch35" \
  "$repo/sparse/common/aclsparse_auxiliary.cpp" "$repo/sparse/common/aclsparse_matdescr.cpp" \
  "$repo/sparse/csrgeam2/arch35/csrgeam2_host.cpp" "$here/native_contract.cpp" \
  -Wl,--gc-sections -o "$out/native_contract"
"$out/native_contract"
