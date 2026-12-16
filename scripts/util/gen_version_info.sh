#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 参考 ops-blas scripts/util/gen_version_info.sh 实现
# 生成 version.info 文件，供 run 包使用

set -euo pipefail

if [ "$#" -ne 3 ] || [ -z "$2" ] || [ -z "$3" ]; then
  echo "Usage: $0 <ascend_install_dir> <gen_file_dir> <run_pkg_version>" >&2
  exit 1
fi

ascend_install_dir=$1
gen_file_dir=$2
run_pkg_version=$3

mkdir -p "${gen_file_dir}"

# create version.info
# Version: run 包版本
echo "Version=${run_pkg_version}" > "${gen_file_dir}/version.info"

# custom_opp_compiler_version: 从 Ascend compiler 读取
if [ -f "${ascend_install_dir}/compiler/version.info" ]; then
  compiler_version=$(awk '/^Version=/ { sub(/^Version=/, ""); sub(/\r$/, ""); print; exit }' "${ascend_install_dir}/compiler/version.info")
  if [[ -n "${compiler_version//[[:space:]]/}" ]]; then
    echo "custom_opp_compiler_version=${compiler_version}" >> "${gen_file_dir}/version.info"
  else
    echo "Warning: compiler/version.info has no valid Version; omitting custom_opp_compiler_version" >&2
  fi
fi
