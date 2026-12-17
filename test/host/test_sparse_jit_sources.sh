#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/sparse/demo/arch22" "$tmp/sparse/demo/arch35" \
         "$tmp/sparse/demo/torch_extension/csrc/arch22"
cp "$root/sparse/CMakeLists.txt" "$tmp/sparse/"
touch "$tmp/sparse/demo/host.cpp" "$tmp/sparse/demo/arch22/native.cpp" \
      "$tmp/sparse/demo/arch35/native.cpp" "$tmp/sparse/demo/torch_extension/csrc/jit.cpp" \
      "$tmp/sparse/demo/torch_extension/csrc/arch22/jit.cpp"
cat > "$tmp/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(JitSources NONE)
set(ARCH_SPECIFIC_DIRS arch22 arch35 arch20)
set(SOC_ARCH_DIRS arch22)
add_subdirectory(sparse)
list(SORT ALL_SPARSE_SRC_FILES)
set(expected "${CMAKE_SOURCE_DIR}/sparse/demo/arch22/native.cpp" "${CMAKE_SOURCE_DIR}/sparse/demo/host.cpp")
if(NOT ALL_SPARSE_SRC_FILES STREQUAL expected)
    message(FATAL_ERROR "Unexpected native library inputs: ${ALL_SPARSE_SRC_FILES}")
endif()
CMAKE
cmake -S "$tmp" -B "$tmp/build"
cmake -S "$tmp" -B "$tmp/build" -DOP_LIST=demo
