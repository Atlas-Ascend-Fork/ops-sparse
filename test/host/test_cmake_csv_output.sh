#!/bin/bash
# Copyright (c) 2026 Xztxzt
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
cat > CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(csv_output C)
include("${SPARSE_ROOT}/cmake/test.cmake")
add_executable(prune_test main.c)
set_target_properties(prune_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test/prune")
ops_sparse_copy_test_csv(prune_test "${CMAKE_CURRENT_SOURCE_DIR}/prune_test.csv")
CMAKE
echo 'int main(void) { return 0; }' > main.c
echo 'set(CMAKE_CONFIGURATION_TYPES "Debug;Release" CACHE STRING "")' > toolchain.cmake

check_csv() {
    local build=$1 dir=$2
    shift 2
    echo '1,2' > prune_test.csv
    cmake -S . -B "$build" -G Ninja -DSPARSE_ROOT="$root" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$PWD/toolchain.cmake" "$@"
    cmake --build "$build" --target prune_test
    cmp prune_test.csv "$dir/prune_test.csv"
    local stamp
    stamp=$(stat -c %y "$dir/prune_test")
    echo '3,4' > prune_test.csv
    cmake --build "$build" --target prune_test
    cmp prune_test.csv "$dir/prune_test.csv"
    test "$stamp" = "$(stat -c %y "$dir/prune_test")"
}

check_csv build build/test/prune
check_csv custom "custom/release bin" "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=$PWD/custom/release bin"
