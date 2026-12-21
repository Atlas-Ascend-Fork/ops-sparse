#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

repo=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

# Keep configuration and SDK-cache scenarios in separate environments.
(
    tmp="$tmp/config"
    mkdir -p "$tmp"
    cp "$repo/build.sh" "$tmp/"
    cd "$tmp"
    mkdir -p test/sample
    mkdir cmake
    cp "$repo/cmake/test_paths.cmake" cmake/
    cat > CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.17)
project(presmoke_config C)
set(OPS_SPARSE_CONFIG_TYPES "${CMAKE_CONFIGURATION_TYPES}" CACHE INTERNAL "Available configurations")
add_compile_definitions(CONFIG_NAME="$<CONFIG>")
add_library(probe SHARED probe.c)
install(TARGETS probe DESTINATION "${CMAKE_SOURCE_DIR}/out")
if(DEFINED ENV{CUSTOM_TEST_OUTPUT})
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/test/custom")
endif()
add_subdirectory(test/sample)
include(cmake/test_paths.cmake)
CMAKE
    cat > probe.c <<'C'
const char *library_config(void) { return CONFIG_NAME; }
C
    cat > test/sample/CMakeLists.txt <<'CMAKE'
add_executable(sample_test sample.c)
target_link_libraries(sample_test PRIVATE probe)
CMAKE
    cat > test/sample/sample.c <<'C'
#include <stdio.h>
const char *library_config(void);
int main(void)
{
    printf("test=%s library=%s\n", CONFIG_NAME, library_config());
    return 0;
}
C

    export ASCEND_HOME_PATH="$tmp" SPARSE_TEST_PRESMOKE=1 CMAKE_GENERATOR="Ninja Multi-Config"
    run_config() {
        CMAKE_BUILD_TYPE="$1" bash build.sh --ops=sample --run > "$1.log" 2>&1 || { cat "$1.log"; exit 1; }
        grep '^test=' "$1.log"
        grep -qx "test=$1 library=$1" "$1.log"
    }

    run_config Debug
    # Leave an old binary in the unqualified location as well as in Debug.
    cp build/test/sample/Debug/sample_test build/test/sample/sample_test
    run_config Release
    # A per-target build without --config would silently rebuild Debug here.
    rm -f build/test/sample/Debug/sample_test
    run_config Release
    test ! -e build/test/sample/Debug/sample_test
    export CUSTOM_TEST_OUTPUT=1
    run_config Release
    test -f build/test/custom/sample_test
    # The old Release executable remains, but the configured custom target must run.
    printf '#!/bin/sh\nexit 47\n' > build/test/sample/Release/sample_test
    chmod +x build/test/sample/Release/sample_test
    run_config Release
    run_config Debug
    # The generated paths also follow a single-config build after reconfiguration.
    mv build build-multi
    unset CUSTOM_TEST_OUTPUT
    export CMAKE_GENERATOR=Ninja
    run_config Debug
    run_config Release

)

(
    tmp="$tmp/prefix"
    mkdir -p "$tmp"
    cd "$tmp"
    cp "$repo/build.sh" "$tmp/"
    mkdir -p "$tmp/old/lib64/cmake/ASC" "$tmp/new" "$tmp/new-prefix/ASC"
    unset ASC_DIR CMAKE_PREFIX_PATH
    export SPARSE_TEST_PRESMOKE=1
    cat > "$tmp/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(PrefixProbe NONE)
find_package(ASC CONFIG REQUIRED)
message(FATAL_ERROR "selected SDK: ${SDK_ID}")
CMAKE
    echo 'set(SDK_ID old)' > "$tmp/old/lib64/cmake/ASC/ASCConfig.cmake"
    echo 'set(SDK_ID new)' > "$tmp/new-prefix/ASC/ASCConfig.cmake"

    probe() {
        ASCEND_HOME_PATH="$tmp/$1" bash "$tmp/build.sh" --ops=spmv --run >"$tmp/log" 2>&1 || :
        grep -F "selected SDK: $1" "$tmp/log" || { cat "$tmp/log"; exit 1; }
    }
    probe old
    export CMAKE_PREFIX_PATH="$tmp/new-prefix"
    probe new

    # A reused build may carry a user-supplied prefix without an environment override.
    unset CMAKE_PREFIX_PATH
    cmake -S "$tmp" -B "$tmp/build" -UASC_DIR \
        "-DCMAKE_PREFIX_PATH=$tmp/new-prefix" >"$tmp/seed.log" 2>&1 || :
    grep -F "selected SDK: new" "$tmp/seed.log"
    probe new
    grep -Fx "CMAKE_PREFIX_PATH:UNINITIALIZED=$tmp/new-prefix" "$tmp/build/CMakeCache.txt"
    mkdir -p "$tmp/other"
    ASCEND_HOME_PATH="$tmp/other" bash "$tmp/build.sh" --ops=spmv --run >"$tmp/log" 2>&1 || :
    grep -F "selected SDK: new" "$tmp/log"
    grep -Fx "CMAKE_PREFIX_PATH:UNINITIALIZED=$tmp/new-prefix" "$tmp/build/CMakeCache.txt"

    # Simulate the cache written by the old driver before upgrading and switching SDKs.
    cmake -S "$tmp" -B "$tmp/build" -UASC_DIR \
        "-DASCEND_CANN_PACKAGE_PATH=$tmp/old" \
        "-DCMAKE_PREFIX_PATH=$tmp/old/lib64/cmake" >"$tmp/seed.log" 2>&1 || :
    grep -F "selected SDK: old" "$tmp/seed.log"
    export CMAKE_PREFIX_PATH="$tmp/new-prefix"
    probe new
    if grep -q '^CMAKE_PREFIX_PATH:' "$tmp/build/CMakeCache.txt"; then
        cat "$tmp/build/CMakeCache.txt"
        exit 1
    fi

    # Standard SDK discovery must preserve unrelated packages in a user's prefix.
    unset CMAKE_PREFIX_PATH
    cmake -S "$tmp" -B "$tmp/build" -UASC_DIR \
        "-DCMAKE_PREFIX_PATH=$tmp/new-prefix" >"$tmp/seed.log" 2>&1 || :
    grep -F "selected SDK: new" "$tmp/seed.log"
    probe old
    grep -Fx "CMAKE_PREFIX_PATH:UNINITIALIZED=$tmp/new-prefix" "$tmp/build/CMakeCache.txt"
    mkdir -p "$tmp/flat/lib64/cmake" "$tmp/lower/lib64/cmake/ASC"
    echo 'set(SDK_ID flat)' > "$tmp/flat/lib64/cmake/ASCConfig.cmake"
    echo 'set(SDK_ID lower)' > "$tmp/lower/lib64/cmake/ASC/asc-config.cmake"
    probe flat
    probe lower
    probe old
    grep -Fx "CMAKE_PREFIX_PATH:UNINITIALIZED=$tmp/new-prefix" "$tmp/build/CMakeCache.txt"

    # Explicitly typed user prefixes are retained even when they name the old SDK.
    cmake -S "$tmp" -B "$tmp/build" -UASC_DIR \
        "-DASCEND_CANN_PACKAGE_PATH=$tmp/old" \
        "-DCMAKE_PREFIX_PATH:PATH=$tmp/old/lib64/cmake" >"$tmp/seed.log" 2>&1 || :
    grep -F "selected SDK: old" "$tmp/seed.log"
    probe flat
    grep -Fx "CMAKE_PREFIX_PATH:PATH=$tmp/old/lib64/cmake" "$tmp/build/CMakeCache.txt"

)
