#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026 Xztxzt
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
if ! command -v cmake >/dev/null 2>&1; then
    echo "cmake is required to run $0" >&2
    exit 1
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unset LINUX_INCLUDE_PATH EAGER_LIBRARY_PATH
mkdir -p "$tmp/modules"
cat > "$tmp/modules/FindGTest.cmake" <<'GTEST'
if(NOT TARGET GTest::GTest)
    add_library(GTest::GTest INTERFACE IMPORTED)
endif()
set(GTest_FOUND TRUE)
GTEST
for op in csrsort cscsort; do
    mkdir -p "$tmp/test/$op/arch35" "$tmp/sparse/$op/arch35"
    cp "$root/test/$op/CMakeLists.txt" "$tmp/test/$op/"
    touch "$tmp/test/$op/arch35/${op}_test.cpp"
done
cat > "$tmp/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(SortSdkPaths NONE)
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/modules")
set(SOC_ARCH_DIRS arch35)
include("${PROJECT_ROOT}/cmake/test.cmake")

# Capture the real targets' CMake arguments without an NPU compiler or SDK.
function(add_executable)
endfunction()
function(target_compile_features)
endfunction()
function(target_include_directories target)
    set_property(GLOBAL PROPERTY "${target}_includes" "${ARGN}")
endfunction()
function(target_link_libraries target)
    get_property(libs GLOBAL PROPERTY "${target}_libs")
    set_property(GLOBAL PROPERTY "${target}_libs" "${libs};${ARGN}")
endfunction()

add_subdirectory(test/csrsort)
add_subdirectory(test/cscsort)
foreach(op csrsort cscsort)
    get_property(includes GLOBAL PROPERTY "${op}_test_includes")
    get_property(libs GLOBAL PROPERTY "${op}_test_libs")
    foreach(directory include asc/include/adv_api)
        if(NOT "${EXPECTED}/${directory}" IN_LIST includes)
            message(FATAL_ERROR "${op} missing SDK include path: ${directory}; got ${includes}")
        endif()
    endforeach()
    foreach(lib libtiling_api.a libplatform.so libgraph_base.so libgraph.so libunified_dlog.so)
        if(NOT "${EXPECTED}/lib64/${lib}" IN_LIST libs)
            message(FATAL_ERROR "${op} missing SDK library path: ${lib}; got ${libs}")
        endif()
    endforeach()
endforeach()
CMAKE
# Pass CMAKE_SYSTEM_PROCESSOR before project() via a toolchain file.
printf 'set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_SYSTEM_PROCESSOR aarch64)\n' > "$tmp/target.cmake"
for layout in default explicit; do
    extra=()
    platform="$tmp/toolkit path/aarch64-linux"
    if [ "$layout" = explicit ]; then
        platform="$tmp/explicit platform"
        extra+=("-DASCEND_CANN_PACKAGE_LINUX_PATH=$platform")
    fi
    cmake -S "$tmp" -B "$tmp/$layout" -DPROJECT_ROOT="$root" \
        -DCMAKE_TOOLCHAIN_FILE="$tmp/target.cmake" \
        -DASCEND_CANN_PACKAGE_PATH="$tmp/toolkit path" -DEXPECTED="$platform" "${extra[@]}"
done

# Verify relative library overrides by linking and executing a real Host binary.
mkdir "$tmp/relative"
cd "$tmp/relative"
mkdir -p src custom/lib64
cat > src/CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(relative_path C)
include("${SPARSE_ROOT}/cmake/test.cmake")
add_executable(link_test main.c)
target_link_libraries(link_test PRIVATE
    "${_ops_sparse_ascendcl_lib}" "${_ops_sparse_libc_sec}" "${_ops_sparse_ascendc_runtime_lib}")
CMAKE

# Make the executable depend on symbols from all three selected libraries.
echo 'int first(void) { return 1; }' > first.c
echo 'int second(void) { return 2; }' > second.c
echo 'int third(void) { return 3; }' > third.c
cc -shared -fPIC first.c -o custom/lib64/libascendcl.so
cc -shared -fPIC second.c -o custom/lib64/libc_sec.so
cc -c third.c -o third.o
ar rcs custom/lib64/libascendc_runtime.a third.o
cat > src/main.c <<'C'
int first(void), second(void), third(void);
int main(void) { return first() + second() + third() != 6; }
C

cmake -S src -B build -G "Unix Makefiles" -DSPARSE_ROOT="$root" -DASCENDCL_PATH=custom/lib64
cmake --build build
build/link_test
grep -Fx "ASCENDCL_PATH:PATH=$PWD/custom/lib64" build/CMakeCache.txt
