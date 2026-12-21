#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unset EIGEN3_INCLUDE_DIR Eigen3_DIR Eigen3_ROOT FETCHCONTENT_SOURCE_DIR_EIGEN CANN_3RD_LIB_PATH
for version in 2 4; do
    mkdir -p "$tmp/v$version/Eigen/src/Core/util"
    touch "$tmp/v$version/Eigen/Eigen"
    printf '#define EIGEN_WORLD_VERSION 3\n#define EIGEN_MAJOR_VERSION %s\n#define EIGEN_MINOR_VERSION 0\n' \
        "$version" > "$tmp/v$version/Eigen/src/Core/util/Macros.h"
done
mkdir -p "$tmp/modules" "$tmp/root/custom"
cp -R "$tmp/v4/Eigen" "$tmp/root/custom/"
cat > "$tmp/modules/FindEigen3.cmake" <<'CMAKE'
find_path(EIGEN3_INCLUDE_DIR Eigen/Eigen HINTS "${Eigen3_ROOT}" PATH_SUFFIXES custom)
if(EIGEN3_INCLUDE_DIR)
    file(STRINGS "${EIGEN3_INCLUDE_DIR}/Eigen/src/Core/util/Macros.h" major
        REGEX "^#define EIGEN_MAJOR_VERSION +[0-9]+")
    string(REGEX MATCH "[0-9]+$" major "${major}")
    set(Eigen3_VERSION "3.${major}.0")
endif()
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Eigen3 REQUIRED_VARS EIGEN3_INCLUDE_DIR VERSION_VAR Eigen3_VERSION)
if(Eigen3_FOUND AND NOT TARGET Eigen3::Eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()
CMAKE
cat > "$tmp/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(EigenDiscovery NONE)
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)
set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY OFF)
set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH OFF)
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH OFF)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
include("${HELPER}")
if(SIBLING_CONFIG)
    foreach(child first second)
        set(dir "${CMAKE_BINARY_DIR}/${child}")
        file(MAKE_DIRECTORY "${dir}")
        file(WRITE "${dir}/CMakeLists.txt" "ops_sparse_require_eigen()\n")
        add_subdirectory("${dir}" "${dir}/build")
    endforeach()
endif()
if(REQUIRED_FIRST)
    ops_sparse_require_eigen()
    ops_sparse_find_eigen()
    if(Eigen3_FOUND)
        message(FATAL_ERROR "Optional lookup reused a download as a local package")
    endif()
    return()
endif()
if(CHECK_OPTIONAL OR OPTIONAL_ONLY)
    ops_sparse_find_eigen()
    if(REPEAT_OPTIONAL)
        ops_sparse_find_eigen()
    endif()
endif()
if(EXPECT_OPTIONAL AND NOT (Eigen3_FOUND AND TARGET Eigen3::Eigen))
    message(FATAL_ERROR "Optional lookup ignored the rooted toolchain module")
endif()
if(EXPECT_OPTIONAL_MISSING AND Eigen3_FOUND)
    message(FATAL_ERROR "Optional lookup accepted an out-of-root alias")
endif()
if(SKIP_REQUIRED)
    return()
endif()
if(OPTIONAL_ONLY)
    if(Eigen3_FOUND OR TARGET Eigen3::Eigen)
        message(FATAL_ERROR "Optional lookup accepted obsolete Eigen3")
    endif()
    return()
endif()
ops_sparse_require_eigen()
get_target_property(actual Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
if(NOT actual STREQUAL EXPECTED)
    message(FATAL_ERROR "Expected ${EXPECTED}, found ${actual}")
endif()
CMAKE
configure() {
    local name=$1
    shift
    cmake -S "$tmp" -B "$tmp/$name" -DHELPER="$repo/cmake/third_party/eigen.cmake" \
        -DEXPECTED="$tmp/v4" -DFETCHCONTENT_FULLY_DISCONNECTED=ON "$@" > "$tmp/$name.log" 2>&1
}
pass() { configure "$@" || { cat "$tmp/$1.log"; exit 1; }; }
reject() {
    local name=$1 diagnostic=$2
    shift 2
    if configure "$name" "$@"; then echo "Unexpected success: $name" >&2; exit 1; fi
    grep -F "$diagnostic" "$tmp/$name.log" >/dev/null || { cat "$tmp/$name.log"; exit 1; }
}
# Reconfigure one build after changing the same explicit version headers.
mkdir -p "$tmp/version-headers-input/Eigen/src/Core/util"
touch "$tmp/version-headers-input/Eigen/Eigen"
check_headers() {
    local optional_only=ON
    if [ "$1" = ON ]; then optional_only=OFF; fi
    printf '%b' "$2" > "$tmp/version-headers-input/Eigen/src/Core/util/Macros.h"
    pass version-headers -DEIGEN3_INCLUDE_DIR="$tmp/version-headers-input" \
        -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL="$1" -DSKIP_REQUIRED="$1" \
        -DOPTIONAL_ONLY="$optional_only"
}
check_headers ON '#define EIGEN_WORLD_VERSION 3\n#define EIGEN_MAJOR_VERSION 4\n#define EIGEN_MINOR_VERSION 0\n'
check_headers ON '  #define EIGEN_WORLD_VERSION 3\n# define EIGEN_MAJOR_VERSION\t3\n#define\tEIGEN_MINOR_VERSION 0\n'
check_headers OFF '#define EIGEN_WORLD_VERSION 3\n#define EIGEN_MAJOR_VERSION 2\n#define EIGEN_MINOR_VERSION 0\n'
check_headers OFF '#define EIGEN_WORLD_VERSION 3\n#define EIGEN_MAJOR_VERSIONt4\n#define EIGEN_MINOR_VERSION 0\n'
check_headers OFF '#define EIGEN_WORLD_VERSION 3\n// #define EIGEN_MAJOR_VERSION 4\n#define EIGEN_MINOR_VERSION 0\n'

mkdir -p "$tmp/required-first/_deps"
cp -R "$tmp/v4" "$tmp/required-first/_deps/eigen-src"
pass required-first -DREQUIRED_FIRST=ON
pass module -DCMAKE_MODULE_PATH="$tmp/modules" -DCMAKE_INCLUDE_PATH="$tmp/v4"
pass rooted -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON -DCMAKE_MODULE_PATH="$tmp/modules" \
    -DEigen3_ROOT="$tmp/root" -DEXPECTED="$tmp/root/custom"
for roots in "$tmp/missing;$tmp/root/" "$tmp/root/;$tmp/missing"; do
    pass roots -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON -DCMAKE_MODULE_PATH="$tmp/modules" \
        -DEigen3_ROOT="$roots" -DEXPECTED="$tmp/root/custom"
done
pass filesystem-root -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT="/" \
    -DCMAKE_INCLUDE_PATH="$tmp/v4"
for first in 2 4; do
    pass "headers$first" -DCMAKE_INCLUDE_PATH="$tmp/v$first;$tmp/v$((6-first))"
done
pass optional-required -DCHECK_OPTIONAL=ON -DCMAKE_MODULE_PATH="$tmp/modules" \
    -DCMAKE_INCLUDE_PATH="$tmp/v2;$tmp/v4"
pass reconfigure -DOPTIONAL_ONLY=ON -DCMAKE_MODULE_PATH="$tmp/modules" -DCMAKE_INCLUDE_PATH="$tmp/v2"
pass reconfigure -DOPTIONAL_ONLY=OFF -DCMAKE_INCLUDE_PATH="$tmp/v2;$tmp/v4"
reject retry 'Eigen3 >= 3.3 not found' -DEigen3_ROOT="$tmp/v2"
pass retry -DEigen3_ROOT="$tmp/v4"
reject outside-module 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT="$tmp/missing" \
    -DCMAKE_INCLUDE_PATH="$tmp/v4"
reject outside-prefix 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT="$tmp/ro" \
    -DCMAKE_INCLUDE_PATH="$tmp/root/custom"
mkdir "$tmp/alias-modules"
cat > "$tmp/alias-modules/FindEigen3.cmake" <<'CMAKE'
add_library(vendor INTERFACE)
target_include_directories(vendor INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/v4")
add_library(Eigen3::Eigen ALIAS vendor)
set(Eigen3_FOUND TRUE)
CMAKE
pass alias-optional -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON -DSKIP_REQUIRED=ON \
    -DCMAKE_MODULE_PATH="$tmp/alias-modules" -DEigen3_ROOT="$tmp/missing"
reject alias-required 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON \
    -DCMAKE_MODULE_PATH="$tmp/alias-modules" -DEigen3_ROOT="$tmp/missing"
pass alias-root -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON -DREPEAT_OPTIONAL=ON \
    -DCMAKE_MODULE_PATH="$tmp/alias-modules" -DEigen3_ROOT="$tmp"
mkdir "$tmp/source-modules"
cat > "$tmp/source-modules/FindEigen3.cmake" <<'CMAKE'
add_library(vendor INTERFACE)
set(build_paths "${CMAKE_CURRENT_SOURCE_DIR}/v4")
if(BUILD_LIST)
    list(APPEND build_paths "${CMAKE_CURRENT_SOURCE_DIR}/root/custom")
elseif(MIXED_LIST)
    set(build_paths "${CMAKE_CURRENT_SOURCE_DIR}/root/custom;${CMAKE_CURRENT_SOURCE_DIR}/v4")
endif()
target_include_directories(vendor INTERFACE
    "$<BUILD_INTERFACE:${build_paths}>" "$<INSTALL_INTERFACE:include>")
if(INSTALL_ONLY)
    set_property(TARGET vendor PROPERTY INTERFACE_INCLUDE_DIRECTORIES "$<INSTALL_INTERFACE:include>")
endif()
add_library(Eigen3::Eigen ALIAS vendor)
set(Eigen3_FOUND TRUE)
CMAKE
pass source-root -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON \
    -DCMAKE_MODULE_PATH="$tmp/source-modules" -DEigen3_ROOT="$tmp" \
    -DEXPECTED="\$<BUILD_INTERFACE:$tmp/v4>;\$<INSTALL_INTERFACE:include>"
reject source-outside 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON \
    -DCMAKE_MODULE_PATH="$tmp/source-modules" -DEigen3_ROOT="$tmp/missing"
reject install-only 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON -DINSTALL_ONLY=ON \
    -DCMAKE_MODULE_PATH="$tmp/source-modules" -DEigen3_ROOT="$tmp"
pass source-list -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON -DBUILD_LIST=ON \
    -DCMAKE_MODULE_PATH="$tmp/source-modules" -DEigen3_ROOT="$tmp" \
    -DEXPECTED="\$<BUILD_INTERFACE:$tmp/v4;$tmp/root/custom>;\$<INSTALL_INTERFACE:include>"
reject source-mixed 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON -DMIXED_LIST=ON \
    -DCMAKE_MODULE_PATH="$tmp/source-modules" -DEigen3_ROOT="$tmp/root"
mkdir -p "$tmp/shadow" "$tmp/config" "$tmp/sysroot/opt/eigen/custom"
printf 'set(Eigen3_FOUND TRUE)\n' > "$tmp/shadow/FindEigen3.cmake"
printf 'set(PACKAGE_VERSION 3.4.0)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n' > "$tmp/config/Eigen3ConfigVersion.cmake"
cat > "$tmp/config/Eigen3Config.cmake" <<'CMAKE'
add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/v4")
set(Eigen3_FOUND TRUE)
CMAKE
pass config-fallback -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON \
    -DCMAKE_MODULE_PATH="$tmp/shadow" -DCMAKE_PREFIX_PATH="$tmp/config"
pass unrooted-only -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT="$tmp/root" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DEXPECTED="$tmp/root/custom"
cp -R "$tmp/v4/Eigen" "$tmp/sysroot/opt/eigen/custom/"
for kind in CMAKE_FIND_ROOT_PATH CMAKE_SYSROOT CMAKE_SYSROOT_COMPILE CMAKE_SYSROOT_LINK; do
    pass "$kind" -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON -D"$kind=$tmp/sysroot" \
        -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT=/opt/eigen \
        -DEXPECTED="$tmp/sysroot/opt/eigen/custom"
done
cp -R "$tmp/v2" "$tmp/sysroot/v2"
cp -R "$tmp/v4" "$tmp/sysroot/v4"
pass relocated-versions -DEigen3_ROOT="/v2;/v4" -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER \
    -DEXPECTED="$tmp/sysroot/v4"
pass relocated-includes -DCMAKE_INCLUDE_PATH="/v2;/v4" -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DEXPECTED="$tmp/sysroot/v4"
pass relocated-order -DEigen3_ROOT="$tmp/v4;/v4" -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER \
    -DEXPECTED="$tmp/sysroot/v4"
mkdir "$tmp/sysroot2"
cp -R "$tmp/v4" "$tmp/sysroot2/v2"
for hint in Eigen3_ROOT CMAKE_INCLUDE_PATH; do
    for mode in ONLY BOTH; do
        pass "dual-$hint-$mode" -D"$hint=/v2" -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot;$tmp/sysroot2" \
            -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE="$mode" -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER \
            -DEXPECTED="$tmp/sysroot2/v2"
    done
done
pass dual-never -DEigen3_ROOT="$tmp/v4" -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot;$tmp/sysroot2" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER
reject relocated-outside 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
    -DCMAKE_MODULE_PATH="$tmp/alias-modules" -DEigen3_ROOT="$tmp" \
    -DEigen3_CONFIG="$tmp/config/Eigen3Config.cmake"
mkdir -p "$tmp/sysroot/pkg/eigen/share/eigen3/cmake" "$tmp/sysroot/pkg/eigen/custom"
cp -R "$tmp/v4/Eigen" "$tmp/sysroot/pkg/eigen/custom/"
cp "$tmp/config/Eigen3ConfigVersion.cmake" "$tmp/sysroot/pkg/eigen/share/eigen3/cmake/"
cat > "$tmp/sysroot/pkg/eigen/share/eigen3/cmake/Eigen3Config.cmake" <<'CMAKE'
if(SIBLING_CONFIG)
    add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
else()
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
endif()
get_filename_component(inc "${CMAKE_CURRENT_LIST_DIR}/../../../custom" REALPATH)
set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${inc}")
set(Eigen3_FOUND TRUE)
CMAKE
pass relocated-config -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON \
    -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DEigen3_ROOT=/pkg/eigen \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
    -DEXPECTED="$tmp/sysroot/pkg/eigen/custom"
pass global-config -DSIBLING_CONFIG=ON -DCMAKE_FIND_PACKAGE_TARGETS_GLOBAL=ON \
    -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DEigen3_ROOT=/pkg/eigen \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
    -DEXPECTED="$tmp/sysroot/pkg/eigen/custom"
mkdir "$tmp/forward-modules"
printf 'find_package(Eigen3 3.3 QUIET NO_MODULE)\n' > "$tmp/forward-modules/FindEigen3.cmake"
for location in pkg/forward outside; do
    install="$tmp/sysroot/$location/custom"
    mkdir -p "$install/share/eigen3/cmake" "$install/include/eigen3"
    cp -R "$tmp/v4/Eigen" "$install/include/eigen3/"
    cp "$tmp/config/Eigen3ConfigVersion.cmake" "$install/share/eigen3/cmake/"
    cat > "$install/share/eigen3/cmake/Eigen3Config.cmake" <<'CMAKE'
add_library(Eigen3::Eigen INTERFACE IMPORTED)
get_filename_component(inc "${CMAKE_CURRENT_LIST_DIR}/../../../include/eigen3" REALPATH)
set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${inc}")
set(Eigen3_FOUND TRUE)
CMAKE
done
pass forwarded-config -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL=ON \
    -DCMAKE_MODULE_PATH="$tmp/forward-modules" -DCMAKE_PREFIX_PATH=/pkg/forward/custom \
    -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DEigen3_ROOT=/pkg/forward \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
    -DEXPECTED="$tmp/sysroot/pkg/forward/custom/include/eigen3"
reject forwarded-outside 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCHECK_OPTIONAL=ON -DEXPECT_OPTIONAL_MISSING=ON \
    -DCMAKE_MODULE_PATH="$tmp/forward-modules" -DCMAKE_PREFIX_PATH=/outside/custom \
    -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DEigen3_ROOT=/pkg/forward \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY
pass staged-root -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DCMAKE_STAGING_PREFIX="$tmp" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER \
    -DCMAKE_MODULE_PATH="$tmp/modules" -DEigen3_ROOT="$tmp/root" -DEXPECTED="$tmp/root/custom"
reject staged-prefix 'Eigen3 module resolved outside Eigen3_ROOT' \
    -DCMAKE_FIND_ROOT_PATH="$tmp/sysroot" -DCMAKE_STAGING_PREFIX="$tmp/v" \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=NEVER \
    -DCMAKE_MODULE_PATH="$tmp/alias-modules" -DEigen3_ROOT="$tmp/v4"
# Exercise the pinned archive when supplied by an offline test environment.
if [ -n "${EIGEN3_TEST_ARCHIVE:-}" ]; then
    mkdir -p "$tmp/archive" "$tmp/bad-archive"
    cp "$EIGEN3_TEST_ARCHIVE" "$tmp/archive/eigen-3.4.0.tar.gz"
    printf 'invalid archive\n' > "$tmp/bad-archive/eigen-3.4.0.tar.gz"
    for name in archive archive-clean; do
        pass "$name" -DCANN_3RD_LIB_PATH="$tmp/archive" \
            -DFETCHCONTENT_FULLY_DISCONNECTED=OFF -DEXPECTED="$tmp/$name/_deps/eigen-src"
    done
    CANN_3RD_LIB_PATH="$tmp/archive" pass archive-env \
        -DFETCHCONTENT_FULLY_DISCONNECTED=OFF -DEXPECTED="$tmp/archive-env/_deps/eigen-src"
    pass archive-explicit -DCANN_3RD_LIB_PATH="$tmp/bad-archive" -DEIGEN3_INCLUDE_DIR="$tmp/v4"
    pass archive-optional -DCANN_3RD_LIB_PATH="$tmp/archive" -DOPTIONAL_ONLY=ON \
        -DFETCHCONTENT_FULLY_DISCONNECTED=OFF
    reject archive-invalid 'SHA256' -DCANN_3RD_LIB_PATH="$tmp/bad-archive" \
        -DFETCHCONTENT_FULLY_DISCONNECTED=OFF
    CANN_3RD_LIB_PATH="$tmp/bad-archive" reject archive-env-invalid 'SHA256' \
        -DFETCHCONTENT_FULLY_DISCONNECTED=OFF
fi
echo 'PASS Eigen3 modules, ordered headers, optional lookup, multiple roots and corrected root'
