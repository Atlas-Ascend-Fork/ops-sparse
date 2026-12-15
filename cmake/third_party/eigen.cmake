# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

include_guard(GLOBAL)

function(_ops_sparse_try_eigen include_dir)
    if(NOT EXISTS "${include_dir}/Eigen/Eigen" OR
       NOT EXISTS "${include_dir}/Eigen/src/Core/util/Macros.h")
        return()
    endif()
    file(STRINGS "${include_dir}/Eigen/src/Core/util/Macros.h" version_lines
        REGEX "^#define EIGEN_(WORLD|MAJOR|MINOR)_VERSION +[0-9]+")
    foreach(component WORLD MAJOR MINOR)
        string(REGEX MATCH "EIGEN_${component}_VERSION +([0-9]+)" match "${version_lines}")
        if(NOT match)
            return()
        endif()
        set(${component} "${CMAKE_MATCH_1}")
    endforeach()
    if("${WORLD}.${MAJOR}.${MINOR}" VERSION_LESS 3.3)
        return()
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
    set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${include_dir}")
endfunction()

function(_ops_sparse_import_eigen include_dir)
    _ops_sparse_try_eigen("${include_dir}")
    if(NOT TARGET Eigen3::Eigen)
        message(FATAL_ERROR "Missing Eigen3 >= 3.3 in ${include_dir}. Set EIGEN3_INCLUDE_DIR to a valid header directory.")
    endif()
endfunction()

# Resolve only for tests whose reference implementation requires Eigen3.
function(ops_sparse_require_eigen)
    if(TARGET Eigen3::Eigen)
        return()
    endif()
    foreach(hint EIGEN3_INCLUDE_DIR Eigen3_DIR Eigen3_ROOT FETCHCONTENT_SOURCE_DIR_EIGEN)
        if(NOT ${hint} AND DEFINED ENV{${hint}} AND NOT "$ENV{${hint}}" STREQUAL "")
            set(${hint} "$ENV{${hint}}")
        endif()
    endforeach()
    if(EIGEN3_INCLUDE_DIR)
        _ops_sparse_import_eigen("${EIGEN3_INCLUDE_DIR}")
        return()
    endif()
    if(FETCHCONTENT_SOURCE_DIR_EIGEN)
        _ops_sparse_import_eigen("${FETCHCONTENT_SOURCE_DIR_EIGEN}")
        return()
    endif()
    if(Eigen3_DIR OR Eigen3_ROOT)
        set(requested_dir "${Eigen3_DIR}")
        find_package(Eigen3 3.3 QUIET CONFIG PATHS "${Eigen3_DIR}" "${Eigen3_ROOT}"
            PATH_SUFFIXES share/eigen3/cmake lib/cmake/eigen3 NO_DEFAULT_PATH)
        if(NOT TARGET Eigen3::Eigen)
            if(requested_dir)
                # Keep an invalid explicit cache entry from becoming an implicit download on retry.
                set(Eigen3_DIR "${requested_dir}" CACHE PATH "Eigen3 package directory" FORCE)
                message(FATAL_ERROR "Eigen3_DIR does not provide Eigen3 >= 3.3: ${requested_dir}")
            endif()
            find_path(_ops_sparse_eigen_include Eigen/Eigen
                PATHS "${Eigen3_ROOT}" PATH_SUFFIXES include/eigen3 include eigen3 NO_DEFAULT_PATH)
            if(NOT _ops_sparse_eigen_include)
                message(FATAL_ERROR "Configured Eigen3_DIR/Eigen3_ROOT does not provide Eigen3 >= 3.3")
            endif()
            _ops_sparse_import_eigen("${_ops_sparse_eigen_include}")
            unset(_ops_sparse_eigen_include CACHE)
        endif()
        return()
    endif()
    find_package(Eigen3 3.3 QUIET CONFIG)
    if(TARGET Eigen3::Eigen)
        return()
    endif()
    find_path(_ops_sparse_eigen_include Eigen/Eigen HINTS ${CANN_3RD_LIB_PATH} ENV CANN_3RD_LIB_PATH
        PATH_SUFFIXES eigen3 eigen include/eigen3)
    if(_ops_sparse_eigen_include)
        _ops_sparse_try_eigen("${_ops_sparse_eigen_include}")
    endif()
    unset(_ops_sparse_eigen_include CACHE)
    if(TARGET Eigen3::Eigen)
        return()
    endif()
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    # Populate headers without importing Eigen's tests or installation rules.
    FetchContent_Declare(eigen
        URL https://gitcode.com/cann-src-third-party/eigen/releases/download/3.4.0/eigen-3.4.0.tar.gz
        URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
        TLS_VERIFY ON)
    FetchContent_GetProperties(eigen)
    if(NOT eigen_POPULATED)
        if(POLICY CMP0169)
            cmake_policy(SET CMP0169 OLD)
        endif()
        FetchContent_Populate(eigen)
    endif()
    _ops_sparse_import_eigen("${eigen_SOURCE_DIR}")
endfunction()
