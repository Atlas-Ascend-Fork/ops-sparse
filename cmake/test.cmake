# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

include("${CMAKE_CURRENT_LIST_DIR}/third_party/eigen.cmake")

if(DEFINED ENV{EAGER_LIBRARY_PATH} AND NOT "$ENV{EAGER_LIBRARY_PATH}" STREQUAL "")
    set(_ops_sparse_ascendcl_dir "$ENV{EAGER_LIBRARY_PATH}")
elseif(DEFINED ASCENDCL_PATH)
    # Preserve CMake's working-directory expansion for untyped -D overrides only.
    get_property(_ops_sparse_path_type CACHE ASCENDCL_PATH PROPERTY TYPE)
    if(_ops_sparse_path_type STREQUAL "UNINITIALIZED")
        set(ASCENDCL_PATH "${ASCENDCL_PATH}" CACHE PATH "Explicit directory containing libascendcl.so")
    endif()
    set(_ops_sparse_ascendcl_dir "${ASCENDCL_PATH}")
    # Older builds cached both the derived default and explicit overrides with the same help text.
    get_property(_ops_sparse_path_help CACHE ASCENDCL_PATH PROPERTY HELPSTRING)
    if(_ops_sparse_path_help STREQUAL "Directory containing libascendcl.so"
       AND NOT ASCENDCL_PATH STREQUAL "${ASCEND_CANN_PACKAGE_PATH}/lib64")
        message(STATUS "Using cached ASCENDCL_PATH=${ASCENDCL_PATH}. No action is needed for a custom path. "
                       "If this is an old SDK default, reconfigure with -U ASCENDCL_PATH "
                       "to use ${ASCEND_CANN_PACKAGE_PATH}/lib64.")
    endif()
else()
    set(_ops_sparse_ascendcl_dir "${ASCEND_CANN_PACKAGE_PATH}/lib64")
endif()
set(_ops_sparse_ascendcl_lib "${_ops_sparse_ascendcl_dir}/libascendcl.so")
set(_ops_sparse_libc_sec "${_ops_sparse_ascendcl_dir}/libc_sec.so")

# Resolve the standalone test include directory from the configured CANN package.
set(_ops_sparse_sdk_platform_dir "${ASCEND_CANN_PACKAGE_LINUX_PATH}")
if(NOT _ops_sparse_sdk_platform_dir AND ASCEND_CANN_PACKAGE_PATH)
    set(_ops_sparse_sdk_platform_dir "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
endif()
set(_ops_sparse_sdk_include)
if(_ops_sparse_sdk_platform_dir)
    set(_ops_sparse_sdk_include "${_ops_sparse_sdk_platform_dir}/include")
endif()

# Profiling library (needed by sparseLt kernel launch functions on arch35)
set(_ops_sparse_ascendc_runtime_lib "${_ops_sparse_ascendcl_dir}/libascendc_runtime.a")

# Use imported targets so the selected package supplies both headers and link options.
function(ops_sparse_find_gtest result)
    find_package(GTest QUIET)
    if(TARGET GTest::gtest)
        set(${result} GTest::gtest PARENT_SCOPE)
    elseif(TARGET GTest::GTest)
        # FindGTest in CMake 3.16 provides the legacy spelling.
        set(${result} GTest::GTest PARENT_SCOPE)
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(GTEST QUIET IMPORTED_TARGET gtest)
        endif()
        if(TARGET PkgConfig::GTEST)
            set(${result} PkgConfig::GTEST PARENT_SCOPE)
        else()
            set(${result} "" PARENT_SCOPE)
        endif()
    endif()
endfunction()

# Register operator test from test/${operator}/${arch_dir}/${operator}_test.cpp.
# Picks the first matching arch dir in SOC_ARCH_DIRS; skips if none found.
function(ops_sparse_add_test operator link_lib)
    set(target "${operator}_test")
    set(_test_src "")
    set(_src_arch "")

    foreach(arch_dir ${SOC_ARCH_DIRS})
        set(_candidate "${CMAKE_CURRENT_SOURCE_DIR}/${arch_dir}/${target}.cpp")
        if(EXISTS ${_candidate})
            set(_test_src ${_candidate})
            set(_src_arch ${arch_dir})
            break()
        endif()
    endforeach()

    if(NOT _test_src)
        message(STATUS "[test/${operator}] no test sources for SOC=${SOC_VERSION} (SOC_ARCH_DIRS=${SOC_ARCH_DIRS}), skipping ${target}")
        file(APPEND ${CMAKE_BINARY_DIR}/test/skipped_tests.list
            "${operator}|no test sources for SOC=${SOC_VERSION} (arch=${SOC_ARCH_DIRS})\n")
        return()
    endif()

    if(NOT IS_DIRECTORY "${CMAKE_SOURCE_DIR}/sparse/${operator}/${_src_arch}")
        message(FATAL_ERROR "[test/${operator}] test arch '${_src_arch}' has no matching src at sparse/${operator}/${_src_arch}")
    endif()

    add_executable(${target} ${_test_src})
    target_compile_features(${target} PRIVATE cxx_std_17)

    target_include_directories(${target} PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/sparse/${operator}/${_src_arch}
        ${CMAKE_SOURCE_DIR}/sparse/common
        ${CMAKE_SOURCE_DIR}/test/frame
        ${_ops_sparse_sdk_include}
        $ENV{LINUX_INCLUDE_PATH}
    )

    target_link_directories(${target} PRIVATE
        ${_ops_sparse_sdk_platform_dir}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
    )
    target_link_libraries(${target} PRIVATE
        "-Wl,--start-group"
        ${link_lib}
        ${_ops_sparse_ascendc_runtime_lib}
        ${_ops_sparse_ascendcl_lib}
        ${_ops_sparse_libc_sec}
        tiling_api
        platform
        unified_dlog
        mmpa
        "-Wl,--end-group"
    )

    if(TEST_USE_EIGEN)
        ops_sparse_link_test_eigen(${target} FALSE)
    endif()
endfunction()

function(ops_sparse_link_test_eigen target required)
    if(required)
        ops_sparse_require_eigen()
    else()
        ops_sparse_find_eigen()
    endif()
    if(required OR (Eigen3_FOUND AND TARGET Eigen3::Eigen))
        target_link_libraries(${target} PRIVATE Eigen3::Eigen)
        target_compile_definitions(${target} PRIVATE SPARSE_TEST_USE_EIGEN)
    endif()
endfunction()

# Register GTest + CSV parameterized test for a new operator.
#
# Signature:
#   ops_sparse_add_gtest_tests(<operator> <link_lib>
#       [VARIANT <name>]                  # precision variant subdir (e.g. 'snnz' under 'nnz')
#                                          # - source searched at test/<op>/<variant>/<arch>/<variant>_test.cpp
#                                          # - binary target stays <operator>_test
#                                          # - CSV copied as <variant>_test.csv
#       [WARN_ON_MISSING_SRC]              # emit warning instead of FATAL_ERROR when sparse/<op>/<arch>/ is missing
#       [EIGEN]                            # link Eigen3 (unconditionally, regardless of TEST_USE_EIGEN cache var)
#       [EIGEN_REQUIRED]                   # resolve mandatory Eigen3, downloading headers if absent
#       [SOURCE_ARCH <dir>]                # test sources taken from a fixed arch dir (e.g. arch35)
#                                          # regardless of target SOC; implementation arch follows SOC.
#       [NO_SRC_DIR]                       # Host-only interface (no sparse/<op>/<arch>/ kernel dir);
#                                          # - skip sparse source dir existence check
#                                          # - test sources searched at test/<op>/ (no arch subdir)
#       [EXTRA_INCLUDES <dir1> <dir2> ...] # additional include directories
#   )
#
# Always links test/frame/test_main.cpp (shared main); test cpp files MUST NOT define main().
function(ops_sparse_add_gtest_tests operator link_lib)
    cmake_parse_arguments(ARG
        "WARN_ON_MISSING_SRC;EIGEN;EIGEN_REQUIRED;NO_SRC_DIR"
        "VARIANT;SOURCE_ARCH"
        "EXTRA_INCLUDES"
        ${ARGN})

    # Source layout:
    #   no VARIANT  -> test/<op>/<arch>/<op>_test.cpp,         CSV: <op>_test.csv
    #   VARIANT v   -> test/<op>/v/<arch>/v_test.cpp,         CSV: v_test.csv
    if(ARG_VARIANT)
        set(_subdir "${ARG_VARIANT}")
        set(_source_prefix "${ARG_VARIANT}")
    else()
        set(_subdir "")
        set(_source_prefix "${operator}")
    endif()

    set(target "${operator}_test")
    set(_test_src "")
    set(_test_arch "")
    set(_src_arch "")

    # Base directory: test/<op>/ (no VARIANT) or test/<op>/<variant>/ (VARIANT)
    # Avoids double-slash when _subdir is empty.
    if(_subdir)
        set(_base_dir "${CMAKE_CURRENT_SOURCE_DIR}/${_subdir}")
    else()
        set(_base_dir "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    # Host-only interface (NO_SRC_DIR): arch-agnostic, test sources at test/<op>/ (no arch subdir)
    if(ARG_NO_SRC_DIR)
        set(_candidate "${_base_dir}/${_source_prefix}_test.cpp")
        if(EXISTS "${_candidate}")
            set(_test_src "${_candidate}")
            set(_src_arch "")
        endif()
    endif()

    # SOURCE_ARCH：测试源码固定取自某个 arch 目录（issue #632，避免跨平台软链接），
    # 实现侧 arch 仍按 SOC_ARCH_DIRS 选择（决定 sparse/<op>/<arch> 的 include）。
    # 显式声明 SOURCE_ARCH 时，源码缺失或当前 SOC 无实现目录都直接报错/按 WARN_ON_MISSING_SRC 跳过，
    # 不回退到普通 arch 搜索，保证测试源码目录（_test_arch）与 include/CSV 始终一致。
    if(ARG_SOURCE_ARCH AND NOT _test_src)
        set(_candidate "${_base_dir}/${ARG_SOURCE_ARCH}/${_source_prefix}_test.cpp")
        if(NOT EXISTS "${_candidate}")
            message(FATAL_ERROR "[test/${operator}] SOURCE_ARCH=${ARG_SOURCE_ARCH} but test source ${_candidate} not found")
        endif()
        set(_test_src "${_candidate}")
        set(_test_arch "${ARG_SOURCE_ARCH}")
        foreach(arch_dir ${SOC_ARCH_DIRS})
            if(IS_DIRECTORY "${CMAKE_SOURCE_DIR}/sparse/${operator}/${arch_dir}")
                set(_src_arch "${arch_dir}")
                break()
            endif()
        endforeach()
        if(NOT _src_arch)
            if(ARG_WARN_ON_MISSING_SRC)
                message(WARNING "[test/${operator}] sparse/${operator} has no source for SOC_ARCH_DIRS=${SOC_ARCH_DIRS}, skipping ${target}")
                file(APPEND ${CMAKE_BINARY_DIR}/test/skipped_tests.list
                    "${operator}|sparse/${operator} has no source for SOC=${SOC_VERSION}\n")
                return()
            endif()
            message(FATAL_ERROR "[test/${operator}] SOURCE_ARCH=${ARG_SOURCE_ARCH} has no matching src under sparse/${operator}/ for SOC_ARCH_DIRS=${SOC_ARCH_DIRS}")
        endif()
    endif()

    # Normal arch-dir search (for non-NO_SRC_DIR, or NO_SRC_DIR fallback if upper not found)
    if(NOT _test_src)
        foreach(arch_dir ${SOC_ARCH_DIRS})
            set(_candidate "${_base_dir}/${arch_dir}/${_source_prefix}_test.cpp")
            if(EXISTS "${_candidate}")
                set(_test_src "${_candidate}")
                set(_test_arch "${arch_dir}")
                set(_src_arch "${arch_dir}")
                break()
            endif()
        endforeach()
    endif()

    if(NOT _test_src)
        message(STATUS "[test/${operator}] no test sources for SOC=${SOC_VERSION} (SOC_ARCH_DIRS=${SOC_ARCH_DIRS}), skipping ${target}")
        file(APPEND ${CMAKE_BINARY_DIR}/test/skipped_tests.list
            "${operator}|no test sources for SOC=${SOC_VERSION} (arch=${SOC_ARCH_DIRS})\n")
        return()
    endif()

    if(NOT ARG_NO_SRC_DIR)
        if(NOT IS_DIRECTORY "${CMAKE_SOURCE_DIR}/sparse/${operator}/${_src_arch}")
            if(ARG_WARN_ON_MISSING_SRC)
                message(WARNING "[test/${operator}] sparse/${operator}/${_src_arch} not found, skipping ${target}")
                file(APPEND ${CMAKE_BINARY_DIR}/test/skipped_tests.list
                    "${operator}|sparse/${operator}/${_src_arch} not found for SOC=${SOC_VERSION}\n")
                return()
            else()
                message(FATAL_ERROR "[test/${operator}] test arch '${_src_arch}' has no matching src at sparse/${operator}/${_src_arch}")
            endif()
        endif()
    endif()

    ops_sparse_find_gtest(_gtest_target)
    if(NOT _gtest_target)
        message(WARNING "[test/${operator}] GTest not found, skipping ${target}")
        return()
    endif()

    add_executable(${target} ${_test_src} ${CMAKE_SOURCE_DIR}/test/frame/test_main.cpp)
    target_compile_features(${target} PRIVATE cxx_std_17)

    target_include_directories(${target} PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/sparse/common
        ${CMAKE_SOURCE_DIR}/test/frame
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${_base_dir}
        ${_ops_sparse_sdk_include}
        $ENV{LINUX_INCLUDE_PATH}
        ${ARG_EXTRA_INCLUDES}
    )

    # Arch-specific include dirs (only when an arch dir was resolved)
    if(_src_arch)
        target_include_directories(${target} PRIVATE
            ${CMAKE_SOURCE_DIR}/sparse/${operator}/${_src_arch}
        )
    endif()
    # 测试源码实际所在 arch 目录（与实现 arch 可能不同，如 arch22 复用 arch35 用例）
    if(_test_arch)
        target_include_directories(${target} PRIVATE ${_base_dir}/${_test_arch})
    endif()

    target_link_directories(${target} PRIVATE
        ${_ops_sparse_sdk_platform_dir}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
    )
    target_link_libraries(${target} PRIVATE
        "-Wl,--start-group"
        ${link_lib}
        ${_ops_sparse_ascendc_runtime_lib}
        ${_ops_sparse_ascendcl_lib}
        ${_ops_sparse_libc_sec}
        tiling_api
        platform
        unified_dlog
        mmpa
        "-Wl,--end-group"
        ${_gtest_target}
        pthread
    )

    # Mandatory references resolve their dependency before compiling tests.
    if(ARG_EIGEN_REQUIRED OR ARG_EIGEN OR TEST_USE_EIGEN)
        ops_sparse_link_test_eigen(${target} ${ARG_EIGEN_REQUIRED})
    endif()

    # Copy CSV to build dir so binary can find it via relative path.
    if(_test_arch)
        set(_csv_file "${_base_dir}/${_test_arch}/${_source_prefix}_test.csv")
    else()
        set(_csv_file "${_base_dir}/${_source_prefix}_test.csv")
    endif()
    # Regenerate the build rule when the optional parameter file appears or disappears.
    file(GLOB _csv_input LIST_DIRECTORIES false CONFIGURE_DEPENDS "${_csv_file}")
    set(_csv_output "$<TARGET_FILE_DIR:${target}>/${_source_prefix}_test.csv")
    if(_csv_input)
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${_csv_file}")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_csv_file}" "${_csv_output}"
            VERBATIM)
    else()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E remove -f "${_csv_output}"
            VERBATIM)
    endif()
endfunction()

# Keep standalone test data current even when building just the executable.
# A separate output rule avoids relinking the executable on CSV-only edits.
function(ops_sparse_copy_test_csv target csv)
    if(NOT TARGET ${target})
        return()
    endif()
    file(GLOB _input LIST_DIRECTORIES false CONFIGURE_DEPENDS "${csv}")
    if(NOT _input)
        return()
    endif()

    get_filename_component(_name "${csv}" NAME)
    get_target_property(_dir ${target} RUNTIME_OUTPUT_DIRECTORY)
    if(NOT _dir)
        set(_dir "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    get_property(_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_multi)
        if(NOT _dir MATCHES "[$]<")
            string(APPEND _dir "/$<CONFIG>")
        endif()
        foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
            string(TOUPPER "${_config}" _upper)
            get_target_property(_override ${target} RUNTIME_OUTPUT_DIRECTORY_${_upper})
            if(_override)
                set(_dir "$<IF:$<CONFIG:${_config}>,${_override},${_dir}>")
            endif()
        endforeach()
    elseif(CMAKE_BUILD_TYPE)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _upper)
        get_target_property(_override ${target} RUNTIME_OUTPUT_DIRECTORY_${_upper})
        if(_override)
            set(_dir "${_override}")
        endif()
    endif()

    # Older CMake accepts generator expressions in COMMAND but not OUTPUT.
    if(CMAKE_VERSION VERSION_LESS 3.20 AND _dir MATCHES "[$]<")
        add_custom_target(${target}_csv
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${csv}" "${_dir}/${_name}"
            DEPENDS "${csv}"
            VERBATIM)
        add_dependencies(${target} ${target}_csv)
        return()
    endif()

    set(_output "${_dir}/${_name}")
    add_custom_command(OUTPUT "${_output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy "${csv}" "${_output}"
        DEPENDS "${csv}"
        VERBATIM)
    add_custom_target(${target}_csv DEPENDS "${_output}")
    add_dependencies(${target} ${target}_csv)
endfunction()
