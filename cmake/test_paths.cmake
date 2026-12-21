# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Called after test targets are defined. TARGET_FILE preserves configuration-specific output overrides.
function(ops_sparse_collect_test_paths directory result)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    set(paths "")
    foreach(target IN LISTS targets)
        get_target_property(type "${target}" TYPE)
        if(type STREQUAL "EXECUTABLE" AND target MATCHES "_test$")
            string(APPEND paths "${target}\t$<TARGET_FILE:${target}>\n")
        endif()
    endforeach()
    get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(child IN LISTS children)
        ops_sparse_collect_test_paths("${child}" child_paths)
        string(APPEND paths "${child_paths}")
    endforeach()
    set("${result}" "${paths}" PARENT_SCOPE)
endfunction()

ops_sparse_collect_test_paths("${CMAKE_CURRENT_SOURCE_DIR}" test_paths)
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/test/test_paths-$<CONFIG>.txt" CONTENT "${test_paths}")
