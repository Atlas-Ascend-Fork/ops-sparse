# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Optional operator-local build declarations. Selection matches OP_LIST/SOC.
# This hook is shared by backends that need generated or external device objects.
function(ops_sparse_configure_extensions target)
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")
    file(GLOB operators LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/sparse/*")
    foreach(directory IN LISTS operators)
        get_filename_component(operator "${directory}" NAME)
        foreach(arch IN LISTS SOC_ARCH_DIRS)
            if(OP_LIST AND NOT operator IN_LIST OP_LIST)
                # Source filtering accepts regular expressions in OP_LIST.
                set(selected FALSE)
                foreach(source IN LISTS ALL_SPARSE_SRC_FILES)
                    string(FIND "${source}" "${directory}/${arch}/" position)
                    if(position EQUAL 0)
                        set(selected TRUE)
                        break()
                    endif()
                endforeach()
                if(NOT selected)
                    continue()
                endif()
            endif()
            set(extension "${directory}/${arch}/build.cmake")
            if(EXISTS "${extension}")
                include("${extension}")
            endif()
        endforeach()
    endforeach()
endfunction()

function(_ops_sparse_drop_legacy_tool_cache tool)
    # Older revisions cached find_program() results in OPS_SPARSE_<TOOL>.
    # Those entries are discovery output, not user overrides: keeping them would
    # hide a linker/compiler newly provided by the SDK. An explicit -D override
    # has a different cache help string, so it is preserved. Entries edited
    # through ccmake/cmake-gui keep the find_program() help string, so their
    # MODIFIED marker must win over the help-string heuristic.
    get_property(_cached CACHE ${tool} PROPERTY VALUE SET)
    if(NOT _cached)
        return()
    endif()
    get_property(_modified CACHE ${tool} PROPERTY MODIFIED)
    if(_modified)
        return()
    endif()
    get_property(_help CACHE ${tool} PROPERTY HELPSTRING)
    if(_help STREQUAL "Path to a program.")
        unset(${tool} CACHE)
    endif()
endfunction()

function(ops_sparse_find_cce_tools compiler linker)
    _ops_sparse_drop_legacy_tool_cache(OPS_SPARSE_CCEC)
    _ops_sparse_drop_legacy_tool_cache(OPS_SPARSE_LLD)
    get_filename_component(asc_bin "${CMAKE_ASC_COMPILER}" DIRECTORY)
    get_filename_component(lld_bin "${CMAKE_ASC_LLD_LINKER}" DIRECTORY)
    set(tool_hints "${asc_bin}" "${lld_bin}"
        "${ASCEND_CANN_PACKAGE_PATH}/bin"
        "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/ccec_compiler/bin"
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin"
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/bin")
    # Cache user overrides only. Discover SDK tools afresh for each configuration.
    # Explicit -D values win; discovery output from older revisions is dropped by
    # _ops_sparse_drop_legacy_tool_cache so a new SDK tool is not masked.
    if(NOT OPS_SPARSE_CCEC)
        find_program(_ops_sparse_ccec NAMES ccec HINTS ${tool_hints} NO_DEFAULT_PATH)
        set(OPS_SPARSE_CCEC "${_ops_sparse_ccec}")
        unset(_ops_sparse_ccec CACHE)
        # Keep the legacy ccec driver when supplied; newer packages expose bisheng.
        if(NOT OPS_SPARSE_CCEC AND EXISTS "${CMAKE_ASC_COMPILER}")
            set(OPS_SPARSE_CCEC "${CMAKE_ASC_COMPILER}")
        endif()
    endif()
    if(NOT OPS_SPARSE_LLD AND EXISTS "${CMAKE_ASC_LLD_LINKER}")
        set(OPS_SPARSE_LLD "${CMAKE_ASC_LLD_LINKER}")
    elseif(NOT OPS_SPARSE_LLD)
        find_program(_ops_sparse_lld NAMES ld.lld HINTS ${tool_hints} NO_DEFAULT_PATH)
        set(OPS_SPARSE_LLD "${_ops_sparse_lld}")
        unset(_ops_sparse_lld CACHE)
    endif()
    if(NOT OPS_SPARSE_CCEC OR NOT OPS_SPARSE_LLD)
        message(FATAL_ERROR "CCE mixed kernels require a CANN ccec/bisheng driver and ld.lld")
    endif()
    set(${compiler} "${OPS_SPARSE_CCEC}" PARENT_SCOPE)
    set(${linker} "${OPS_SPARSE_LLD}" PARENT_SCOPE)
endfunction()

function(ops_sparse_add_cce_mixed_family target source name)
    cmake_parse_arguments(ARG "" "OUTPUT_DIR" "DEFINITIONS;INCLUDES;DEPENDS" ${ARGN})
    ops_sparse_find_cce_tools(cce_compiler cce_linker)
    set(options -std=c++17 -c -x cce --cce-aicore-only
        "$<$<CONFIG:Debug>:-O0>" "$<$<NOT:$<CONFIG:Debug>>:-O2>")
    foreach(definition IN LISTS ARG_DEFINITIONS)
        list(APPEND options "-D${definition}")
    endforeach()
    foreach(directory IN LISTS ARG_INCLUDES)
        list(APPEND options "-I${directory}")
    endforeach()
    file(MAKE_DIRECTORY "${ARG_OUTPUT_DIR}")
    foreach(side aic aiv)
        if(side STREQUAL "aic")
            set(architecture dav-c220-cube)
        else()
            set(architecture dav-c220-vec)
        endif()
        add_custom_command(OUTPUT "${ARG_OUTPUT_DIR}/${name}_${side}.o"
            COMMAND ${cce_compiler} ${options} "--cce-aicore-arch=${architecture}"
                "${source}" -o "${ARG_OUTPUT_DIR}/${name}_${side}.o"
            DEPENDS "${source}" ${ARG_DEPENDS} VERBATIM COMMAND_EXPAND_LISTS)
    endforeach()
    set(binary "${ARG_OUTPUT_DIR}/${name}.o")
    add_custom_command(OUTPUT "${binary}"
        COMMAND ${cce_linker} -m aicorelinux -Ttext=0
            "${ARG_OUTPUT_DIR}/${name}_aic.o" "${ARG_OUTPUT_DIR}/${name}_aiv.o"
            --allow-multiple-definition -static -o "${binary}"
        DEPENDS "${ARG_OUTPUT_DIR}/${name}_aic.o" "${ARG_OUTPUT_DIR}/${name}_aiv.o" VERBATIM)
    add_custom_target(${name}_binary DEPENDS "${binary}")
    add_dependencies(${target} ${name}_binary)
    set(OPS_SPARSE_LAST_CCE_BINARY "${binary}" PARENT_SCOPE)
endfunction()
