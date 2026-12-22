# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#### CPACK to package run #####

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake)

# makeself 依赖的路径（与 build.sh 中 CANN_3RD_LIB_PATH 对应）
if(NOT DEFINED CANN_3RD_LIB_PATH)
  set(CANN_3RD_LIB_PATH "${CMAKE_SOURCE_DIR}/third-party")
endif()
# download makeself package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/third_party/makeself-fetch.cmake)

# Ascend 安装路径，用于生成 version.info 中的 compiler 版本
if(NOT DEFINED ASCEND_INSTALL_DIR)
  if(DEFINED ASCEND_CANN_PACKAGE_PATH AND ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_INSTALL_DIR "${ASCEND_CANN_PACKAGE_PATH}")
  else()
    set(ASCEND_INSTALL_DIR "$ENV{ASCEND_HOME_PATH}")
    if(NOT ASCEND_INSTALL_DIR)
      set(ASCEND_INSTALL_DIR "$ENV{ASCEND_TOOLKIT_HOME}")
    endif()
    if(NOT ASCEND_INSTALL_DIR)
      set(ASCEND_INSTALL_DIR "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
  endif()
endif()

# The version target runs in the build tree, but SDK paths refer to the source tree.
if(NOT "${ASCEND_INSTALL_DIR}" STREQUAL "" AND NOT IS_ABSOLUTE "${ASCEND_INSTALL_DIR}")
  get_filename_component(ASCEND_INSTALL_DIR "${ASCEND_INSTALL_DIR}" ABSOLUTE
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# 生成 version.info 到 build 目录，供 install 使用
set(OPS_SPARSE_VERSION_INFO "${CMAKE_BINARY_DIR}/version.info")
add_custom_target(gen_ops_sparse_version_info ALL
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}"
  COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/util/gen_version_info.sh"
    "${ASCEND_INSTALL_DIR}"
    "${CMAKE_BINARY_DIR}"
    "${OPS_SPARSE_RUN_VERSION}"
  VERBATIM
  BYPRODUCTS "${OPS_SPARSE_VERSION_INFO}"
  COMMENT "Generating version.info for ops_sparse run package"
)

# 安装 version.info 到 run 包的 share/info/ops_sparse 目录
install(FILES "${OPS_SPARSE_VERSION_INFO}"
  DESTINATION share/info/ops_sparse
  PERMISSIONS OWNER_READ GROUP_READ WORLD_READ
)

# 安装 install.sh 和 help.info 到 run 包，供 --install 使用
install(PROGRAMS "${CMAKE_SOURCE_DIR}/scripts/package/install.sh"
  DESTINATION share/info/ops_sparse
)
install(FILES "${CMAKE_SOURCE_DIR}/scripts/package/help.info"
  DESTINATION share/info/ops_sparse
)

function(pack _soc_version)
  # 打印路径
  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  message(STATUS "CMAKE_SOURCE_DIR = ${CMAKE_SOURCE_DIR}")
  message(STATUS "CMAKE_BINARY_DIR = ${CMAKE_BINARY_DIR}")
  # ============= CPack =============
  # SOC_VERSION -> CPACK_CHIP_SHORT 映射（参考 ops-nn remove_ascend）
  string(TOLOWER "${_soc_version}" _soc_lower)
  if(_soc_lower MATCHES "^ascend910b")
    set(CPACK_CHIP_SHORT "910b")
  elseif(_soc_lower MATCHES "^ascend950")
    set(CPACK_CHIP_SHORT "950")
  elseif(_soc_lower MATCHES "^ascend910_93")
    set(CPACK_CHIP_SHORT "A3")
  elseif(_soc_lower MATCHES "^ascend310p")
    set(CPACK_CHIP_SHORT "310p")
  else()
    set(CPACK_CHIP_SHORT "950")
  endif()
  set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
  set(CPACK_PACKAGE_VERSION "${OPS_SPARSE_RUN_VERSION}")
  if("${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "")
    message(FATAL_ERROR "Set CMAKE_SYSTEM_PROCESSOR to the target architecture before packaging.")
  endif()
  if(CMAKE_CXX_COMPILER_LOADED AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|aarch64)$")
    # Check the C++ target without linking or running cross-built code.
    include(CheckCXXSourceCompiles)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    unset(OPS_SPARSE_PACKAGE_ARCH_MATCHES CACHE)
    check_cxx_source_compiles("
      #ifndef __${CMAKE_SYSTEM_PROCESSOR}__
      #error Package processor differs from compiler target
      #endif
      int main() { return 0; }" OPS_SPARSE_PACKAGE_ARCH_MATCHES)
    if(NOT OPS_SPARSE_PACKAGE_ARCH_MATCHES)
      message(FATAL_ERROR "Cannot verify C++ compiler target for ${CMAKE_SYSTEM_PROCESSOR}. Check the toolchain file.")
    endif()
  endif()
  set(CPACK_PACKAGE_FILE_NAME "cann-${CPACK_CHIP_SHORT}-ops-sparse-${OPS_SPARSE_RUN_VERSION}_linux-${CMAKE_SYSTEM_PROCESSOR}")
  message(STATUS "CPACK_PACKAGE_FILE_NAME=${CPACK_PACKAGE_FILE_NAME} (SOC=${_soc_version} -> ${CPACK_CHIP_SHORT})")

  set(CPACK_INSTALL_PREFIX "/")

  set(CPACK_CMAKE_SOURCE_DIR "${CMAKE_SOURCE_DIR}")
  set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
  set(CPACK_CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
  set(CPACK_CMAKE_CURRENT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  set(CPACK_MAKESELF_PATH "${MAKESELF_PATH}")
  set(CPACK_SOC "${_soc_version}")
  set(CPACK_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
  set(CPACK_SET_DESTDIR ON)
  set(CPACK_GENERATOR External)
  set(CPACK_EXTERNAL_PACKAGE_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/makeself.cmake")
  set(CPACK_EXTERNAL_ENABLE_STAGING true)
  set(CPACK_PACKAGE_DIRECTORY "${CMAKE_SOURCE_DIR}/build_out")

  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  include(CPack)
endfunction()
