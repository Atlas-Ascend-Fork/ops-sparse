# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------


# Search only the selected SDK, and rediscover after an in-place SDK switch.
unset(_OPBASE_LIBRARY CACHE)
unset(_OPBASE_LIBRARY)
find_file(_OPBASE_LIBRARY NAMES libops_base.so
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64"
          "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OPBASE
    REQUIRED_VARS _OPBASE_LIBRARY
    FAIL_MESSAGE "OPBASE requires libops_base.so in the selected CANN SDK (${ASCEND_CANN_PACKAGE_PATH})")
if(OPBASE_FOUND)
    if(NOT TARGET OPBASE::ops_base)
        add_library(OPBASE::ops_base SHARED IMPORTED)
    endif()
    set_target_properties(OPBASE::ops_base PROPERTIES IMPORTED_LOCATION "${_OPBASE_LIBRARY}")
endif()
unset(_OPBASE_LIBRARY CACHE)
unset(_OPBASE_LIBRARY)
