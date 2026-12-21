#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set -e

BUILD_OPS=""
OPS_EXPLICIT=FALSE
RUN_TEST=OFF
RUN_DEVICE=0
DEVICE_SPECIFIED=FALSE
ENABLE_PACKAGE=FALSE
ENABLE_TORCH_EXTENSION=FALSE

BASE_PATH=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
export BASE_PATH
# Run tools that use relative paths from the repository root.
cd "${BASE_PATH}"
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"
CANN_3RD_LIB_PATH="${CANN_3RD_LIB_PATH:-${BASE_PATH}/third-party}"

ARCH_INFO=$(uname -m)

# 分隔线和错误打印函数（参考 ops-blas build.sh）
dotted_line="----------------------------------------------------------------"
print_error() {
  echo
  echo $dotted_line
  local msg="$1"
  echo -e "\033[31m[ERROR] ${msg}\033[0m"
  echo $dotted_line
  echo
}

print_skip() {
  echo -e "\033[33m[SKIP] ${1}\033[0m"
}

# 支持的 SOC 版本
# 按字符串长度从长到短排序，避免前缀匹配时出错
SUPPORT_COMPUTE_UNIT_SHORT=("ascend910_93" "ascend910b" "ascend950" "ascend310p")
SUPPORT_COMPUTE_UNIT_SHORT=($(printf '%s\n' "${SUPPORT_COMPUTE_UNIT_SHORT[@]}" | awk '{print length($0) " " $0}' | sort -rn | cut -d ' ' -f2-))

show_usage() {
    echo "Usage:"
    echo "  bash build.sh                                # 只编译库"
    echo "  bash build.sh --ops=spmv                       # 编译指定算子"
    echo "  bash build.sh --ops=spmv,spmm                  # 编译多个算子（逗号分隔）"
    echo "  bash build.sh --run                            # 编译并运行全部 test"
    echo "  bash build.sh --ops=spmv --run                 # 编译并运行指定算子测试"
    echo "  bash build.sh --ops=spmv --run --device=1      # 指定测试可见的 NPU 设备"
    echo "  bash build.sh --pkg                            # 编译并打包 run 包"
    echo "  bash build.sh --pkg --soc=ascend950            # 打包指定 SOC 的 run 包"
    echo "  bash build.sh --torch_extension                 # 构建全部 Torch Extension wheel"
    echo "  bash build.sh --torch_extension --ops=spmm      # 构建指定算子的 Torch Extension wheel"
    echo "  bash build.sh --help                           # 查看构建用法"
}

# ==========================
# 解析参数
# ==========================
for arg in "$@"; do
    case $arg in
        -h|--help)
            show_usage
            exit 0
            ;;
        --ops=*)
            BUILD_OPS="${arg#*=}"
            OPS_EXPLICIT=TRUE
            ;;
        --run)
            RUN_TEST=ON
            ;;
        --device=*)
            DEVICE_SPECIFIED=TRUE
            RUN_DEVICE="${arg#*=}"
            if [[ ! "${RUN_DEVICE}" =~ ^[0-9]{1,10}$ ]] || (( 10#${RUN_DEVICE} > 2147483647 )); then
                print_error "--device requires a non-negative 32-bit device ID"
                exit 1
            fi
            RUN_DEVICE=$((10#${RUN_DEVICE}))
            ;;
        --soc=*)
            SOC_VERSION="${arg#*=}"
            if [ -z "${SOC_VERSION}" ]; then
                print_error "--soc requires a non-empty SoC version"
                exit 1
            fi
            ;;
        --pkg)
            ENABLE_PACKAGE=TRUE
            ;;
        --torch_extension)
            ENABLE_TORCH_EXTENSION=TRUE
            ;;
        *)
            echo "Unknown option: $arg" >&2
            show_usage >&2
            exit 1
            ;;
    esac
done

if [ "${OPS_EXPLICIT}" == "TRUE" ]; then
    # Ignore surrounding whitespace, including line endings from files.
    BUILD_OPS="${BUILD_OPS#"${BUILD_OPS%%[![:space:]]*}"}"
    BUILD_OPS="${BUILD_OPS%"${BUILD_OPS##*[![:space:]]}"}"
    if [ -z "${BUILD_OPS}" ]; then
        print_error "--ops requires at least one non-empty operator name"
        exit 1
    fi
    # read consumes a single line. Do not silently discard later operators.
    if [[ "${BUILD_OPS}" == *$'\n'* || "${BUILD_OPS}" == *$'\r'* ]]; then
        print_error "--ops expects a single comma-separated line"
        exit 1
    fi
    _raw_ops=()
    IFS=',' read -ra _raw_ops <<< "${BUILD_OPS}" || true
    _filtered_ops=""
    for _op in "${_raw_ops[@]}"; do
        _op="${_op#"${_op%%[![:space:]]*}"}"
        _op="${_op%"${_op##*[![:space:]]}"}"
        [ -n "${_op}" ] || continue
        _filtered_ops="${_filtered_ops:+${_filtered_ops},}${_op}"
    done
    if [ -z "${_filtered_ops}" ]; then
        print_error "--ops requires at least one non-empty operator name"
        exit 1
    fi
    BUILD_OPS="${_filtered_ops}"
fi

if [ "${DEVICE_SPECIFIED}" == "TRUE" ] && [ "${RUN_TEST}" != "ON" ]; then
    print_error "--device requires --run"
    exit 1
fi

# 校验 --run 和 --pkg 不能同时使用
if [ "${RUN_TEST}" == "ON" ] && { [ "${ENABLE_PACKAGE}" == "TRUE" ] || [ "${ENABLE_TORCH_EXTENSION}" == "TRUE" ]; }; then
  print_error "--run cannot be used with --pkg or --torch_extension"
  exit 1
fi

if [ "${ENABLE_PACKAGE}" == "TRUE" ] && [ "${ENABLE_TORCH_EXTENSION}" == "TRUE" ]; then
  print_error "--pkg cannot be used with --torch_extension"
  exit 1
fi

# --run 且未指定 --ops：默认包含 test 下所有含 CMakeLists.txt 的算子子目录
if [ "${RUN_TEST}" == "ON" ] && [ -z "${BUILD_OPS}" ]; then
    TEST_OP_LIST=()
    shopt -s nullglob
    for d in "${BASE_PATH}/test"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        if [ -f "${d}/CMakeLists.txt" ]; then
            has_sub=0
            for d2 in "${d}"*/; do
                [ -d "$d2" ] || continue
                if [ -f "${d2}/CMakeLists.txt" ]; then
                    has_sub=1
                    TEST_OP_LIST+=("$(basename "$d2")")
                fi
            done
            [ "$has_sub" -eq 0 ] && TEST_OP_LIST+=("$name")
        else
            for d2 in "${d}"*/; do
                [ -d "$d2" ] || continue
                name2=$(basename "$d2")
                if [ -f "${d2}/CMakeLists.txt" ]; then
                    TEST_OP_LIST+=("$name2")
                fi
            done
        fi
    done
    shopt -u nullglob
    if [ ${#TEST_OP_LIST[@]} -eq 0 ]; then
        print_error "No tests found under test/ (expected test/<op>/CMakeLists.txt)"
        exit 1
    fi
    BUILD_OPS=$(printf '%s\n' "${TEST_OP_LIST[@]}" | sort | paste -sd, -)
fi

# 展开 --ops 里的组目录为叶子算子（如 --ops=sparseLt → matmulDescriptorInit,matmulPlanInit）
# 组目录定义：test/<name>/ 下存在含 CMakeLists.txt 的子目录；否则按普通算子保留。
# 通用逻辑，不限定具体组名/算子名，新增组目录自动生效。
if [ -n "${BUILD_OPS}" ]; then
    IFS=',' read -ra _ops_arr <<< "${BUILD_OPS}"
    _expanded=()
    shopt -s nullglob
    for _op in "${_ops_arr[@]}"; do
        if [ -d "${BASE_PATH}/test/${_op}" ]; then
            _has_leaf=0
            for _d2 in "${BASE_PATH}/test/${_op}"/*/; do
                if [ -f "${_d2}CMakeLists.txt" ]; then
                    _leaf=$(basename "${_d2}")
                    _expanded+=("${_leaf}")
                    _has_leaf=1
                fi
            done
            [ "$_has_leaf" -eq 0 ] && _expanded+=("${_op}")
        else
            _expanded+=("${_op}")
        fi
    done
    shopt -u nullglob
    # A group and an explicitly requested leaf may select the same test.
    BUILD_OPS=$(printf '%s\n' "${_expanded[@]}" | awk '!seen[$0]++' | paste -sd, -)
fi

if [ "${ENABLE_TORCH_EXTENSION}" == "TRUE" ]; then
    echo "Building Torch Extension wheel (ops: ${BUILD_OPS:-all})"
    if ! python3 -c 'import build; assert getattr(build, "__file__", None)' 2>/dev/null; then
        print_error "Python package 'build' is required; run: python3 -m pip install -r torch_extension/requirements.txt"
        exit 1
    fi
    if [ -n "${BUILD_OPS}" ]; then
        export TORCH_EXTENSION_OPS="${BUILD_OPS}"
    else
        unset TORCH_EXTENSION_OPS
    fi

    (
        cd "${BASE_PATH}/torch_extension"
        python3 -m build --wheel -n --outdir "${BUILD_OUT_PATH}"
    )
    exit 0
fi

# ==========================
# 环境检查（Ascend/CANN）
# ==========================
ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}}"
if [ -z "${ASCEND_HOME}" ]; then
    echo "Error: Ascend/CANN environment is not configured."
    echo "Please source the Ascend environment script first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"
    echo "  or source \${HOME}/Ascend/ascend-toolkit/latest/set_env.sh"
    exit 1
fi
# 确保后续使用的 ASCEND_HOME_PATH 有值
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_HOME}}"
# test 使用变量
export LINUX_INCLUDE_PATH="${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/include"
export EAGER_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"

echo "BUILD_OPS=${BUILD_OPS}, RUN_TEST=${RUN_TEST}, ENABLE_PACKAGE=${ENABLE_PACKAGE}"

# 默认 SOC_VERSION，ASCEND_CANN_PACKAGE_PATH 使用环境变量
if [ -z "${SOC_VERSION}" ]; then
    SOC_VERSION="ascend910b3"
fi

# 校验 SOC 是否在支持列表中（前缀匹配）
soc_lower=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
matched=""
for support_unit in "${SUPPORT_COMPUTE_UNIT_SHORT[@]}"; do
    if [[ "${soc_lower}" == "${support_unit}"* ]]; then
        matched="${support_unit}"
        break
    fi
done
if [ -z "${matched}" ]; then
    echo "Error: The soc [${SOC_VERSION}] is not supported."
    echo "Supported SOC: ${SUPPORT_COMPUTE_UNIT_SHORT[*]}"
    exit 1
fi

# ==========================
# 构建
# ==========================
# PreSmoke invokes build.sh once per operator in the same workspace.
if [ "${SPARSE_TEST_PRESMOKE:-0}" != "1" ] || [ "${RUN_TEST}" != "ON" ]; then
    rm -rf -- "${BUILD_PATH}"
fi
mkdir -p -- "${BUILD_PATH}"

# Default Release; override via CMAKE_BUILD_TYPE=Debug.
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
CMAKE_OPTIONS=(
    # Rediscover SDK paths if a previous PreSmoke run used another toolkit.
    "-UASC_DIR" "-UASCEND_CANN_PACKAGE_LINUX_PATH"
    "-DSOC_VERSION=${SOC_VERSION}"
    "-DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME}"
    "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    "-DENABLE_PACKAGE=${ENABLE_PACKAGE}"
)

# Older runs cached the automatically discovered SDK prefix. Drop only that
# value when changing toolkits; other cached prefixes belong to the user.
# Legacy untyped caches have no ownership marker, so an identical user value is ambiguous.
if [ -f "${BUILD_PATH}/CMakeCache.txt" ]; then
    OLD_ASCEND_HOME=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "${BUILD_PATH}/CMakeCache.txt")
    OLD_CMAKE_PREFIX=$(sed -n 's/^CMAKE_PREFIX_PATH:UNINITIALIZED=//p' "${BUILD_PATH}/CMakeCache.txt")
    if [ -n "${OLD_ASCEND_HOME}" ] && [ "${OLD_ASCEND_HOME}" != "${ASCEND_HOME}" ]; then
        for p in "${OLD_ASCEND_HOME}/lib64/cmake" "${OLD_ASCEND_HOME}/compiler/latest/lib64/cmake" \
                 "${OLD_ASCEND_HOME}/ascendc/lib64/cmake"; do
            if [ "${OLD_CMAKE_PREFIX}" = "${p}" ]; then
                CMAKE_OPTIONS+=("-UCMAKE_PREFIX_PATH")
                break
            fi
        done
    fi
fi

# Some SDKs leave this CMake variable unset. Use the same existing platform
# directory as LINUX_INCLUDE_PATH without inventing a path for other layouts.
if [ -d "${ASCEND_HOME}/${ARCH_INFO}-linux" ]; then
    CMAKE_OPTIONS+=("-DASCEND_CANN_PACKAGE_LINUX_PATH=${ASCEND_HOME}/${ARCH_INFO}-linux")
fi

# 帮助 find_package(ASC) 定位 ASCConfig.cmake（CMake 查找 ASC/ASCConfig.cmake 或 ASC/asc-config.cmake）
if [ -z "${ASC_DIR}" ]; then
    for p in "${ASCEND_HOME}/lib64/cmake" "${ASCEND_HOME}/compiler/latest/lib64/cmake" \
             "${ASCEND_HOME}/ascendc/lib64/cmake"; do
        if [ -f "${p}/ASC/ASCConfig.cmake" ] || [ -f "${p}/ASC/asc-config.cmake" ]; then
            CMAKE_OPTIONS+=("-DASC_DIR=${p}/ASC")
            break
        elif [ -f "${p}/ASCConfig.cmake" ] || [ -f "${p}/asc-config.cmake" ]; then
            CMAKE_OPTIONS+=("-DASC_DIR=${p}")
            break
        fi
    done
fi
[ -n "${ASC_DIR}" ] && CMAKE_OPTIONS+=("-DASC_DIR=${ASC_DIR}")

if [ -n "${BUILD_OPS}" ]; then
    # 将逗号分隔转换为 CMake 列表格式（分号分隔）
    OP_LIST_CMAKE="${BUILD_OPS//,/;}"
    CMAKE_OPTIONS+=("-DBUILD_TEST=ON" "-DOP_LIST=${OP_LIST_CMAKE}")
fi

if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
    CMAKE_OPTIONS+=("-DCANN_3RD_LIB_PATH=${CANN_3RD_LIB_PATH}")
fi

cmake -S "${BASE_PATH}" -B "${BUILD_PATH}" "${CMAKE_OPTIONS[@]}"
CONFIG_TYPES=$(sed -n 's/^OPS_SPARSE_CONFIG_TYPES:INTERNAL=//p' "${BUILD_PATH}/CMakeCache.txt")
if [ -n "${CONFIG_TYPES}" ]; then
    IFS=';' read -ra CONFIGS <<< "${CONFIG_TYPES}"
    config_found=false
    for config in "${CONFIGS[@]}"; do
        if [ "${config}" = "${BUILD_TYPE}" ]; then
            config_found=true
            break
        fi
    done
    if [ "${config_found}" = false ]; then
        print_error "Unknown configuration '${BUILD_TYPE}'. Available configurations: ${CONFIG_TYPES}"
        exit 1
    fi
fi

build_parallel_args=(-j)
if [ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
    build_parallel_args=()
fi
cmake --build "${BUILD_PATH}" --config "${BUILD_TYPE}" "${build_parallel_args[@]}"
if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
    cmake --build "${BUILD_PATH}" --config "${BUILD_TYPE}" --target package
else
    cmake --install "${BUILD_PATH}" --config "${BUILD_TYPE}"
fi


# ==========================
# 运行算子测试
# ==========================
if [ "${RUN_TEST}" == "ON" ]; then
    # 将逗号分隔的算子名转换为数组
    IFS=',' read -ra OP_ARRAY <<< "${BUILD_OPS}"

    FAILED_OPS=()
    PASSED_OPS=()
    SKIPPED_OPS=()

    # 读取 CMake 配置阶段生成的 skip 清单
    declare -A SKIP_REASON_MAP=()
    SKIPPED_FILE="${BUILD_PATH}/test/skipped_tests.list"
    if [ -f "${SKIPPED_FILE}" ]; then
        while IFS='|' read -r skip_op skip_reason || [ -n "${skip_op}" ]; do
            [ -z "${skip_op}" ] && continue
            SKIP_REASON_MAP["${skip_op}"]="${skip_reason}"
        done < "${SKIPPED_FILE}"
    fi

    TEST_LIBRARY_PATH="${BUILD_PATH}"
    if [ -n "${CONFIG_TYPES}" ]; then
        TEST_LIBRARY_PATH="${BUILD_PATH}/${BUILD_TYPE}:${BUILD_PATH}"
    fi
    for op in "${OP_ARRAY[@]}"; do
        # 当前 SOC 不支持该算子时，直接标记为 skip，避免误报 fail
        if [ -n "${SKIP_REASON_MAP[${op}]+x}" ]; then
            echo ""
            echo "========== Skipping ${op}_test =========="
            print_skip "${op}_test: not supported on SOC '${SOC_VERSION}' (${SKIP_REASON_MAP[${op}]})"
            SKIPPED_OPS+=("${op}")
            continue
        fi

        # A previous configuration may have left a binary for a removed target.
        if [ "${SPARSE_TEST_PRESMOKE:-0}" = "1" ]; then
            cmake --build "${BUILD_PATH}" --config "${BUILD_TYPE}" --target "${op}_test"
        fi
        test_suffix="${op}_test"
        if [ -n "${CONFIG_TYPES}" ]; then
            test_suffix="${BUILD_TYPE}/${op}_test"
        fi
        TEST_BIN="${BUILD_PATH}/test/${op}/${test_suffix}"
        TEST_PATHS="${BUILD_PATH}/test/test_paths-${BUILD_TYPE}.txt"
        if [ -f "${TEST_PATHS}" ]; then
            TEST_BIN=""
            while IFS=$'\t' read -r target binary; do
                if [ "${target}" = "${op}_test" ]; then
                    TEST_BIN="${binary}"
                    break
                fi
            done < "${TEST_PATHS}"
        elif [ ! -f "${TEST_BIN}" ]; then
            found=$(find "${BUILD_PATH}/test" -path "*/${test_suffix}" -type f 2>/dev/null | head -1)
            [ -n "$found" ] && TEST_BIN="$found"
        fi
        echo ""
        echo "========== Running ${op}_test =========="
        if [ ! -f "${TEST_BIN}" ]; then
            print_error "Test binary not found: ${TEST_BIN} (build may have failed)"
            FAILED_OPS+=("${op}")
            continue
        fi

        # 临时禁用 errexit 以捕获测试退出码
        set +e
        TEST_DIR="$(dirname "${TEST_BIN}")"
        (
            cd "${TEST_DIR}" || exit 1
            if [ "${DEVICE_SPECIFIED}" == "TRUE" ]; then
                # Runtime maps this single visible device to user device ID 0.
                export ASCEND_RT_VISIBLE_DEVICES="${RUN_DEVICE}"
            fi
            LD_LIBRARY_PATH="${TEST_LIBRARY_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" "./$(basename "${TEST_BIN}")"
        )
        exit_code=$?
        set -e
        if [ $exit_code -eq 0 ]; then
            echo "[PASS] ${op}_test"
            PASSED_OPS+=("${op}")
        else
            echo "[FAIL] ${op}_test (exit code: $exit_code)"
            FAILED_OPS+=("${op}")
        fi
    done

    # 汇总测试结果
    echo ""
    echo "========================================"
    echo "Test Summary:"
    echo "  Passed:  ${#PASSED_OPS[@]} - ${PASSED_OPS[*]}"
    skipped_detail=""
    if [ ${#SKIPPED_OPS[@]} -gt 0 ]; then
        skipped_detail=" (not supported on ${SOC_VERSION})"
    fi
    echo "  Skipped: ${#SKIPPED_OPS[@]} - ${SKIPPED_OPS[*]}${skipped_detail}"
    echo "  Failed:  ${#FAILED_OPS[@]} - ${FAILED_OPS[*]}"
    echo "========================================"

    if [ ${#FAILED_OPS[@]} -gt 0 ]; then
        exit 1
    fi
fi
