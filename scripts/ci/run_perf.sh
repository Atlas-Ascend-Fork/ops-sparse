#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# 公共 GTest 性能模式（SPARSE_PERF=1）执行入口，覆盖所有 CSV 驱动套件（issue #633/#634）：
#   bash build.sh --soc=ascend910_93 --ops=<op>
#   bash scripts/ci/run_perf.sh [op ...]
# 每个用例输出一行 `[PERF] case=<suite>.<case> min_us=... avg_us=... runs=N`。
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
BUILD_DIR="${ROOT_PATH}/build/test"
REPEAT=${PERF_REPEAT:-3}
PERF_TIMEOUT_SECONDS=${PERF_TIMEOUT_SECONDS:-600}

if [ "$#" -gt 0 ]; then
    OPS=("$@")
else
    mapfile -t OPS < <(find "${BUILD_DIR}" -type f -name "*_test" -printf '%f\n' 2>/dev/null |
        sed 's/_test$//' | sort -u)
fi
if [ "${#OPS[@]}" -eq 0 ]; then
    echo "[ERROR] no test binaries under ${BUILD_DIR}; build first" >&2
    exit 2
fi

failed=()
measured=0
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
for op in "${OPS[@]}"; do
    # 收集全部匹配（多架构构建产物可能同时存在）；不用 head，避免 SIGPIPE +
    # pipefail 提前中止，也避免只跑其中一个而被静默跳过（issue #633/#634）。
    mapfile -t binaries < <(find "${BUILD_DIR}" -type f -name "${op}_test" 2>/dev/null | sort)
    if [ "${#binaries[@]}" -eq 0 ]; then
        echo "[ERROR] ${op}: ${op}_test not found" >&2
        failed+=("${op}:missing")
        continue
    fi
    for binary in "${binaries[@]}"; do
        echo "==== perf: ${op} (${binary}) ===="
        rc=0
        (
            cd -- "$(dirname -- "${binary}")" || exit 1
            libs="${ROOT_PATH}/build"
            config=""
            configs="Debug;Release;RelWithDebInfo;MinSizeRel"
            cached_configs=""
            cache="${ROOT_PATH}/build/CMakeCache.txt"
            if [[ -f "$cache" ]]; then
                cached_configs=$(sed -n 's/^CMAKE_CONFIGURATION_TYPES:STRING=//p' "$cache")
                configs=${cached_configs:-$configs}
            fi
            IFS=';' read -r -a config_names <<< "$configs"
            relative_dir=${PWD#"${BUILD_DIR}/"}
            # Only a suffix below the operator directory identifies a configuration.
            if [[ "$relative_dir" == */* ]]; then
                for candidate in "${config_names[@]}"; do
                    if [[ "${PWD##*/}" == "$candidate" ]]; then
                        config=$candidate
                        break
                    fi
                done
            fi
            if [[ -z "$config" && ! -f "${libs}/libops_sparse.so" && ! -f "${libs}/libops_sparseLt.so" ]]; then
                if [[ -f "$cache" && -z "$cached_configs" ]]; then
                    config=$(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$cache")
                fi
            fi
            if [[ -z "$config" && ! -f "${libs}/libops_sparse.so" && ! -f "${libs}/libops_sparseLt.so" ]]; then
                # Flat test output may accompany a single configuration's library.
                for candidate in "${config_names[@]}"; do
                    if [[ -f "${libs}/${candidate}/libops_sparse.so" ||
                          -f "${libs}/${candidate}/libops_sparseLt.so" ]]; then
                        if [[ -n "$config" ]]; then
                            echo "[ERROR] ambiguous library configuration for ${binary}" >&2
                            exit 1
                        fi
                        config=$candidate
                    fi
                done
            fi
            if [[ -n "$config" ]]; then
                # Missing local libraries can still be resolved by LD_LIBRARY_PATH or RUNPATH.
                if [[ -f "${libs}/${config}/libops_sparse.so" || -f "${libs}/${config}/libops_sparseLt.so" ]]; then
                    libs="${libs}/${config}:${libs}"
                fi
            fi
            export LD_LIBRARY_PATH="${libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
            SPARSE_PERF=1 timeout --signal=TERM --kill-after=30s "${PERF_TIMEOUT_SECONDS}s" \
                "${binary}" --gtest_repeat="${REPEAT}"
        ) 2>&1 | tee "$log" || rc=$?
        if [ "${rc}" -ne 0 ]; then
            failed+=("${op}:${binary}")
        elif grep -q '^\[PERF\] case=' "$log"; then
            measured=$((measured + 1))
        elif [ "$#" -gt 0 ]; then
            failed+=("${binary}:no-timing")
        else
            echo "[SKIP] no timing samples from ${binary}" >&2
        fi
    done
done

if [ "${#failed[@]}" -ne 0 ]; then
    echo "[ERROR] perf suite failed: ${failed[*]}" >&2
    exit 1
fi
if [ "$measured" -eq 0 ]; then
    echo "[ERROR] no timing samples" >&2
    exit 1
fi
echo "[PASS] measured binaries: $measured"
