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
# Host UT runner for Python unittest and Bash build regressions.
# Uses the manifest and default CMake suites; no CANN or NPU is required.
set -euo pipefail

ROOT_PATH=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT_PATH}"
PYTHON_BIN=${PYTHON:-python3}
MANIFEST=${HOST_UT_MANIFEST:-test/host_ut_manifest.txt}
UT_TIMEOUT_SECONDS=${UT_TIMEOUT_SECONDS:-2340}

if [ ! -f "${MANIFEST}" ]; then
    echo "[ERROR] host UT manifest not found: ${MANIFEST}" >&2
    exit 2
fi

mapfile -t FILES < <(grep -vE '^\s*(#|$)' "${MANIFEST}")
if [ "${#FILES[@]}" -eq 0 ]; then
    echo "[ERROR] host UT manifest is empty: ${MANIFEST}" >&2
    exit 2
fi
if [ -z "${HOST_UT_MANIFEST:-}" ]; then
    shopt -s nullglob
    FILES+=(test/host/test_cmake_*.sh)
    shopt -u nullglob
fi
for f in "${FILES[@]}"; do
    if [ ! -f "${f}" ]; then
        echo "[ERROR] manifest entry does not exist: ${f}" >&2
        exit 2
    fi
done

echo "[INFO] running ${#FILES[@]} host UT suites from ${MANIFEST}"
if ! command -v g++ >/dev/null; then
    echo "[ERROR] g++ is required to build host UT suites" >&2
    exit 1
fi
exec timeout --signal=TERM --kill-after=30s "${UT_TIMEOUT_SECONDS}s" \
    "$BASH" -c 'set -e; python_bin=$1; runner=$2; shift 2
    # Host suites build and execute native programs in their temporary directory.
    flags=$("$python_bin" -c "import os, tempfile
mask = getattr(os, \"ST_NOEXEC\", 0)
print(mask and os.statvfs(tempfile.gettempdir()).f_flag & mask)")
    if [ "$flags" != 0 ]; then
        TMPDIR=$(mktemp -d "$PWD/.host-ut-tmp.XXXXXX")
        export TMPDIR
        trap "rm -rf -- \"\$TMPDIR\" || :" EXIT
        trap "exit 143" TERM
    fi
    for suite in "$@"; do
        case "$suite" in
            *.sh) echo "[INFO] running Bash suite: $suite"; "$BASH" "$suite" ;;
            *.py) "$python_bin" "$runner" "$suite" ;;
            *) echo "[ERROR] unsupported host suite: $suite" >&2; exit 2 ;;
        esac
    done' \
    host-ut "${PYTHON_BIN}" scripts/ci/run_host_suite.py "${FILES[@]}"
