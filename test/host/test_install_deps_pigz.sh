#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
script=${INSTALL_DEPS_SCRIPT:-$test_dir/../../install_deps.sh}
bash_bin=$BASH
awk_bin=$(command -v awk)
chmod_bin=$(command -v chmod)
empty_path=$(mktemp -d)
trap 'rm -f "$empty_path/pigz" "$empty_path/calls"; rmdir "$empty_path"' EXIT

read -r -d '' fixture <<'SH' || true
set -euo pipefail
source "$1"
mode=$2
PATH=$3
awk_bin=$4
chmod_bin=$5
awk() { "$awk_bin" "$@"; }
printf 0 > "$PATH/calls"
sudo() {
    local calls=$(< "$PATH/calls")
    printf '%s' "$((calls + 1))" > "$PATH/calls"
    if [[ "$mode" == mandatory_failed || "$mode" == manager_failed ]]; then return 37; fi
    case "$mode" in
        unavailable) return 0 ;;
        outdated) printf '#!%s\necho "pigz 2.3"\n' "$BASH" > "$PATH/pigz" ;;
        broken) printf '#!%s\nexit 1\n' "$BASH" > "$PATH/pigz" ;;
        *) printf '#!%s\necho "pigz 2.8"\n' "$BASH" > "$PATH/pigz" ;;
    esac
    "$chmod_bin" +x "$PATH/pigz"
}
detect_os() { OS=debian; PKG_MANAGER=not_executed; }
install_gawk() { :; }
install_python() { :; }
install_gcc() { :; }
install_cmake() { :; }
install_dos2unix() {
    if [[ "$mode" == mandatory_failed ]]; then install_packages dos2unix; fi
    echo MANDATORY_CONTINUED
}
install_patch() { echo PATCH_CONTINUED; }
if [[ "$mode" == broken_before ]]; then pigz() { return 1; }; fi
if [[ "$mode" == installed ]]; then pigz() { echo 'pigz 2.8'; }; fi
if [[ "$mode" == old ]]; then pigz() { echo 'pigz 2.3'; }; fi
main
calls=$(< "$PATH/calls")
echo "STATE skipped=$PIGZ_SKIPPED calls=$calls"
SH

run_case() {
    local mode=$1 input=$2 expected=$3
    local output
    rm -f "$empty_path/pigz"
    output=$(printf '%s' "$input" | "$bash_bin" -c "$fixture" fixture "$script" "$mode" "$empty_path" "$awk_bin" "$chmod_bin")
    [[ "$output" == *MANDATORY_CONTINUED* && "$output" == *PATCH_CONTINUED* && "$output" == *"STATE $expected"* ]] || {
        printf 'unexpected result: %s\n%s\n' "$mode" "$output"
        exit 1
    }
}
run_case missing '' 'skipped=true calls=0'
run_case old '' 'skipped=true calls=0'
run_case installed '' 'skipped=false calls=0'
run_case missing n 'skipped=true calls=0'
run_case missing y 'skipped=false calls=1'
run_case missing $'\n' 'skipped=false calls=1'
run_case unavailable y 'skipped=true calls=1'
run_case outdated y 'skipped=true calls=1'
run_case broken y 'skipped=true calls=1'
run_case broken_before n 'skipped=true calls=0'
run_case manager_failed y 'skipped=true calls=1'
rm -f "$empty_path/pigz"
rc=0
output=$(printf n | "$bash_bin" -c "$fixture" fixture "$script" mandatory_failed "$empty_path" "$awk_bin" "$chmod_bin") || rc=$?
[[ "$rc" == 37 && "$output" != *MANDATORY_CONTINUED* && "$output" != *PATCH_CONTINUED* ]] || {
    printf 'mandatory installation did not stop: rc=%s\n%s\n' "$rc" "$output"
    exit 1
}
echo 'PASS: 12 pigz cases; optional failure continued; mandatory failure preserved exit 37; package manager mocked'
