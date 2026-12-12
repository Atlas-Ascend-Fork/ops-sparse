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
empty_path=$(mktemp -d)
trap 'rmdir "$empty_path"' EXIT

read -r -d '' fixture <<'SH' || true
set -euo pipefail
source "$1"
mode=$2
PATH=$3
awk_bin=$4
awk() { "$awk_bin" "$@"; }
calls=0
run_command() { calls=$((calls + 1)); pigz() { echo 'pigz 2.8'; }; }
detect_os() { OS=debian; PKG_MANAGER=not_executed; }
install_gawk() { :; }
install_python() { :; }
install_gcc() { :; }
install_cmake() { :; }
install_dos2unix() { echo MANDATORY_CONTINUED; }
install_patch() { :; }
if [[ "$mode" == installed ]]; then pigz() { echo 'pigz 2.8'; }; fi
if [[ "$mode" == old ]]; then pigz() { echo 'pigz 2.3'; }; fi
main
echo "STATE skipped=$PIGZ_SKIPPED calls=$calls"
SH

run_case() {
    local mode=$1 input=$2 expected=$3
    local output
    output=$(printf '%s' "$input" | "$bash_bin" -c "$fixture" fixture "$script" "$mode" "$empty_path" "$awk_bin")
    [[ "$output" == *MANDATORY_CONTINUED* && "$output" == *"STATE $expected"* ]] || {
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
echo 'PASS: 6 pigz EOF/input cases; mandatory dependencies continued; package manager mocked'
