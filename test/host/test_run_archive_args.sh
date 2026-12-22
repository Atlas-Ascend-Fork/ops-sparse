#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
installer="$root/scripts/package/install.sh"

# The CANN makeself header passes --$0 and --$PWD before user arguments.
# --help exercises option parsing without modifying an installation.
for archive in pkg.run ./pkg.run /opt/pkg.run dist/pkg.run ../dist/pkg.run dist/v=1/pkg.run; do
    bash "$installer" "--$archive" "--$PWD" --help >/dev/null
done
# Bare --pkg.run without trailing --$PWD is still accepted before user options.
bash "$installer" --pkg.run --help >/dev/null

tmp=$(mktemp -d)
trap 'rm -f "$tmp/v=1/pkg.run"; rmdir "$tmp/v=1" "$tmp"' EXIT
mkdir "$tmp/v=1"
touch "$tmp/v=1/pkg.run"
bash "$installer" --v=1/pkg.run "--$tmp" --help >/dev/null
if bash "$installer" --unknown=dist/pkg.run "--$tmp" --help >/dev/null; then
    echo "Unexpectedly accepted unknown option with working directory" >&2
    exit 1
fi

for bad in --unknown=dist/pkg.run --bad/option --dist/pkg.run; do
    if bash "$installer" "$bad" --help >/dev/null; then
        echo "Unexpectedly accepted $bad" >&2
        exit 1
    fi
done
if bash "$installer" --quiet --dist/pkg.run "--$PWD" --help >/dev/null; then
    echo "Archive metadata must precede user options" >&2
    exit 1
fi
