#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TEST_DIR="$(mktemp -d)"
trap 'rm -rf -- "${TEST_DIR}"' EXIT
PKG="${TEST_DIR}/package"
INSTALL="${PKG}/share/info/ops_sparse/install.sh"
TARGET="${TEST_DIR}/target"
KERNELS="${TARGET}/cann/lib64/cube_spmm_1d_kernels"
MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
mkdir -p "${PKG}/lib64/cube_spmm_1d_kernels" "${PKG}/include" "$(dirname "${INSTALL}")"
cp "${ROOT}/scripts/package/install.sh" "${INSTALL}"
printf 'library\n' > "${PKG}/lib64/libops_sparse.so"
printf 'header\n' > "${PKG}/include/cann_ops_sparse.h"
printf 'kernel\n' > "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"

install_package() {
  bash "${INSTALL}" --install --quiet --install-path="${TARGET}" >/dev/null
}

uninstall_package() {
  bash "${INSTALL}" --uninstall --quiet --install-path="${TARGET}" >/dev/null
}

# Preserve pre-existing objects and nested content through install and reinstall.
mkdir -p "${KERNELS}/third-party"
printf 'sentinel\n' > "${KERNELS}/sentinel.o"
printf 'nested\n' > "${KERNELS}/third-party/keep"
install_package
cmp "${PKG}/lib64/cube_spmm_1d_kernels/owned.o" "${KERNELS}/owned.o"
grep -Fxq 'owned.o' "${MANIFEST}"
install_package
[ "$(wc -l < "${MANIFEST}")" -eq 2 ]
printf 'updated\n' > "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"
install_package
cmp "${PKG}/lib64/cube_spmm_1d_kernels/owned.o" "${KERNELS}/owned.o"

# A mismatched directory binding fails before removing any installed file.
cp "${MANIFEST}" "${TEST_DIR}/saved-manifest"
printf 'directory=%s\nowned.o\n' "${TEST_DIR}/different-directory" > "${MANIFEST}"
if uninstall_package; then
  echo 'Mismatched kernel ownership directory was accepted' >&2
  exit 1
fi
cmp "${PKG}/lib64/cube_spmm_1d_kernels/owned.o" "${KERNELS}/owned.o"
cp "${TEST_DIR}/saved-manifest" "${MANIFEST}"

# Uninstall uses installed ownership even when the invoking archive has changed.
rm -- "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"
uninstall_package
[ ! -e "${KERNELS}/owned.o" ]
grep -Fxq 'sentinel' "${KERNELS}/sentinel.o"
grep -Fxq 'nested' "${KERNELS}/third-party/keep"

# Identical pre-existing objects stay unowned and survive uninstall.
printf 'identical\n' > "${PKG}/lib64/cube_spmm_1d_kernels/shared.o"
cp "${PKG}/lib64/cube_spmm_1d_kernels/shared.o" "${KERNELS}/shared.o"
install_package
[ ! -e "${MANIFEST}" ]
uninstall_package
grep -Fxq 'identical' "${KERNELS}/shared.o"

# Refuse conflicting objects before copying any host library.
printf 'different\n' > "${PKG}/lib64/cube_spmm_1d_kernels/shared.o"
if install_package; then
  echo 'Conflicting unowned object was overwritten' >&2
  exit 1
fi
grep -Fxq 'identical' "${KERNELS}/shared.o"
[ ! -e "${TARGET}/cann/lib64/libops_sparse.so" ]

# A malformed manifest must never direct uninstall outside the kernel directory.
mkdir -p "$(dirname "${MANIFEST}")"
printf 'directory=%s\n../sentinel.o\n' "$(cd "${KERNELS}" && pwd -P)" > "${MANIFEST}"
if uninstall_package; then
  echo 'Invalid ownership manifest was accepted' >&2
  exit 1
fi
grep -Fxq 'sentinel' "${KERNELS}/sentinel.o"

# Removed kernel directories and lib64 parents remain recoverable.
TARGET="${TEST_DIR}/removed-directories"
install_package
rm -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels/shared.o"
rmdir -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels"
uninstall_package
[ ! -e "${TARGET}/cann/share/info/ops_sparse" ]
install_package
rm -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels/shared.o" "${TARGET}/cann/lib64/libops_sparse.so"
rmdir -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels" "${TARGET}/cann/lib64"
uninstall_package
[ ! -e "${TARGET}/cann/share/info/ops_sparse" ]
install_package
rm -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels/shared.o" "${TARGET}/cann/lib64/libops_sparse.so"
rmdir -- "${TARGET}/cann/lib64/cube_spmm_1d_kernels" "${TARGET}/cann/lib64"
install_package
cmp "${PKG}/lib64/cube_spmm_1d_kernels/shared.o" "${TARGET}/cann/lib64/cube_spmm_1d_kernels/shared.o"
uninstall_package

# Where supported, reject a kernel-directory symlink for both operations.
TARGET="${TEST_DIR}/symlink-target"
mkdir -p "${TARGET}/cann/lib64" "${TEST_DIR}/external"
ln -s "${TEST_DIR}/external" "${TARGET}/cann/lib64/cube_spmm_1d_kernels"
if [ -L "${TARGET}/cann/lib64/cube_spmm_1d_kernels" ]; then
  if install_package; then
    echo 'Kernel-directory symlink was accepted for install' >&2
    exit 1
  fi
  mkdir -p "${TARGET}/cann/share/info/ops_sparse"
  printf 'shared.o\n' > "${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
  printf 'external\n' > "${TEST_DIR}/external/shared.o"
  if uninstall_package; then
    echo 'Kernel-directory symlink was accepted for uninstall' >&2
    exit 1
  fi
  grep -Fxq 'external' "${TEST_DIR}/external/shared.o"
else
  echo 'Skipped symlink checks because this filesystem creates link copies'
fi

# Retargeting the supported lib64 symlink must not transfer ownership.
TARGET="${TEST_DIR}/retargeted"
mkdir -p "${TARGET}/cann" "${TEST_DIR}/sdk-first" "${TEST_DIR}/sdk-second/cube_spmm_1d_kernels"
ln -s "${TEST_DIR}/sdk-first" "${TARGET}/cann/lib64"
if [ -L "${TARGET}/cann/lib64" ]; then
  install_package
  rm -- "${TARGET}/cann/lib64"
  ln -s "${TEST_DIR}/sdk-second" "${TARGET}/cann/lib64"
  printf 'foreign\n' > "${TEST_DIR}/sdk-second/cube_spmm_1d_kernels/shared.o"
  if uninstall_package; then
    echo 'Retargeted lib64 was accepted for uninstall' >&2
    exit 1
  fi
  grep -Fxq 'foreign' "${TEST_DIR}/sdk-second/cube_spmm_1d_kernels/shared.o"
  grep -Fxq 'different' "${TEST_DIR}/sdk-first/cube_spmm_1d_kernels/shared.o"
else
  echo 'Skipped lib64 retarget check because this filesystem creates link copies'
fi
echo 'Package kernel ownership checks passed'
