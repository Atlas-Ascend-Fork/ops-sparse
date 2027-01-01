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
printf 'header\n' > "${PKG}/include/cann_ops_sparseLt.h"
printf 'kernel\n' > "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"

install_package() {
  bash "${INSTALL}" --install --quiet --install-path="${TARGET}" >/dev/null
}

uninstall_package() {
  bash "${INSTALL}" --uninstall --quiet --install-path="${TARGET}" >/dev/null
}

# Validate the required install payload before touching an older installation.
for required in lib64/libops_sparse.so include/cann_ops_sparse.h include/cann_ops_sparseLt.h; do
  (
    pkg_copy="${TEST_DIR}/incomplete-${required##*/}"
    cp -R "${PKG}" "${pkg_copy}"
    rm "${pkg_copy}/${required}"
    printf 'optional library\n' > "${pkg_copy}/lib64/libops_sparseLt.so"
    INSTALL="${pkg_copy}/share/info/ops_sparse/install.sh"
    TARGET="${pkg_copy}-target"
    mkdir -p "${TARGET}/cann/lib64"
    printf 'old library\n' > "${TARGET}/cann/lib64/libops_sparse.so"
    if install_package; then
      echo "Install succeeded without ${required}" >&2
      exit 1
    fi
    grep -Fxq 'old library' "${TARGET}/cann/lib64/libops_sparse.so"
    [ ! -e "${TARGET}/cann/lib64/libops_sparseLt.so" ]
  )
done

check_payload_directory_conflict() (
  local relative="$1" kind="$2" collision external
  cp -r "${PKG}" "${TEST_DIR}/payload-${kind}-${relative##*/}"
  PKG="${TEST_DIR}/payload-${kind}-${relative##*/}"
  INSTALL="${PKG}/share/info/ops_sparse/install.sh"
  TARGET="${TEST_DIR}/target-${kind}-${relative##*/}"
  printf 'v1\n' > "${INSTALL%/*}/version.info"
  install_package
  printf 'new library\n' > "${PKG}/lib64/libops_sparse.so"
  printf 'new header\n' > "${PKG}/include/cann_ops_sparse.h"
  printf 'new kernel\n' > "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"
  printf 'v2\n' > "${INSTALL%/*}/version.info"
  collision="${TARGET}/cann/${relative}"
  rm -- "${collision}"
  if [ "${kind}" = symlink ]; then
    external="${TEST_DIR}/external-${relative##*/}"
    mkdir "${external}"
    printf 'external\n' > "${external}/keep"
    ln -s "${external}" "${collision}"
    if [ ! -L "${collision}" ]; then
      echo 'Skipped payload symlink conflict because this filesystem creates link copies'
      return 0
    fi
  else
    mkdir "${collision}"
  fi
  if install_package; then
    echo "Upgrade accepted a directory in place of ${relative}" >&2
    exit 1
  fi
  [ -d "${collision}" ]
  [ ! -e "${collision}/${relative##*/}" ]
  if [ "${kind}" = symlink ]; then
    grep -Fxq 'external' "${external}/keep"
    [ "$(find "${external}" -mindepth 1 -maxdepth 1 | wc -l)" -eq 1 ]
  fi
  if [ "${relative}" != lib64/libops_sparse.so ]; then
    grep -Fxq 'library' "${TARGET}/cann/lib64/libops_sparse.so"
  fi
  if [ "${relative}" != include/cann_ops_sparse.h ]; then
    grep -Fxq 'header' "${TARGET}/cann/include/cann_ops_sparse.h"
  fi
  grep -Fxq 'kernel' "${TARGET}/cann/lib64/cube_spmm_1d_kernels/owned.o"
  grep -Fxq 'v1' "${TARGET}/cann/share/info/ops_sparse/version.info"
)

for relative in lib64/libops_sparse.so include/cann_ops_sparse.h; do
  check_payload_directory_conflict "${relative}" directory
  check_payload_directory_conflict "${relative}" symlink
done

# Reject known metadata conflicts before overwriting an installed payload.
(
  cp -r "${PKG}" "${TEST_DIR}/upgrade-package"
  PKG="${TEST_DIR}/upgrade-package"
  INSTALL="${PKG}/share/info/ops_sparse/install.sh"
  TARGET="${TEST_DIR}/upgrade-target"
  info="${TARGET}/cann/share/info/ops_sparse"
  printf 'v1\n' > "${INSTALL%/*}/version.info"
  install_package
  printf 'local\n' > "${info}/.keep"
  printf 'package\n' > "${INSTALL%/*}/.keep"
  printf 'new library\n' > "${PKG}/lib64/libops_sparse.so"
  printf 'new header\n' > "${PKG}/include/cann_ops_sparse.h"
  printf 'new kernel\n' > "${PKG}/lib64/cube_spmm_1d_kernels/owned.o"
  printf 'v2\n' > "${INSTALL%/*}/version.info"
  rm -- "${info}/version.info"
  mkdir -- "${info}/version.info"
  chmod a-w "${info}"
  check_permissions=no
  [ -w "${info}" ] || check_permissions=yes
  if install_package; then
    echo 'Upgrade accepted a directory in place of version.info' >&2
    exit 1
  fi
  grep -Fxq 'library' "${TARGET}/cann/lib64/libops_sparse.so"
  grep -Fxq 'header' "${TARGET}/cann/include/cann_ops_sparse.h"
  grep -Fxq 'kernel' "${TARGET}/cann/lib64/cube_spmm_1d_kernels/owned.o"
  [ -d "${info}/version.info" ]
  if [ "${check_permissions}" = yes ]; then
    [ ! -w "${info}" ]
  else
    echo 'Skipped metadata permission check because write permissions are not enforced'
  fi
  chmod u+w "${info}"
  rmdir -- "${info}/version.info"
  printf 'v1\n' > "${info}/version.info"

  # A copy which writes a metadata file and then fails must report failure.
  real_cp=$(command -v cp)
  mkdir "${TEST_DIR}/fault-tools"
  cat > "${TEST_DIR}/fault-tools/cp" <<'CP_WRAPPER'
#!/bin/bash
for argument in "$@"; do
  case "${argument}" in
    */share/info/ops_sparse/version.info)
      "${REAL_CP}" -f -- "${argument}" "${@: -1}"
      exit 1
      ;;
  esac
done
exec "${REAL_CP}" "$@"
CP_WRAPPER
  chmod +x "${TEST_DIR}/fault-tools/cp"
  chmod a-w "${info}"
  if PATH="${TEST_DIR}/fault-tools:${PATH}" REAL_CP="${real_cp}" \
      bash "${INSTALL}" --install --quiet --install-path="${TARGET}" > "${TEST_DIR}/metadata-failure.log"; then
    echo 'Upgrade accepted a partially failed metadata copy' >&2
    exit 1
  fi
  grep -Fq 'Failed to install package metadata' "${TEST_DIR}/metadata-failure.log"
  if grep -Fq 'installed successfully' "${TEST_DIR}/metadata-failure.log"; then
    echo 'Failed metadata copy was reported as successful' >&2
    exit 1
  fi
  if [ "${check_permissions}" = yes ]; then
    [ ! -w "${info}" ]
  fi
  chmod u+w "${info}"
  grep -Fxq 'v2' "${info}/version.info"
  chmod a-w "${info}/version.info"
  printf 'v3\n' > "${INSTALL%/*}/version.info"
  install_package
  grep -Fxq 'v3' "${info}/version.info"
  grep -Fxq 'local' "${info}/.keep"
  cmp "${PKG}/lib64/libops_sparse.so" "${TARGET}/cann/lib64/libops_sparse.so"
  cmp "${PKG}/include/cann_ops_sparse.h" "${TARGET}/cann/include/cann_ops_sparse.h"
  cmp "${PKG}/lib64/cube_spmm_1d_kernels/owned.o" "${TARGET}/cann/lib64/cube_spmm_1d_kernels/owned.o"
)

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

# A malformed ownership record is recoverable only when its objects are absent.
for recovery_kind in absent empty-directory; do
  for manifest_kind in empty header filename unterminated; do
    TARGET="${TEST_DIR}/malformed-${recovery_kind}-${manifest_kind}"
    KERNELS="${TARGET}/cann/lib64/cube_spmm_1d_kernels"
    MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
    for operation in uninstall reinstall; do
      install_package
      case "${manifest_kind}" in
        empty) : > "${MANIFEST}" ;;
        header) printf 'directory=/incomplete' > "${MANIFEST}" ;;
        filename) printf 'directory=%s\nshared' "$(cd "${KERNELS}" && pwd -P)" > "${MANIFEST}" ;;
        unterminated) printf 'directory=%s\nshared.o' "$(cd "${KERNELS}" && pwd -P)" > "${MANIFEST}" ;;
      esac
      cp "${MANIFEST}" "${TEST_DIR}/malformed-manifest"
      # Existing objects must remain protected even if their ownership is corrupt.
      printf 'foreign\n' > "${KERNELS}/foreign.o"
      if install_package || uninstall_package; then
        echo 'Malformed ownership was accepted with existing kernel objects' >&2
        exit 1
      fi
      cmp "${TEST_DIR}/malformed-manifest" "${MANIFEST}"
      grep -Fxq 'foreign' "${KERNELS}/foreign.o"
      grep -Fxq 'different' "${KERNELS}/shared.o"
      rm -- "${KERNELS}/shared.o" "${KERNELS}/foreign.o"
      # Hidden entries must prevent recovery just like ordinary objects.
      printf 'hidden\n' > "${KERNELS}/.keep"
      if install_package || uninstall_package; then
        echo 'Malformed ownership was accepted with hidden kernel-directory content' >&2
        exit 1
      fi
      cmp "${TEST_DIR}/malformed-manifest" "${MANIFEST}"
      grep -Fxq 'hidden' "${KERNELS}/.keep"
      rm -- "${KERNELS}/.keep"
      if [ "${recovery_kind}" = absent ]; then
        rmdir -- "${KERNELS}"
      else
        empty_inode=$(stat -c '%i' "${KERNELS}")
      fi
      if [ "${operation}" = reinstall ]; then
        install_package
        grep -Fxq 'shared.o' "${MANIFEST}"
        cmp "${PKG}/lib64/cube_spmm_1d_kernels/shared.o" "${KERNELS}/shared.o"
        if [ "${recovery_kind}" = empty-directory ]; then
          [ "$(stat -c '%i' "${KERNELS}")" = "${empty_inode}" ]
        fi
      fi
      uninstall_package
      if [ "${recovery_kind}" = empty-directory ] && [ "${operation}" = uninstall ]; then
        [ -d "${KERNELS}" ]
        [ "$(stat -c '%i' "${KERNELS}")" = "${empty_inode}" ]
      fi
      [ ! -e "${TARGET}/cann/share/info/ops_sparse" ]
    done
  done
done

# Failed header publication leaves neither a partial manifest nor temporary files.
TARGET="${TEST_DIR}/failed-manifest-publication"
MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
mkdir -p "${TEST_DIR}/fail-bin"
printf '#!/bin/bash\nexit 1\n' > "${TEST_DIR}/fail-bin/mv"
chmod +x "${TEST_DIR}/fail-bin/mv"
if PATH="${TEST_DIR}/fail-bin:${PATH}" install_package; then
  echo 'Failed kernel manifest publication was accepted' >&2
  exit 1
fi
[ ! -e "${MANIFEST}" ]
[ -z "$(find "$(dirname "${MANIFEST}")" -name 'cube_spmm_1d_kernels.list.*' -print -quit)" ]
(umask 022; install_package)
[ "$(stat -c '%a' "${MANIFEST}")" = 644 ]
uninstall_package

# A directory appearing during publication must never receive the temporary file.
TARGET="${TEST_DIR}/manifest-directory-during-publication"
MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
mkdir -p "${TEST_DIR}/directory-bin"
cat > "${TEST_DIR}/directory-bin/mv" <<'EOF'
#!/bin/bash
destination="${@: -1}"
mkdir -- "${destination}"
printf 'sentinel\n' > "${destination}/keep"
exec "${TEST_REAL_MV}" "$@"
EOF
chmod +x "${TEST_DIR}/directory-bin/mv"
if TEST_REAL_MV="$(command -v mv)" PATH="${TEST_DIR}/directory-bin:${PATH}" install_package; then
  echo 'Kernel manifest directory was accepted during publication' >&2
  exit 1
fi
[ -d "${MANIFEST}" ]
grep -Fxq 'sentinel' "${MANIFEST}/keep"
[ "$(find "${MANIFEST}" -mindepth 1 -maxdepth 1 | wc -l)" -eq 1 ]
[ -z "$(find "$(dirname "${MANIFEST}")" -name 'cube_spmm_1d_kernels.list.*' -print -quit)" ]

# Failure to search an ancestor must not be mistaken for absent objects.
TARGET="${TEST_DIR}/inaccessible-directory"
KERNELS="${TARGET}/cann/lib64/cube_spmm_1d_kernels"
MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
install_package
cp "${MANIFEST}" "${TEST_DIR}/accessible-manifest"
: > "${MANIFEST}"
chmod u-x "${TARGET}/cann/lib64"
if [ ! -x "${TARGET}/cann/lib64" ]; then
  accepted=no
  for operation in install uninstall; do
    if "${operation}_package"; then
      accepted=yes
    fi
  done
  chmod u+x "${TARGET}/cann/lib64"
  [ "${accepted}" = no ]
  [ -f "${MANIFEST}" ]
  [ ! -s "${MANIFEST}" ]
  cmp "${PKG}/lib64/cube_spmm_1d_kernels/shared.o" "${KERNELS}/shared.o"
else
  chmod u+x "${TARGET}/cann/lib64"
  echo 'Skipped inaccessible ancestor check because search permissions are not enforced'
fi
cp "${TEST_DIR}/accessible-manifest" "${MANIFEST}"
uninstall_package

# An absent destination does not permit ownership to follow a different binding.
TARGET="${TEST_DIR}/missing-mismatched-directory"
KERNELS="${TARGET}/cann/lib64/cube_spmm_1d_kernels"
MANIFEST="${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
install_package
rm -- "${KERNELS}/shared.o"
rmdir -- "${KERNELS}"
printf 'directory=%s\nshared.o\n' "${TEST_DIR}/original-directory" > "${MANIFEST}"
cp "${MANIFEST}" "${TEST_DIR}/mismatched-manifest"
if install_package || uninstall_package; then
  echo 'Mismatched ownership binding was accepted with an absent destination' >&2
  exit 1
fi
cmp "${TEST_DIR}/mismatched-manifest" "${MANIFEST}"
mkdir -- "${KERNELS}"
if install_package || uninstall_package; then
  echo 'Mismatched ownership binding was accepted with an empty destination' >&2
  exit 1
fi
cmp "${TEST_DIR}/mismatched-manifest" "${MANIFEST}"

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
  rm -- "${TARGET}/cann/share/info/ops_sparse/cube_spmm_1d_kernels.list"
  uninstall_package
  [ -L "${TARGET}/cann/lib64/cube_spmm_1d_kernels" ]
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
