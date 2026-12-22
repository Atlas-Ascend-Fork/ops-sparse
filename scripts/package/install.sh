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

set -e

OPP_PLATFORM_DIR="ops_sparse"
PARAM_INVALID="0x0002"
FILE_NOT_EXIST="0x0080"

# 默认安装路径：root 用户 /usr/local/Ascend，普通用户 ~/Ascend
if [ "$(id -u)" != "0" ]; then
  DEFAULT_INSTALL_PATH="${HOME}/Ascend"
else
  DEFAULT_INSTALL_PATH="/usr/local/Ascend"
fi

# 解压目录：脚本位于 share/info/ops_sparse/install.sh，归档根目录为 ../../..
RUN_PKG_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
TARGET_INSTALL_PATH="${DEFAULT_INSTALL_PATH}"
IS_INSTALL="n"
IS_UNINSTALL="n"
IS_QUIET="n"
PKG_VERSION_DIR="cann"

exitlog() {
  echo "[OpsSparse] [$(date '+%Y-%m-%d %H:%M:%S')] [INFO]: End Time: $(date '+%Y-%m-%d %H:%M:%S')"
}

logandprint() {
  echo "[OpsSparse] [$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

# 检查安装路径合法性（禁止明显非法字符如空格、<>|&$等）
check_install_path_valid() {
  local path="$1"
  case "${path}" in
    *' '*|*'<'*|*'>'*|*'|'*|*'&'*|*'$'*|*';'*|*'`'*)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

check_install_path() {
  TARGET_INSTALL_PATH="$1"
  if [ -z "${TARGET_INSTALL_PATH}" ]; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID}; --install-path cannot be empty."
    exitlog
    exit 1
  fi
  if [[ "${TARGET_INSTALL_PATH}" == *" "* ]]; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID}; --install-path cannot contain spaces."
    exitlog
    exit 1
  fi
  if ! check_install_path_valid "${TARGET_INSTALL_PATH}"; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID}; --install-path contains invalid characters."
    exitlog
    exit 1
  fi
  # 拒绝 ~user 形式（~ 后紧跟非 / 的字符，如 ~root、~root/path）；
  # 脚本仅支持 ~ 与 ~/...，不查询 passwd 做 ~user 展开
  if [[ "${TARGET_INSTALL_PATH}" =~ ^~[^/] ]]; then
    logandprint "[ERROR]: ERR_NO:${PARAM_INVALID}; --install-path does not support '~user' form (e.g. ~root); use an absolute path or ~/... instead."
    exitlog
    exit 1
  fi
  # 展开 ~（必须在转换为绝对路径之前，否则 ~/... 会被拼成 $PWD/~/...）
  if [[ "${TARGET_INSTALL_PATH}" == ~* ]]; then
    TARGET_INSTALL_PATH="${TARGET_INSTALL_PATH/#\~/$HOME}"
  fi
  # 转换为绝对路径
  if [[ "${TARGET_INSTALL_PATH}" != /* ]]; then
    TARGET_INSTALL_PATH="$(cd "${USER_PWD:-.}" && pwd)/${TARGET_INSTALL_PATH}"
  fi
  # 若路径为软链接，解析为实际路径
  if resolved=$(readlink -f "${TARGET_INSTALL_PATH}" 2>/dev/null) && [ -n "${resolved}" ]; then
    TARGET_INSTALL_PATH="${resolved}"
  fi
}

# 解析参数（makeself 将用户参数传给脚本：./xxx.run --install --install-path=/opt/ascend）
# makeself 可能将 run 文件路径作为第一个参数传入，需跳过
get_opts() {
  # CANN makeself passes --$0 followed by --$PWD. Consume both metadata
  # arguments together when --/* follows --*.run; allow bare --pkg.run alone.
  if [[ "${1:-}" == --*.run && "$1" != --install-path=* ]]; then
    # A leading name=value can also be a user option. Only consume it if
    # the supplied working directory actually contains that archive.
    if [[ "${2:-}" == --/* && ( "${1%%/*}" != *=* || -f "${2#--}/${1#--}" ) ]]; then
      shift 2
    elif [[ "$1" != */* && "$1" != *=* ]]; then
      shift
    fi
  fi
  while [ $# -gt 0 ]; do
    # 跳过 makeself 传入的路径参数（如 --./xxx.run、--/path/to/dir、./xxx.run）
    # 注意：不能再用 *".run"* 过滤，否则 --install-path=/path/pkg.run 会被当作包路径整体跳过
    if [[ "$1" == ./* ]] || [[ "$1" == /* ]] || [[ "$1" == --./* ]] || [[ "$1" == --/* ]]; then
      shift
      continue
    fi
    case "$1" in
      --install)
        IS_INSTALL="y"
        shift
        ;;
      --uninstall)
        IS_UNINSTALL="y"
        shift
        ;;
      --install-path=*)
        check_install_path "${1#*=}"
        shift
        ;;
      --quiet)
        IS_QUIET="y"
        shift
        ;;
      --help|-h)
        show_help
        exit 0
        ;;
      -*)
        logandprint "[ERROR]: ERR_NO:${PARAM_INVALID}; Unsupported parameter: $1"
        exitlog
        exit 1
        ;;
      *)
        shift
        ;;
    esac
  done
}

show_help() {
  if [ -f "$(dirname "$0")/help.info" ]; then
    cat "$(dirname "$0")/help.info"
  else
    echo "Usage: $0 [options]"
    echo "  --install                 Install ops_sparse libraries"
    echo "  --install-path=<path>     Specify installation path (default: ${DEFAULT_INSTALL_PATH})"
    echo "  --uninstall               Uninstall ops_sparse"
    echo "  --quiet                   Quiet mode"
    echo "  --help                    Show this help"
  fi
}

# 获取目标安装目录（TARGET_INSTALL_PATH + PKG_VERSION_DIR）
get_target_version_dir() {
  echo "${TARGET_INSTALL_PATH}/${PKG_VERSION_DIR}"
}

# 临时授予目录写权限（参考 ops-nn RESET_MOD=750 方式）
# 记录被修改的目录到 DIRS_GRANTED_WRITE 数组，以便后续恢复
DIRS_GRANTED_WRITE=()

grant_write_if_needed() {
  local dir="$1"
  if [ -d "${dir}" ] && [ ! -w "${dir}" ]; then
    if chmod u+w "${dir}" 2>/dev/null; then
      DIRS_GRANTED_WRITE+=("${dir}")
    else
      logandprint "[WARNING]: Failed to grant write permission on ${dir}."
    fi
  fi
}

# 恢复之前临时授予写权限的目录
restore_permissions() {
  local i=${#DIRS_GRANTED_WRITE[@]}
  while [ $i -gt 0 ]; do
    i=$((i - 1))
    local dir="${DIRS_GRANTED_WRITE[$i]}"
    if [ -d "${dir}" ]; then
      if ! chmod u-w "${dir}" 2>/dev/null; then
        logandprint "[WARNING]: Failed to restore write permission on ${dir}."
      fi
    fi
  done
  DIRS_GRANTED_WRITE=()
}

trap 'restore_permissions' EXIT

kernel_directory_path() {
  readlink -m -- "$1"
}

kernel_directory_is_empty() {
  local entry
  [ -d "$1" ] && [ -r "$1" ] && [ -x "$1" ] || return 1
  entry=$(find "$1" -mindepth 1 -maxdepth 1 -print -quit) || return 1
  [ -z "${entry}" ]
}

handle_invalid_kernel_manifest() {
  local manifest="$1" destination="$2" reason="$3"
  local parent="${destination%/*}"
  while [ ! -e "${parent}" ] && [ ! -L "${parent}" ] && [ "${parent}" != / ]; do
    parent="${parent%/*}"
    [ -n "${parent}" ] || parent=/
  done
  if [ -d "${parent}" ] && [ -x "${parent}" ] && [ ! -L "${destination}" ] &&
      { [ ! -e "${destination}" ] || kernel_directory_is_empty "${destination}"; }; then
    # Keep existing empty directories and reject hidden or inaccessible contents.
    rm -f -- "${manifest}"
    return $?
  fi
  logandprint "[ERROR]: ${reason}: ${manifest}"
  return 1
}

validate_kernel_manifest() {
  local manifest="$1" destination="$2"
  local name recorded_directory current_directory
  if [ -L "${manifest}" ] || { [ -e "${manifest}" ] && [ ! -f "${manifest}" ]; }; then
    logandprint "[ERROR]: Invalid kernel ownership manifest: ${manifest}"
    return 1
  fi
  if [ -f "${manifest}" ]; then
    if [ -L "${destination}" ] || { [ -e "${destination}" ] && [ ! -d "${destination}" ]; }; then
      logandprint "[ERROR]: Kernel directory must be a real directory."
      return 1
    fi
    current_directory=$(kernel_directory_path "${destination}") || return 1
    {
      if ! IFS= read -r recorded_directory || [[ ! "${recorded_directory}" == directory=/* ]]; then
        handle_invalid_kernel_manifest "${manifest}" "${destination}" "Invalid kernel ownership header"
        return $?
      fi
      if [ "${recorded_directory}" != "directory=${current_directory}" ]; then
        logandprint "[ERROR]: Installed kernel directory changed since installation."
        return 1
      fi
      while IFS= read -r name; do
        if [[ ! "${name}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.o$ ]]; then
          handle_invalid_kernel_manifest "${manifest}" "${destination}" "Invalid kernel filename"
          return $?
        fi
      done
      if [ -n "${name}" ]; then
        handle_invalid_kernel_manifest "${manifest}" "${destination}" "Truncated kernel filename"
        return $?
      fi
    } < "${manifest}"
  fi
}

prepare_kernel_install() {
  local source="$1" destination="$2" manifest="$3"
  local file name
  validate_kernel_manifest "${manifest}" "${destination}"
  if [ ! -d "${source}" ]; then
    return 0
  fi
  if [ -L "${source}" ] || [ -L "${destination}" ] || { [ -e "${destination}" ] && [ ! -d "${destination}" ]; }; then
    logandprint "[ERROR]: Kernel directory must be a real directory."
    return 1
  fi
  for file in "${source}"/*.o; do
    [ -e "${file}" ] || [ -L "${file}" ] || continue
    name="${file##*/}"
    if [ ! -f "${file}" ] || [ -L "${file}" ] || [[ ! "${name}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.o$ ]]; then
      logandprint "[ERROR]: Invalid packaged kernel object: ${name}"
      return 1
    fi
    if [ -L "${destination}/${name}" ] || { [ -e "${destination}/${name}" ] && [ ! -f "${destination}/${name}" ]; }; then
      logandprint "[ERROR]: Invalid kernel destination: ${name}"
      return 1
    fi
    if [ -f "${destination}/${name}" ] && ! grep -Fxq -- "${name}" "${manifest}" 2>/dev/null; then
      if ! cmp -s -- "${file}" "${destination}/${name}"; then
        logandprint "[ERROR]: Refusing to overwrite an unowned kernel object: ${name}"
        return 1
      fi
    fi
  done
}

create_kernel_manifest() (
  local manifest="$1" directory="$2" temporary_manifest
  temporary_manifest=$(mktemp "${manifest}.XXXXXX") || return 1
  trap 'rm -f -- "${temporary_manifest}"' EXIT
  printf 'directory=%s\n' "${directory}" > "${temporary_manifest}" || return 1
  chmod -- =rw "${temporary_manifest}" || return 1
  mv -fT -- "${temporary_manifest}" "${manifest}"
)

install_kernel_objects() {
  local source="$1" destination="$2" manifest="$3"
  local file name current_directory
  [ -d "${source}" ] || return 0
  mkdir -p "${destination}"
  grant_write_if_needed "${destination}"
  current_directory=$(kernel_directory_path "${destination}") || return 1
  for file in "${source}"/*.o; do
    [ -f "${file}" ] || continue
    name="${file##*/}"
    if [ -f "${destination}/${name}" ] && ! grep -Fxq -- "${name}" "${manifest}" 2>/dev/null; then
      continue
    fi
    # Record ownership before copying so a failed install can still be uninstalled.
    if [ ! -f "${manifest}" ]; then
      create_kernel_manifest "${manifest}" "${current_directory}" || return 1
    fi
    if ! grep -Fxq -- "${name}" "${manifest}" 2>/dev/null; then
      printf '%s\n' "${name}" >> "${manifest}"
    fi
    cp -f -- "${file}" "${destination}/${name}"
  done
}

uninstall_kernel_objects() {
  local destination="$1" manifest="$2"
  local name
  validate_kernel_manifest "${manifest}" "${destination}"
  [ -f "${manifest}" ] || return 0
  if [ -L "${destination}" ] || { [ -e "${destination}" ] && [ ! -d "${destination}" ]; }; then
    logandprint "[ERROR]: Kernel directory must be a real directory."
    return 1
  fi
  grant_write_if_needed "${destination}"
  {
    IFS= read -r name
    while IFS= read -r name || [ -n "${name}" ]; do
      rm -f -- "${destination}/${name}"
    done
  } < "${manifest}"
  rm -f -- "${manifest}"
  rmdir -- "${destination}" 2>/dev/null || true
}

validate_install_destinations() {
  local destination="$1" source
  shift
  for source in "$@"; do
    [ -f "${source}" ] || continue
    if [ -d "${destination}/${source##*/}" ]; then
      logandprint "[ERROR]: File destination is a directory: ${destination}/${source##*/}"
      return 1
    fi
  done
}

do_install() {
  local target_dir
  target_dir=$(get_target_version_dir)
  local target_lib64="${target_dir}/lib64"
  local target_include="${target_dir}/include"
  local target_share="${target_dir}/share"
  local target_share_info="${target_dir}/share/info"
  local target_info="${target_dir}/share/info/${OPP_PLATFORM_DIR}"

  local src_lib64="${RUN_PKG_ROOT}/lib64"
  local src_include="${RUN_PKG_ROOT}/include"
  local src_info="${RUN_PKG_ROOT}/share/info/${OPP_PLATFORM_DIR}"

  local required_file
  for required_file in "${src_lib64}/libops_sparse.so" "${src_include}/cann_ops_sparse.h" "${src_include}/cann_ops_sparseLt.h"; do
    if [ ! -f "${required_file}" ]; then
      logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; Run package is missing ${required_file}."
      return 1
    fi
  done

  if [ "${IS_QUIET}" != "y" ]; then
    logandprint "[INFO]: Installing ops_sparse to ${target_dir}"
    logandprint "[INFO]: Continue? [y/n]"
    if ! read -r yn; then
      logandprint "[ERROR]: Failed to read confirmation; use --quiet for non-interactive installation."
      exit 1
    fi
    if [ "${yn}" != "y" ] && [ "${yn}" != "Y" ]; then
      logandprint "[INFO]: Installation cancelled."
      exit 0
    fi
  fi

  # lib64/include 可能是软链接（如 cann-9.0.0/lib64 -> x86_64-linux/lib64），
  # 需要解析到实际目录来检查权限
  local real_lib64="${target_lib64}"
  local real_include="${target_include}"
  if [ -L "${target_lib64}" ]; then
    real_lib64="$(readlink -f "${target_lib64}")"
  fi
  if [ -L "${target_include}" ]; then
    real_include="$(readlink -f "${target_include}")"
  fi

  # 临时授予写权限（参考 ops-nn 的 reset_mod_dirs 机制）
  grant_write_if_needed "${target_dir}"
  grant_write_if_needed "${real_lib64}"
  grant_write_if_needed "${real_include}"
  grant_write_if_needed "${target_share}"
  grant_write_if_needed "${target_share_info}"
  grant_write_if_needed "${target_info}"

  mkdir -p "${target_lib64}" "${target_include}" "${target_info}"

  # Validate device objects before updating any of the installed libraries.
  prepare_kernel_install "${src_lib64}/cube_spmm_1d_kernels" \
    "${real_lib64}/cube_spmm_1d_kernels" "${target_info}/cube_spmm_1d_kernels.list"

  # Detect file-to-directory collisions before replacing installed binaries.
  if ! validate_install_destinations "${real_lib64}" "${src_lib64}"/*.so ||
     ! validate_install_destinations "${real_include}" "${src_include}"/*.h ||
     ! validate_install_destinations "${target_info}" "${src_info}"/*; then
    restore_permissions
    return 1
  fi

  # 复制已验证的主库以及可选的动态库
  so_count=0
  for f in "${src_lib64}"/*.so; do
    if [ -f "$f" ]; then
      cp -f "$f" "${real_lib64}/"
      so_count=$((so_count + 1))
    fi
  done

  # 复制头文件
  for f in "${src_include}"/*.h; do
    [ -f "$f" ] && cp -f "$f" "${real_include}/"
  done

  # 复制 version.info 等
  if [ -d "${src_info}" ]; then
    if ! cp -rf -- "${src_info}"/* "${target_info}/"; then
      restore_permissions
      logandprint "[ERROR]: Failed to install package metadata in ${target_info}."
      return 1
    fi
  fi

  install_kernel_objects "${src_lib64}/cube_spmm_1d_kernels" \
    "${real_lib64}/cube_spmm_1d_kernels" "${target_info}/cube_spmm_1d_kernels.list"

  # 恢复被临时修改的目录权限
  restore_permissions

  logandprint "[INFO]: ops_sparse installed successfully to ${target_dir}"
  logandprint "[INFO]: Libraries: ${target_lib64}/ (${so_count} .so files)"
  logandprint "[INFO]: Headers:   ${target_include}/"
}

do_uninstall() {
  local target_dir
  target_dir=$(get_target_version_dir)
  local target_lib64="${target_dir}/lib64"
  local target_include="${target_dir}/include"
  local target_info="${target_dir}/share/info/${OPP_PLATFORM_DIR}"

  if [ ! -d "${target_dir}" ]; then
    logandprint "[INFO]: No installation found at ${target_dir}"
    exit 0
  fi

  if [ "${IS_QUIET}" != "y" ]; then
    logandprint "[INFO]: Uninstall ops_sparse from ${target_dir}? [y/n]"
    if ! read -r yn; then
      logandprint "[ERROR]: Failed to read confirmation; use --quiet for non-interactive uninstallation."
      exit 1
    fi
    if [ "${yn}" != "y" ] && [ "${yn}" != "Y" ]; then
      logandprint "[INFO]: Uninstall cancelled."
      exit 0
    fi
  fi

  local real_lib64="${target_lib64}"
  local real_include="${target_include}"
  if [ -L "${target_lib64}" ]; then
    real_lib64="$(readlink -f "${target_lib64}")"
  fi
  if [ -L "${target_include}" ]; then
    real_include="$(readlink -f "${target_include}")"
  fi

  # 临时授予写权限以便删除文件
  grant_write_if_needed "${real_lib64}"
  grant_write_if_needed "${real_include}"
  grant_write_if_needed "${target_dir}/share/info"
  grant_write_if_needed "${target_info}"

  uninstall_kernel_objects "${real_lib64}/cube_spmm_1d_kernels" \
    "${target_info}/cube_spmm_1d_kernels.list"

  if [ -d "${real_lib64}" ] && ! rm -f -- "${real_lib64}"/libops_sparse*.so; then
    logandprint "[ERROR]: Failed to remove ops_sparse libraries from ${real_lib64}."
    return 1
  fi
  if [ -d "${real_include}" ] && ! rm -f -- "${real_include}"/cann_ops_sparse*.h; then
    logandprint "[ERROR]: Failed to remove ops_sparse headers from ${real_include}."
    return 1
  fi
  if [ -d "${target_info}" ]; then
    rm -rf "${target_info}"
  fi

  restore_permissions

  logandprint "[INFO]: ops_sparse uninstalled from ${target_dir}"
}

main() {
  logandprint "[INFO]: Start ops_sparse run package."
  get_opts "$@"

  if [ "${IS_INSTALL}" = "y" ] && [ "${IS_UNINSTALL}" = "y" ]; then
    logandprint "[ERROR]: Cannot use --install and --uninstall together."
    exit 1
  fi
  if [ "${IS_INSTALL}" != "y" ] && [ "${IS_UNINSTALL}" != "y" ]; then
    show_help
    exit 0
  fi

  if [ "${IS_INSTALL}" = "y" ]; then
    do_install
  else
    do_uninstall
  fi
  exitlog
}

main "$@"
