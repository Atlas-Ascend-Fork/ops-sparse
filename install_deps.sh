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

PIGZ_SKIPPED=false

set -euo pipefail

run_command() {
    local cmd="$*"
    echo "Executing command: $cmd"

    local output=""
    local exit_code=0
    output=$("$@" 2>&1) || exit_code=$?
    if [ "$exit_code" -ne 0 ]; then
         echo -e "\nCommand execution failed!"
         echo -e "\nFailed command: $cmd"
         echo -e "\nError output: $output"
         echo -e "\nExit code: $exit_code"
         exit $exit_code
    fi
}

# source 必须在当前 shell 执行；run_command 用命令替换捕获输出，会在子 shell 中 source，
# 激活脚本设置的 PATH 等环境变量随即丢失（RHEL7 的 rh-python38 enable 与 macOS 的
# python@3.10 PATH 都依赖该行为）。
source_environment() {
    local script="$1"
    echo "Executing command: source $script"
    if [[ ! -f "$script" ]]; then
        echo "Error: activation script not found: $script" >&2
        return 1
    fi
    # 激活脚本可能引用未定义变量，source 期间临时关闭 nounset（与 pre_smoke.sh 的
    # CANN 环境脚本处理一致），source 后恢复。
    set +u
    local exit_code=0
    # shellcheck disable=SC1090
    source "$script" || exit_code=$?
    set -u
    if [ "$exit_code" -ne 0 ]; then
        echo -e "\nCommand execution failed!"
        echo -e "\nFailed command: source $script"
        echo -e "\nExit code: $exit_code"
        exit $exit_code
    fi
}

version_ge() {
    # Version comparison, format: xx.xx.xx
    local curr_arr=() req_arr=() i curr req
    local current="${1%%[!0-9.]*}" required="${2%%[!0-9.]*}"
    IFS='.' read -r -a curr_arr <<< "$current"
    IFS='.' read -r -a req_arr <<< "$required"

    for ((i=0; i<${#req_arr[@]}; i++)); do
        curr=${curr_arr[i]:-0}
        req=${req_arr[i]:-0}
        if (( 10#$curr > 10#$req )); then
            return 0
        elif (( 10#$curr < 10#$req )); then
            return 1
        fi
    done
    return 0
}

compiler_version() {
    local macros version
    macros=$("$1" -dM -E -x "${2:-c}" - </dev/null 2>/dev/null) || return 1
    # Clang defines GNU compatibility macros and also implements -dumpversion.
    [[ "$macros" == *'#define __GNUC__ '* && "$macros" != *'#define __clang__ '* ]] || return 1
    version=$("$1" -dumpfullversion -dumpversion 2>/dev/null) || version=""
    if [[ ! "$version" =~ ^[0-9]+(\.[0-9]+)*([-+~][^[:space:]]*)?$ ]]; then
        version=$("$1" -dumpversion 2>/dev/null) || return 1
    fi
    [[ "$version" =~ ^[0-9]+(\.[0-9]+)*([-+~][^[:space:]]*)?$ ]] || return 1
    printf '%s\n' "$version"
}

compiler_command() {
    if [[ "${OS:-}" == macos || "${OSTYPE:-}" == darwin* ]]; then
        if [[ "$1" == gcc ]]; then
            printf '%s\n' "${CC:-gcc}"
        else
            printf '%s\n' "${CXX:-g++}"
        fi
    else
        printf '%s\n' "$1"
    fi
}

gcc_pair_version() {
    local gcc_cmd="${1:-$(compiler_command gcc)}" gpp_cmd="${2:-$(compiler_command g++)}" gcc_ver gpp_ver
    command -v "$gcc_cmd" &>/dev/null && command -v "$gpp_cmd" &>/dev/null || return 1
    gcc_ver=$(compiler_version "$gcc_cmd") || return 1
    gpp_ver=$(compiler_version "$gpp_cmd" c++) || return 1
    if version_ge "$gcc_ver" "$gpp_ver"; then
        printf '%s\n' "$gpp_ver"
    else
        printf '%s\n' "$gcc_ver"
    fi
}

use_brew_compiler_pair() {
    local prefix="$1" major="$2" required="$3" version
    version=$(gcc_pair_version "$prefix/bin/gcc-$major" "$prefix/bin/g++-$major") || return 1
    version_ge "$version" "$required" || return 1
    export CC="$prefix/bin/gcc-$major" CXX="$prefix/bin/g++-$major"
    printf 'export CC=%q\nexport CXX=%q\n' "$CC" "$CXX" >> ~/.zshrc
}

debian_gcc_pkg_available() {
    local ver="$1"
    apt-cache show "gcc-${ver}" &>/dev/null || return 1
    local candidate
    candidate=$(apt-cache policy "gcc-${ver}" 2>/dev/null | awk '/Candidate:/ {print $2}')
    [[ -n "$candidate" && "$candidate" != "(none)" ]]
}

debian_gcc_max_alternative_priority() {
    local max_pri=0
    local query_out
    if ! query_out=$(update-alternatives --query gcc 2>/dev/null); then
        echo 0
        return 0
    fi
    max_pri=$(echo "$query_out" | awk '
        /[Pp]riority:/ {
            line = $0
            sub(/.*[Pp]riority:[[:space:]]*/, "", line)
            if ((line + 0) > m) m = line + 0
        }
        END { print m + 0 }
    ')
    echo "${max_pri:-0}"
}

debian_set_gcc_alternative() {
    local ver="$1"
    local gcc_path="/usr/bin/gcc-${ver}"
    local gpp_path="/usr/bin/g++-${ver}"
    local max_pri new_pri

    max_pri=$(debian_gcc_max_alternative_priority)
    new_pri=$((max_pri + 1))
    echo "Registering ${gcc_path} with priority ${new_pri} (current max: ${max_pri})"

    run_command sudo update-alternatives --install /usr/bin/gcc gcc "$gcc_path" "$new_pri" \
        --slave /usr/bin/g++ g++ "$gpp_path"
    run_command sudo update-alternatives --set gcc "$gcc_path"
}

install_gcc_debian() {
    local req_ver="$1"
    run_command sudo $PKG_MANAGER update
    run_command sudo $PKG_MANAGER install -y gcc g++ build-essential

    local curr_ver
    if curr_ver=$(gcc_pair_version); then
        if version_ge "$curr_ver" "$req_ver"; then
            echo "GCC installed via gcc/g++ packages ($curr_ver)"
            return 0
        fi
    fi

    echo "Trying versioned GCC packages (gcc >= ${req_ver})..."
    local ver gcc_path gpp_path installed_ver
    for ver in 14 13 12 11 10 9 8 7; do
        if ! debian_gcc_pkg_available "$ver"; then
            continue
        fi
        run_command sudo $PKG_MANAGER install -y "gcc-${ver}" "g++-${ver}"
        gcc_path="/usr/bin/gcc-${ver}"
        gpp_path="/usr/bin/g++-${ver}"
        if ! installed_ver=$(gcc_pair_version "$gcc_path" "$gpp_path"); then
            continue
        fi
        if ! version_ge "$installed_ver" "$req_ver"; then
            echo "gcc-${ver} is ${installed_ver} (< ${req_ver}), trying next..."
            continue
        fi
        debian_set_gcc_alternative "$ver"
        echo "GCC set to ${installed_ver} via ${gcc_path}"
        return 0
    done

    echo "No GCC package found that meets version >= ${req_ver}. Please install manually."
    exit 1
}

detect_os() {
    # OS detection, supports debian (uses apt), rhel (uses dnf or yum), macos
    if [[ "$(uname -s)" == "Linux" ]]; then
        if [[ -f /etc/debian_version ]]; then
            OS="debian"
            PKG_MANAGER="apt"
        elif [[ -f /etc/redhat-release ]]; then
            OS="rhel"
            if command -v dnf &> /dev/null; then
                PKG_MANAGER="dnf"
            else
                PKG_MANAGER="yum"
            fi
        elif grep -qE '^NAME="openEuler"$|^NAME="EulerOS"$' /etc/os-release 2>/dev/null; then
            OS="euler"
            PKG_MANAGER="dnf"
        else
            echo "Unsupported Linux distribution, please install manually"
            exit 1
        fi
    elif [[ "$(uname -s)" == "Darwin" ]]; then
        OS="macos"
        if ! command -v brew &> /dev/null; then
            echo "Please install Homebrew first"
            exit 1
        fi
        PKG_MANAGER="brew"
    else
        echo "Unsupported OS type, please install manually"
        exit 1
    fi
}

install_packages() {
    case "$OS" in
        macos) run_command brew install "$@" ;;
        debian|rhel|euler) run_command sudo $PKG_MANAGER install -y "$@" ;;
    esac
}

install_command() {
    local name="$1" refresh="${2:-false}"
    echo -e "\n==== Checking $name ===="
    if command -v "$name" &>/dev/null; then
        echo "$name has been installed"
        return
    fi
    echo "Installing $name..."
    if [[ "$OS" == debian && "$refresh" == true ]]; then
        run_command sudo $PKG_MANAGER update
    fi
    install_packages "$name"
    if command -v "$name" &>/dev/null; then
        echo "$name installed successfully"
    else
        echo "$name installation failed"
        exit 1
    fi
}

install_gawk() {
    install_command gawk true
}

dependency_version() {
    case "$1" in
        Python) python3 --version 2>&1 | awk '{print $2}' ;;
        CMake) cmake --version | awk '/^cmake/ {print $3}' ;;
        pigz) pigz --version 2>&1 | awk '{print $2}' ;;
        GCC) compiler_version "$2" c ;;
        G++) compiler_version "$2" c++ ;;
    esac
}

verify_installed_version() {
    local name="$1" command="$2" required="$3" current
    if ! command -v "$command" &>/dev/null; then
        echo "$name installation failed"
        exit 1
    fi
    current=$(dependency_version "$name")
    if ! version_ge "$current" "$required"; then
        echo "$name version still doesn't meet requirements, please install manually"
        exit 1
    fi
    echo "$name installed successfully ($current)"
}

install_python() {
    # Python version >= 3.7.0
    echo -e "\n==== Checking Python ===="
    local req_ver="3.7.0"
    local curr_ver=""

    if command -v python3 &> /dev/null; then
        curr_ver=$(dependency_version Python)
        echo "Current Python version: $curr_ver"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "Python version meets requirements"
            return
        fi
    fi
    echo "Installing Python..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-dev
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y centos-release-scl
                run_command sudo $PKG_MANAGER install -y rh-python38 rh-python38-python-devel
                source_environment /opt/rh/rh-python38/enable
                echo "Need to execute 'source /opt/rh/rh-python38/enable' to activate python3.8"
            else
                run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-devel
            fi
            ;;
        macos)
            run_command brew install python@3.10
            # Do not source ~/.zshrc from this bash script: zsh-only syntax would
            # fail and abort the installer. Export PATH for this process and make
            # the shell profile entry idempotent instead.
            export PATH="/usr/local/opt/python@3.10/bin:$PATH"
            local zshrc_line
            zshrc_line='export PATH="/usr/local/opt/python@3.10/bin:$PATH"'
            if ! grep -Fqx "$zshrc_line" ~/.zshrc 2>/dev/null; then
                echo "$zshrc_line" >> ~/.zshrc
            fi
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y python3 python3-pip python3-devel
            ;;
    esac

    verify_installed_version Python python3 "$req_ver"
}

rhel_gcc_pkg_available() {
    local pkg="$1"
    if command -v repoquery &> /dev/null; then
        repoquery -q "$pkg" 2>/dev/null | grep -q "$pkg"
    elif command -v dnf &> /dev/null; then
        dnf list available "$pkg" 2>/dev/null | grep -q "$pkg"
    elif command -v yum &> /dev/null; then
        yum list available "$pkg" 2>/dev/null | grep -q "$pkg"
    else
        return 1
    fi
}

install_gcc() {
    # GCC version >= 7.3.0
    echo -e "\n==== Checking GCC ===="
    local req_ver="7.3.0"
    local curr_ver=""

    curr_ver=$(gcc_pair_version) || curr_ver="0.0.0"
    echo "Current GCC/G++ minimum version: $curr_ver"
    if version_ge "$curr_ver" "$req_ver"; then
        echo "GCC version meets requirements ($curr_ver)"
        return
    fi

    echo "Installing GCC..."
    case "$OS" in
        debian)
            install_gcc_debian "$req_ver"
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                sudo $PKG_MANAGER install -y centos-release-scl 2>/dev/null || true
                local _dt_ver _dt_ok=0
                for _dt_ver in 9 10 11; do
                    local _pkg_gcc="devtoolset-${_dt_ver}-gcc"
                    local _pkg_gpp="devtoolset-${_dt_ver}-gcc-c++"
                    if ! rhel_gcc_pkg_available "$_pkg_gcc"; then
                        continue
                    fi
                    run_command sudo $PKG_MANAGER install -y "$_pkg_gcc" "$_pkg_gpp"
                    source /opt/rh/devtoolset-${_dt_ver}/enable 2>/dev/null || true
                    echo "Need to execute 'source /opt/rh/devtoolset-${_dt_ver}/enable' to activate GCC${_dt_ver}"
                    _dt_ok=1
                    break
                done
                if [[ "$_dt_ok" == "0" ]]; then
                    echo "No devtoolset available, falling back to system gcc"
                    run_command sudo $PKG_MANAGER install -y gcc gcc-c++
                fi
            else
                run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            fi
            ;;
        macos)
            if ! xcode-select -p &> /dev/null; then
                xcode-select --install 2>/dev/null || true
            fi
            local _brew_ver _brew_prefix _brew_driver _brew_ok=0
            for _brew_ver in 11 12 13; do
                if ! brew list "gcc@${_brew_ver}" &>/dev/null && brew info "gcc@${_brew_ver}" &>/dev/null; then
                    run_command brew install "gcc@${_brew_ver}"
                fi
                _brew_prefix=$(brew --prefix "gcc@${_brew_ver}" 2>/dev/null) || continue
                use_brew_compiler_pair "$_brew_prefix" "$_brew_ver" "$req_ver" || continue
                _brew_ok=1
                break
            done
            if [[ "$_brew_ok" == "0" ]]; then
                echo "Warning: could not install gcc@11/12/13 via brew, trying default gcc"
                brew list gcc &>/dev/null || brew install gcc 2>/dev/null || true
                if _brew_prefix=$(brew --prefix gcc 2>/dev/null); then
                    for _brew_driver in "$_brew_prefix"/bin/gcc-*; do
                        _brew_ver=${_brew_driver##*/gcc-}
                        [[ "$_brew_ver" =~ ^[0-9]+$ ]] || continue
                        use_brew_compiler_pair "$_brew_prefix" "$_brew_ver" "$req_ver" && break
                    done
                fi
            fi
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            ;;
    esac

    if curr_ver=$(gcc_pair_version); then
        if version_ge "$curr_ver" "$req_ver"; then
            echo "GCC installed successfully ($curr_ver)"
        else
            echo "Warning: GCC/G++ version ${curr_ver} < ${req_ver}, may affect compilation. Please install manually."
        fi
    else
        echo "Warning: GCC/G++ not found after installation attempts, may affect compilation. Please install manually."
    fi
}

install_cmake() {
    # CMake version >= 3.16.0
    echo -e "\n==== Checking CMake ===="
    local req_ver="3.16.0"
    local curr_ver=""

    if command -v cmake &> /dev/null; then
        curr_ver=$(dependency_version CMake)
        echo "Current CMake version: $curr_ver"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "CMake meets requirements"
            return
        fi
    fi

    echo "Installing CMake..."
    case "$OS" in
        debian)
            if grep -q "Ubuntu 18.04" /etc/os-release; then
                echo "Ubuntu 18.04: install CMake >= ${req_ver} from a trusted source and make it available on PATH, then rerun this script." >&2
                return 1
            fi
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y cmake make
            ;;
        rhel)
            if grep -q "release 7" /etc/redhat-release; then
                run_command sudo $PKG_MANAGER install -y epel-release
                run_command sudo $PKG_MANAGER install -y cmake3 make
                run_command sudo ln -s /usr/bin/cmake3 /usr/bin/cmake
            else
                run_command sudo $PKG_MANAGER install -y cmake make
            fi
            ;;
        macos)
            run_command brew install cmake
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y cmake make
            ;;
    esac

    verify_installed_version CMake cmake "$req_ver"
}

install_pigz() {
    # pigz version >= 2.4
    echo -e "\n==== Checking pigz ===="
    local req_ver="2.4"
    local curr_ver=""

    if command -v pigz &> /dev/null && curr_ver=$(dependency_version pigz); then
        echo "Current pigz version: $curr_ver"
        if version_ge "$curr_ver" "$req_ver"; then
            echo "pigz meets requirements"
            return
        fi
    fi

    # EOF in non-interactive runs skips this optional dependency.
    read -p "Install pigz? [Y/n] " -n 1 -r || REPLY="n"
    echo
    if [[ -n "$REPLY" && ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping pigz installation"
        PIGZ_SKIPPED=true
        return
    fi

    echo "Installing pigz..."
    if ! (install_packages pigz); then
        echo "Warning: pigz installation failed; continuing without it"
        PIGZ_SKIPPED=true
        return 0
    fi

    if command -v pigz &> /dev/null && curr_ver=$(dependency_version pigz) &&
        version_ge "$curr_ver" "$req_ver"; then
        echo "pigz installed successfully ($curr_ver)"
    else
        PIGZ_SKIPPED=true
        echo "No usable pigz >= $req_ver after installation; continuing without it"
    fi
}

install_dos2unix() {
    install_command dos2unix
}

install_patch() {
    install_command patch
}

is_eigen_installed() {
    local candidates=("/usr/include/eigen3" "/usr/local/include/eigen3"
        "/opt/homebrew/include/eigen3" "$HOME/.local/include/eigen3")
    if [[ -n "${EIGEN3_INCLUDE_DIR:-}" ]]; then
        candidates+=("${EIGEN3_INCLUDE_DIR}")
    fi
    local dir macros version
    for dir in "${candidates[@]}"; do
        macros="${dir}/Eigen/src/Core/util/Macros.h"
        if [[ ! -f "${dir}/Eigen/Eigen" || ! -f "${macros}" ]]; then
            continue
        fi
        version=$(awk '
            $1 == "#define" && $2 == "EIGEN_WORLD_VERSION" { w = $3 }
            $1 == "#define" && $2 == "EIGEN_MAJOR_VERSION" { ma = $3 }
            $1 == "#define" && $2 == "EIGEN_MINOR_VERSION" { mi = $3 }
            END { if (w != "" && ma != "" && mi != "") print w "." ma "." mi }
        ' "${macros}")
        if [[ -n "${version}" ]] && version_ge "${version}" "3.3"; then
            return 0
        fi
    done
    return 1
}

install_eigen() {
    echo -e "\n==== Checking Eigen3 ===="
    if is_eigen_installed; then
        echo "Eigen3 has been installed"
        return
    fi
    echo "Installing Eigen3..."
    case "$OS" in
        debian) sudo $PKG_MANAGER install -y libeigen3-dev || true ;;
        rhel|euler) sudo $PKG_MANAGER install -y eigen3-devel || true ;;
        macos) brew install eigen || true ;;
    esac
    if is_eigen_installed; then
        echo "Eigen3 installed successfully"
    else
        EIGEN_MISSING=true
        echo "Warning: Eigen3 >= 3.3 was not installed automatically; tests such as spmv_op and cube_spmm_1d require Eigen3."
        echo "  Install it manually (e.g. 'sudo apt-get install -y libeigen3-dev' or 'sudo yum install -y eigen3-devel'),"
        echo "  or set EIGEN3_INCLUDE_DIR / preload \${CANN_3RD_LIB_PATH}/eigen-3.4.0.tar.gz."
    fi
}

check_dependencies_silent() {
    local args=("$@")
    local check_pkgz="false"
    local check_dos2unix="false"

    for arg in "${args[@]}"; do
        case "$arg" in
            --pkg)
                check_pkgz="true"
                check_dos2unix="true"
                ;;
            --opkernel)
                check_dos2unix="true"
                ;;
        esac
    done

    local missing_deps=()
    declare -A req_versions
    req_versions["gawk"]=""
    req_versions["Python"]="3.7.0"
    req_versions["GCC"]="7.3.0"
    req_versions["G++"]="7.3.0"
    req_versions["CMake"]="3.16.0"
    req_versions["pigz"]="2.4"
    req_versions["dos2unix"]=""

    check_deps() {
        local name="$1"
        local cmd="$2"
        local req_ver="$3"

        if ! command -v "$cmd" &> /dev/null; then
            missing_deps+=("$name")
            return
        fi

        if [[ -n "$req_ver" ]]; then
            local curr_ver=""
            curr_ver=$(dependency_version "$name" "$cmd") || curr_ver=""
        
            if [[ -z "$curr_ver" ]] || ! version_ge "$curr_ver" "$req_ver"; then
                missing_deps+=("$name")
            fi
        fi
    }

    check_deps "gawk" "gawk" "${req_versions["gawk"]}"
    check_deps "Python" "python3" "${req_versions["Python"]}"
    check_deps "GCC" "$(compiler_command gcc)" "${req_versions["GCC"]}"
    check_deps "G++" "$(compiler_command g++)" "${req_versions["G++"]}"
    check_deps "CMake" "cmake" "${req_versions["CMake"]}"
    if [[ "$check_dos2unix" == "true" ]]; then
        check_deps "dos2unix" "dos2unix" "${req_versions["dos2unix"]}"
    fi
    if [[ "$check_pkgz" == "true" ]]; then
        check_deps "pigz" "pigz" "${req_versions["pigz"]}"
    fi

    if [[ ${#missing_deps[@]} -eq 0 ]]; then
        return 0
    else
        echo -e "\n Missing dependencies:"
        for dep in "${missing_deps[@]}"; do
            local req_ver="${req_versions[$dep]}"
            if [[ -n "$req_ver" ]]; then
                echo " - $dep (required: >= $req_ver)"
            else
                echo " - $dep"
            fi
        done
        echo -e "\n Please run:"
        echo -e "\n    bash install_deps.sh\n"
        echo -e "    to install all missing dependencies."
        echo -e "    After installation, re-run this script.\n"
        return 1
    fi
}

main() {
    echo "===================================================="
    echo "Starting project dependency installation"
    echo "===================================================="

    detect_os
    install_gawk
    install_python
    install_gcc
    install_cmake
    install_pigz
    install_dos2unix
    install_patch
    install_eigen

    echo -e "===================================================="
    if [[ "${EIGEN_MISSING:-false}" == "true" ]]; then
        echo "Warning: Eigen3 is missing; Eigen-required tests (spmv_op, cube_spmm_1d) cannot be built."
    fi
    if [[ "${PIGZ_SKIPPED:-false}" == "true" ]]; then
        local install_hint
        case "$OS" in
            macos)
                install_hint="brew install pigz"
                ;;
            *)
                install_hint="sudo $PKG_MANAGER install pigz"
                ;;
        esac
        echo "All mandatory dependencies installed successfully! (pigz skipped, run '$install_hint' to install manually)"
    elif [[ "${EIGEN_MISSING:-false}" == "true" ]]; then
        echo "Dependencies installed with warnings: Eigen3 is missing (see the hint above)."
    else
        echo "All dependencies installed successfully!"
    fi
    echo "===================================================="
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
