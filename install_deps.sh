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
    IFS='.' read -r -a curr_arr <<< "$1"
    IFS='.' read -r -a req_arr <<< "$2"

    for ((i=0; i<${#req_arr[@]}; i++)); do
        curr=${curr_arr[i]:-0}
        req=${req_arr[i]}
        if (( curr > req )); then
            return 0
        elif (( curr < req )); then
            return 1
        fi
    done
    return 0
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

    if command -v gcc &> /dev/null; then
        local curr_ver
        curr_ver=$(gcc --version | awk '/^gcc/ {print $NF}')
        if version_ge "$curr_ver" "$req_ver"; then
            echo "GCC installed via gcc/g++ packages ($curr_ver)"
            return 0
        fi
    fi

    echo "Trying versioned GCC packages (gcc >= ${req_ver})..."
    local ver gcc_path installed_ver
    for ver in 14 13 12 11 10 9 8 7; do
        if ! debian_gcc_pkg_available "$ver"; then
            continue
        fi
        run_command sudo $PKG_MANAGER install -y "gcc-${ver}" "g++-${ver}"
        gcc_path="/usr/bin/gcc-${ver}"
        if [[ ! -x "$gcc_path" ]]; then
            continue
        fi
        installed_ver=$("$gcc_path" --version | awk '/^gcc/ {print $NF}')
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

install_gawk() {
    echo -e "\n==== Checking gawk ===="

    if command -v gawk &> /dev/null; then
        echo "gawk has been installed"
        return
    fi

    echo "Installing gawk..."
    case "$OS" in
        debian)
            run_command sudo $PKG_MANAGER update
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        rhel|euler)
            run_command sudo $PKG_MANAGER install -y gawk
            ;;
        macos)
            run_command brew install gawk
            ;;
    esac

    if command -v gawk &> /dev/null; then
        echo "gawk installed successfully"
    else
        echo "gawk installation failed"
        exit 1
    fi
}

install_python() {
    # Python version >= 3.7.0
    echo -e "\n==== Checking Python ===="
    local req_ver="3.7.0"
    local curr_ver=""

    if command -v python3 &> /dev/null; then
        curr_ver=$(python3 --version 2>&1 | awk '{print $2}')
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

    if command -v python3 &> /dev/null; then
        curr_ver=$(python3 --version 2>&1 | awk '{print $2}')
        if version_ge "$curr_ver" "$req_ver"; then
            echo "Python installed successfully ($curr_ver)"
        else
            echo "Python version still doesn't meet requirements, please install manually"
            exit 1
        fi
    else
        echo "Python installation failed"
        exit 1
    fi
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

    if command -v gcc &> /dev/null; then
        curr_ver=$(gcc --version | awk '/^gcc/ {print $NF}')
    elif command -v g++ &> /dev/null; then
        curr_ver=$(g++ --version | awk '/^g\+\+/ {print $NF}')
    else
        curr_ver="0.0.0"
    fi
    echo "Current GCC version: $curr_ver"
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
            local _brew_ver _brew_ok=0
            for _brew_ver in 11 12 13; do
                if brew list "gcc@${_brew_ver}" &>/dev/null; then
                    _brew_ok=1
                elif brew info "gcc@${_brew_ver}" &>/dev/null; then
                    run_command brew install "gcc@${_brew_ver}"
                    _brew_ok=1
                fi
                if [[ "$_brew_ok" == "1" ]]; then
                    echo "export CC=/usr/local/bin/gcc-${_brew_ver}" >> ~/.zshrc
                    echo "export CXX=/usr/local/bin/g++-${_brew_ver}" >> ~/.zshrc
                    source ~/.zshrc 2>/dev/null || true
                    break
                fi
            done
            if [[ "$_brew_ok" == "0" ]]; then
                echo "Warning: could not install gcc@11/12/13 via brew, trying default gcc"
                brew install gcc 2>/dev/null || true
            fi
            ;;
        euler)
            run_command sudo $PKG_MANAGER install -y gcc gcc-c++
            ;;
    esac

    if command -v gcc &> /dev/null; then
        curr_ver=$(gcc --version | awk '/^gcc/ {print $NF}')
        if version_ge "$curr_ver" "$req_ver"; then
            echo "GCC installed successfully ($curr_ver)"
        else
            echo "Warning: GCC version ${curr_ver} < ${req_ver}, may affect compilation. Please install manually."
        fi
    else
        echo "Warning: GCC not found after installation attempts, may affect compilation. Please install manually."
    fi
}

install_cmake() {
    # CMake version >= 3.16.0
    echo -e "\n==== Checking CMake ===="
    local req_ver="3.16.0"
    local curr_ver=""

    if command -v cmake &> /dev/null; then
        curr_ver=$(cmake --version | awk '/^cmake/ {print $3}')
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

    if command -v cmake &> /dev/null; then
        curr_ver=$(cmake --version | awk '/^cmake/ {print $3}')
        if version_ge "$curr_ver" "$req_ver"; then
            echo "CMake installed successfully ($curr_ver)"
        else
            echo "CMake version still doesn't meet requirements, please install manually"
            exit 1
        fi
    else
        echo "CMake installation failed"
        exit 1
    fi
}

install_pigz() {
    # pigz version >= 2.4
    echo -e "\n==== Checking pigz ===="
    local req_ver="2.4"
    local curr_ver=""

    if command -v pigz &> /dev/null; then
        curr_ver=$(pigz --version 2>&1 | awk '{print $2}')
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
    case "$OS" in
        debian|rhel|euler)
            run_command sudo $PKG_MANAGER install -y pigz
            ;;
        macos)
            run_command brew install pigz
            ;;
    esac

    if command -v pigz &> /dev/null; then
        curr_ver=$(pigz --version 2>&1 | awk '{print $2}')
        echo "pigz installed successfully ($curr_ver)"
    else
        echo "pigz installation failed, can be ignored"
    fi
}

install_dos2unix() {
    echo -e "\n==== Checking dos2unix ===="

    if command -v dos2unix &> /dev/null; then
        echo "dos2unix has been installed"
        return
    fi

    echo "Installing dos2unix..."
    case "$OS" in
        debian|rhel|euler)
            run_command sudo $PKG_MANAGER install -y dos2unix
            ;;
        macos)
            run_command brew install dos2unix
            ;;
    esac

    if command -v dos2unix &> /dev/null; then
        echo "dos2unix installed successfully"
    else
        echo "dos2unix installation failed"
        exit 1
    fi
}

install_patch() {
    echo -e "\n==== Checking patch ===="

    if command -v patch &> /dev/null; then
        echo "patch has been installed"
        return
    fi

    echo "Installing patch..."
    case "$OS" in
        debian|rhel|euler)
            run_command sudo $PKG_MANAGER install -y patch
            ;;
        macos)
            run_command brew install patch
            ;;
    esac

    if command -v patch &> /dev/null; then
        echo "patch installed successfully"
    else
        echo "patch installation failed"
        exit 1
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
            case "$cmd" in
                python3)
                    curr_ver=$(python3 --version 2>&1 | awk '{print $2}')
                    ;;
                gcc|g++)
                    curr_ver=$(gcc --version | awk '/^gcc/ {print $NF}') 
                    ;;
                cmake)
                    curr_ver=$(cmake --version | awk '/^cmake/ {print $3}') 
                    ;;
                pigz)
                    curr_ver=$(pigz --version 2>&1 | awk '{print $2}') 
                    ;;
            esac
        
            if [[ -z "$curr_ver" ]] || ! version_ge "$curr_ver" "$req_ver"; then
                missing_deps+=("$name")
            fi
        fi
    }

    check_deps "gawk" "gawk" "${req_versions["gawk"]}"
    check_deps "Python" "python3" "${req_versions["Python"]}"
    check_deps "GCC" "gcc" "${req_versions["GCC"]}"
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

    echo -e "===================================================="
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
    else
        echo "All dependencies installed successfully!"
    fi
    echo "===================================================="
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi