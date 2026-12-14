# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Standalone loader for aclSparseScatterReduce_prod PyTorch/torch_npu C++ extension."""

import atexit
import importlib
import os
import platform
import threading
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

import torch_npu  # noqa: F401

_LOCK = threading.Lock()
_MODULE = None


def _resolve_ops_sparse_root() -> Path:
    env_root = os.environ.get("OPS_SPARSE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def _resolve_lib_dir(repo_root: Path) -> Path:
    env_lib = os.environ.get("OPS_SPARSE_LIB_DIR")
    candidates = []
    if env_lib:
        candidates.append(Path(env_lib).resolve())
    candidates.extend([
        repo_root / "build_out" / "lib64",
        repo_root / "build",
    ])
    cann_home = (
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/cann"
    )
    candidates.append(Path(cann_home) / "lib64")
    for cand in candidates:
        if (cand / "libops_sparse.so").is_file():
            return cand
    raise RuntimeError(f"libops_sparse.so not found in {[str(c) for c in candidates]}")


def _collect_build_flags(repo_root: Path, lib_dir: Path):
    torch_npu_dir = Path(torch_npu.__file__).resolve().parent
    cann_home = Path(
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/cann"
    ).resolve()
    arch_root = cann_home / f"{platform.machine()}-linux"

    include_paths = [
        str(repo_root / "include"),
        str(repo_root / "torch_extension" / "cann_ops_sparse" / "common"),
        str(cann_home / "include"),
        str(arch_root / "include"),
        str(torch_npu_dir / "include"),
    ]
    acl_third_party = torch_npu_dir / "include" / "third_party" / "acl" / "inc"
    if acl_third_party.is_dir():
        include_paths.append(str(acl_third_party))

    lib_dirs = [
        str(lib_dir),
        str(torch_npu_dir / "lib"),
        str(cann_home / "lib64"),
        str(arch_root / "lib64"),
    ]
    ldflags = []
    for directory in lib_dirs:
        if os.path.isdir(directory):
            ldflags.extend([f"-L{directory}", "-Wl,-rpath," + directory])
    ldflags.extend(["-lops_sparse", "-ltorch_npu", "-lascendcl"])
    return include_paths, ldflags


def _build_jit_extension():
    repo_root = _resolve_ops_sparse_root()
    lib_dir = _resolve_lib_dir(repo_root)
    include_paths, ldflags = _collect_build_flags(repo_root, lib_dir)
    src = Path(__file__).resolve().parent / "csrc" / "scatter_reduce_prod.cpp"
    build_dir = os.environ.get("SCATTER_REDUCE_PROD_EXT_BUILD_DIR")
    if build_dir:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return load(
        name="_cann_ops_sparse_scatter_reduce_prod",
        sources=[str(src)],
        extra_include_paths=include_paths,
        extra_cflags=["-O2", "-std=c++17"],
        extra_ldflags=ldflags,
        build_directory=build_dir,
        verbose=False,
    )


def load_extension():
    """Load prebuilt or JIT-built scatter_reduce_prod C++ extension (registers PrivateUse1 + Autograd)."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    with _LOCK:
        if _MODULE is not None:
            return _MODULE
        try:
            mod = importlib.import_module("_cann_ops_sparse_scatter_reduce_prod")
        except ImportError:
            mod = _build_jit_extension()
        atexit.register(mod.release_cached_handles)
        _MODULE = mod
        return _MODULE
