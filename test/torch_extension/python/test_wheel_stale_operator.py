# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]


def test_checkout_with_stale_operator_cache(tmp_path):
    # Switching branches can leave only ignored bytecode under a removed op.
    project = tmp_path / "torch_extension"
    shutil.copytree(
        ROOT / "torch_extension",
        project,
        ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"),
    )
    shutil.copy2(ROOT / "LICENSE", tmp_path)
    (tmp_path / "include").mkdir()
    shutil.copy2(ROOT / "include/cann_ops_sparse.h", tmp_path / "include")
    sparse = tmp_path / "sparse"
    shutil.copytree(
        ROOT / "sparse/gather/torch_extension", sparse / "gather/torch_extension"
    )
    cache = sparse / "removed_op/torch_extension/__pycache__"
    cache.mkdir(parents=True)
    (cache / "wrapper.pyc").touch()

    env = os.environ.copy()
    env.pop("TORCH_EXTENSION_OPS", None)
    command = [sys.executable, "setup.py", "bdist_wheel"]
    subprocess.run(command, cwd=project, env=env, check=True)
    (wheel,) = (project / "dist").glob("*.whl")
    with ZipFile(wheel) as built:
        package = "cann_ops_sparse/ops/sparse"
        assert f"{package}/gather/__init__.py" in built.namelist()
        assert built.read(f"{package}/__init__.py").splitlines() == [
            b"from . import gather"
        ]

    env["TORCH_EXTENSION_OPS"] = "removed_op"
    invalid = subprocess.run(command, cwd=project, env=env, capture_output=True)
    assert invalid.returncode != 0
    assert b"operators without torch_extension: removed_op" in invalid.stderr
