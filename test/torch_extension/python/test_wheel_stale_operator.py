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

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def project(tmp_path):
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

    return project


@pytest.mark.parametrize(
    "prior", [[], ["build"], ["build_py"], ["sdist"], ["egg_info"]]
)
def test_checkout_with_stale_operator_cache(project, prior):
    stale = [
        "cann_ops_sparse/common/obsolete.h",
        "cann_ops_sparse/obsolete.py",
        "removed_package/__init__.py",
        "obsolete.py",
    ]
    for name in stale:
        artifact = project / "build/lib" / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.touch()
    old_metadata = project / "cann_ops_sparse.egg-info/obsolete"
    old_metadata.parent.mkdir(exist_ok=True)
    old_metadata.touch()
    marker = project / "build/obsolete"
    marker.touch()

    env = os.environ.copy()
    env.pop("TORCH_EXTENSION_OPS", None)
    command = [sys.executable, "setup.py", *prior, "bdist_wheel"]
    subprocess.run(command, cwd=project, env=env, check=True)
    (wheel,) = (project / "dist").glob("*.whl")
    with ZipFile(wheel) as built:
        assert not set(stale).intersection(built.namelist())
        if not prior:
            assert not marker.exists()
            assert not old_metadata.exists()
        package = "cann_ops_sparse/ops/sparse"
        assert f"{package}/gather/__init__.py" in built.namelist()
        assert built.read(f"{package}/__init__.py").splitlines() == [
            b"from . import gather"
        ]

    env["TORCH_EXTENSION_OPS"] = "removed_op"
    invalid = subprocess.run(command, cwd=project, env=env, capture_output=True)
    assert invalid.returncode != 0
    assert b"operators without torch_extension: removed_op" in invalid.stderr


def test_wheel_from_repository_root(project, monkeypatch):
    monkeypatch.delenv("TORCH_EXTENSION_OPS", raising=False)
    caller_file = project.parent / "build/lib/other_project.py"
    caller_file.parent.mkdir(parents=True)
    caller_file.touch()
    subprocess.run(
        [sys.executable, "torch_extension/setup.py", "build", "bdist_wheel"],
        cwd=project.parent,
        check=True,
    )
    assert caller_file.exists()
    (wheel,) = (project / "dist").glob("*.whl")
    with ZipFile(wheel) as built:
        assert "other_project.py" not in built.namelist()
        assert "cann_ops_sparse/__init__.py" in built.namelist()
        assert "cann_ops_sparse/ops/sparse/gather/__init__.py" in built.namelist()


@pytest.mark.parametrize("command", ["build", "build_py"])
def test_custom_build_lib_is_preserved(project, monkeypatch, command):
    monkeypatch.delenv("TORCH_EXTENSION_OPS", raising=False)
    custom = project / "custom"
    marker = custom / "cann_ops_sparse/keep.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("keep", encoding="utf-8")
    subprocess.run(
        [sys.executable, "setup.py", command, "--build-lib", str(custom)],
        cwd=project,
        check=True,
    )
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (custom / "cann_ops_sparse/__init__.py").is_file()


@pytest.mark.parametrize("argument", ["--name", "--invalid-option"])
def test_setup_import_and_execution_restore_directory(project, argument):
    script = """
import os
from pathlib import Path
import runpy
import sys
original = Path.cwd()
setup_path = sys.argv[1]
runpy.run_path(setup_path, run_name="setup_import")
assert Path.cwd() == original
assert not (Path(setup_path).parent / "LICENSE").exists()
sys.argv = [setup_path, sys.argv[2]]
try:
    runpy.run_path(setup_path, run_name="__main__")
except SystemExit:
    pass
assert Path.cwd() == original
assert not (Path(setup_path).parent / "LICENSE").exists()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(project / "setup.py"), argument],
        cwd=project.parent, check=True,
    )


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("stale_alias", [False, True])
def test_skip_build_reuses_current_files_and_prunes_stale(
    project, monkeypatch, custom, stale_alias
):
    monkeypatch.delenv("TORCH_EXTENSION_OPS", raising=False)
    build_lib = project / ("custom" if custom else "build/lib")
    if custom:
        (project / "setup.cfg").write_text("[build]\nbuild_lib = custom\n", encoding="utf-8")
    extension = project.parent / "sparse/gather/torch_extension"
    obsolete_source = extension / "obsolete.py"
    obsolete_source.write_text("# removed source\n", encoding="utf-8")
    subprocess.run([sys.executable, "setup.py", "build"], cwd=project, check=True)
    obsolete_source.unlink()
    stale = [
        "removed_package/__init__.py",
        "obsolete.py",
        "cann_ops_sparse/obsolete.py",
        "cann_ops_sparse/common/obsolete.h",
        "cann_ops_sparse/ops/sparse/removed_op/__init__.py",
        "cann_ops_sparse/csrc/sparse/removed_op/obsolete.cpp",
        "cann_ops_sparse/ops/sparse/gather/obsolete.py",
    ]
    for name in stale:
        artifact = build_lib / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("# stale\n", encoding="utf-8")
    retained = "cann_ops_sparse/ops/sparse/gather/__init__.py"
    prebuilt = b"# valid prebuilt content must be reused\n"
    (build_lib / retained).write_bytes(prebuilt)
    if stale_alias:
        alias = build_lib / "obsolete.py"
        alias.unlink()
        try:
            alias.symlink_to(Path(retained))
        except OSError as error:
            pytest.skip(f"File symlinks unavailable: {error}")
    subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel", "--skip-build"],
        cwd=project, check=True,
    )
    (wheel,) = (project / "dist").glob("*.whl")
    with ZipFile(wheel) as built:
        assert not set(stale).intersection(built.namelist())
        assert built.read(retained) == prebuilt

    for name in stale:
        assert (build_lib / name).is_file()
    assert (build_lib / retained).read_bytes() == prebuilt
    if stale_alias:
        assert alias.is_symlink()
        assert alias.read_bytes() == prebuilt


def _add_spmv(project):
    shutil.copytree(
        ROOT / "sparse/spmv/torch_extension",
        project.parent / "sparse/spmv/torch_extension",
    )


def test_skip_build_rejects_missing_selected_operator(project):
    _add_spmv(project)
    env = os.environ.copy()
    env["TORCH_EXTENSION_OPS"] = "gather"
    subprocess.run([sys.executable, "setup.py", "build"], cwd=project, env=env, check=True)
    env["TORCH_EXTENSION_OPS"] = "gather,spmv"
    failed = subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel", "--skip-build"],
        cwd=project, env=env, capture_output=True,
    )
    assert failed.returncode != 0
    assert b"--skip-build requires current prebuilt files" in failed.stderr
    assert b"spmv" in failed.stderr
    assert not list((project / "dist").glob("*.whl"))


def test_skip_build_isolates_retained_wheel_staging(project):
    _add_spmv(project)
    env = os.environ.copy()
    env["TORCH_EXTENSION_OPS"] = "gather,spmv"
    subprocess.run([sys.executable, "setup.py", "build"], cwd=project, env=env, check=True)
    command = [sys.executable, "setup.py", "bdist_wheel", "--skip-build"]
    subprocess.run([*command, "--keep-temp"], cwd=project, env=env, check=True)
    retained = list((project / "build").glob("bdist.*/wheel-*/cann_ops_sparse/ops/sparse/spmv/__init__.py"))
    assert len(retained) == 1
    previous = retained[0].read_bytes()
    env["TORCH_EXTENSION_OPS"] = "gather"
    subprocess.run(command, cwd=project, env=env, check=True)
    assert retained[0].read_bytes() == previous
    (wheel,) = (project / "dist").glob("*.whl")
    with ZipFile(wheel) as built:
        assert not any("/spmv/" in name for name in built.namelist())
        assert built.read("cann_ops_sparse/ops/sparse/__init__.py").splitlines() == [b"from . import gather"]


def test_explicit_bdist_dir_is_honored_and_rejects_stale_files(project):
    env = os.environ.copy()
    env["TORCH_EXTENSION_OPS"] = "gather"
    subprocess.run([sys.executable, "setup.py", "build"], cwd=project, env=env, check=True)
    requested = project / "custom-wheel"
    command = [
        sys.executable, "setup.py", "bdist_wheel", "--skip-build",
        "--bdist-dir", str(requested), "--keep-temp",
    ]
    subprocess.run(command, cwd=project, env=env, check=True)
    retained = requested / "cann_ops_sparse/ops/sparse/gather/__init__.py"
    assert retained.is_file()
    previous = retained.read_bytes()
    failed = subprocess.run(command, cwd=project, env=env, capture_output=True)
    assert failed.returncode != 0
    assert b"--bdist-dir must be empty" in failed.stderr
    assert retained.read_bytes() == previous
