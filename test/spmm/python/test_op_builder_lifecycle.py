# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Offline checks for the public builder's native-resource exit callbacks."""

import importlib.util
import logging
import ntpath
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

BUILDER_SOURCE = (Path(__file__).resolve().parents[3] / "torch_extension" /
                  "cann_ops_sparse" / "op_builder" / "builder.py")
LOGGER = logging.getLogger(__name__)
SPARSE_LIBRARY_NAME = "ops_sparse.lib" if os.name == "nt" else "libops_sparse.so"
# Keep relative path fixtures on the working drive if Windows TEMP is on another drive.
RELATIVE_PATH_TEMP_DIR = "." if os.name == "nt" else None


@contextmanager
def fake_builder_environment(native_module, *, builder_os=os):
    cpp_extension = types.ModuleType("torch.utils.cpp_extension")
    cpp_extension.load = Mock(return_value=native_module)
    modules = {name: types.ModuleType(name) for name in ("torch", "torch.utils")}
    modules["torch.utils.cpp_extension"] = cpp_extension
    backend_spec = types.SimpleNamespace(submodule_search_locations=["/fake/torch_npu"])
    with patch.dict(sys.modules, modules), \
            patch("importlib.util.find_spec", return_value=backend_spec), \
            patch("os.path.isdir", return_value=True), \
            patch("os.path.isfile", return_value=True):
        spec = importlib.util.spec_from_file_location("op_builder_lifecycle_test", BUILDER_SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class FakeBuilder(module.OpBuilder):
            def sources(self):
                return ["csrc/fake.cpp"]

        with patch.object(module, "os", builder_os):
            yield FakeBuilder, cpp_extension.load


def wrapper_source_or_library_exists(name):
    path = Path(name)
    return path.name == "fake.cpp" or path.exists()


def run_exit_order_child():
    import atexit

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    def shutdown_backend():
        LOGGER.info("BACKEND_SHUTDOWN")

    def release_handles():
        LOGGER.info("HANDLES_RELEASED")

    atexit.register(shutdown_backend)
    native = types.SimpleNamespace(release_cached_handles=release_handles)
    with fake_builder_environment(native) as (builder, _):
        builder("exit-order").load()


class OpBuilderLifecycleTest(unittest.TestCase):
    def test_library_discovery_preserves_directory_priority(self):
        for available, configured, expected in (
                (("arch",), "", "arch"),
                (("root", "arch"), "", "root"),
                (("root", "arch"), "explicit", "root"),
                (("arch",), "explicit", "arch"),
                (("root", "arch", "explicit"), "explicit", "explicit")):
            with self.subTest(available=available, configured=configured), \
                    tempfile.TemporaryDirectory(dir=RELATIVE_PATH_TEMP_DIR) as tmp:
                root = Path(tmp).resolve()
                directories = {"root": root / "lib64", "arch": root / "aarch64-linux" / "lib64",
                               "explicit": root / "custom" / "lib64"}
                for name in available:
                    directory = directories.get(name)
                    self.assertIsNotNone(directory)
                    directory.mkdir(parents=True)
                    (directory / SPARSE_LIBRARY_NAME).touch()
                configured_directory = directories.get(configured)
                relative_directory = os.path.relpath(configured_directory) if configured_directory else ""
                with fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
                        patch.dict(os.environ, {"ASCEND_HOME_PATH": tmp, "OPS_SPARSE_LIB_DIR":
                                                relative_directory}), \
                        patch("platform.machine", return_value="aarch64"), \
                        patch("os.path.isfile", side_effect=wrapper_source_or_library_exists):
                    builder("library-discovery").load()
                jit_load.assert_called_once()
                flags = jit_load.call_args.kwargs.get("extra_ldflags")
                self.assertTrue(flags)
                self.assertIn(str(directories.get(expected)), flags[0])

    def test_relative_roots_preserve_symlink_parent_resolution(self):
        with tempfile.TemporaryDirectory(dir=RELATIVE_PATH_TEMP_DIR) as tmp:
            root = Path(tmp).resolve()
            target = root / "target" / "nested"
            target.mkdir(parents=True)
            # Windows normalizes ".." before following directory symlinks.
            sdk = (root if os.path is ntpath else root / "target") / "sdk"
            (sdk / "lib64").mkdir(parents=True)
            (sdk / "include").mkdir()
            (sdk / "lib64" / SPARSE_LIBRARY_NAME).touch()
            link = root / "linked"
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Creating a directory symlink is unavailable")
            configured_sdk = os.path.join(os.path.relpath(link), "..", "sdk")
            configured_lib = os.path.join(configured_sdk, "lib64")
            with fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
                    patch.dict(os.environ, {"ASCEND_HOME_PATH": configured_sdk,
                                            "OPS_SPARSE_LIB_DIR": configured_lib}), \
                    patch("os.path.isfile", side_effect=wrapper_source_or_library_exists):
                builder("relative-root-symlink").load()
            arguments = jit_load.call_args.kwargs
            self.assertIn(str(sdk / "lib64"), arguments["extra_ldflags"][0])
            self.assertIn(str(sdk / "include"), arguments["extra_include_paths"])

    def test_windows_import_library_discovery(self):
        sdk = r"C:\Ascend Toolkit"
        lib_dir = sdk + r"\lib64"
        import_library = lib_dir + r"\ops_sparse.lib"
        files = {import_library, lib_dir + r"\ops_sparse.dll", r"C:\project\cann_ops_sparse\csrc\fake.cpp"}
        windows_path = types.SimpleNamespace(
            abspath=lambda _: r"C:\project\cann_ops_sparse\op_builder\builder.py",
            dirname=ntpath.dirname,
            isdir={sdk, lib_dir}.__contains__,
            isfile=lambda path: ntpath.normpath(path) in files,
            join=ntpath.join,
            realpath=ntpath.normpath,
        )
        windows_os = types.SimpleNamespace(
            name="nt", path=windows_path,
            environ={"ASCEND_HOME_PATH": sdk, "OPS_SPARSE_LIB_DIR": sdk + r"\unused"},
        )
        with fake_builder_environment(types.SimpleNamespace(), builder_os=windows_os) as (builder, jit_load):
            builder("windows-import-library").load()
            jit_load.assert_called_once()

            files.remove(import_library)
            retry = builder("windows-dll-only")
            with self.assertRaisesRegex(RuntimeError, r"ops_sparse\.lib was not found"):
                retry.load()
            jit_load.assert_called_once()

            files.add(import_library)
            retry.load()
            self.assertEqual(jit_load.call_count, 2)
            backend_dir = ntpath.join("/fake/torch_npu", "lib")
            for call in jit_load.call_args_list:
                flags = " ".join(call.kwargs["extra_ldflags"])
                self.assertIn("ops_sparse.lib", flags)
                self.assertIn(lib_dir, flags)
                self.assertLess(flags.index(lib_dir), flags.index(backend_dir))

    def test_missing_library_reports_the_search_scope(self):
        for configured in (False, True):
            with self.subTest(configured=configured), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                standard = root / "lib64"
                architecture = root / "aarch64-linux" / "lib64"
                explicit = root / "custom" / "lib64"
                with fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
                        patch.dict(os.environ, {"ASCEND_HOME_PATH": tmp, "OPS_SPARSE_LIB_DIR":
                                                str(explicit) if configured else ""}), \
                        patch("platform.machine", return_value="aarch64"), \
                        patch("os.path.isfile", side_effect=wrapper_source_or_library_exists), \
                        self.assertRaises(RuntimeError) as failure:
                    builder("missing-library").load()
                message = str(failure.exception)
                self.assertEqual(str(explicit) in message, configured)
                self.assertIn(str(standard), message)
                self.assertIn(str(architecture), message)
                self.assertLess(message.index(str(standard)), message.index(str(architecture)))
                jit_load.assert_not_called()

    def test_retry_discovers_library_installed_in_another_candidate(self):
        for configured, installed in ((False, "arch"), (True, "root"), (True, "arch")):
            with self.subTest(configured=configured, installed=installed):
                self.check_retry_after_library_installation(configured, installed)

    def check_retry_after_library_installation(self, configured, installed):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            directories = {"root": root / "lib64", "arch": root / "aarch64-linux" / "lib64",
                           "explicit": root / "custom" / "lib64"}
            native = types.SimpleNamespace()
            with fake_builder_environment(native) as (builder, jit_load), \
                    patch.dict(os.environ, {"ASCEND_HOME_PATH": tmp, "OPS_SPARSE_LIB_DIR":
                                            str(directories.get("explicit")) if configured else ""}), \
                    patch("platform.machine", return_value="aarch64"), \
                    patch("os.path.isfile", side_effect=wrapper_source_or_library_exists):
                instance = builder("retry-installed-library")
                with self.assertRaises(RuntimeError) as failure:
                    instance.load()
                self.assertTrue(str(failure.exception).startswith(f"{SPARSE_LIBRARY_NAME} was not found."))
                jit_load.assert_not_called()
                directory = directories.get(installed)
                self.assertIsNotNone(directory)
                directory.mkdir(parents=True)
                (directory / SPARSE_LIBRARY_NAME).touch()
                self.assertIs(instance.load(), native)
                self.assertIs(instance.load(), native)
                jit_load.assert_called_once()
                self.assertIn(str(directory), jit_load.call_args.kwargs["extra_ldflags"][0])

    def test_retry_reports_the_initialized_search_scope(self):
        with tempfile.TemporaryDirectory() as tmp, \
                fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
                patch.dict(os.environ, {"ASCEND_HOME_PATH": tmp, "OPS_SPARSE_LIB_DIR": ""}), \
                patch("platform.machine", return_value="aarch64"), \
                patch("os.path.isfile", side_effect=lambda name: Path(name).name == "fake.cpp"):
            instance = builder("retry-missing-library")
            with self.assertRaises(RuntimeError) as first_failure:
                instance.load()
            changed_directory = str(Path(tmp).resolve() / "changed")
            with patch.dict(os.environ, {"OPS_SPARSE_LIB_DIR": changed_directory}):
                with self.assertRaises(RuntimeError) as fresh_failure:
                    builder("fresh-missing-library").load()
                with self.assertRaises(RuntimeError) as retry_failure:
                    instance.load()
            self.assertIn(changed_directory, str(fresh_failure.exception))
            self.assertEqual(str(retry_failure.exception), str(first_failure.exception))
            self.assertNotIn(changed_directory, str(retry_failure.exception))
            jit_load.assert_not_called()

    def test_cached_module_registers_one_release_callback(self):
        release = Mock()
        native = types.SimpleNamespace(release_cached_handles=release)
        with fake_builder_environment(native) as (builder, jit_load), \
                patch("atexit.register") as register:
            first = builder("cached")
            self.assertIs(first.load(), native)
            self.assertIs(first.load(), native)
            self.assertIs(builder("cached").load(), native)
            jit_load.assert_called_once()
            register.assert_called_once_with(release)
            release.assert_not_called()

    def test_module_without_release_hook_still_loads(self):
        native = types.SimpleNamespace()
        with fake_builder_environment(native) as (builder, _), \
                patch("atexit.register") as register:
            self.assertIs(builder("no-hook").load(), native)
            register.assert_not_called()

    def test_failed_build_does_not_register_or_cache(self):
        release = Mock()
        native = types.SimpleNamespace(release_cached_handles=release)
        with fake_builder_environment(native) as (builder, jit_load), \
                patch("atexit.register") as register:
            jit_load.side_effect = [RuntimeError("build failed"), native]
            instance = builder("retry")
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                instance.load()
            register.assert_not_called()
            self.assertIs(instance.load(), native)
            self.assertEqual(jit_load.call_count, 2)
            register.assert_called_once_with(release)

    def test_native_resources_release_before_backend_shutdown(self):
        result = subprocess.run([sys.executable, __file__, "--exit-order-child"],
                                capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["HANDLES_RELEASED", "BACKEND_SHUTDOWN"])


def run_host_command(command, directory):
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True,
                            check=False, timeout=60)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)


def create_host_libraries(directory, cxx, ar):
    # Harmless fixture archives stand in only for linkable library files;
    # no vendor API or device operation is implemented or invoked.
    (directory / "empty.cpp").write_text("void fixture_unused() {}\n", encoding="utf-8")
    run_host_command([cxx, "-c", "empty.cpp", "-o", "empty.o"], directory)
    for name in ("ops_sparse", "torch_npu", "c_sec"):
        run_host_command([ar, "rcs", f"lib{name}.a", "empty.o"], directory)


def builder_linker_flags(directory):
    # Observe flags at the public load boundary; keep source/path discovery
    # and the production builder's flag construction active.
    with fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
            patch.object(builder, "_get_ops_sparse_lib_dir", return_value=(directory, (directory,))), \
            patch.dict(os.environ, {"ASCEND_HOME_PATH": "/fake/cann"}):
        builder("link-path-probe").load()
        return jit_load.call_args.kwargs["extra_ldflags"]


def builder_linker_flags_for_platform(directory, platform_name):
    # Supply the target platform's directory spelling independent of the host filesystem.
    with fake_builder_environment(types.SimpleNamespace()) as (builder, jit_load), \
            patch.object(builder, "_get_ops_sparse_lib_dir", return_value=(directory, (directory,))), \
            patch.object(os, "name", platform_name):
        builder("link-path-probe").load()
        return jit_load.call_args.kwargs["extra_ldflags"]


class OpBuilderLinkerPathTest(unittest.TestCase):
    def test_library_flags_round_trip_ninja_and_shell(self):
        for directory in ("/plain/lib", "/lib with spaces", "/single'quote", "/cash$directory"):
            with self.subTest(directory=directory):
                flags = builder_linker_flags(directory)
                decoded = shlex.split(" ".join(flags).replace("$$", "$"))
                self.assertEqual(decoded[:5], [f"-L{directory}", "-Xlinker", "-rpath", "-Xlinker", f"{directory}"])
                self.assertEqual(decoded[-3:], ["-lops_sparse", "-ltorch_npu", "-lc_sec"])

    def test_plain_flags_preserve_link_order(self):
        arch_root = f"/fake/cann/{platform.machine()}-linux"
        self.assertEqual(builder_linker_flags("/first"), [
            "-L/first", "-Xlinker", "-rpath", "-Xlinker", "/first",
            "-L/fake/torch_npu/lib", "-Xlinker", "-rpath", "-Xlinker", "/fake/torch_npu/lib",
            "-L/fake/cann/lib64", "-Xlinker", "-rpath", "-Xlinker", "/fake/cann/lib64",
            f"-L{arch_root}/lib64", "-Xlinker", "-rpath", "-Xlinker", f"{arch_root}/lib64",
            "-lops_sparse", "-ltorch_npu", "-lc_sec",
        ])

    def test_windows_flags_use_libpath_and_dot_lib(self):
        # link.exe has no -L/-rpath: it takes /LIBPATH: and <name>.lib, and POSIX
        # single quotes would reach it verbatim, so the flags must differ.
        for directory in ("C:\\plain\\lib", "C:\\lib with spaces", "C:\\cash$directory"):
            with self.subTest(directory=directory):
                flags = builder_linker_flags_for_platform(directory, "nt")
                self.assertEqual(flags[0], '"/LIBPATH:{}"'.format(directory.replace("$", "$$")))
                self.assertEqual(flags[-3:], ["ops_sparse.lib", "torch_npu.lib", "c_sec.lib"])
                joined = " ".join(flags)
                self.assertNotIn("'", joined)
                self.assertNotIn("-Wl,-rpath", joined)
                self.assertNotIn("-lops_sparse", joined)

    def test_posix_flags_unchanged_by_platform_split(self):
        flags = builder_linker_flags_for_platform("/plain/lib", "posix")
        self.assertEqual(flags[:5], ["-L/plain/lib", "-Xlinker", "-rpath", "-Xlinker", "/plain/lib"])
        self.assertEqual(flags[-3:], ["-lops_sparse", "-ltorch_npu", "-lc_sec"])

    def test_get_linker_flags_follows_os_name(self):
        nt_flags = builder_linker_flags_for_platform("/fake/lib", "nt")
        self.assertEqual(nt_flags[0], '"/LIBPATH:/fake/lib"')
        self.assertEqual(nt_flags[-1], "c_sec.lib")
        posix_flags = builder_linker_flags_for_platform("/fake/lib", "posix")
        self.assertEqual(posix_flags[0], "-L/fake/lib")

    def test_real_ninja_link_preserves_library_directory(self):
        tools = [shutil.which(name) for name in ("c++", "ar", "ninja")]
        if not all(tools):
            self.skipTest("Host integration test requires c++, ar and ninja")
        cxx, ar, ninja = tools
        for name in ("plain", "lib,stable", "lib with spaces", "single'quote", "cash$directory"):
            with self.subTest(directory=name), tempfile.TemporaryDirectory() as temporary:
                self.link_fixture(Path(temporary), name, cxx, ar, ninja)

    def link_fixture(self, root, name, cxx, ar, ninja):
        libraries = root / name
        libraries.mkdir()
        create_host_libraries(libraries, cxx, ar)
        (root / "main.cpp").write_text("int main() {return 0;}\n", encoding="utf-8")
        flags = " ".join(builder_linker_flags(libraries))
        # Match Torch's POSIX Ninja variable/command boundary. All path names
        # and commands here are controlled Host test fixtures.
        (root / "build.ninja").write_text(
            f"ldflags = {flags}\nrule link\n"
            f"  command = {shlex.quote(cxx)} main.cpp -o program $ldflags\n"
            "build program: link main.cpp\n", encoding="utf-8",
        )
        run_host_command([ninja, "-f", "build.ninja"], root)
        self.assertTrue((root / "program").is_file())

    def test_real_torch_loader_preserves_linker_and_include_paths(self):
        tools = [shutil.which(name) for name in ("c++", "ar", "ninja")]
        if not all(tools):
            self.skipTest("Host integration test requires c++, ar and ninja")
        cxx, ar, _ = tools
        for name in ("plain", "lib,stable", "lib with spaces", "single'quote", "cash$directory"):
            with self.subTest(directory=name), tempfile.TemporaryDirectory() as temporary:
                self.torch_link_fixture(Path(temporary), name, cxx, ar)

    def torch_link_fixture(self, root, name, cxx, ar):
        from torch.utils.cpp_extension import load

        libraries = root / name
        libraries.mkdir()
        create_host_libraries(libraries, cxx, ar)
        headers = root / "include with spaces and 'quote"
        headers.mkdir()
        (headers / "fixture.h").write_text("constexpr int fixture_value = 0;\n", encoding="utf-8")
        source = root / "main.cpp"
        source.write_text('#include "fixture.h"\nint main() {return fixture_value;}\n', encoding="utf-8")
        build = root / "build"
        build.mkdir()
        # Exercise the real Torch loader/Ninja writer with unchanged raw
        # include paths. Torch already quotes POSIX include arguments itself.
        executable = load(
            name="ops_sparse_host_link_probe", sources=[str(source)],
            extra_include_paths=[str(headers)],
            extra_ldflags=builder_linker_flags(libraries),
            build_directory=str(build), is_python_module=False,
            is_standalone=True, with_cuda=False, verbose=False,
        )
        run_host_command([executable], root)


if __name__ == "__main__":
    if sys.argv[1:] == ["--exit-order-child"]:
        run_exit_order_child()
    else:
        unittest.main(verbosity=2)
