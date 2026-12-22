# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the incremental check with real Git indexes and oat-py."""
import importlib.util
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts/oat_check.py"
spec = importlib.util.spec_from_file_location("oat_check", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class StagedPathsTest(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("oat") is None:
            self.skipTest("Install oat-py to execute this integration suite")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name)
        for name in ("OAT.xml", "LICENSE", ".gitignore"):
            shutil.copy2(ROOT / name, self.repo / name)
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=str(self.repo), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, check=True)

    def add_file(self, name, compliant=False, stage=True):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "int value = 1;\n"
        if compliant:
            header = HELPER.read_text(encoding="utf-8").splitlines()[1:11]
            content = "\n".join("//" + line[1:] for line in header) + "\n" + content
        path.write_text(content, encoding="utf-8")
        if stage:
            self.git("add", "--", name)
        return path

    def scan(self, *args):
        summary = self.repo / "oat_reports/result.txt"
        if summary.exists():
            summary.unlink()
        result = subprocess.run([sys.executable, str(HELPER), *args], cwd=str(self.repo),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result, summary.read_text(encoding="utf-8") if summary.exists() else ""

    def test_bad_paths_are_scanned(self):
        for name in ("plain.cpp", "host tests/bad case.cpp", "测试/用例.cpp", "quote'file.cpp"):
            with self.subTest(name=name):
                self.git("reset", "-q")
                self.add_file(name)
                result, summary = self.scan()
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Files Checked: 1", summary)
                self.assertIn("License Header Invalid Total Count: 1", summary)

    def test_mixed_paths_count_actual_files(self):
        self.add_file("plain.cpp")
        self.add_file("host tests/bad case.cpp")
        result, summary = self.scan()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Files Checked: 2", summary)
        self.assertIn("License Header Invalid Total Count: 2", summary)

    def test_glob_name_does_not_select_unstaged_file(self):
        self.add_file("case[1].cpp")
        self.add_file("case1.cpp", compliant=True, stage=False)
        result, summary = self.scan()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Files Checked: 1", summary)

    def test_explicit_space_path(self):
        self.add_file("host tests/bad case.cpp", stage=False)
        result, summary = self.scan("host tests/bad case.cpp")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Files Checked: 1", summary)

    def test_explicit_relative_path_uses_the_caller_directory(self):
        self.add_file("case.cpp", compliant=True, stage=False)
        subdir_file = self.add_file("driver/case.cpp", stage=False)
        result = subprocess.run(
            [sys.executable, str(HELPER), "case.cpp"],
            cwd=subdir_file.parent, capture_output=True,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        summary = (self.repo / "oat_reports/result.txt").read_text(encoding="utf-8")
        self.assertIn("Files Checked: 1", summary)
        self.assertIn("License Header Invalid Total Count: 1", summary)

    def test_compliant_space_path_is_scanned(self):
        self.add_file("host tests/good case.cpp", compliant=True)
        result, summary = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Files Checked: 1", summary)
        timestamp = next(line[len("Scan Time: "):] for line in summary.splitlines()
                         if line.startswith("Scan Time: "))
        self.assertIsNotNone(datetime.fromisoformat(timestamp).utcoffset())

    def test_partial_staging_checks_index_contents(self):
        name = "host tests/partial.cpp"
        for staged_compliant in (False, True):
            with self.subTest(staged_compliant=staged_compliant):
                staged = self.add_file(name, compliant=staged_compliant).read_bytes()
                working = self.add_file(name, compliant=not staged_compliant, stage=False).read_bytes()
                result, summary = self.scan()
                self.assertEqual(result.returncode, 0 if staged_compliant else 1,
                                 result.stdout + result.stderr)
                self.assertIn("Files Checked: 1", summary)
                self.assertEqual((self.repo / name).read_bytes(), working)
                self.assertEqual(self.git("show", ":" + name).stdout, staged)
                explicit, explicit_summary = self.scan(name)
                self.assertEqual(explicit.returncode, 1 if staged_compliant else 0,
                                 explicit.stdout + explicit.stderr)
                self.assertIn("Files Checked: 1", explicit_summary)

    def test_staged_file_removed_from_worktree_is_checked(self):
        self.add_file("removed.cpp").unlink()
        result, summary = self.scan()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Files Checked: 1", summary)
        self.assertIn("License Header Invalid Total Count: 1", summary)

    def test_empty_index(self):
        result, summary = self.scan()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(summary, "")
        self.assertFalse((self.repo / "oat_reports").exists())

    def test_renamed_file_is_scanned_independently_of_git_configuration(self):
        self.add_file("old.cpp")
        self.git("-c", "user.name=OAT Test", "-c", "user.email=oat@example.invalid",
                 "commit", "-qm", "Add source")
        self.git("mv", "old.cpp", "renamed source.cpp")
        for detect_renames in ("true", "false"):
            with self.subTest(diff_renames=detect_renames):
                self.git("config", "diff.renames", detect_renames)
                renamed = self.git("diff", "--cached", "--find-renames", "--name-status").stdout
                self.assertTrue(renamed.startswith(b"R100\t"), renamed)
                result, summary = self.scan()
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Files Checked: 1", summary)
                self.assertIn("License Header Invalid Total Count: 1", summary)

    def test_explicit_source_archive(self):
        self.add_file("archive.cpp", stage=False)
        shutil.rmtree(self.repo / ".git")
        result, summary = self.scan("archive.cpp")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Files Checked: 1", summary)
        result, _ = self.scan()
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"not a git repository", result.stderr)

    def test_unrepresentable_and_missing_paths_fail(self):
        self.add_file("comma,name.cpp")
        result, _ = self.scan()
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"comma-separated", result.stderr)
        result, _ = self.scan("missing.cpp")
        self.assertEqual(result.returncode, 2)

    def test_git_error_fails(self):
        environment = dict(os.environ, GIT_INDEX_FILE=str(self.repo / "broken-index"), LC_ALL="C")
        (self.repo / "broken-index").write_bytes(b"invalid")
        result = subprocess.run([sys.executable, str(HELPER)], cwd=str(self.repo),
                                env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"index", result.stderr)

    def test_report_requires_both_policy_counts(self):
        with self.assertRaises(ValueError):
            helper.report_sections("License Header Invalid Total Count: 0\n")
        with self.assertRaises(ValueError):
            helper.report_sections("Invalid File Type Total Count: 0\n" * 2)
        counts, sections = helper.report_sections(
            "Invalid File Type Total Count: 1\nName: bad.cpp\n"
            "License Not Compatible Total Count: 0\n"
            "License Header Invalid Total Count: 2\nName: other.cpp\n"
            "Copyright Header Invalid Total Count: 1\nName: excluded.cpp\n")
        self.assertEqual(sum(counts.values()), 3)
        self.assertNotIn("Name: excluded.cpp", sections[helper.BLOCKING_HEADERS[1]])


class ReportSectionsTest(unittest.TestCase):
    def test_rejects_invalid_blocking_count(self):
        valid = "Invalid File Type Total Count: 0\nLicense Header Invalid Total Count: 0\n"
        for header in helper.BLOCKING_HEADERS:
            invalid = header + " unknown\n"
            for report in (invalid + valid, valid + invalid):
                with self.subTest(report=report), self.assertRaises(ValueError):
                    helper.report_sections(report)


class RenamedPathsTest(unittest.TestCase):
    def test_collects_rename_destination_with_either_git_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.run([helper.git_executable(), *args], cwd=root,
                                      capture_output=True, check=True)

            git("init", "-q")
            (root / "original.cpp").write_text("int value = 1;\n", encoding="utf-8")
            git("add", "original.cpp")
            git("-c", "user.name=OAT Test", "-c", "user.email=oat@example.invalid",
                "commit", "-qm", "Add source")
            git("mv", "original.cpp", "renamed source.cpp")
            for setting in ("true", "false"):
                with self.subTest(diff_renames=setting):
                    git("config", "diff.renames", setting)
                    status = git("diff", "--cached", "--find-renames", "--name-status").stdout
                    self.assertTrue(status.startswith(b"R100\t"), status)
                    self.assertEqual(helper.collect_files(root, []),
                                     [str(root / "renamed source.cpp")])

    def test_snapshot_retains_renamed_index_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            snapshot = Path(directory) / "snapshot"
            root.mkdir()
            subprocess.run([helper.git_executable(), "init", "-q", str(root)], check=True)
            original = root / "original.cpp"
            original.write_bytes(b"staged original\n")
            subprocess.run([helper.git_executable(), "add", "."], cwd=root, check=True)
            subprocess.run([helper.git_executable(), "-c", "user.name=OAT Test",
                            "-c", "user.email=oat@example.invalid", "commit", "-qm", "base"], cwd=root, check=True)
            name = "nested/renamed source.cpp"
            (root / "nested").mkdir()
            subprocess.run([helper.git_executable(), "mv", "original.cpp", name], cwd=root, check=True)
            (root / name).write_bytes(b"working changes\n")
            self.assertEqual(helper.collect_files(root, [], snapshot), [str(snapshot / name)])
            self.assertEqual((snapshot / name).read_bytes(), b"staged original\n")
            self.assertEqual((root / name).read_bytes(), b"working changes\n")


class GitFailureTest(unittest.TestCase):
    def test_repository_probe_uses_stable_locale(self):
        result = subprocess.CompletedProcess(
            ["git"], 128, stdout=b"", stderr=b"fatal: not a git repository")
        environment = dict(os.environ, LC_ALL="zh_CN.UTF-8")
        with mock.patch.object(helper.os, "environ", environment):
            with mock.patch.object(helper.subprocess, "run", return_value=result) as run:
                self.assertEqual(helper.repository_root(True), Path.cwd())
        self.assertEqual(run.call_args[1]["env"]["LC_ALL"], "C")
        self.assertTrue(Path(run.call_args[0][0][0]).is_absolute())

    def test_explicit_paths_do_not_hide_repository_errors(self):
        result = subprocess.CompletedProcess(
            ["git"], 128, stdout=b"", stderr=b"fatal: detected dubious ownership")
        with mock.patch.object(helper.subprocess, "run", return_value=result):
            with self.assertRaises(subprocess.CalledProcessError):
                helper.repository_root(True)

    def test_git_diagnostic_is_reported(self):
        error = subprocess.CalledProcessError(128, ["git"], stderr=b"fatal: index file corrupt")
        with mock.patch.object(helper, "repository_root", side_effect=error):
            with self.assertLogs(helper.LOGGER, level="ERROR") as records:
                self.assertEqual(helper.main(["explicit.cpp"]), 2)
        self.assertIn("fatal: index file corrupt", records.output[0])

    def test_staged_query_uses_absolute_git_path(self):
        result = subprocess.CompletedProcess(["git"], 0, stdout=b"", stderr=b"")
        with mock.patch.object(helper.subprocess, "run", return_value=result) as run:
            self.assertEqual(helper.collect_files(Path.cwd(), []), [])
        self.assertTrue(Path(run.call_args[0][0][0]).is_absolute())

    def test_missing_git_fails_for_explicit_files(self):
        with mock.patch.object(helper.shutil, "which", return_value=None):
            with self.assertLogs(helper.LOGGER, level="ERROR") as records:
                self.assertEqual(helper.main(["explicit.cpp"]), 2)
        self.assertIn("Git executable was not found", records.output[0])


if __name__ == "__main__":
    unittest.main()
