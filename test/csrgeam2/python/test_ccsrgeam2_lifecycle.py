# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ccsrgeam2_atk_lifecycle import install
from collect_ccsrgeam2_atk import create_overlay, load_collector


class TestAccuracyLifecycle(unittest.TestCase):
    @staticmethod
    def _materials():
        env_path = os.getenv("CCSRGEAM2_TEST_CASES")
        if env_path:
            return Path(env_path)
        return Path(__file__).resolve().parents[3] / "task_materials" / "aclsparseCcsrgeam2" / "test_cases"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, CCSRGEAM2_RECORD_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        observed = []
        root = self.root

        class Plugin:
            device = "npu"
            task_result = SimpleNamespace(
                case_config=SimpleNamespace(strategy={"profile": "performance", "case_index": 1})
            )

            def __init__(self):
                self.closed = False
                self.values = None
                self.operation = None

            def __call__(self, inp, with_output=False):
                if inp == "bad output" and self.device:
                    raise ValueError("device execution failed")
                return (inp, with_output)

            def init_by_input_data(self, inp):
                self.values = inp
                self.operation = object() if self.device == "npu" else None

            def export_custom_data(self, inp):
                observed.append((self, inp))
                if inp == "error":
                    raise ValueError("profiler failed")
                digest = inp
                result = {"input_sha256": digest}
                directory = root / "npu"
                directory.mkdir(exist_ok=True)
                (directory / (digest + ".json")).write_text(json.dumps(dict(suite="performance", backend="npu",
                    case_index=1, input_sha256=digest, custom_data=result)))
                return result

            def close(self):
                self.closed = True
                self.operation = None

        install(Plugin)
        self.plugin = Plugin
        self.observed = observed

    def test_measure_original_input_once_after_device_outputs(self):
        inp = "f" * 64
        p = self.plugin()
        p.init_by_input_data(inp)
        self.assertEqual(p(inp), (inp, False))
        self.assertEqual(self.observed, [])
        self.assertEqual(p(inp, True), (inp, True))
        self.assertEqual(p.export_custom_data(inp), {"input_sha256": inp})
        self.assertEqual(p(inp, True), (inp, True))
        with patch("common.core.input_hash", side_effect=lambda value: value):
            other = self.plugin()
            other.init_by_input_data(inp)
            self.assertEqual(other(inp, True), (inp, True))
            other.init_by_input_data("0" * 64)
            with self.assertRaisesRegex(ValueError, "different input"):
                other("0" * 64, True)
        self.assertEqual(self.observed, [(p, inp)])
        self.assertFalse(p.closed)
        self.assertTrue(other.closed)

    def test_failed_callback_closes_and_blocks_replay(self):
        p = self.plugin()
        p.init_by_input_data("error")
        with self.assertRaisesRegex(ValueError, "profiler failed"):
            p("error", True)
        with self.assertRaisesRegex(RuntimeError, "previous ATK"):
            p.export_custom_data("error")
        other = self.plugin()
        other.init_by_input_data("error")
        with self.assertRaisesRegex(RuntimeError, "previously failed"):
            other("error", True)
        self.assertTrue(p.closed and other.closed)
        self.assertEqual(len(self.observed), 1)
        self.assertFalse(list(self.root.rglob("completed.sha256")))

    def test_cpu_and_failed_device_output_do_not_start_profiling(self):
        p = self.plugin()
        p.device = "cpu"
        p.init_by_input_data("cpu")
        self.assertEqual(p("cpu", True), ("cpu", True))
        p.device = "npu"
        p.init_by_input_data("bad output")
        with self.assertRaisesRegex(ValueError, "device execution failed"):
            p("bad output", True)
        self.assertTrue(p.closed)
        self.assertEqual(self.observed, [])

    def test_provenance_binding_is_stable_between_collection_directories(self):
        materials = self._materials()
        if not materials.is_dir():
            self.skipTest("task_materials test_cases directory is required")
        overlay, digest = create_overlay(materials, self.root / "trace")
        other, second_digest = create_overlay(materials, self.root / "event")
        self.assertEqual(digest, second_digest)
        self.assertEqual((overlay / "callback_sources" / "official.source").read_bytes(),
                         (materials / "atk" / "function_ccsrgeam2.py").read_bytes())
        self.assertTrue((overlay / "function_ccsrgeam2.py").read_bytes().startswith(
            (materials / "atk" / "function_ccsrgeam2.py").read_bytes()))
        collector = load_collector(materials, other)
        task = collector.build_commands(materials / "official_performance.json", "performance", "npu")[1]
        self.assertEqual(task[task.index("-p") + 1], str(other))
        self.assertEqual(task[task.index("-tk") + 1], "accuracy")

    def test_real_atk_registry_loads_the_class_and_patched_method(self):
        try:
            version = importlib.metadata.version("ATK")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("the published ATK 26.9.24 wheel is required")
        if version != "26.9.24":
            self.skipTest("the published ATK 26.9.24 wheel is required")
        materials = self._materials()
        if not materials.is_dir():
            self.skipTest("task_materials test_cases directory is required")
        overlay, _ = create_overlay(materials, self.root / "registry")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join((str(materials), str(materials / "atk"), env.get("PYTHONPATH", "")))
        # Each ATK subprocess has a fresh registry and must resolve both the class and the patched methods.
        script = """from pathlib import Path
import inspect, sys
from atk.common.registry import get_import_errors
from atk.tasks.task_plugins_register import API_REGISTRY
from atk.tasks.api_execute.base_api import BaseApi
overlay = Path(sys.argv[1]).resolve()
API_REGISTRY.register_from_path(str(overlay), "Api")
assert not get_import_errors(), get_import_errors()
cls = API_REGISTRY["sparse_ccsrgeam2"]
assert issubclass(cls, BaseApi)
assert Path(inspect.getmodule(cls).__file__).resolve() == overlay/"function_ccsrgeam2.py"
assert cls.__call__.__name__ == "complete_output"
assert Path(inspect.getmodule(cls.__call__).__file__).resolve() == overlay/"callback_sources"/"lifecycle.source"
"""
        subprocess.run([sys.executable, "-c", script, str(overlay)], env=env, check=True)
