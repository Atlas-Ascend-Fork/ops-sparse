# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression fixtures for host/device correlation, with no hardware measurements."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch


def _load_normalize():
    try:
        from normalize_ccsrgeam2_msprof import normalize as normalize_impl
    except ModuleNotFoundError as exc:
        # Only the external ATK harness is optional. Surface broken imports inside it.
        if exc.name not in {"performance", "performance.kernel"}:
            raise
        return None
    return normalize_impl


normalize = _load_normalize()


class TestMsprofImport(unittest.TestCase):
    def test_missing_harness_allows_skip(self):
        for name in ("performance", "performance.kernel"):
            with self.subTest(name=name), patch(
                "builtins.__import__", side_effect=ModuleNotFoundError(name=name)
            ):
                self.assertIsNone(_load_normalize())

    def test_missing_transitive_dependency_is_not_skipped(self):
        for name in ("performance_extra_fixture", "performance.helper", "other_fixture"):
            error = ModuleNotFoundError(name=name)
            with self.subTest(name=name), patch(
                "builtins.__import__", side_effect=error
            ):
                with self.assertRaises(ModuleNotFoundError) as caught:
                    _load_normalize()
                self.assertIs(caught.exception, error)


class TestMsprofAttribution(unittest.TestCase):
    def setUp(self):
        if normalize is None:
            self.skipTest("task_materials test_cases directory is required")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / "msprof_fixture.db"
        self.clock = self.root / "clock.jsonl"
        clock_rows = (
            {"format": "ccsrgeam2-msprof-clock-v1", "host": "fixture"},
            {"monotonic_before_ns": 10, "monotonic_after_ns": 11, "realtime_ns": 10010},
            {"monotonic_before_ns": 1010, "monotonic_after_ns": 1011, "realtime_ns": 11010},
            {"exit_status": 0},
        )
        self.clock.write_text("\n".join(json.dumps(v) for v in clock_rows))
        self.label = "CCSRGEAM2:0:nnz:0"
        meta = dict(label=self.label, pid=7, native_tid=8, monotonic_start_ns=100, monotonic_end_ns=200)
        (self.root / "official_atk.log").write_text(self.label + "\nCCSRGEAM2_HOST " + json.dumps(meta) + "\n")
        self.tid = (7 << 32) + 8
        with sqlite3.connect(self.db) as con:
            con.executescript("""
                CREATE TABLE HOST_INFO(hostName);
                INSERT INTO HOST_INFO VALUES ('fixture');
                CREATE TABLE STRING_IDS(id PRIMARY KEY, value);
                INSERT INTO STRING_IDS VALUES (1, 'aclrtLaunchKernel'),(2, 'rtKernelLaunch'),
                    (3, 'customAiv'),(4, 'AI_VECTOR_CORE'),(5, 'implementationSpecificDispatch');
                CREATE TABLE ENUM_API_TYPE(id PRIMARY KEY, name);
                INSERT INTO ENUM_API_TYPE VALUES (1, 'acl'), (2, 'runtime');
                CREATE TABLE CANN_API(startNs, endNs, globalTid, connectionId, type, name);
                CREATE TABLE TASK(
                    startNs, endNs, globalTaskId, deviceId, streamId, taskId, globalPid, taskType, connectionId
                );
                INSERT INTO TASK VALUES (10400,11195,21,0,3,20,7,1,17),(11200,12007,23,0,3,22,7,1,19);
                CREATE TABLE COMPUTE_TASK_INFO(globalTaskId, name, taskType);
                INSERT INTO COMPUTE_TASK_INFO VALUES (21,3,4), (23,3,4);
            """)
            con.executemany("INSERT INTO CANN_API VALUES (?,?,?,?,?,?)", [
                (10101, 10198, self.tid, None, 1, 1), (10105, 10130, self.tid, 17, 2, 2),
                (10143, 10172, self.tid, 19, 2, 5),
            ])

    def run_pilot(self):
        return normalize(self.db, self.root, self.clock, self.root / "result", True, 50)

    def test_task_durations_and_source_rows_survive_asynchronous_completion(self):
        result = self.run_pilot()
        self.assertEqual(result["device_activities"], 2)
        with (self.root / "result/pilot_kernel.csv").open() as f:
            self.assertEqual([r["duration_us"] for r in csv.DictReader(f)], ["0.795", "0.807"])
        mapping = (self.root / "result/mapping.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["api_row"] for row in mapping], [2, 3])

    def test_ambiguous_clock_boundary_fails(self):
        with sqlite3.connect(self.db) as con:
            con.execute("UPDATE CANN_API SET startNs=10099 WHERE connectionId=17")
        with self.assertRaisesRegex(ValueError, "uncertain edge"):
            self.run_pilot()

    def test_unrelated_thread_cannot_claim_matched_task(self):
        with sqlite3.connect(self.db) as con:
            con.execute("INSERT INTO CANN_API VALUES (10110,10120,?,17,2,2)", (self.tid + 1,))
        with self.assertRaisesRegex(ValueError, "inside a marked launch and outside"):
            self.run_pilot()

    def test_partial_device_capture_fails_even_with_a_kernel_in_range(self):
        with sqlite3.connect(self.db) as con:
            con.execute("DELETE FROM TASK WHERE connectionId=17")
        with self.assertRaisesRegex(ValueError, "has no linked device task"):
            self.run_pilot()
        self.assertFalse((self.root / "result").exists())

    def test_msprof_uses_its_own_raw_clock_epoch(self):
        rows = [json.loads(line) for line in self.clock.read_text().splitlines()]
        for row in rows[1:-1]:
            row["monotonic_raw_ns"] = row["monotonic_before_ns"] + 50
            row["realtime_ns"] += 1000000
        self.clock.write_text("\n".join(json.dumps(v) for v in rows))
        info = self.root / "host/start_info"
        info.parent.mkdir()
        info.write_text(json.dumps({"clockMonotonicRaw": "1050", "collectionTimeBegin": "11"}))
        with sqlite3.connect(self.db) as con:
            con.execute("UPDATE CANN_API SET startNs=10105,endNs=10194 WHERE name=1")
        result = self.run_pilot()
        self.assertEqual(result["input_databases"][0]["clock_source"], "host/start_info + MONOTONIC_RAW")

    def test_kernel_classification_can_be_verified_by_device_engine(self):
        with sqlite3.connect(self.db) as con:
            con.execute("DELETE FROM COMPUTE_TASK_INFO WHERE globalTaskId=21")
            con.execute("UPDATE TASK SET taskType=4 WHERE globalTaskId=21")
        self.assertEqual(self.run_pilot()["device_activities"], 2)

    def test_cli_node_connection_retains_nested_acl_and_runtime_launch(self):
        with sqlite3.connect(self.db) as con:
            con.executescript("""
                INSERT INTO STRING_IDS VALUES (6, 'launch');
                INSERT INTO ENUM_API_TYPE VALUES (3, 'node');
                UPDATE CANN_API SET type=3, name=6 WHERE connectionId=17;
            """)
            con.executemany("INSERT INTO CANN_API VALUES (?,?,?,?,?,?)", [
                (10107, 10129, self.tid, 20, 1, 1), (10109, 10126, self.tid, 21, 2, 2)])
        self.run_pilot()
        first = json.loads((self.root / "result/mapping.jsonl").read_text().splitlines()[0])
        self.assertEqual([h["api_type"] for h in first["host_launch_chain"]], ["acl", "node", "acl", "runtime"])

    def test_two_disjoint_runtime_calls_cannot_hide_under_one_connected_node(self):
        with sqlite3.connect(self.db) as con:
            con.executemany("INSERT INTO CANN_API VALUES (?,?,?,?,?,?)", [
                (10108, 10112, self.tid, 20, 2, 2), (10114, 10118, self.tid, 21, 2, 2)])
        with self.assertRaisesRegex(ValueError, "multiple independent launches"):
            self.run_pilot()


if __name__ == "__main__":
    unittest.main()
