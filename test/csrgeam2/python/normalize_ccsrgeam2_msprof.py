# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Attribute exported msprof device tasks to official Ccsrgeam2 ATK host ranges."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass, replace
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

CASES = Path(__file__).resolve().parents[3] / "task_materials/aclsparseCcsrgeam2/test_cases"
sys.path.insert(0, str(CASES))
from performance.kernel import COLUMNS, kernel_totals, sha256, validate_trace

LABEL = re.compile(r"CCSRGEAM2:(0|[1-9][0-9]*):(nnz|compute|combined):(0|[1-9][0-9]*)")
COMPUTE_ENGINES = {"KERNEL_AIVEC", "KERNEL_AICORE", "KERNEL_AICPU", "AI_CORE", "AI_VECTOR_CORE", "AI_CPU"}


def checked_int(value, what):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {what}: {value!r}")
    return value


class Clocks:
    def __init__(self, path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        header, *anchors, footer = rows
        if header.get("format") != "ccsrgeam2-msprof-clock-v1" or footer.get("exit_status") != 0:
            raise ValueError("missing clock metadata or unsuccessful profiled command")
        self.host = header["host"]
        self.times, self.offsets, self.raw_offsets = [], [], []
        clock_keys = ("monotonic_before_ns", "realtime_ns", "monotonic_after_ns")
        for row in anchors:
            before, unix, after = [checked_int(row[k], k) for k in clock_keys]
            if not before <= after or (self.times and before <= self.times[-1][1]):
                raise ValueError("invalid or overlapping clock observations")
            self.times.append((before, after))
            self.offsets.append((unix - after, unix - before))
            if "monotonic_raw_ns" in row:
                raw = checked_int(row["monotonic_raw_ns"], "monotonic_raw_ns")
                self.raw_offsets.append((raw - after, raw - before))
        if len(self.times) < 2:
            raise ValueError("clock observations must bracket the collection")
        self.before = [pair[0] for pair in self.times]
        self.after = [pair[1] for pair in self.times]

    def bounds(self, start, end, raw=False):
        left = bisect_right(self.after, start) - 1
        right = bisect_left(self.before, end)
        if left < 0 or right >= len(self.times):
            raise ValueError("host marker is outside the clock capture")
        offsets = (self.raw_offsets if raw else self.offsets)[left:right + 1]
        return min(v[0] for v in offsets), max(v[1] for v in offsets)

    def project(self, markers, start_info):
        # msprof converts its host CLOCK_MONOTONIC_RAW timestamps to Unix time
        # with the fixed offset from this particular PROF session's host/start_info.
        if len(self.raw_offsets) != len(self.times):
            raise ValueError("the formal conversion needs same-run CLOCK_MONOTONIC_RAW observations")
        info = json.loads(start_info.read_text())
        begin_us, raw = int(info["collectionTimeBegin"]), int(info["clockMonotonicRaw"])
        epoch = begin_us * 1000 - raw
        # The exporter computes the offset in double-precision microseconds.
        error_ns = math.ceil(1000 * math.ulp(float(begin_us))) + 2
        result = {}
        for label, marker in markers.items():
            low, high = self.bounds(marker.start, marker.end, raw=True)
            result[label] = replace(marker, low=low + epoch - error_ns, high=high + epoch + error_ns)
        return result


@dataclass(frozen=True)
class Marker:
    label: str
    pid: int
    tid: int
    start: int
    end: int
    low: int
    high: int

    @property
    def global_tid(self):
        return (self.pid << 32) | self.tid


def _parse_host_marker(line, markers, clocks, repeats):
    row = json.loads(line.partition(" ")[2])
    label = row["label"]
    match = LABEL.fullmatch(label)
    if not match or label in markers:
        raise ValueError(f"unexpected or duplicate host range {label!r}")
    if int(match[1]) >= 203 or int(match[3]) >= repeats:
        raise ValueError(f"unexpected or duplicate host range {label!r}")
    marker_keys = ("pid", "native_tid", "monotonic_start_ns", "monotonic_end_ns")
    pid, tid, start, end = [checked_int(row[k], k) for k in marker_keys]
    if not (0 < pid < 2**32 and 0 < tid < 2**32 and 0 < start < end):
        raise ValueError(f"invalid host range {label}")
    markers[label] = Marker(label, pid, tid, start, end, *clocks.bounds(start, end))


def _record_log_line(line, labels, markers, clocks, repeats):
    text = line.strip()
    if LABEL.fullmatch(text):
        if text in labels:
            raise ValueError(f"duplicate printed range {text}")
        labels.add(text)
    if text.startswith("CCSRGEAM2_HOST "):
        _parse_host_marker(text, markers, clocks, repeats)


def load_markers(log, clocks, pilot, repeats):
    markers, labels = {}, set()
    with log.open(encoding="utf-8") as lines:
        for line in lines:
            _record_log_line(line, labels, markers, clocks, repeats)
    if not markers or labels != markers.keys():
        raise ValueError("printed ATK labels and host ranges do not match")
    if not pilot and len(markers) != 203 * 3 * repeats:
        raise ValueError(f"incomplete host ranges: found {len(markers)}, expected {203 * 3 * repeats}")
    return markers


class ThreadRanges:
    def __init__(self, markers):
        self.ranges = sorted(markers, key=lambda m: m.start)
        self.starts = [m.start + m.low for m in self.ranges]
        for left, right in zip(self.ranges, self.ranges[1:]):
            if left.end + left.high >= right.start + right.low:
                raise ValueError(f"overlapping or clock-ambiguous host ranges {left.label}, {right.label}")

    def lookup(self, start, end):
        i = bisect_right(self.starts, end) - 1
        if i < 0:
            return None
        marker = self.ranges[i]
        if start > marker.end + marker.high:
            return None
        if start >= marker.start + marker.high and end <= marker.end + marker.low:
            return marker
        raise ValueError(f"host launch [{start}, {end}] intersects uncertain edge of {marker.label}")


def is_kernel_launch(name, kind):
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return ("launch" in compact and "kernel" in compact) or (kind == "node" and compact == "launch")


def encloses(outer, inner):
    return outer["api_start"] <= inner["api_start"] <= inner["api_end"] <= outer["api_end"]


def _collect_launches(db, ranges):
    engines = sorted(COMPUTE_ENGINES)
    query = """
        SELECT a.rowid AS api_row, a.startNs AS api_start, a.endNs AS api_end,
               a.globalTid AS global_tid, a.connectionId AS connection, n.value AS api_name,
               lower(k.name) AS api_type, a.connectionId IN (
                   SELECT t.connectionId FROM TASK t LEFT JOIN COMPUTE_TASK_INFO c ON t.globalTaskId = c.globalTaskId
                   LEFT JOIN STRING_IDS hw ON hw.id = t.taskType
                   WHERE t.connectionId >= 0 AND (c.globalTaskId IS NOT NULL OR upper(hw.value) IN ({engines}))
               ) AS has_compute
        FROM CANN_API a JOIN STRING_IDS n ON n.id = a.name JOIN ENUM_API_TYPE k ON k.id = a.type
    """.format(engines=",".join("?" for _ in engines))
    launches, owners, outside = {}, {}, set()
    for api in db.execute(query, engines):
        thread = ranges.get(api["global_tid"])
        if not api["has_compute"] and not is_kernel_launch(api["api_name"], api["api_type"]):
            continue
        marker = None if thread is None else thread.lookup(api["api_start"], api["api_end"])
        if marker is None:
            outside.add(api["connection"])
            continue
        conn = api["connection"]
        # NULL connection IDs on outer ACL wrappers are reconciled with the
        # contained runtime launch below; an unmatched launch always fails.
        record = dict(api)
        record["marker"] = marker
        launches[api["api_row"]] = record
        if conn is not None and conn >= 0:
            prior = owners.setdefault(conn, marker)
            if prior != marker:
                raise ValueError(f"connection {conn} is reused by {prior.label} and {marker.label}")
    if not launches:
        return launches, {}
    shared = outside.intersection(owners)
    if shared:
        raise ValueError(f"connection {min(shared)} occurs both inside a marked launch and outside it")
    connected = defaultdict(list)
    for row in launches.values():
        if row["connection"] in owners:
            connected[row["connection"]].append(row)
    return launches, connected


def _collect_tasks(db, connected, evidence):
    task_query = """
        SELECT t.rowid AS task_row, t.connectionId AS connection, t.globalTaskId AS global_task,
               t.deviceId AS device, t.streamId AS stream, t.taskId AS task, t.globalPid AS global_pid,
               t.startNs AS device_start, t.endNs AS device_end, t.taskType AS hardware_type, hw.value AS hardware_name,
               info.globalTaskId AS compute_id, n.value AS kernel_name, cls.value AS compute_type
        FROM TASK t LEFT JOIN COMPUTE_TASK_INFO info ON t.globalTaskId = info.globalTaskId
        LEFT JOIN STRING_IDS n ON n.id = info.name LEFT JOIN STRING_IDS cls ON cls.id = info.taskType
        LEFT JOIN STRING_IDS hw ON hw.id = t.taskType
    """
    rows, matched, seen_tasks = [], set(), set()
    for task in db.execute(task_query):
        apis = connected.get(task["connection"])
        if not apis:
            continue
        marker = apis[0]["marker"]
        if task["compute_id"] is None and task["hardware_name"] not in COMPUTE_ENGINES:
            raise ValueError(f"{marker.label}: TASK row {task['task_row']} lacks verifiable compute classification")
        if task["global_pid"] != marker.pid:
            raise ValueError(f"{marker.label}: linked device task PID differs from host launch")
        if task["task_row"] in seen_tasks:
            raise ValueError(f"{marker.label}: ambiguous compute metadata for TASK row {task['task_row']}")
        seen_tasks.add(task["task_row"])
        api = min(apis, key=lambda a: a["api_end"] - a["api_start"])
        for other in apis:
            if not encloses(other, api):
                raise ValueError(f"{marker.label}: connection {task['connection']} has distinct invocations")
            matched.add(other["api_row"])
        ns = task["device_end"] - task["device_start"]
        if ns <= 0:
            raise ValueError(f"{marker.label}: invalid device TASK duration")
        rows.append(dict(label=marker.label, pid=marker.pid, tid=marker.tid, monotonic_start_ns=marker.start,
                         monotonic_end_ns=marker.end, offset_low_ns=marker.low, offset_high_ns=marker.high,
                         profile_sha256=evidence, api_rows=[a["api_row"] for a in apis],
                         api_row=api["api_row"], api_name=api["api_name"], api_type=api["api_type"],
                         api_start=api["api_start"], api_end=api["api_end"], duration_ns=ns, **dict(task)))
    return rows, matched


def _attach_unmatched_launch(ident, api, owners_by_label, nested, enclosing):
    same_range = owners_by_label[api["marker"].label]
    # 950 CLI exports a device-linked node:launch which encloses ACL and
    # runtime launch API calls, each carrying its own unlinked connectionId.
    parents = {r["connection"] for r in same_range if encloses(r, api)}
    if len(parents) == 1:
        nested[parents.pop()].append(api)
        return
    if not parents and api["api_type"] in {"acl", "node"}:
        children = {r["connection"] for r in same_range if encloses(api, r)}
        if children:
            for child in children:
                enclosing[child].append(api)
            return
    raise ValueError(f"{api['marker'].label}: host launch {api['api_name']} row {ident} has no linked device task")


def _match_nested_launches(launches, matched):
    owners_by_label = defaultdict(list)
    for ident in matched:
        api = launches[ident]
        owners_by_label[api["marker"].label].append(api)
    nested = defaultdict(list)
    enclosing = defaultdict(list)
    for ident, api in launches.items():
        if ident not in matched:
            _attach_unmatched_launch(ident, api, owners_by_label, nested, enclosing)
    return nested, enclosing


def _build_launch_chains(connected, nested, enclosing):
    chains = {}
    fields = ("api_row", "api_type", "api_name", "api_start", "api_end", "connection")
    for connection, members in connected.items():
        children = sorted(nested[connection], key=lambda a: (a["api_start"], -a["api_end"]))
        if any(not encloses(x, y) for x, y in zip(children, children[1:])):
            label = members[0]["marker"].label
            raise ValueError(f"{label}: multiple independent launches under connection {connection}")
        related = sorted(members + children + enclosing[connection], key=lambda a: (a["api_start"], -a["api_end"]))
        chains[connection] = [{k: api[k] for k in fields} for api in related]
    return chains


def read_database(db, markers, clocks, evidence):
    # The DB uses local Unix nanoseconds. Thread decoding and TASK.connectionId
    # use the msprof export specification, independent of device completion order.
    hosts = {row[0] for row in db.execute("SELECT hostName FROM HOST_INFO")}
    if hosts != {clocks.host}:
        raise ValueError(f"clock host {clocks.host!r} differs from DB host names {hosts}")
    thread_ids = {row[0] for row in db.execute("SELECT DISTINCT globalTid FROM CANN_API")}
    ranges = defaultdict(list)
    for marker in markers.values():
        if marker.global_tid in thread_ids:
            ranges[marker.global_tid].append(marker)
    if not ranges:
        return []
    ranges = {tid: ThreadRanges(group) for tid, group in ranges.items()}
    db.row_factory = sqlite3.Row
    launches, connected = _collect_launches(db, ranges)
    if not launches:
        return []
    rows, matched = _collect_tasks(db, connected, evidence)
    nested, enclosing = _match_nested_launches(launches, matched)
    chains = _build_launch_chains(connected, nested, enclosing)
    for row in rows:
        row["host_launch_chain"] = chains.get(row["connection"], [])
    return rows


def _load_profile_activities(profile, dbs, markers, clocks, pilot):
    activities, sources = [], []
    for path in dbs:
        digest = sha256(path)
        info = path.parent / "host/start_info"
        entry = dict(file=str(path.relative_to(profile) if profile.is_dir() else path.name), sha256=digest)
        if info.is_file() and len(clocks.raw_offsets) == len(clocks.times):
            projected = clocks.project(markers, info)
            entry.update(clock_source="host/start_info + MONOTONIC_RAW", start_info_sha256=sha256(info))
        elif pilot:
            projected = markers
            entry["clock_source"] = "pilot only: same-host bracketed realtime"
        else:
            raise ValueError(f"{path}: original host/start_info and paired MONOTONIC_RAW clock log required")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            activities.extend(read_database(db, projected, clocks, digest))
        sources.append(entry)
    seen, labels = set(), set()
    for row in activities:
        key = (row["pid"], row["device"], row["stream"], row["task"], row["device_start"])
        if key in seen:
            raise ValueError(f"duplicate physical activity {key} across raw databases")
        seen.add(key)
        labels.add(row["label"])
    missing = sorted(markers.keys() - labels)
    if missing:
        raise ValueError(f"{len(missing)} marked invocations lack a correlated kernel, starting with {missing[:5]}")
    return activities, sources, len(seen)


def _write_normalized_output(output, activities, markers, sources, activity_count, paths, pilot, repeats):
    log, clock, trace = paths
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "normalization"
        stage.mkdir()
        csv_path = stage / ("pilot_kernel.csv" if pilot else "npu_kernel.csv")
        with csv_path.open("w", newline="") as csvfile, (stage / "mapping.jsonl").open("w") as details:
            writer = csv.writer(csvfile)
            writer.writerow(COLUMNS)
            for row in sorted(activities, key=lambda r: (r["label"], r["device_start"], r["global_task"])):
                _, case, scope, sample = row["label"].split(":")
                launch_id = f"{row['profile_sha256']}:api:{row['api_row']}"
                kernel_id = f"{row['profile_sha256']}:task:{row['task_row']}"
                ns = row["duration_ns"]
                writer.writerow(("npu", case, scope, sample, launch_id, kernel_id, f"{ns // 1000}.{ns % 1000:03d}"))
                details.write(json.dumps(dict(row, launch_id=launch_id, kernel_id=kernel_id)) + "\n")
        if not pilot:
            kernel_totals(csv_path, "npu", repeats)
        summary = dict(pilot=pilot, repeats=repeats, host_ranges=len(markers), device_activities=activity_count,
                       input_databases=sources, log_sha256=sha256(log), clock_sha256=sha256(clock),
                       normalizer_sha256=sha256(Path(__file__)), csv_sha256=sha256(csv_path),
                       mapping_sha256=sha256(stage / "mapping.jsonl"))
        if not pilot:
            summary["trace_metadata_sha256"] = sha256(trace / "npu_records.json")
        (stage / "sources.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    return summary


def normalize(profile, trace, clock, output, pilot=False, repeats=50):
    if not pilot:
        validate_trace(trace / "npu_records.json", "npu", repeats)
    if output.exists():
        raise FileExistsError(output)
    dbs = sorted(profile.rglob("msprof_*.db")) if profile.is_dir() else [profile]
    if not dbs or any(not p.is_file() or not p.match("msprof_*.db") for p in dbs):
        raise ValueError("no msprof_*.db found; export the original PROF directory with --type=db")
    clocks = Clocks(clock)
    log = trace / "official_atk.log"
    markers = load_markers(log, clocks, pilot, repeats)
    activities, sources, activity_count = _load_profile_activities(profile, dbs, markers, clocks, pilot)
    return _write_normalized_output(
        output, activities, markers, sources, activity_count, (log, clock, trace), pilot, repeats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "trace", "clock", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="diagnose a subset; never emit a formal CSV")
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 50:
        parser.error("at least 50 samples per scope are required")
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    logging.info("%s", json.dumps(normalize(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
