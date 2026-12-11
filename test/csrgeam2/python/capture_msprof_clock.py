# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Record simultaneous Linux clock observations around an unmodified msprof command."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def observe():
    # The wall-clock read took place within this monotonic bracket. Choose the
    # narrowest observed bracket to reduce uncertainty under scheduler preemption.
    samples = []
    for _ in range(7):
        before = time.monotonic_ns()
        raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        unix = time.time_ns()
        after = time.monotonic_ns()
        samples.append((before, raw, unix, after))
    before, raw, unix, after = min(samples, key=lambda s: s[3] - s[0])
    return dict(monotonic_before_ns=before, monotonic_raw_ns=raw, realtime_ns=unix, monotonic_after_ns=after)


def _write_record(log, payload):
    log.write(json.dumps(payload) + "\n")
    log.flush()


def _monitor_command(command, log):
    with subprocess.Popen(command) as process:
        while True:
            try:
                status = process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                _write_record(log, observe())
                continue
            _write_record(log, observe())
            _write_record(log, dict(exit_status=status))
            return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("a command to monitor is required")
    with args.output.open("x", encoding="utf-8") as log:
        header = dict(format="ccsrgeam2-msprof-clock-v1", host=socket.gethostname(),
                      boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                      pid=os.getpid(), command=args.command)
        _write_record(log, header)
        _write_record(log, observe())
        return _monitor_command(args.command, log)


if __name__ == "__main__":
    raise SystemExit(main())
