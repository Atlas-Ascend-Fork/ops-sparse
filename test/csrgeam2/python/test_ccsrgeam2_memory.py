# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import unittest

from ccsrgeam2_memory import NativeMemoryTrace, reconstruct


def event(t, op, address, size, kind=1, device=0, pid=123):
    return dict(pid=pid, device=device, op=op, kind=kind, correlation=t, start=t - 1,
                end=t, address=address, bytes=size, stream=0)


class TestNativeMemory(unittest.TestCase):
    def setUp(self):
        self.buffers = dict(row_a=(100, 16), handle_workspace=(200, 32), operator_workspace=(300, 16))
        self.trace = [event(2, 0, 100, 16), event(4, 0, 200, 32), event(8, 0, 400, 8),
                      event(10, 1, 400, 0), event(12, 0, 300, 16), event(14, 0, 400, 4),
                      event(16, 1, 400, 4), event(18, 0, 999, 10000, kind=2),
                      event(20, 0, 999, 10000, device=1), event(22, 0, 999, 10000, pid=55)]

    def test_transient_peak_address_reuse_and_input_baseline(self):
        self.assertEqual(reconstruct(self.trace[::-1], 123, 0, 5, self.buffers),
                         dict(baseline_bytes=48, peak_bytes=68, extra_peak_bytes=20, workspace_peak_bytes=52))

    def test_unrecorded_physical_backing_and_inconsistent_release_are_rejected(self):
        for changes in (self.trace[1:], self.trace + [event(99, 1, 999, 3)],
                        self.trace + [event(99, 1, 100, 12)], self.trace + [event(99, 0, 100, 12)],
                        self.trace + [event(99, 0, 999, 9, kind=3)]):
            with self.assertRaises(ValueError):
                reconstruct(changes, 123, 0, 5, self.buffers)

    def test_zero_lengths_and_allocated_unused_elements_remain_auditable(self):
        trace = [event(2, 0, 100, 32), event(4, 0, 200, 8),
                 event(6, 0, 300, 24), event(8, 0, 400, 16)]
        buffers = dict(handle_workspace=(100, 32), operator_workspace=(200, 8),
                       val_c=(300, 24), col_a=(400, 4), col_b=(0, 0))
        summary = reconstruct(trace, 123, 0, 4, buffers, dict(val_c=8, col_a=0, col_b=0))
        self.assertEqual(summary, dict(baseline_bytes=40, peak_bytes=80, extra_peak_bytes=40,
                                       workspace_peak_bytes=72))
        for name, extent in [('col_a', (990, 4)), ('handle_workspace', (0, 0))]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'backing'):
                reconstruct(trace, 123, 0, 4, {**buffers, name: extent}, dict(val_c=8, col_a=0, col_b=0))
        with self.assertRaisesRegex(ValueError, 'logical/physical'):
            reconstruct(trace, 123, 0, 4, buffers, dict(val_c=25, col_a=0, col_b=0))

    def test_workspace_and_io_must_be_independent_spans(self):
        self.buffers["row_b"] = (200, 4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            reconstruct(self.trace, 123, 0, 5, self.buffers)

    def test_device_crosscheck_missing_inputs_sample_raises_value_error(self):
        trace = object.__new__(NativeMemoryTrace)
        trace.pid = 123
        trace.device = 0
        trace.device_samples = [
            (10, 9, 1000, 2000, "start"),
            (20, 19, 900, 2000, "poll"),
            (30, 29, 800, 2000, "poll"),
        ]
        summary = {"baseline_bytes": 100, "peak_bytes": 200, "workspace_peak_bytes": 100}
        with self.assertRaisesRegex(ValueError, "missing inputs sample in device-total memory series"):
            trace.device_crosscheck([], summary)


if __name__ == "__main__":
    unittest.main()
