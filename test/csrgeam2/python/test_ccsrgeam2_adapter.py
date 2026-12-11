# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes as ct
import os
import unittest

import torch
from ccsrgeam2_adapter import GEAM, NNZ, Native, prepare_ccsrgeam2, validate


def sample():
    values = dict(m=3, n=4, base_a=0, base_b=1, base_c=1, pointer_mode="host",
                  alpha=torch.tensor(1 + 2j, dtype=torch.complex64), beta=torch.tensor(0j, dtype=torch.complex64))
    for suffix, base in (("a", 0), ("b", 1)):
        values["row_" + suffix] = torch.tensor([base, base + 2, base + 2, base + 3], dtype=torch.int32)
        values["col_" + suffix] = torch.tensor([base, base + 3, base], dtype=torch.int32)
        values["val_" + suffix] = torch.tensor([0j, 2 - 3j, -1j], dtype=torch.complex64)
    return values


def _assert_npu_matches_golden(values, equal_nan_values=False):
    from common.core import golden

    op = prepare_ccsrgeam2("npu", values, 0)
    try:
        op.reset()
        actual = op.run_combined()
        op.synchronize()
        expected = golden(values)
        if not equal_nan_values:
            for got, ref in zip(actual, expected):
                torch.testing.assert_close(got.cpu().to(ref.dtype), ref, rtol=0, atol=0)
            return
        for got, ref in zip(actual[:3], expected[:3]):
            torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)
        result = torch.view_as_real(actual[3].cpu()).double()
        ref = torch.view_as_real(expected[3])
        torch.testing.assert_close(result, ref, rtol=0, atol=0, equal_nan=True)
    finally:
        op.close()


def _fill_csr_side(values, side, base, row_lists, val_mod, val_shift, imag_sign, imag_bias):
    offsets, columns = [base], []
    for row_cols in row_lists:
        columns.extend(col + base for col in row_cols)
        offsets.append(len(columns) + base)
    values["row_" + side] = torch.tensor(offsets, dtype=torch.int32)
    values["col_" + side] = torch.tensor(columns, dtype=torch.int32)
    real = (torch.arange(len(columns)) % val_mod - val_shift).float()
    values["val_" + side] = torch.complex(real, imag_sign * real + imag_bias)


def _build_single_operand_values(active, empty, mode, count):
    values = sample()
    base = values["base_" + active]
    values.update(m=3, n=count, base_c=1 - base, pointer_mode=mode)
    values["row_" + active] = torch.tensor([base, base, base + count, base + count], dtype=torch.int32)
    values["col_" + active] = torch.arange(base, base + count, dtype=torch.int32)
    real = (torch.arange(count) % 17 - 8).float()
    values["val_" + active] = torch.complex(real, -real + 3)
    values["val_" + active][0] = complex(float("inf"), 0)
    values["row_" + empty] = torch.full((4,), 1 - base, dtype=torch.int32)
    values["col_" + empty] = torch.empty(0, dtype=torch.int32)
    values["val_" + empty] = torch.empty(0, dtype=torch.complex64)
    return values


def _run_queued_phase(op, values, phase):
    from common.core import golden

    values["val_a"] = values["val_a"] + (1 - 2j)
    op.update_values(values["val_a"], values["val_b"])
    op.reset(phase)
    result = op.run_combined() if phase == "combined" else op.run_compute()
    op.synchronize()
    for actual, expected in zip(result, golden(values)):
        actual = actual.cpu().to(expected.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    op.assert_inputs_unchanged()


class TestInputs(unittest.TestCase):
    def test_all_modes_and_nonmonotone_across_empty_row_boundaries(self):
        for mode in ("host", "device"):
            v = sample()
            v["pointer_mode"] = mode
            self.assertEqual(validate(v), 6)

    def test_invalid_order_and_duplicates(self):
        for bad in ([1, 0, 0], [0, 0, 0]):
            v = sample()
            v["col_a"] = torch.tensor(bad, dtype=torch.int32)
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                validate(v)

    def test_shapes_bounds_and_value_storage(self):
        for patch in ({"base_a": 2}, {"n": 1}, {"base_c": -1}, {"pointer_mode": "invalid"},
                      {"alpha": torch.tensor(2.)}, {"val_a": sample()["val_a"].conj()}):
            v = sample()
            v.update(patch)
            with self.assertRaises(ValueError):
                validate(v)
        v = sample()
        for s, base in (("a", 0), ("b", 1)):
            v["row_" + s].fill_(base)
            v["col_" + s] = torch.empty(0, dtype=torch.int32)
            v["val_" + s] = torch.empty(0, dtype=torch.complex64)
        self.assertEqual(validate(v), 0)

    def test_c_function_signatures(self):
        self.assertEqual(len(GEAM), 19)
        self.assertEqual(len(NNZ), 15)
        self.assertIs(GEAM[5], ct.c_int)
        with self.assertRaises(ValueError):
            Native("cpu")


@unittest.skipUnless(os.environ.get("CCSRGEAM2_TEST_NPU") == "1", "requires an idle Ascend 950")
class TestNpuDispatch(unittest.TestCase):
    def test_long_rows_with_and_without_subset_coordinates(self):
        # Put long rows on the first and last lanes of a warp, then in the
        # partial final warp. Include a noncontiguous major row and a column
        # lying just beyond it so both subset and general merge paths run.
        major = list(range(0, 514, 2))
        subset = [0, 16, 128, 256, 512]
        special = {
            0: (major, subset), 1: (subset, major), 30: (major, []),
            31: (major, subset + [513]), 32: (major, major), 34: ([], major),
        }
        for mode in ("host", "device"):
            values = sample()
            values.update(m=35, n=515, pointer_mode=mode,
                          beta=torch.tensor(-1 + 1j, dtype=torch.complex64))
            rows_a = [special.get(row, ([], []))[0] for row in range(values["m"])]
            rows_b = [special.get(row, ([], []))[1] for row in range(values["m"])]
            _fill_csr_side(values, "a", 0, rows_a, 11, 5, 1, 1)
            _fill_csr_side(values, "b", 1, rows_b, 11, 5, 1, 1)
            with self.subTest(mode=mode):
                _assert_npu_matches_golden(values)

    def test_wide_row_partitions(self):
        # Exercise boundaries inside and between warp tiles.
        major = list(range(101, 302, 3))
        interval = range(77, 174)
        sparse_side = {x for x in interval if x % 9 < 2}
        rows = [(major, major), (major, [x + 1 for x in major]),
                (major, list(range(70))), (major, []),
                (major, sorted(major[::3] + list(range(400, 453)))),
                (list(range(43)), list(range(12, 111))),
                ([], major),
                (major, [x + (i % 3 - 1) for i, x in enumerate(major)]),
                (major, [x + (3 if i == 31 else 1) for i, x in enumerate(major)]),
                (major, [x + (3 if i == 60 else 1) for i, x in enumerate(major)]),
                (list(range(20, 350)), list(range(5, 230, 3))),
                (list(range(35, 300, 5)), list(range(20, 350))),
                (sorted(sparse_side), [x for x in interval if x not in sparse_side])]
        for mode in ("host", "device"):
            values = sample()
            values.update(m=len(rows), n=512, pointer_mode=mode,
                          beta=torch.tensor(-1 + 1j, dtype=torch.complex64))
            _fill_csr_side(values, "a", 0, [pair[0] for pair in rows], 19, 9, -1, 2)
            _fill_csr_side(values, "b", 1, [pair[1] for pair in rows], 19, 9, -1, 2)
            with self.subTest(mode=mode):
                _assert_npu_matches_golden(values)

    def test_single_operand_flat_positions_and_scalars(self):
        count = 1031
        for active, empty in (("a", "b"), ("b", "a")):
            for mode in ("host", "device"):
                values = _build_single_operand_values(active, empty, mode, count)
                self._check_single_operand_scalars(values, active, mode)

    def test_queued_reset_and_value_updates_before_native_launch(self):
        import torch_npu

        stream = torch.npu.Stream(device=0)
        with torch.npu.stream(stream):
            for mode in ("host", "device"):
                self._exercise_queued_mode(mode)

    def _check_single_operand_scalars(self, values, active, mode):
        key = "alpha" if active == "a" else "beta"
        for scalar in (0j, -2 + 1j):
            values[key] = torch.tensor(scalar, dtype=torch.complex64)
            with self.subTest(active=active, mode=mode, scalar=scalar):
                _assert_npu_matches_golden(values, equal_nan_values=True)

    def _exercise_queued_mode(self, mode):
        values = sample()
        values["pointer_mode"] = mode
        op = prepare_ccsrgeam2("npu", values, 0)
        try:
            for phase in ("combined", "compute") * 4:
                with self.subTest(mode=mode, phase=phase):
                    _run_queued_phase(op, values, phase)
        finally:
            op.close()


if __name__ == "__main__":
    unittest.main()
