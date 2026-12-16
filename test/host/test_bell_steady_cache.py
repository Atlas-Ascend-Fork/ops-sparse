# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the BELL hook with the ACL/NPU boundary replaced by host doubles."""
import ast
import ctypes
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref


class Tensor:
    shape = (4, 4)
    dtype = "float32"
    version = 0
    strides = (4, 1)

    @staticmethod
    def data_ptr():
        return 1234

    def stride(self):
        return self.strides


class BellSteadyCacheTest(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "densetosparse/python/ops_sparse_test_npu.py"
        names = {"_bell_steady_key", "_bell_steady_hit", "_dense_to_sparse_npu"}
        tree = ast.parse(source.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        self.calls = 0
        library = SimpleNamespace(aclsparseCreateDnMat=lambda *args: 0,
                                  aclsparseDestroyDnMat=lambda *args: 0)
        npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1))
        self.scope = dict(ctypes=ctypes, weakref=weakref, torch=SimpleNamespace(npu=npu),
                          _BELL_STEADY={}, _bell_steady_enabled=lambda: True,
                          _tensor_version=lambda dense: dense.version,
                          _set_stream=lambda stream: None, _lib=library, _HANDLE=None,
                          _ACL_DT={"float32": 0}, _ptr=lambda dense: None,
                          _chk=lambda *args: None, _bell=self.convert)
        exec(compile(tree, str(source), "exec"), self.scope)

    def convert(self, *args):
        self.calls += 1
        return object()

    def run_hook(self, dense, base=0, layout="row", block=2):
        return self.scope["_dense_to_sparse_npu"]("blocked_ell", dense, base, layout, block)

    def test_repeated_operand_hits(self):
        dense = Tensor()
        self.assertIs(self.run_hook(dense), self.run_hook(dense))
        self.assertEqual(self.calls, 1)

    def test_conversion_inputs_invalidate(self):
        for change in ("layout", "stride", "shape", "base", "block", "version", "identity"):
            with self.subTest(change=change):
                self.scope["_BELL_STEADY"].clear()
                dense = Tensor()
                first = self.run_hook(dense)
                options = {}
                if change == "layout":
                    options["layout"] = "col"
                elif change == "stride":
                    dense.strides = (1, 4)
                elif change == "shape":
                    dense.shape = (2, 8)
                elif change in ("base", "block"):
                    options[change] = 1
                elif change == "version":
                    dense.version += 1
                else:
                    dense = Tensor()  # Same address/version, different object.
                before = self.calls
                second = self.run_hook(dense, **options)
                self.assertIsNot(first, second)
                self.assertEqual(self.calls, before + 1)
                self.assertIs(second, self.run_hook(dense, **options))


if __name__ == "__main__":
    unittest.main()
