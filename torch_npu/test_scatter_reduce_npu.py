# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A5 regressions for the ScatterReduce Torch bridge."""

import itertools
import os
import unittest

import torch
from torch import _neg_view

import torch_npu


class ScatterReduceNpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.ops.load_library(os.environ["OPS_SPARSE_SCATTER_TORCH_LIBRARY"])
        cls.device = torch.device("npu:0")

    def test_negative_view_upstream_gradient(self) -> None:
        index = torch.tensor([[0, 0], [1, 1]], dtype=torch.int64, device=self.device)
        for reduce, expected_value in (("mean", -0.5), ("sum", -1.0)):
            with self.subTest(reduce=reduce):
                self_tensor = torch.ones((2, 2), dtype=torch.float32, device=self.device, requires_grad=True)
                src = torch.ones_like(self_tensor, requires_grad=True)
                out = self_tensor.scatter_reduce(0, index, src, reduce=reduce, include_self=True)
                self.assertIn("ScatterReduceAutograd", out.grad_fn.name())
                grad = _neg_view(torch.ones_like(out))
                self.assertTrue(grad.is_neg())

                grad_self, grad_src = torch.autograd.grad(out, (self_tensor, src), grad, create_graph=False)
                expected = torch.full((2, 2), expected_value, dtype=torch.float32)
                for result in (grad_self, grad_src):
                    self.assertEqual(result.device, self.device)
                    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    def make_fractal_nz(self, tensor: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        result = torch_npu.npu_format_cast(tensor.to(self.device), torch_npu.Format.FRACTAL_NZ)
        if transpose:
            result = result.transpose(-2, -1)
            self.assertFalse(result.is_contiguous())
        self.assertEqual(torch_npu.get_npu_format(result), torch_npu.Format.FRACTAL_NZ)
        return result

    def check_fractal_nz_forward_and_backward(self, transpose: bool) -> None:
        values = torch.arange(1024).reshape(32, 32).remainder(23).to(torch.float16)
        index = torch.arange(32).bitwise_xor(1).view(32, 1).expand_as(values).contiguous()
        upstream = values.remainder(7)
        self_tensor = self.make_fractal_nz(values, transpose).requires_grad_()
        src = self.make_fractal_nz(values + 1, transpose).requires_grad_()
        grad = self.make_fractal_nz(upstream, transpose)
        if transpose:
            values = values.transpose(-2, -1)
            upstream = upstream.transpose(-2, -1)

        actual = self_tensor.scatter_reduce(0, index.to(self.device), src, reduce="mean", include_self=True)
        self.assertIn("ScatterReduceAutograd", actual.grad_fn.name())
        expected = values.scatter_reduce(0, index, values + 1, reduce="mean", include_self=True)
        torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=0)
        grad_self, grad_src = torch.autograd.grad(actual, (self_tensor, src), grad, create_graph=False)
        torch.testing.assert_close(grad_self.cpu(), upstream / 2, rtol=0, atol=0)
        torch.testing.assert_close(grad_src.cpu(), upstream.gather(0, index) / 2, rtol=0, atol=0)

    def test_fractal_nz_forward_and_backward(self) -> None:
        self.check_fractal_nz_forward_and_backward(transpose=False)

    def test_transposed_fractal_nz_forward_and_backward(self) -> None:
        self.check_fractal_nz_forward_and_backward(transpose=True)

    def check_fractal_nz_writeback(self, transpose: bool) -> None:
        values = torch.arange(1024).reshape(32, 32).remainder(23).to(torch.float16)
        index = torch.arange(32).bitwise_xor(1).view(32, 1).expand_as(values).contiguous()
        index_npu = index.to(self.device)
        src = torch.ones_like(values)
        src_npu = src.to(self.device)
        inplace = self.make_fractal_nz(values, transpose)
        out = self.make_fractal_nz(torch.zeros_like(values), transpose)
        if transpose:
            values = values.transpose(-2, -1)
        expected = values.scatter_reduce(0, index, src, reduce="sum", include_self=True)

        self.assertIs(inplace.scatter_reduce_(0, index_npu, src_npu, reduce="sum"), inplace)
        torch.scatter_reduce(values.to(self.device), 0, index_npu, src_npu, reduce="sum", out=out)
        for result in (inplace, out):
            self.assertEqual(torch_npu.get_npu_format(result), torch_npu.Format.FRACTAL_NZ)
            source = result.transpose(-2, -1) if transpose else result
            nd = torch_npu.npu_format_cast(source, torch_npu.Format.ND)
            actual = nd.transpose(-2, -1) if transpose else nd
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_fractal_nz_writeback(self) -> None:
        self.check_fractal_nz_writeback(transpose=False)

    def test_transposed_fractal_nz_writeback(self) -> None:
        self.check_fractal_nz_writeback(transpose=True)

    def test_fractal_nz_slice_reports_unsupported_offset(self) -> None:
        values = torch.arange(1024, dtype=torch.float16).reshape(32, 32)
        view = self.make_fractal_nz(values)[16:, :].transpose(-2, -1)
        self.assertEqual(torch_npu.get_npu_format(view), torch_npu.Format.FRACTAL_NZ)
        self.assertGreater(view.storage_offset(), 0)
        self.assertFalse(view.is_contiguous())
        index = torch.zeros(view.shape, dtype=torch.int64, device=self.device)
        src = torch.ones(view.shape, dtype=view.dtype, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "private-format slices with a nonzero storage offset"):
            view.scatter_reduce(0, index, src, reduce="sum")

    def test_scalar_and_vector_self_with_both_index_dtypes(self) -> None:
        src = torch.tensor([3.0, 9.0, 2.0])
        for shape, dtype, reduce, include_self in itertools.product(
            ((), (1,)), (torch.int32, torch.int64), ("sum", "mean"), (True, False)
        ):
            with self.subTest(shape=shape, dtype=dtype, reduce=reduce, include_self=include_self):
                initial = torch.ones(shape)
                index = torch.zeros(3, dtype=dtype)
                expected = initial.scatter_reduce(-1, index, src, reduce=reduce, include_self=include_self)
                inputs = initial.to(self.device)
                index_npu, src_npu = index.to(self.device), src.to(self.device)
                actual = inputs.scatter_reduce(-1, index_npu, src_npu, reduce=reduce, include_self=include_self)
                out = torch.empty(0, device=self.device)
                torch.scatter_reduce(inputs, -1, index_npu, src_npu, reduce=reduce, include_self=include_self, out=out)
                inplace = inputs.clone()
                inplace.scatter_reduce_(-1, index_npu, src_npu, reduce=reduce, include_self=include_self)
                for result in (actual, out, inplace):
                    torch.testing.assert_close(result.cpu(), expected)

    def test_scalar_index_and_source(self) -> None:
        initial = torch.tensor([3.0, 9.0])
        index = torch.tensor(1, dtype=torch.int32)
        src = torch.tensor(2.0)
        expected = initial.scatter_reduce(0, index, src, reduce="sum")
        actual = initial.to(self.device).scatter_reduce(0, index.to(self.device), src.to(self.device), reduce="sum")
        torch.testing.assert_close(actual.cpu(), expected)

    def test_scalar_and_int32_backward(self) -> None:
        cases = (
            ((), (3,), torch.int32),
            ((), (3,), torch.int64),
            ((1,), (), torch.int32),
            ((1, 2), (3, 2), torch.int32),
        )
        for (shape, src_shape, dtype), reduce, include_self, inplace in itertools.product(
            cases, ("sum", "mean"), (True, False), (True, False)
        ):
            with self.subTest(shape=shape, src_shape=src_shape, dtype=dtype, reduce=reduce,
                              include_self=include_self, inplace=inplace):
                initial = torch.ones(shape, requires_grad=True)
                src = torch.ones(src_shape, requires_grad=True)
                index = torch.zeros(src_shape, dtype=dtype)
                initial_npu = initial.detach().to(self.device).requires_grad_()
                src_npu = src.detach().to(self.device).requires_grad_()
                if inplace:
                    expected = initial.clone().scatter_reduce_(0, index, src, reduce=reduce, include_self=include_self)
                    actual = initial_npu.clone().scatter_reduce_(0, index.to(self.device), src_npu,
                                                                 reduce=reduce, include_self=include_self)
                else:
                    expected = initial.scatter_reduce(0, index, src, reduce=reduce, include_self=include_self)
                    actual = initial_npu.scatter_reduce(0, index.to(self.device), src_npu,
                                                        reduce=reduce, include_self=include_self)
                expected_gradients = torch.autograd.grad(expected, (initial, src), torch.ones_like(expected))
                gradients = torch.autograd.grad(actual, (initial_npu, src_npu), torch.ones_like(actual))
                for grad, reference in zip(gradients, expected_gradients):
                    torch.testing.assert_close(grad.cpu(), reference)

    def test_integer_mean_wraps_count_and_sum(self) -> None:
        for dtype, length, include_self, expected in (
            (torch.uint8, 256, False, 1),
            (torch.uint8, 255, True, 2),
            (torch.int8, 128, False, -1),
            (torch.int32, 2, False, -147483648),
        ):
            with self.subTest(dtype=dtype, length=length, include_self=include_self):
                src = torch.zeros(length, dtype=dtype)
                if dtype == torch.int32:
                    src.fill_(2000000000)
                else:
                    src[0] = 1
                index = torch.zeros(length, dtype=torch.int64)
                initial = torch.ones(1, dtype=dtype)
                reference = initial.scatter_reduce(0, index, src, reduce="mean", include_self=include_self)
                self.assertEqual(reference.item(), expected)
                actual = initial.to(self.device).scatter_reduce(
                    0, index.to(self.device), src.to(self.device), reduce="mean", include_self=include_self
                )
                torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)

    def test_fractal_nz_scatter_dependencies(self) -> None:
        values = torch.arange(1024).reshape(32, 32).remainder(23).to(torch.float16)
        index = torch.arange(16).view(1, 16).expand(32, 16).contiguous()
        index_npu = index.to(self.device)
        source = self.make_fractal_nz(values)
        gathered = self.make_fractal_nz(torch.zeros(index.shape, dtype=values.dtype))
        zeroed = self.make_fractal_nz(torch.zeros_like(values))

        torch.ops.ops_sparse.scatter_grad_gather_out(source, 1, index_npu, gathered)
        torch.ops.ops_sparse.scatter_grad_zero_out(source, 1, index_npu, zeroed)
        gathered_nd = torch_npu.npu_format_cast(gathered, torch_npu.Format.ND)
        zeroed_nd = torch_npu.npu_format_cast(zeroed, torch_npu.Format.ND)
        torch.testing.assert_close(gathered_nd.cpu(), values.gather(1, index), rtol=0, atol=0)
        torch.testing.assert_close(zeroed_nd.cpu(), values.scatter(1, index, 0.0), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
