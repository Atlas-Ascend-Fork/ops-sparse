# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Check the NPU compatibility implementation against native ATen for CSR gradients."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch


source = Path(__file__).resolve().parents[2] / "sparse/spgeam/torch_extension/csr_indices.py"
spec = spec_from_file_location("spgeam_csr_indices", source)
implementation = module_from_spec(spec)
spec.loader.exec_module(implementation)


@pytest.mark.parametrize("batch", [(), (2,), (2, 3), (0,)])
@pytest.mark.parametrize("out_int32,transpose", [(False, False), (False, True), (True, False), (True, True)])
def test_batched_indices_and_out(batch, out_int32, transpose):
    row = torch.tensor([0, 0, 2, 2, 3], dtype=torch.int32).expand(*batch, 5)
    col = torch.tensor([1, 3, 2], dtype=torch.int64).expand(*batch, 3)
    if batch == (2, 3):
        row = row.clone()
        row[1] = torch.tensor([0, 1, 1, 3, 3])
    opts = dict(out_int32=out_int32, transpose=transpose)
    aten_csr_to_coo = getattr(torch.ops.aten, "_convert_indices_from_csr_to_coo")
    expected = aten_csr_to_coo(row, col, **opts)
    actual = implementation.csr_to_coo(row, col, **opts)
    torch.testing.assert_close(actual, expected)
    out = torch.empty_like(expected.T).T
    assert implementation.csr_to_coo(row, col, out=out, **opts) is out
    torch.testing.assert_close(out, expected)


def test_empty_and_output_dtype():
    row = torch.tensor([0, 0, 0])
    col = torch.empty(0, dtype=torch.int32)
    out = torch.empty(0, dtype=torch.int64)
    assert implementation.csr_to_coo(row, col, out=out) is out
    assert out.shape == (2, 0)
    with pytest.raises(RuntimeError):
        implementation.csr_to_coo(row, col, out_int32=True, out=out)


validation_spec = spec_from_file_location("spgeam_csr_validate", source.with_name("csr_validate.py"))
validation = module_from_spec(validation_spec)
validation_spec.loader.exec_module(validation)


@pytest.mark.parametrize("is_crow", [False, True])
@pytest.mark.parametrize("pointers,indices,extent,valid", [
    ([0], [], 0, True), ([0, 0, 0], [], 3, True), ([0, 0, 2, 3], [0, 2, 0], 3, True),
    ([1, 1, 1], [0], 3, False), ([0, 1, 0], [1], 3, False), ([0, 2, 1, 2], [0, 1], 3, False),
    ([0, 0, 2], [1, 0], 2, False), ([0, 2], [1, 1], 2, False), ([0, 1], [2], 2, False),
    ([0, 1], [-1], 2, False), ([0, 1, 2], [1, 0], 2, True),
])
def test_sparse_validation_matches_aten(is_crow, pointers, indices, extent, valid):
    crow = torch.tensor(pointers, dtype=torch.int32).expand(2, len(pointers))
    col = torch.tensor(indices, dtype=torch.int32).expand(2, len(indices))
    args = (is_crow, crow, col, len(pointers) - 1, extent, len(indices))
    aten_validate = getattr(torch.ops.aten, "_validate_compressed_sparse_indices")
    for op in (aten_validate, validation.validate_compressed_indices):
        if valid:
            assert op(*args) is None
        else:
            with pytest.raises(RuntimeError):
                op(*args)


compression_spec = spec_from_file_location("spgeam_coo_indices", source.with_name("coo_indices.py"))
compression = module_from_spec(compression_spec)
compression_spec.loader.exec_module(compression)


@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("out_int32", [True, False])
@pytest.mark.parametrize("rows,size", [([], 0), ([], 4), (2, 5), ([0, 0, 2, 2, 4], 7)])
def test_coo_compression_matches_aten(rows, size, index_type, out_int32):
    indices = torch.tensor(rows, dtype=index_type)
    aten_coo_to_csr = getattr(torch.ops.aten, "_convert_indices_from_coo_to_csr")
    expected = aten_coo_to_csr(indices, size, out_int32=out_int32)
    actual = compression.coo_to_csr(indices, size, out_int32=out_int32)
    torch.testing.assert_close(actual, expected)
    storage = torch.full((2 * (size + 1),), -1, dtype=expected.dtype)
    out = storage[::2]
    assert compression.coo_to_csr(indices, size, out_int32=out_int32, out=out) is out
    torch.testing.assert_close(out, expected)
    assert storage[1::2].eq(-1).all()


@pytest.mark.parametrize("is_crow", [True, False])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("extent", [2**31 - 1, 2**31, 2**32 + 8])
def test_sparse_index_dimension_limit(is_crow, dtype, extent):
    args = (is_crow, torch.tensor([0, 1], dtype=dtype), torch.tensor([1], dtype=dtype), 1, extent, 1)
    aten_validate = getattr(torch.ops.aten, "_validate_compressed_sparse_indices")
    for op in (aten_validate, validation.validate_compressed_indices):
        if extent <= torch.iinfo(dtype).max:
            op(*args)
        else:
            with pytest.raises(RuntimeError):
                op(*args)


@pytest.mark.parametrize("is_crow", [True, False])
@pytest.mark.parametrize("field", ["cdim", "dim", "nnz"])
@pytest.mark.parametrize("extent", [2**31 - 1, 2**31])
def test_empty_batch_int32_metadata_boundaries(is_crow, field, extent):
    cdim = extent if field == "cdim" else 1
    dim = extent if field == "dim" else 1
    nnz = extent if field == "nnz" else 0
    pointers = torch.empty((0, cdim + 1), dtype=torch.int32)
    indices = torch.empty((0, nnz), dtype=torch.int32)
    aten_validate = getattr(torch.ops.aten, "_validate_compressed_sparse_indices")
    for op in (aten_validate, validation.validate_compressed_indices):
        if extent == torch.iinfo(torch.int32).max:
            assert op(is_crow, pointers, indices, cdim, dim, nnz) is None
        else:
            with pytest.raises(RuntimeError):
                op(is_crow, pointers, indices, cdim, dim, nnz)


@pytest.mark.parametrize("is_crow", [True, False])
@pytest.mark.parametrize("cdim,nnz", [(2**31, 0), (1, 2**31)])
def test_nonempty_batch_rejects_int32_overflow_before_reading_indices(is_crow, cdim, nnz):
    # Zero-stride views keep a real batch without allocating billions of indices.
    scalar = torch.zeros(1, dtype=torch.int32)
    pointers = scalar.expand(1, cdim + 1)
    indices = scalar.expand(1, nnz)
    field = "nnz" if nnz else ("row dimension" if is_crow else "column dimension")
    aten_validate = getattr(torch.ops.aten, "_validate_compressed_sparse_indices")
    with pytest.raises(RuntimeError, match=field):
        aten_validate(is_crow, pointers, indices, cdim, 1, nnz)
    # A missing guard must fail the test without materializing the expanded tensors.
    with pytest.raises(RuntimeError, match=field):
        validation.validate_compressed_indices(is_crow, pointers.to("meta"), indices.to("meta"), cdim, 1, nnz)
