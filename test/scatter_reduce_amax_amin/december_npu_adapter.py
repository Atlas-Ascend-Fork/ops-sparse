# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Native NPU adapter (DECEMBER_NPU_ADAPTER) calling exported aclSparseScatterReduce_{amax,amin} directly."""

import ctypes
import os
from functools import lru_cache

import torch
import torch_npu

# aclDataType values from CANN acl_base.h
_ACL_DTYPE = {
    torch.float32: 0,    # ACL_FLOAT
    torch.float16: 1,    # ACL_FLOAT16
    torch.int8: 2,       # ACL_INT8
    torch.int32: 3,      # ACL_INT32
    torch.uint8: 4,      # ACL_UINT8
    torch.int16: 6,      # ACL_INT16
    torch.int64: 9,      # ACL_INT64
    torch.float64: 11,   # ACL_DOUBLE
    torch.bool: 12,      # ACL_BOOL
    torch.complex64: 16, # ACL_COMPLEX64
    torch.complex128: 17,  # ACL_COMPLEX128
    torch.bfloat16: 27,  # ACL_BF16
}

_STATUS_SUCCESS = 0
_STATUS_NOT_SUPPORTED = 8


@lru_cache(maxsize=1)
def _load_lib():
    lib_dir = os.environ.get("OPS_SPARSE_LIB_DIR", "")
    candidates = []
    if lib_dir:
        candidates.append(os.path.join(lib_dir, "libops_sparse.so"))
    for env_var in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        root = os.environ.get(env_var, "")
        if root:
            candidates.append(os.path.join(root, "lib64", "libops_sparse.so"))
    lib_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not lib_path:
        raise RuntimeError(f"libops_sparse.so not found in {candidates}")

    lib = ctypes.CDLL(lib_path)

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_bool = ctypes.c_bool

    lib.aclsparseCreate.argtypes = [ctypes.POINTER(c_vp)]
    lib.aclsparseCreate.restype = c_i32
    lib.aclsparseDestroy.argtypes = [c_vp]
    lib.aclsparseDestroy.restype = c_i32
    lib.aclsparseSetStream.argtypes = [c_vp, c_vp]
    lib.aclsparseSetStream.restype = c_i32

    lib.aclSparseCreateTensorDescr.argtypes = [
        ctypes.POINTER(c_vp), c_i32, c_i64_p, c_i64_p, c_i32, c_vp, c_i64, c_i32
    ]
    lib.aclSparseCreateTensorDescr.restype = c_i32
    lib.aclSparseCreateConstTensorDescr.argtypes = [
        ctypes.POINTER(c_vp), c_i32, c_i64_p, c_i64_p, c_i32, c_vp, c_i64, c_i32
    ]
    lib.aclSparseCreateConstTensorDescr.restype = c_i32
    lib.aclSparseDestroyTensorDescr.argtypes = [c_vp]
    lib.aclSparseDestroyTensorDescr.restype = c_i32

    for sym in ("aclSparseScatterReduce_amax", "aclSparseScatterReduce_amin"):
        fn = getattr(lib, sym)
        fn.argtypes = [c_vp, c_vp, c_i64, c_vp, c_vp, c_bool, c_vp]
        fn.restype = c_i32

    return lib


def _make_descr(lib, tensor: torch.Tensor, const: bool):
    ndim = tensor.dim()
    if ndim > 0:
        arr_t = ctypes.c_int64 * ndim
        shape_arr = arr_t(*tensor.shape)
        stride_arr = arr_t(*tensor.stride())
    else:
        shape_arr = None
        stride_arr = None
    acl_dt = _ACL_DTYPE.get(tensor.dtype, -1)
    data_ptr = ctypes.c_void_p(tensor.data_ptr()) if tensor.numel() > 0 else ctypes.c_void_p(0)
    dev_id = tensor.device.index if tensor.device.type == "npu" else -1
    descr = ctypes.c_void_p()
    fn = lib.aclSparseCreateConstTensorDescr if const else lib.aclSparseCreateTensorDescr
    st = fn(ctypes.byref(descr), ndim, shape_arr, stride_arr, acl_dt, data_ptr, 0, dev_id)
    if st != _STATUS_SUCCESS:
        raise RuntimeError(f"aclSparseCreateTensorDescr failed with status {st}")
    return descr


def _move_preserving_strided_padding(tensor: torch.Tensor, device: str):
    """Move tensor to NPU preserving exact storage padding (e.g. sentinel 19 for strided views)."""
    if tensor.is_contiguous():
        out = tensor.to(device)
        return out, None
    # Recreate full underlying storage on NPU so sentinel padding stays intact and verifiable.
    storage_nbytes = tensor.untyped_storage().nbytes()
    n_elems = storage_nbytes // tensor.element_size()
    flat_cpu = torch.empty(n_elems, dtype=tensor.dtype)
    flat_cpu.set_(tensor.untyped_storage(), 0, (n_elems,), (1,))
    flat_npu = flat_cpu.to(device)
    view_npu = torch.empty(0, dtype=tensor.dtype, device=device)
    view_npu.set_(flat_npu.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride())
    return view_npu, flat_npu


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    bit_dt = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.detach().cpu().contiguous().view(bit_dt),
                       b.detach().cpu().contiguous().view(bit_dt))


def _check_invalid_reason(spec, status, self_t, idx_t, src_t, dim):
    if status == _STATUS_SUCCESS:
        raise AssertionError(f"Invalid case {spec.get('invalid')} unexpectedly succeeded")
    if idx_t.dtype not in (torch.int64, torch.int32):
        raise RuntimeError(f"scatter_reduce: unsupported dtype for index: {idx_t.dtype} (status={status})")
    if self_t.dtype != src_t.dtype:
        raise RuntimeError(
            f"scatter_reduce: self.dtype ({self_t.dtype}) must equal src.dtype ({src_t.dtype}) (status={status})"
        )
    if idx_t.dim() != self_t.dim() or src_t.dim() != self_t.dim():
        raise RuntimeError(
            f"scatter_reduce: index must have the same number of dimensions as self "
            f"({idx_t.dim()} vs {self_t.dim()}) (status={status})"
        )
    ndim = self_t.dim()
    valid_dim = (dim in (0, -1)) if ndim == 0 else (-ndim <= dim < ndim)
    if not valid_dim:
        raise IndexError(f"scatter_reduce: dimension out of range (dim={dim}, ndim={ndim}, status={status})")
    raise RuntimeError(f"scatter_reduce rejected input with aclsparseStatus_t={status}")


def _prepare_output_tensor(spec, self_npu, self_flat, device, strided):
    if spec.get("entry") == "inplace":
        sentinel = self_flat.detach().cpu().clone() if self_flat is not None else None
        return self_npu, self_flat, sentinel, None
    if strided:
        padded_shape = list(spec["self_shape"])
        padded_shape[-1] *= 2
        out_storage = torch.full(padded_shape, 19, dtype=self_npu.dtype, device=device)
        out_npu = out_storage[..., ::2]
        out_flat = out_storage.reshape(-1)
        sentinel = out_storage[..., 1::2].detach().cpu().clone()
        return out_npu, out_flat, sentinel, padded_shape
    return torch.empty(self_npu.shape, dtype=self_npu.dtype, device=device), None, None, None


def _invoke_native_kernel(lib, native_fn, symbol, spec, tensors, dim, include_self, device_id):
    self_npu, idx_npu, src_npu, out_npu = tensors
    handle = ctypes.c_void_p()
    st = lib.aclsparseCreate(ctypes.byref(handle))
    if st != _STATUS_SUCCESS:
        raise RuntimeError(f"aclsparseCreate failed: {st}")

    descrs = []
    try:
        stream_ptr = ctypes.c_void_p(torch.npu.current_stream(device_id).npu_stream)
        st = lib.aclsparseSetStream(handle, stream_ptr)
        if st != _STATUS_SUCCESS:
            raise RuntimeError(f"aclsparseSetStream failed: {st}")

        d_self = _make_descr(lib, self_npu, const=True)
        descrs.append(d_self)
        d_idx = _make_descr(lib, idx_npu, const=True)
        descrs.append(d_idx)
        d_src = _make_descr(lib, src_npu, const=True)
        descrs.append(d_src)
        d_out = _make_descr(lib, out_npu, const=False)
        descrs.append(d_out)

        st = native_fn(handle, d_self, int(dim), d_idx, d_src, include_self, d_out)
        if spec.get("category") == "invalid":
            _check_invalid_reason(spec, st, self_npu, idx_npu, src_npu, dim)
        if st != _STATUS_SUCCESS:
            raise RuntimeError(f"{symbol} failed with aclsparseStatus_t={st}")
        torch.npu.synchronize(device_id)
    finally:
        for d in descrs:
            lib.aclSparseDestroyTensorDescr(d)
        lib.aclsparseDestroy(handle)


def _verify_sentinels(spec, strided, current_tensors, before_tensors, out_flat, sentinel_before, padded_shape):
    self_npu, src_npu, idx_npu = current_tensors
    before_self, before_src, before_idx = before_tensors
    if spec.get("entry") != "inplace" and not _same_bits(self_npu, before_self):
        raise AssertionError("Native non-inplace scatter_reduce mutated self")
    if not _same_bits(src_npu, before_src) or not _same_bits(idx_npu, before_idx):
        raise AssertionError("Native scatter_reduce mutated read-only src or index")
    if sentinel_before is None:
        return
    if spec.get("entry") != "inplace":
        out_sentinel_after = out_flat.reshape(padded_shape)[..., 1::2].detach().cpu()
        if not _same_bits(out_sentinel_after, sentinel_before):
            raise AssertionError("Native scatter_reduce corrupted strided output padding sentinel")
    elif strided:
        inp_padded = list(spec["self_shape"])
        inp_padded[-1] *= 2
        if not _same_bits(
            out_flat.reshape(inp_padded)[..., 1::2].detach().cpu(),
            sentinel_before.reshape(inp_padded)[..., 1::2],
        ):
            raise AssertionError("Native inplace scatter_reduce corrupted strided self padding sentinel")


def execute(name, spec, data, device_id):
    lib = _load_lib()
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)

    symbol = data.get("symbol") or spec.get("symbol")
    if symbol not in ("aclSparseScatterReduce_amax", "aclSparseScatterReduce_amin"):
        raise ValueError(f"Unexpected native symbol: {symbol}")
    native_fn = getattr(lib, symbol)

    self_npu, self_flat = _move_preserving_strided_padding(data["self"], device)
    src_npu, _ = _move_preserving_strided_padding(data["src"], device)
    idx_npu, _ = _move_preserving_strided_padding(data["index"], device)

    before_tensors = (self_npu.detach().clone(), src_npu.detach().clone(), idx_npu.detach().clone())
    strided = spec.get("layout") == "strided" and len(spec["self_shape"]) > 0
    out_npu, out_flat, sentinel_before, padded_shape = _prepare_output_tensor(
        spec, self_npu, self_flat, device, strided
    )

    dim = len(spec["src_shape"]) + 2 if spec.get("invalid") == "dim" else spec["dim"]
    include_self = bool(spec["include_self"])
    _invoke_native_kernel(
        lib, native_fn, symbol, spec, (self_npu, idx_npu, src_npu, out_npu), dim, include_self, device_id
    )
    _verify_sentinels(
        spec, strided, (self_npu, src_npu, idx_npu), before_tensors, out_flat, sentinel_before, padded_shape
    )
    return (out_npu,)


def _destroy_descrs(lib, descrs):
    for d in descrs:
        lib.aclSparseDestroyTensorDescr(d)


def _create_native_descrs(lib, self_t, idx_t, src_t, out_t):
    return (
        _make_descr(lib, self_t, const=True),
        _make_descr(lib, idx_t, const=True),
        _make_descr(lib, src_t, const=True),
        _make_descr(lib, out_t, const=False),
    )


def prepare(name, spec, data, device_id):
    from harness import Operation

    lib = _load_lib()
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    symbol = data.get("symbol") or spec.get("symbol")
    native_fn = getattr(lib, symbol)

    self_orig, _ = _move_preserving_strided_padding(data["self"], device)
    src_npu, _ = _move_preserving_strided_padding(data["src"], device)
    idx_npu, _ = _move_preserving_strided_padding(data["index"], device)
    dim = int(spec["dim"])
    include_self = bool(spec["include_self"])

    handle = ctypes.c_void_p()
    if lib.aclsparseCreate(ctypes.byref(handle)) != _STATUS_SUCCESS:
        raise RuntimeError("aclsparseCreate failed")

    state = {}

    def reset(phase):
        _destroy_descrs(lib, state.get("descrs", ()))
        state.clear()
        self_work = self_orig.clone()
        out_work = self_work if spec.get("entry") == "inplace" else torch.empty_like(self_work)
        stream_ptr = ctypes.c_void_p(torch.npu.current_stream(device_id).npu_stream)
        lib.aclsparseSetStream(handle, stream_ptr)
        descrs = _create_native_descrs(lib, self_work, idx_npu, src_npu, out_work)
        state.update(self=self_work, out=out_work, descrs=descrs)

    def forward():
        d_self, d_idx, d_src, d_out = state["descrs"]
        st = native_fn(handle, d_self, dim, d_idx, d_src, include_self, d_out)
        if st != _STATUS_SUCCESS:
            raise RuntimeError(f"{symbol} failed with {st}")

    def close():
        _destroy_descrs(lib, state.get("descrs", ()))
        state.clear()
        lib.aclsparseDestroy(handle)

    io_bytes = (
        self_orig.untyped_storage().nbytes()
        + src_npu.untyped_storage().nbytes()
        + idx_npu.untyped_storage().nbytes()
        + (0 if spec.get("entry") == "inplace" else self_orig.numel() * self_orig.element_size())
    )
    reset("forward")
    return Operation(
        phases={"forward": forward},
        reset=reset,
        io_bytes=io_bytes,
        metadata=dict(symbol=symbol, surface="native", reduce=spec["reduce"],
                      entry=spec["entry"], dtype=spec["dtype"], include_self=include_self),
        close=close,
    )
