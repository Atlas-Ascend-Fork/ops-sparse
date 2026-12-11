# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check coverage of one raw ACL allocation and a real torch_npu backing allocation."""
import argparse
import csv
import ctypes as ct
import logging
import os
from pathlib import Path

import torch
import torch_npu

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("library", type=Path)
parser.add_argument("raw_csv", type=Path)
parser.add_argument("--device", type=int, default=0)
args = parser.parse_args()
torch.npu.set_device(args.device)
torch.npu.current_stream(args.device).synchronize()
trace = ct.CDLL(str(args.library.resolve()))
# Ask the default ELF lookup scope so LD_PRELOAD interposition also covers this probe.
real_acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
acl = ct.CDLL(None)
acl.aclrtMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_int]
acl.aclrtFree.argtypes = [ct.c_void_p]
ptr = ct.c_void_p()
dropped = ct.c_size_t()


def check(result, name):
    if result:
        raise RuntimeError(f"{name} returned {result}")


def _find_matches(records, target_addr, target_size):
    found = []
    for rec in records:
        if rec["op"] != 0:
            continue
        if rec["address"] <= target_addr and target_addr + target_size <= rec["address"] + rec["bytes"]:
            found.append(rec)
    return found


def _has_release(records, alloc):
    for rec in records:
        if rec["op"] == 1 and rec["address"] == alloc["address"] and rec["start"] >= alloc["start"]:
            return True
    return False


logging.basicConfig(level=logging.INFO, format="%(message)s")
check(trace.ccsr_mem_start(os.fsencode(args.raw_csv)), "msPTI start")
try:
    check(acl.aclrtMalloc(ct.byref(ptr), 65536, 0), "aclrtMalloc")
    tensor = torch.empty(123457, dtype=torch.uint8, device=f"npu:{args.device}")
    torch_addr = tensor.data_ptr()
    del tensor
    torch.npu.synchronize(args.device)
    check(acl.aclrtFree(ptr), "aclrtFree")
finally:
    check(trace.ccsr_mem_stop(ct.byref(dropped)), "msPTI stop")
if dropped.value:
    raise RuntimeError(f"msPTI dropped {dropped.value} records")
with args.raw_csv.open() as stream:
    rows = [dict((k, int(v)) for k, v in row.items()) for row in csv.DictReader(stream)]
device = [r for r in rows if r["pid"] == os.getpid() and r["device"] == args.device and r["kind"] == 1]
for label, address, size in (("aclrtMalloc", ptr.value, 65536), ("torch.empty", torch_addr, 123457)):
    matches = _find_matches(device, address, size)
    if len(matches) != 1 or not _has_release(device, matches[0]):
        raise RuntimeError(f"allocation/release missing for {label}; address={address} raw={args.raw_csv}")
    logging.info("%s allocation and release seen at %#x; %s backing bytes", label, address, matches[0]["bytes"])
logging.info("memory probe passed, raw file: %s", args.raw_csv)
