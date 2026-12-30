# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Compile the production arch22 host code with ACL/launcher stand-ins.

Run with python3 test/host/test_gather_arch22.py (requires g++, no CANN/NPU).
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def without_includes(path):
    return "\n" + "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                            if not line.lstrip().startswith(("#include", "#pragma once"))) + "\n"


STUBS = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>
using aclDataType = int;
using aclsparseIndexBase_t = int;
using aclsparseStatus_t = int;
using aclError = int;
constexpr int ACL_SUCCESS=0, ACL_FLOAT=1, ACL_FLOAT16=2, ACL_BF16=3, ACL_COMPLEX64=4;
constexpr int ACL_SPARSE_STATUS_SUCCESS=0, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR=1;
constexpr int ACL_SPARSE_STATUS_INVALID_VALUE=2, ACL_SPARSE_STATUS_INTERNAL_ERROR=3;
constexpr int ACL_SPARSE_STATUS_NOT_SUPPORTED=4, ACL_SPARSE_INDEX_32I=0;
constexpr int ACL_SPARSE_INDEX_BASE_ZERO=0, ACL_SPARSE_INDEX_BASE_ONE=1;
constexpr int ACL_DEV_ATTR_VECTOR_CORE_NUM=0, ACL_MEMCPY_DEVICE_TO_HOST=0;
#define OP_LOGE(...) ((void)0)
#define OP_LOGD(...) ((void)0)
#define OP_LOGW(...) ((void)0)
#define CHECK_ACL(call) do { if ((call) != 0) return ACL_SPARSE_STATUS_INTERNAL_ERROR; } while (0)
#define GM_ADDR uint8_t *
struct aclsparseContext { void *stream=nullptr; };
using aclsparseHandle_t = aclsparseContext *;
struct aclsparseDnVecDescr {
    uint32_t signature=kDnVecSignature;
    uint64_t nums=1; void *values=nullptr; int64_t stride=1; aclDataType valueType=ACL_FLOAT;
};
struct aclsparseSpVecDescr {
    uint32_t signature=kSpVecSignature;
    uint64_t size=1, nnz=1; void *indices=nullptr, *values=nullptr;
    int idxType=ACL_SPARSE_INDEX_32I; aclsparseIndexBase_t idxBase=0; aclDataType valueType=ACL_FLOAT;
};
using aclsparseConstDnVecDescr_t = const aclsparseDnVecDescr *;
using aclsparseSpVecDescr_t = aclsparseSpVecDescr *;
int device=0, queryRet=0, queries=0, copies=0, launches=0;
int64_t cores=32;
int aclrtGetDevice(int32_t *out) { *out=device; return 0; }
int aclrtGetDeviceInfo(int32_t, int, int64_t *out) { ++queries; *out=cores; return queryRet; }
int aclrtMemcpy(void *out, size_t, const void *in, size_t n, int) {
    ++copies; std::memcpy(out,in,n); return 0;
}
void *aclsparseGetEffectiveWorkspace(aclsparseContext *h) { return h; }
size_t aclsparseGetEffectiveWorkspaceSize(aclsparseContext *) { return 1; }
'''

CASES = r'''
void gather_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, const GatherTilingData &, uint32_t blocks, void *) {
    assert(blocks>0 && blocks<=GATHER_MAX_CORE_NUM); ++launches;
}
void CheckTileSizes() {
    GatherTilingData tiling{};
    ++device; cores=40;
    assert(ComputeGatherTiling(tiling,512,1024,ACL_FLOAT,0)==ACL_SPARSE_STATUS_SUCCESS);
    assert(tiling.blockNum==40 && tiling.tileNn==16);
    for (uint32_t c=0;c<tiling.blockNum;++c) {
        assert(tiling.coreNnzCount[c]<=tiling.tileNn);
    }
    ++device; cores=1;
    for (int type : {ACL_FLOAT16, ACL_BF16, ACL_FLOAT, ACL_COMPLEX64}) {
        const uint32_t elem=ValueElemBytes(type);
        const uint32_t minY=(GATHER_UB_BUDGET_BYTES-GATHER_TILE_NN_MAX*(8+elem))/elem;
        for (uint32_t count=1;count<=8193;++count) {
            assert(ComputeGatherTiling(tiling,count,minY,type,0)==ACL_SPARSE_STATUS_SUCCESS);
            const uint32_t tile=tiling.tileNn;
            assert(tile>=8 && tile<=4096 && (tile&(tile-1))==0);
            assert(tile>=std::min(count,4096U));
            assert(tile==8 || tile/2<count);
            const uint32_t queueBytes=8*tile+((tile*elem+31)&~31U);
            const uint32_t yCap=((GATHER_UB_BUDGET_BYTES-queueBytes)/elem)&~15U;
            assert(minY<=yCap && queueBytes+minY*elem<=GATHER_UB_BUDGET_BYTES);
            assert(ComputeGatherTiling(tiling,count,minY+1,type,0)==ACL_SPARSE_STATUS_SUCCESS);
            uint32_t originalTile=4096;
            while (originalTile>count && originalTile>8) { originalTile>>=1; }
            assert(tiling.tileNn==originalTile);
        }
        assert(ComputeGatherTiling(tiling,UINT32_MAX,INT64_MAX,type,0)==ACL_SPARSE_STATUS_SUCCESS);
        assert(tiling.tileNn==4096);
    }
}
int main() {
    GatherTilingData invalid{};
    assert(ComputeGatherTiling(invalid,1,1,-1,0)==ACL_SPARSE_STATUS_NOT_SUPPORTED);
    assert(queries==0);
    aclsparseContext handle;
    float value=1;
    float output[2]={};
    int32_t indices[]={0,0};
    aclsparseDnVecDescr y; y.values=&value;
    aclsparseSpVecDescr x; x.indices=indices; x.values=output;
    assert(aclsparseGather(&handle,nullptr,&x)==ACL_SPARSE_STATUS_INVALID_VALUE);
    assert(aclsparseGather(&handle,&y,nullptr)==ACL_SPARSE_STATUS_INVALID_VALUE);
    x.nnz=0;
    assert(aclsparseGather(&handle,&y,&x)==ACL_SPARSE_STATUS_SUCCESS);
    y.signature=kSpVecSignature;
    assert(aclsparseGather(&handle,&y,&x)==ACL_SPARSE_STATUS_INVALID_VALUE);
    y.signature=kDnVecSignature;
    x.signature=kDnVecSignature;
    assert(aclsparseGather(&handle,&y,&x)==ACL_SPARSE_STATUS_INVALID_VALUE);
    assert(queries==0 && copies==0 && launches==0);
    auto raw = [&](int64_t nnz, int64_t len=1) {
        return aclsparseGatherRaw(&handle,&value,len,ACL_FLOAT,indices,output,nnz,0);
    };
    for (int64_t bad : {0LL, -1LL, 4294967296LL}) {
        ++device; cores=bad;
        assert(raw(1)==ACL_SPARSE_STATUS_INTERNAL_ERROR);
        assert(copies==0 && launches==0);
        cores=32;
        assert(raw(2)==ACL_SPARSE_STATUS_SUCCESS); // duplicate indices, nnz > y_len
        copies=launches=0;
    }
    ++device; queryRet=1;
    assert(raw(1)==ACL_SPARSE_STATUS_INTERNAL_ERROR);
    assert(copies==0 && launches==0);
    queryRet=0; cores=32;
    int previous=queries;
    assert(raw(2)==ACL_SPARSE_STATUS_SUCCESS && queries==previous+1);
    assert(raw(2)==ACL_SPARSE_STATUS_SUCCESS && queries==previous+1); // successful query cached
    CheckTileSizes();
}
'''


def descriptor_signature_declarations():
    """Mirror signature declarations from the production common header.

    The host regression deliberately builds without CANN headers. Reading the
    canonical enum keeps this standalone stub independent of duplicated numeric
    literals while still failing loudly when the production names change.
    """
    header = ROOT / "sparse/common/aclsparse_descr_internal.h"
    text = header.read_text(encoding="utf-8")
    declarations = []
    for name in ("kDnVecSignature", "kSpVecSignature"):
        match = re.search(rf"^\s*{re.escape(name)}\s*=\s*(0x[0-9A-Fa-f]+|[0-9]+)\s*,?\s*$",
                          text, flags=re.MULTILINE)
        if match is None:
            raise AssertionError(f"{name} is missing from {header}")
        declarations.append(f"constexpr uint32_t {name}={match.group(1)};")
    return "#include <cstdint>\n" + "\n".join(declarations) + "\n"


class GatherHostTest(unittest.TestCase):
    def test_core_query_recovery(self):
        compiler = shutil.which("g++")
        if compiler is None:
            raise RuntimeError("g++ is required to compile the Gather host regression")
        compiler = str(Path(compiler).absolute())
        op = ROOT / "sparse/gather/arch22"
        source = (descriptor_signature_declarations() + STUBS
                  + without_includes(op / "gather_tiling_data.h")
                  + without_includes(op / "gather_kernel.h")
                  + without_includes(op / "gather_host.cpp") + CASES)
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / "gather.cpp"
            binary = Path(directory) / "gather"
            cpp.write_text(source, encoding="utf-8")
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            str(cpp), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
