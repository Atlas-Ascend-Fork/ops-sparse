# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile production workspace helpers with context-aware ACL stand-ins."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "sparse/common"


def strip_includes(source):
    return "\n".join(line for line in source.splitlines()
                     if not line.lstrip().startswith(("#include", "#pragma once")))


STUBS = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <new>
#include <vector>
using aclrtContext=void*; using aclrtStream=void*; using aclrtEvent=void*;
using aclsparseHandle_t=void*; using aclsparseStatus_t=int; using aclError=int;
using aclsparsePointerMode_t=int;
using aclmdlRICaptureStatus=int; using aclmdlRI=void*;
constexpr int ACL_MODEL_RI_CAPTURE_STATUS_NONE=0;
int captureMode=0;
int aclrtCtxGetCurrentDefaultStream(void **s) { *s=reinterpret_cast<void*>(99); return 0; }
int aclmdlRICaptureGetInfo(void *, int *mode, void **) { *mode=captureMode; return 0; }
constexpr int ACL_SUCCESS=0, ACL_MEM_MALLOC_HUGE_FIRST=0, ACL_SPARSE_POINTER_MODE_HOST=0;
constexpr int ACL_EVENT_CAPTURE_STREAM_PROGRESS=1;
constexpr int ACL_SPARSE_STATUS_SUCCESS=0, ACL_SPARSE_STATUS_INVALID_VALUE=1;
constexpr int ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR=2, ACL_SPARSE_STATUS_INTERNAL_ERROR=3;
constexpr int ACL_SPARSE_STATUS_ALLOC_FAILED=4, ACL_SPARSE_STATUS_EXECUTION_FAILED=5;
constexpr int ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES=6;
void *current=reinterpret_cast<void*>(1), *owner=current;
void *stream=reinterpret_cast<void*>(2), *old=reinterpret_cast<void*>(3);
void *other=reinterpret_cast<void*>(4), *next=reinterpret_cast<void*>(6), *dead=nullptr;
bool failSync=false, failFree=false, failGetContext=false, failRecord=false, failOnce=false;
bool failCreate=false, failEventSync=false, failDestroy=false;
int failRestore=0, creates=0, records=0, destroys=0, frees=0;
std::map<aclrtEvent,aclrtContext> events;
std::vector<aclrtStream> synchronizedStreams;
std::vector<aclrtContext> synchronizedContexts, freedContexts;
int aclrtGetCurrentContext(void **out) { *out=current; return failGetContext; }
int aclrtSetCurrentContext(void *ctx) {
    if(failRestore && ctx==other) { --failRestore; return 1; }
    current=ctx; return 0;
}
int aclrtSynchronizeStream(void *s) {
    assert(!dead || s!=dead); synchronizedStreams.push_back(s); return failSync;
}
int aclrtFree(void *) { ++frees; freedContexts.push_back(current); return failFree; }
int aclrtMalloc(void **p, size_t, int) { *p=reinterpret_cast<void*>(5); return 0; }
int aclrtCreateEventExWithFlag(void **e, uint32_t flags) {
    assert(flags==ACL_EVENT_CAPTURE_STREAM_PROGRESS); ++creates; if(failCreate) return 1;
    *e=reinterpret_cast<void*>(100+creates); events[*e]=current; return 0;
}
int aclrtRecordEvent(void *e, void *) {
    assert(events.at(e)==current); ++records;
    if (failOnce) { failOnce=false; return 1; }
    return failRecord;
}
int aclrtSynchronizeEvent(void *e) {
    assert(events.at(e)==current); synchronizedContexts.push_back(current); return failEventSync;
}
int aclrtSynchronizeDevice() { assert(false); return 1; }
int aclrtDestroyEvent(void *e) {
    assert(events.at(e)==current); ++destroys; if(failDestroy) return 1;
    events.erase(e); return 0;
}
"""

CASES = r"""
void init(aclsparseContext &h) {
    h.default_workspace=old; h.default_workspace_size=16; h.default_workspace_context=owner;
}
void use(aclsparseContext &h) {
    WorkspaceLease lease; assert(lease.Get(&h)==h.default_workspace); lease.MarkSubmitted(); assert(lease.Finish()==0);
}
int main() {
    aclsparseContext h; init(h); void *pointer=nullptr; size_t size=0;
    assert(aclsparseGetWorkspace(&h,&pointer,&size)==0 && pointer==old && size==16);
    failGetContext=true;
    assert(aclsparseGetEffectiveWorkspace(&h)==old);
    assert(aclsparseEnsureDefaultWorkspace(&h,8)==0 && creates==0);
    failGetContext=false;
    h.use_user_workspace=true; h.user_workspace=next; h.user_workspace_size=8;
    { WorkspaceLease lease; assert(lease.Get(&h)==next && lease.Finish()==0); }
    assert(aclsparseEnsureDefaultWorkspace(&h,32)==ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES);
    assert(creates==0 && records==0); h.use_user_workspace=false;
    assert(aclsparseSetStream(&h,stream)==0); use(h); use(h);
    assert(creates==1 && records==2 && synchronizedContexts.empty() && synchronizedStreams.empty());
    assert(aclsparseSetStream(&h,next)==0); use(h);
    assert(creates==1 && synchronizedContexts.size()==1);
    // A -> B -> A without a submission on B still changes the epoch.
    assert(aclsparseSetStream(&h,stream)==0 && aclsparseSetStream(&h,next)==0); use(h);
    assert(synchronizedContexts.size()==2);
    { WorkspaceLease lease; assert(lease.Get(&h)==old); }
    assert(records==4); // Host rejection did not submit work or replace the previous completion event.
    dead=next; assert(aclsparseSetStream(&h,stream)==0);
    assert(aclsparseEnsureDefaultWorkspace(&h,32)==0);
    assert(synchronizedContexts.size()==3 && synchronizedStreams.empty() && frees==1);
    assert(creates==1 && destroys==0); // Growth retains the completed event.
    use(h); assert(creates==1);
    assert(freedContexts==std::vector<aclrtContext>{owner});
    // SpSM Solve reuses the Analysis buffer without a host wait.
    const auto plan=h.workspaceGeneration;
    const auto waits=synchronizedContexts.size();
    { WorkspaceLease lease; assert(lease.Get(&h,plan)==h.default_workspace && lease.Finish()==0); }
    assert(synchronizedContexts.size()==waits);
    h.use_user_workspace=true;
    { WorkspaceLease lease; assert(lease.Get(&h,plan)==h.default_workspace); }
    h.use_user_workspace=false;
    failGetContext=true;
    { WorkspaceLease lease; assert(!lease.Get(&h,plan) && lease.Status()==ACL_SPARSE_STATUS_EXECUTION_FAILED); }
    failGetContext=false;
    assert(aclsparseSetStream(&h,nullptr)==0 && aclsparseSetStream(&h,stream)==0);
    { WorkspaceLease lease; assert(lease.Get(&h,plan)==h.default_workspace); }
    assert(synchronizedContexts.size()==waits+1 && h.workspaceGeneration==plan);
    { WorkspaceLease lease; assert(lease.Get(&h)==h.default_workspace); }
    assert(h.workspaceGeneration==plan);
    failFree=true;
    assert(aclsparseEnsureDefaultWorkspace(&h,64)!=0);
    { WorkspaceLease lease; assert(lease.Get(&h,plan)==h.default_workspace); }
    failFree=false;
    assert(aclsparseEnsureDefaultWorkspace(&h,64)==0);
    { WorkspaceLease lease; assert(lease.Get(&h,plan)==nullptr); }
    use(h);
    const auto newPlan=h.workspaceGeneration;
    use(h);
    { WorkspaceLease lease; assert(lease.Get(&h,newPlan)==nullptr); }
}
"""

DEFAULT_CONTEXT_GROWTH = r"""
void init(aclsparseContext &h) {
    h.default_workspace=old; h.default_workspace_size=16; h.default_workspace_context=owner;
}
int main() {
    auto *h=new aclsparseContext; init(*h);
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); assert(lease.Finish()==0); }
    current=other;
    { WorkspaceLease lease; assert(lease.Get(h)==old && current==other); lease.MarkSubmitted(); assert(lease.Finish()==0); }
    assert((synchronizedContexts==std::vector<aclrtContext>{owner}));
    assert(creates==2 && destroys==1);
    current=owner; assert(aclsparseDestroy(h)==0 && current==owner);
    assert((synchronizedContexts==std::vector<aclrtContext>{owner,other}));
    assert(events.empty() && freedContexts==std::vector<aclrtContext>{owner});
    aclsparseContext retry; init(retry);
    { WorkspaceLease lease; assert(lease.Get(&retry)==old); lease.MarkSubmitted(); }
    current=other; failRestore=1; auto count=synchronizedContexts.size();
    { WorkspaceLease lease; assert(lease.Get(&retry)==nullptr && lease.Finish()!=0); }
    assert(current==other && retry.default_workspace==old);
    assert(synchronizedContexts.size()==count+1);
    { WorkspaceLease lease; assert(lease.Get(&retry)==old); lease.MarkSubmitted(); assert(lease.Finish()==0); }
    assert(synchronizedContexts.size()==count+1);
    assert(aclsparseEnsureDefaultWorkspace(&retry,32)==0 && current==other);
}
"""

DEFAULT_CONTEXT_SWITCH = r"""
int main() {
    auto *h=new aclsparseContext;
    h->default_workspace=old; h->default_workspace_size=16; h->default_workspace_context=owner;
    assert(aclsparseSetStream(h,stream)==0); failCreate=true;
    captureMode=1;
    const auto epoch=h->workspaceGeneration;
    assert(aclsparseEnsureDefaultWorkspace(h,32)!=0 && h->default_workspace==old);
    assert(h->default_workspace_size==16 && h->workspaceGeneration==epoch && frees==0);
    { WorkspaceLease lease; assert(!lease.Get(h) && lease.Finish()!=0); }
    h->use_user_workspace=true; h->user_workspace=other;
    { WorkspaceLease lease; assert(lease.Get(h)==other && lease.Finish()==0); }
    h->use_user_workspace=false; captureMode=0;
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); lease.MarkCompleted(); }
    assert(creates==0 && records==0 && synchronizedStreams.empty());
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); assert(lease.Finish()==0); }
    assert(synchronizedStreams==std::vector<aclrtStream>{stream});
    synchronizedStreams.clear();
    failCreate=false;
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); assert(lease.Finish(1)==1); }
    assert(aclsparseSetStream(h,next)==0); failEventSync=true;
    { WorkspaceLease lease; assert(lease.Get(h)==nullptr && lease.Finish()!=0); }
    failEventSync=false; failRecord=true;
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); assert(lease.Finish()==0); }
    assert(synchronizedStreams==std::vector<aclrtStream>{next});
    failRecord=false; failOnce=true; failSync=true; failEventSync=true;
    { WorkspaceLease lease; assert(lease.Get(h)==old); lease.MarkSubmitted(); assert(lease.Finish()!=0); }
    assert(aclsparseEnsureDefaultWorkspace(h,32)!=0 && h->default_workspace==old && frees==0);
    failEventSync=false; failSync=false;
    assert(aclsparseEnsureDefaultWorkspace(h,32)==0 && frees==1);
    { WorkspaceLease lease; assert(lease.Get(h)==h->default_workspace); lease.MarkSubmitted(); }
    failEventSync=true;
    assert(aclsparseEnsureDefaultWorkspace(h,64)!=0 && frees==1);
    failEventSync=false; current=other; failRestore=1;
    auto count=synchronizedContexts.size();
    assert(aclsparseEnsureDefaultWorkspace(h,64)!=0 && frees==1 && current==other);
    assert(synchronizedContexts.size()==count+1);
    failFree=true;
    assert(aclsparseEnsureDefaultWorkspace(h,64)!=0 && frees==2);
    assert(synchronizedContexts.size()==count+1);
    failFree=false; assert(aclsparseEnsureDefaultWorkspace(h,64)==0);
    failGetContext=true; auto recorded=records;
    { WorkspaceLease lease; assert(lease.Get(h)==nullptr && lease.Finish()!=0); }
    assert(records==recorded); failGetContext=false;
    { WorkspaceLease lease; assert(lease.Get(h)==h->default_workspace); lease.MarkSubmitted(); }
    failDestroy=true; assert(aclsparseDestroy(h)!=0);
    assert(!h->default_workspace && h->workspaceDone);
    count=synchronizedContexts.size(); failDestroy=false;
    assert(aclsparseDestroy(h)==0 && synchronizedContexts.size()==count);
    h=new aclsparseContext;
    assert(aclsparseSetStream(h,stream)==0 && aclsparseEnsureDefaultWorkspace(h,16)==0);
    failRecord=true; failSync=true;
    { WorkspaceLease lease; assert(lease.Get(h)); lease.MarkSubmitted(); assert(lease.Finish()!=0); }
    assert(aclsparseSetStream(h,next)!=0 && aclsparseEnsureDefaultWorkspace(h,32)!=0);
    assert(aclsparseDestroy(h)!=0 && h->default_workspace);
    failSync=false;
    assert(aclsparseDestroy(h)==0);
    h=new aclsparseContext;
    failRecord=false; failEventSync=true;
    assert(aclsparseSetStream(h,stream)==0 && aclsparseEnsureDefaultWorkspace(h,16)==0);
    { WorkspaceLease lease; assert(lease.Get(h)); lease.MarkSubmitted(); }
    count=synchronizedStreams.size();
    assert(aclsparseDestroy(h)==0 && synchronizedStreams.size()==count+1);
}
"""


def run_probe(cases=CASES):
    compiler = shutil.which("g++")
    if compiler is None:
        raise unittest.SkipTest("g++ is required")
    header = strip_includes((COMMON / "aclsparse_handle_internal.h").read_text(encoding="utf-8"))
    source = (COMMON / "aclsparse_auxiliary.cpp").read_text(encoding="utf-8")
    helpers = strip_includes(source.split('extern "C" {', 1)[0])
    lifecycle = source.split("aclsparseStatus_t aclsparseDestroy(", 1)[1].split(
        "aclsparseStatus_t aclsparseGetStream(", 1)[0]
    helpers += "\naclsparseStatus_t aclsparseDestroy(" + lifecycle
    query = source.split("aclsparseStatus_t aclsparseGetWorkspace(", 1)[1].split(
        "aclsparseStatus_t aclsparseGetVersion(", 1)[0]
    helpers += "\naclsparseStatus_t aclsparseGetWorkspace(" + query
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "probe.cpp").write_text(STUBS + header + helpers + cases, encoding="utf-8")
        binary = path / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Wno-unused-function",
                        str(path / "probe.cpp"), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


class WorkspaceGrowthTest(unittest.TestCase):
    def test_workspace_lifecycle(self):
        run_probe()

    def test_default_context_growth_and_destroy(self):
        run_probe(DEFAULT_CONTEXT_GROWTH)

    def test_restore_and_destroy_retries(self):
        run_probe(DEFAULT_CONTEXT_SWITCH)


if __name__ == "__main__":
    unittest.main()
