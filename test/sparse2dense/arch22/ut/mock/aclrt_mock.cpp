// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// the CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You should not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ============================================================================
// aclrt_mock.cpp — aclrt 运行时桩实现（Host 内存语义，真实运行面与签名同 acl/acl_rt.h）。
// 仅实现 op_host 源码引用的 4 个符号；UT 二进制不链接 libascendcl，符号由本桩闭合。
#include "aclrt_mock.h"

#include <acl/acl.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace s2d_ut_mock {
namespace {
std::mutex g_mu;
std::vector<MemcpyRecord> g_memcpy;
std::vector<HostAllocRecord> g_alloc;
std::vector<SyncRecord> g_sync;
std::vector<void *> g_free;
size_t g_memcpySkipCount = 0;
size_t g_memcpyFailBudget = 0;
bool g_syncFail = false;
size_t g_seq = 0;
}  // namespace

void ResetLogs()
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_memcpy.clear();
    g_alloc.clear();
    g_sync.clear();
    g_free.clear();
    g_memcpySkipCount = 0;
    g_memcpyFailBudget = 0;
    g_syncFail = false;
    g_seq = 0;
}

const std::vector<MemcpyRecord> &MemcpyLog()
{
    return g_memcpy;
}

const std::vector<HostAllocRecord> &HostAllocLog()
{
    return g_alloc;
}

const std::vector<SyncRecord> &SyncStreamLog()
{
    return g_sync;
}

const std::vector<void *> &FreeHostLog()
{
    return g_free;
}

void FailNextMemcpy(size_t skip, size_t times)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_memcpySkipCount = skip;
    g_memcpyFailBudget = times;
}

void SetSyncStreamFail(bool fail)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_syncFail = fail;
}

bool InAnyHostAlloc(const void *p, size_t len)
{
    const uintptr_t q = reinterpret_cast<uintptr_t>(p);
    for (const auto &a : g_alloc) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(a.ptr);
        if (q >= b && q + len <= b + a.bytes) {
            return true;
        }
    }
    return false;
}

void RecordMemcpy(void *dst, const void *src, size_t bytes, int kind)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_memcpy.push_back(MemcpyRecord{dst, src, bytes, kind, ++g_seq});
}

void RecordAlloc(void *ptr, size_t bytes)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_alloc.push_back(HostAllocRecord{ptr, bytes});
}

void RecordSync(void *stream, int result)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_sync.push_back(SyncRecord{stream, result, ++g_seq});
}

void RecordFree(void *ptr)
{
    std::lock_guard<std::mutex> lk(g_mu);
    g_free.push_back(ptr);
}

bool TakeMemcpyFault()
{
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_memcpySkipCount > 0UL) {
        --g_memcpySkipCount;
        return false;
    }
    if (g_memcpyFailBudget == 0UL) {
        return false;
    }
    --g_memcpyFailBudget;
    return true;
}

bool SyncShouldFail()
{
    std::lock_guard<std::mutex> lk(g_mu);
    return g_syncFail;
}

}  // namespace s2d_ut_mock

extern "C" {

// 签名与 acl_rt.h L2119 一致
aclError aclrtMallocHost(void **hostPtr, size_t size)
{
    if (hostPtr == nullptr || size == 0UL) {
        return ACL_ERROR_INVALID_PARAM;
    }
    void *p = nullptr;
    if (posix_memalign(&p, 64UL, size) != 0 || p == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;  // 资源不足（与真实接口失败路径同语义）
    }
    *hostPtr = p;
    s2d_ut_mock::RecordAlloc(p, size);
    return ACL_SUCCESS;
}

// 签名与 acl_rt.h L2152 一致
aclError aclrtFreeHost(void *hostPtr)
{
    s2d_ut_mock::RecordFree(hostPtr);
    free(hostPtr);
    return ACL_SUCCESS;
}

// 签名与 acl_rt.h L2249 一致；UT 无设备，D2H/D2D 均按 Host 直拷承接（校验链只用 D2H）。
// 拷贝以 std::copy 承接（长度已校验 count <= destMax、无重叠，位元等价 memcpy）。
// 故障注入优先于参数校验：skip 计数用尽且失败预算仍有余量时直接返回入队
// 失败（不拷贝、不记账）。
aclError aclrtMemcpyAsync(void *dst, size_t destMax, const void *src, size_t count,
    aclrtMemcpyKind kind, aclrtStream stream)
{
    (void)stream;
    if (s2d_ut_mock::TakeMemcpyFault()) {
        return ACL_ERROR_INTERNAL_ERROR;
    }
    if (dst == nullptr || src == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (count > destMax) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (count != 0UL) {
        const char *s = static_cast<const char *>(src);
        std::copy(s, s + count, static_cast<char *>(dst));
    }
    s2d_ut_mock::RecordMemcpy(dst, src, count, static_cast<int>(kind));
    return ACL_SUCCESS;
}

// 签名与 acl_rt.h L2755 一致；UT 同步即返回（拷贝已在 Host 内完成）。
// 调用一律记账（含故障注入失败），供「失败路径仍同步流」语义断言。
aclError aclrtSynchronizeStream(aclrtStream stream)
{
    const aclError result = s2d_ut_mock::SyncShouldFail() ? ACL_ERROR_INTERNAL_ERROR : ACL_SUCCESS;
    s2d_ut_mock::RecordSync(stream, result);
    return result;
}

}  // extern "C"
