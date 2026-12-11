/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Attribute public AscendCL allocation requests made by the sparse library and the uncached NPU allocator.
#include <acl/acl.h>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <unistd.h>

namespace {
std::mutex fileMutex;
std::FILE *rawLog = nullptr;
std::atomic<bool> enabled{false};
std::atomic<uint64_t> serial{0};
thread_local unsigned nesting = 0;
int ioError = 0;
uint64_t Now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
template <typename Fn> Fn Resolve(const char *name)
{
    void *symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        void *handle = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (handle) symbol = dlsym(handle, name);
    }
    if (!symbol) {
        std::fprintf(stderr, "unresolved real AscendCL symbol %s: %s\n", name, dlerror());
        std::abort();
    }
    return reinterpret_cast<Fn>(symbol);
}
void Record(int op, void *ptr, size_t size, uint64_t start)
{
    static auto getDevice = Resolve<decltype(&aclrtGetDevice)>("aclrtGetDevice");
    int device = -1;
    aclError rc = getDevice(&device);
    std::lock_guard<std::mutex> lock(fileMutex);
    if (rawLog && (rc || !ptr || device < 0 || std::fprintf(rawLog,
        "%i,1,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIuPTR ",%zu,%u,%d,0\n",
        op, ++serial, start, Now(), reinterpret_cast<uintptr_t>(ptr), size, unsigned(getpid()), device) < 0)) {
        ioError = -2;
    }
}
using AllocFn = aclError (*)(void **, size_t, aclrtMemMallocPolicy);
aclError Allocation(AllocFn real, void **ptr, size_t size, aclrtMemMallocPolicy policy)
{
    if (!enabled.load()) return real(ptr, size, policy);
    ++nesting;
    const auto start = Now();
    aclError rc = real(ptr, size, policy);
    if (nesting == 1 && rc == ACL_SUCCESS) Record(0, *ptr, size, start);
    --nesting;
    return rc;
}
}

extern "C" aclError aclrtMalloc(void **ptr, size_t size, aclrtMemMallocPolicy policy)
{
    static auto real = Resolve<AllocFn>("aclrtMalloc");
    return Allocation(real, ptr, size, policy);
}
extern "C" aclError aclrtMallocAlign32(void **ptr, size_t size, aclrtMemMallocPolicy policy)
{
    static auto real = Resolve<AllocFn>("aclrtMallocAlign32");
    return Allocation(real, ptr, size, policy);
}
extern "C" aclError aclrtMallocCached(void **ptr, size_t size, aclrtMemMallocPolicy policy)
{
    static auto real = Resolve<AllocFn>("aclrtMallocCached");
    return Allocation(real, ptr, size, policy);
}
extern "C" aclError aclrtFree(void *ptr)
{
    static auto real = Resolve<decltype(&aclrtFree)>("aclrtFree");
    if (!enabled.load()) return real(ptr);
    ++nesting;
    const auto start = Now();
    aclError rc = real(ptr);
    if (nesting == 1 && rc == ACL_SUCCESS && ptr) Record(1, ptr, 0, start);
    --nesting;
    return rc;
}
extern "C" int ccsr_mem_start(const char *path)
{
    std::lock_guard<std::mutex> lock(fileMutex);
    if (rawLog) return -4;
    rawLog = std::fopen(path, "wx");
    if (!rawLog) return -5;
    std::fputs("op,kind,correlation,start,end,address,bytes,pid,device,stream\n", rawLog);
    ioError = 0;
    enabled.store(true);
    return 0;
}
extern "C" int ccsr_mem_time(uint64_t *out)
{
    *out = Now();
    return 0;
}
extern "C" int ccsr_mem_stop(size_t *dropped)
{
    std::lock_guard<std::mutex> lock(fileMutex);
    if (!rawLog) return -4;
    enabled.store(false);
    *dropped = 0;
    if (std::fclose(rawLog)) ioError = -1;
    rawLog = nullptr;
    return ioError;
}
extern "C" const char *ccsr_mem_method() { return "AscendCL public allocation interposer"; }

extern "C" int ccsr_mem_context(aclrtContext *out)
{
    static auto real = Resolve<decltype(&aclrtGetCurrentContext)>("aclrtGetCurrentContext");
    return real(out);
}
extern "C" int ccsr_mem_bind(aclrtContext context)
{
    static auto real = Resolve<decltype(&aclrtSetCurrentContext)>("aclrtSetCurrentContext");
    return real(context);
}
extern "C" int ccsr_mem_info(size_t *freeBytes, size_t *totalBytes)
{
    static auto real = Resolve<decltype(&aclrtGetMemInfo)>("aclrtGetMemInfo");
    return real(ACL_HBM_MEM, freeBytes, totalBytes);
}
