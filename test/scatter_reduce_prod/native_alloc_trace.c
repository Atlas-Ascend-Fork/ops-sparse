/**
 * ----------------------------------------------------------------------------------------------------------
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ----------------------------------------------------------------------------------------------------------
 */
/*
 * Lightweight LD_PRELOAD native HBM allocation tracer for Ascend ACL runtime.
 * Intercepts aclrtMalloc / aclrtMallocAlign32 / aclrtFree to record true
 * process-wide native-inclusive current & peak device memory (in bytes)
 * across both PyTorch caching allocator blocks and library/CANN native buffers.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int aclError;
typedef int aclrtMemMallocPolicy;

typedef aclError (*fn_aclrtMalloc)(void **devPtr, size_t size, aclrtMemMallocPolicy policy);
typedef aclError (*fn_aclrtMallocAlign32)(void **devPtr, size_t size, aclrtMemMallocPolicy policy);
typedef aclError (*fn_aclrtFree)(void *devPtr);

typedef struct {
    void *ptr;
    size_t size;
} AllocRec;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static AllocRec *g_recs = NULL;
static size_t g_rec_count = 0;
static size_t g_rec_cap = 0;
static uint64_t g_cur_bytes = 0;
static uint64_t g_peak_bytes = 0;
static uint64_t g_malloc_calls = 0;
static uint64_t g_free_calls = 0;

static void record_alloc(void *ptr, size_t size)
{
    if (!ptr) {
        return;
    }
    pthread_mutex_lock(&g_mu);
    if (g_rec_count == g_rec_cap) {
        size_t new_cap = g_rec_cap ? g_rec_cap * 2 : 4096;
        AllocRec *n = (AllocRec *)realloc(g_recs, new_cap * sizeof(AllocRec));
        if (n) {
            g_recs = n;
            g_rec_cap = new_cap;
        }
    }
    if (g_rec_count < g_rec_cap) {
        g_recs[g_rec_count].ptr = ptr;
        g_recs[g_rec_count].size = size;
        g_rec_count++;
    }
    g_cur_bytes += (uint64_t)size;
    if (g_cur_bytes > g_peak_bytes) {
        g_peak_bytes = g_cur_bytes;
    }
    g_malloc_calls++;
    pthread_mutex_unlock(&g_mu);
}

static void record_free(void *ptr)
{
    if (!ptr) {
        return;
    }
    pthread_mutex_lock(&g_mu);
    for (size_t i = g_rec_count; i > 0; --i) {
        if (g_recs[i - 1].ptr == ptr) {
            size_t sz = g_recs[i - 1].size;
            g_recs[i - 1] = g_recs[g_rec_count - 1];
            g_rec_count--;
            if (g_cur_bytes >= sz) {
                g_cur_bytes -= sz;
            } else {
                g_cur_bytes = 0;
            }
            break;
        }
    }
    g_free_calls++;
    pthread_mutex_unlock(&g_mu);
}

aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy)
{
    static fn_aclrtMalloc real_fn = NULL;
    if (!real_fn) {
        real_fn = (fn_aclrtMalloc)dlsym(RTLD_NEXT, "aclrtMalloc");
    }
    aclError ret = real_fn(devPtr, size, policy);
    if (ret == 0 && devPtr && *devPtr) {
        record_alloc(*devPtr, size);
    }
    return ret;
}

aclError aclrtMallocAlign32(void **devPtr, size_t size, aclrtMemMallocPolicy policy)
{
    static fn_aclrtMallocAlign32 real_fn = NULL;
    if (!real_fn) {
        real_fn = (fn_aclrtMallocAlign32)dlsym(RTLD_NEXT, "aclrtMallocAlign32");
    }
    aclError ret = real_fn(devPtr, size, policy);
    if (ret == 0 && devPtr && *devPtr) {
        record_alloc(*devPtr, size);
    }
    return ret;
}

aclError aclrtFree(void *devPtr)
{
    static fn_aclrtFree real_fn = NULL;
    if (!real_fn) {
        real_fn = (fn_aclrtFree)dlsym(RTLD_NEXT, "aclrtFree");
    }
    record_free(devPtr);
    return real_fn(devPtr);
}

void native_trace_reset_peak(void)
{
    pthread_mutex_lock(&g_mu);
    g_peak_bytes = g_cur_bytes;
    pthread_mutex_unlock(&g_mu);
}

uint64_t native_trace_current_bytes(void)
{
    pthread_mutex_lock(&g_mu);
    uint64_t v = g_cur_bytes;
    pthread_mutex_unlock(&g_mu);
    return v;
}

uint64_t native_trace_peak_bytes(void)
{
    pthread_mutex_lock(&g_mu);
    uint64_t v = g_peak_bytes;
    pthread_mutex_unlock(&g_mu);
    return v;
}

uint64_t native_trace_malloc_calls(void)
{
    pthread_mutex_lock(&g_mu);
    uint64_t v = g_malloc_calls;
    pthread_mutex_unlock(&g_mu);
    return v;
}

uint64_t native_trace_free_calls(void)
{
    pthread_mutex_lock(&g_mu);
    uint64_t v = g_free_calls;
    pthread_mutex_unlock(&g_mu);
    return v;
}
