/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Collect process-local device allocation and release events for the official memory case.
#include <mspti_activity.h>

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {
std::FILE *rawLog = nullptr;
std::atomic<int> failure{0};
std::mutex logMutex;
bool callbacksReady = false;

void Request(uint8_t **buffer, size_t *size, size_t *limit)
{
    *size = 1024 * 1024;
    *limit = 0;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer) {
        *size = 0;
        failure.store(-1);
    }
}

void Complete(uint8_t *buffer, size_t, size_t valid)
{
    std::lock_guard<std::mutex> lock(logMutex);
    msptiActivity *record = nullptr;
    while (valid) {
        const auto status = msptiActivityGetNextRecord(buffer, valid, &record);
        if (status == MSPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (status != MSPTI_SUCCESS || !rawLog || !record || record->kind != MSPTI_ACTIVITY_KIND_MEMORY) {
            failure.store(-2);
            break;
        }
        const auto *m = reinterpret_cast<const msptiActivityMemory *>(record);
        if (std::fprintf(rawLog, "%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u,%u,%u\n",
                         unsigned(m->memoryOperationType), unsigned(m->memoryKind), m->correlationId, m->start,
                         m->end, m->address, m->bytes, m->processId, m->deviceId, m->streamId) < 0) {
            failure.store(-3);
        }
    }
    std::free(buffer);
}
}

extern "C" int ccsr_mem_start(const char *path)
{
    if (rawLog) return -4;
    rawLog = std::fopen(path, "wx");
    if (!rawLog) return -5;
    std::fputs("op,kind,correlation,start,end,address,bytes,pid,device,stream\n", rawLog);
    failure.store(0);
    int rc = 0;
    if (!callbacksReady) {
        rc = msptiActivityRegisterCallbacks(Request, Complete);
        callbacksReady = rc == MSPTI_SUCCESS;
    }
    if (!rc) rc = msptiActivityEnable(MSPTI_ACTIVITY_KIND_MEMORY);
    if (rc) {
        std::fclose(rawLog);
        rawLog = nullptr;
    }
    return rc;
}

extern "C" int ccsr_mem_time(uint64_t *timeNs)
{
    return msptiGetTimestamp(timeNs);
}

extern "C" int ccsr_mem_stop(size_t *dropped)
{
    if (!rawLog) return -4;
    // Flush with the activity still enabled so that all pending records are delivered.
    int flush = msptiActivityFlushAll(0);
    int disable = msptiActivityDisable(MSPTI_ACTIVITY_KIND_MEMORY);
    int drop = msptiActivityGetNumDroppedRecords(nullptr, 0, dropped);
    std::lock_guard<std::mutex> lock(logMutex);
    int closed = std::fclose(rawLog);
    rawLog = nullptr;
    if (flush || disable || drop || closed || failure.load()) {
        std::fprintf(stderr, "msPTI memory stop flush=%d disable=%d drop=%d close=%d callback=%d\n",
                     flush, disable, drop, closed, failure.load());
        return -6;
    }
    return 0;
}
