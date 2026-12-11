/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Selected host contract tests model a vector core grant. Unexpected device work aborts.
#pragma once
#include <cstdlib>
#include <cstdint>
namespace platform_ascendc {
inline uint32_t testVectorCores = 0;
inline uint64_t testUbBytes = 0;
enum class CoreMemType { UB };
struct PlatformAscendC {
    unsigned GetCoreNumAiv() { return testVectorCores; }
    unsigned GetCoreNumAic() { std::abort(); }
    void GetCoreMemSize(CoreMemType, uint64_t &size) { size = testUbBytes; }
};
struct PlatformAscendCManager {
    static PlatformAscendC *GetInstance()
    {
        if (!testVectorCores) std::abort();
        static PlatformAscendC platform;
        return &platform;
    }
};
}
