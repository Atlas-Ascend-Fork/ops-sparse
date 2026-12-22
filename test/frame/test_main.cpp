/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared GTest main entry point for all new-operator tests.
// Individual test files (TEST_P) must NOT define their own main().
//
// Optional performance mode (issue #633/#634): with SPARSE_PERF=1 the main installs a
// listener that prints each case's wall-clock time (min across --gtest_repeat runs):
//   SPARSE_PERF=1 <op>_test --gtest_repeat=3
//   [PERF] case=SpsmCases/... min_us=... avg_us=... runs=3
// The timing covers everything a case does (data setup / H2D / NPU launch / D2H / golden),
// so it is a stable per-case latency baseline for any CSV-driven suite on any SOC.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace
{

struct PerfRecord
{
    double minUs = 0.0;
    double sumUs = 0.0;
    int runs = 0;
};

template <typename Info>
auto TestSuiteName(const Info& info, int) -> decltype(info.test_suite_name())
{
    return info.test_suite_name();
}

template <typename Info>
auto TestSuiteName(const Info& info, long) -> decltype(info.test_case_name())
{
    return info.test_case_name();
}

class PerfListener : public ::testing::EmptyTestEventListener
{
   public:
    void OnTestStart(const ::testing::TestInfo& info) override
    {
        currentName_ = std::string(TestSuiteName(info, 0)) + "." + info.name();
        start_ = std::chrono::steady_clock::now();
    }

    void OnTestEnd(const ::testing::TestInfo& info) override
    {
        // Exclude skipped and failed tests from the performance baseline.
        const ::testing::TestResult* result = info.result();
#ifdef GTEST_SKIP
        if (result != nullptr && result->Skipped())
        {
            return;
        }
#endif
        if (result != nullptr && result->Failed())
        {
            return;
        }
        const double elapsedUs =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start_).count();
        PerfRecord& record = records_[currentName_];
        record.runs += 1;
        record.sumUs += elapsedUs;
        record.minUs = (record.runs == 1) ? elapsedUs : std::min(record.minUs, elapsedUs);
    }

    void OnTestProgramEnd(const ::testing::UnitTest&) override
    {
        for (const auto& entry : records_)
        {
            std::printf("[PERF] case=%s min_us=%.1f avg_us=%.1f runs=%d\n", entry.first.c_str(), entry.second.minUs,
                        entry.second.sumUs / entry.second.runs, entry.second.runs);
        }
        std::fflush(stdout);
    }

   private:
    std::string currentName_;
    std::chrono::steady_clock::time_point start_{};
    std::map<std::string, PerfRecord> records_;
};

bool PerfEnabled()
{
    // Enable performance reporting only for explicit supported values.
    const char* value = std::getenv("SPARSE_PERF");
    if (value == nullptr)
    {
        return false;
    }
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 || std::strcmp(value, "TRUE") == 0;
}

}  // namespace

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    if (PerfEnabled())
    {
        // Append transfers listener ownership to GoogleTest.
        ::testing::UnitTest::GetInstance()->listeners().Append(new PerfListener());
    }
    return RUN_ALL_TESTS();
}
