/**
 * ----------------------------------------------------------------------------------------------------------
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

#include "test/ltmatmul/ltmatmul_golden.h"

using namespace sparse_test;

struct Scenario {
    const char* name;
    float alpha;
    float beta;
    float bias;
    bool hasBias;
    int act;
    int expected;
};

namespace {
constexpr int m = 32, k = 32, n = 32;
struct GoldenChecks {
    std::vector<int8_t> a = std::vector<int8_t>(m * k, 0);
    std::vector<int8_t> b = std::vector<int8_t>(k * n, 0);
    std::vector<int8_t> c = std::vector<int8_t>(m * n, 1);

    GoldenChecks()
    {
        for (int i = 0; i < m; ++i) {
            a[i * k] = 1;
        }
        for (int j = 0; j < n; ++j) {
            b[j] = 1;
        }
    }
    int checks = 0, failures = 0;
    template <typename T>
    void check(const std::vector<T>& actual, const std::vector<int32_t>& expected, const std::string& name)
    {
        const bool passed = actual.size() == expected.size() &&
                            std::equal(actual.begin(), actual.end(), expected.begin());
        ++checks;
        failures += !passed;
        std::cout << name << ": " << (passed ? "PASS" : "FAIL") << '\n';
    }

    void scenarios();
    void rowScalingAndPruning();
    void exactAccumulation();
};

void GoldenChecks::scenarios()
{
    // Expected values are fixed results of the complete epilogue, not intermediate rounding.
    const std::vector<Scenario> scenarios = {
        {"fractional bias", 0.4f, 0, 0.4f, true, 0, 1},
        {"GeLU amplification", 0.4f, 0, 0.4f, true, 2, 6},
        {"beta plus bias", 0.2f, 0.2f, 0.4f, true, 2, 6},
        {"negative fraction", -0.4f, 0, -0.4f, true, 0, -1},
        {"GeLU without bias", 0.8f, 0, 0, false, 2, 6},
        {"integer control", 2, 1, 2, true, 0, 5},
        {"default ReLU", 0.4f, 0, 0.4f, true, 1, 1},
        {"positive saturation", 200, 0, 0.4f, true, 0, 200},
        {"negative saturation", -200, 0, -0.4f, true, 0, -200},
        {"fractional cancellation", 0.6f, 0, -0.4f, true, 0, 0},
        {"no epilogue", 0.4f, 0, 0, false, 0, 0},
        {"identity control", 1, 0, 0, false, 0, 1},
    };
    for (const auto& s : scenarios) {
        const std::vector<float> bias = s.hasBias ? std::vector<float>(m, s.bias) : std::vector<float>{};
        const std::vector<float> alpha(m, s.alpha), beta(m, s.beta);
        const std::vector<int32_t> expected(m * n, s.expected);
        const std::vector<int32_t> expected8(m * n, std::max(-128, std::min(127, s.expected)));
        std::vector<int32_t> d32;
        std::vector<int8_t> d8;
        LtMatmulGoldenRunInt8WithEpilogue(a, b, c, d32, m, k, n, s.alpha, s.beta, false, false, "STRIP", bias, s.act,
                                          100, 0, 10);
        check(d32, expected, std::string(s.name) + " scalar INT32");
        LtMatmulGoldenRunInt8WithEpilogueVec(a, b, c, d32, m, k, n, alpha, beta, false, false, "STRIP", bias, s.act,
                                             100, 0, 10);
        check(d32, expected, std::string(s.name) + " vector INT32");
        LtMatmulGoldenRunInt8ToInt8WithEpilogue(a, b, c, d8, m, k, n, s.alpha, s.beta, false, false, "STRIP", bias,
                                                s.act, 100, 0, 10);
        check(d8, expected8, std::string(s.name) + " scalar INT8");
        LtMatmulGoldenRunInt8ToInt8WithEpilogueVec(a, b, c, d8, m, k, n, alpha, beta, false, false, "STRIP", bias,
                                                   s.act, 100, 0, 10);
        check(d8, expected8, std::string(s.name) + " vector INT8");
        // These entry points consume Host vectors; a already satisfies 2:4 sparsity.
        LtMatmulGoldenRunInt8WithNpuPruneEpilogue(a, b, c, d8, m, k, n, s.alpha, s.beta, a, true, bias, s.act, 100, 0,
                                                  10);
        check(d8, expected8, std::string(s.name) + " supplied pruned A scalar");
        LtMatmulGoldenRunInt8VecWithNpuPruneEpilogue(a, b, c, d8, m, k, n, alpha, beta, a, true, bias, s.act, 100, 0,
                                                     10);
        check(d8, expected8, std::string(s.name) + " supplied pruned A vector");
    }
}

void GoldenChecks::rowScalingAndPruning()
{
    std::vector<float> alpha(m, 0.4f), beta(m, 0), bias(m, 0.4f);
    std::vector<int32_t> expected(m * n, 6), d32;
    std::vector<int8_t> d8;
    for (int i = 1; i < m; i += 2) {
        alpha[i] = 0;
        beta[i] = 0.2f;
        std::fill(expected.begin() + i * n, expected.begin() + (i + 1) * n, 4);
    }
    LtMatmulGoldenRunInt8WithEpilogueVec(a, b, c, d32, m, k, n, alpha, beta, false, false, "STRIP", bias, 2, 100, 0,
                                         10);
    check(d32, expected, "per-row alpha and beta");

    // B-sparse has two stored values per group; zero columns still receive bias.
    for (int j = 0; j < n; ++j) {
        b[j] = j % 4 < 2 ? 1 : 0;
    }
    for (int i = 0; i < m * n; ++i) {
        expected[i] = i % 4 < 2 ? 6 : 3;
    }
    alpha.assign(m, 0.4f);
    beta.assign(m, 0);
    LtMatmulGoldenRunInt8WithEpilogue(a, b, c, d32, m, k, n, 0.4f, 0, false, true, "STRIP", bias, 2, 100, 0, 10);
    check(d32, expected, "CPU-pruned B scalar");
    LtMatmulGoldenRunInt8WithEpilogueVec(a, b, c, d32, m, k, n, alpha, beta, false, true, "STRIP", bias, 2, 100, 0, 10);
    check(d32, expected, "CPU-pruned B vector");
    for (bool sparseA : {true, false}) {
        for (bool supplied : {true, false}) {
            const auto pruned = supplied ? (sparseA ? a : b) : std::vector<int8_t>{};
            LtMatmulGoldenRunInt8WithNpuPruneEpilogue(a, b, c, d8, m, k, n, 0.4f, 0, pruned, sparseA, bias, 2, 100, 0,
                                                      10);
            check(d8, expected, "pruned input and fallback scalar");
            LtMatmulGoldenRunInt8VecWithNpuPruneEpilogue(a, b, c, d8, m, k, n, alpha, beta, pruned, sparseA, bias, 2,
                                                         100, 0, 10);
            check(d8, expected, "pruned input and fallback vector");
        }
    }
}

void GoldenChecks::exactAccumulation()
{
    std::vector<int32_t> d32;
    // Preserve the existing exact INT32 path above the FP32 consecutive-integer range.
    constexpr int largeK = 2112;
    a.assign(m * largeK, 0);
    b.assign(largeK * n, 127);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < largeK; ++p) {
            a[i * largeK + p] = p % 4 < 2 ? 127 : 0;
        }
        a[i * largeK] = 126;
    }
    constexpr int32_t sum = (largeK / 2) * 127 * 127 - 127;
    LtMatmulGoldenRunInt8WithEpilogue(a, b, c, d32, m, largeK, n, 2, 0, false, false, "STRIP", {}, 0, 100, 0, 1);
    check(d32, std::vector<int32_t>(m * n, 2 * sum), "exact integral scaling without epilogue");
    LtMatmulGoldenRunInt8WithEpilogueVec(a, b, c, d32, m, largeK, n, std::vector<float>(m, 1), {}, false, false,
                                         "STRIP", {}, 0, 100, 0, 1);
    check(d32, std::vector<int32_t>(m * n, sum), "exact identity vector without epilogue");
}
} // namespace

int main()
{
    GoldenChecks suite;
    suite.scenarios();
    suite.rowScalingAndPruning();
    suite.exactAccumulation();
    std::cout << "Checks: " << suite.checks << ", failures: " << suite.failures << '\n';
    return suite.failures == 0 ? 0 : 1;
}
