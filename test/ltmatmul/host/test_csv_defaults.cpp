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
#include <cmath>
#include <iostream>
#include <vector>

#include "test/ltmatmul/ltmatmul_param.h"
#include "test/ltmatmul/ltmatmul_golden.h"

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "Usage: test_csv_defaults <ltmatmul_test.csv>\n";
        return 1;
    }
    const auto cases = sparse_test::GetCasesFromCsv<sparse_test::MatmulParam>(argv[1]);
    if (cases.size() != 14) {
        std::cerr << "Expected 14 CSV cases, got " << cases.size() << '\n';
        return 1;
    }
    int failures = 0;
    for (const auto& p : cases) {
        const bool explicitZero = p.note == "zero";
        const float expectedUpperBound = explicitZero ? 0.0f : FLT_MAX;
        const float expectedScaling = explicitZero ? 0.0f : 1.0f;
        const float expected = p.activationType == 0 ? 1.0f :
                               explicitZero ? 0.0f : p.activationType == 1 ? 1.0f : 0.841192007f;
        std::vector<float> a(p.m * p.k, 0), b(p.k * p.n, 0), c(p.m * p.n, 0), d;
        for (int i = 0; i < p.m; ++i) {
            a[i * p.k] = 1;
        }
        for (int j = 0; j < p.n; ++j) {
            b[j] = 1;
        }
        // Match GoldenActType in arch35/ltmatmul_test.cpp: scaling-only implies GeLU.
        const int32_t actType = p.activationType == 3 ? sparse_test::EPILOGUE_ACT_GELU : p.activationType;
        sparse_test::LtMatmulGoldenRunWithEpilogue(
            a, b, c, d, p.m, p.k, p.n, p.alpha, p.beta, p.algConfigId, p.splitK,
            p.isColOrder(), !p.isSparseA(), p.prune_alg, {}, actType,
            p.reluUpperBound, p.reluThreshold, p.geluScaling);
        const bool passed = p.reluUpperBound == expectedUpperBound && p.geluScaling == expectedScaling &&
                            d.size() == 1024 && std::all_of(d.begin(), d.end(), [&](float value) {
                                return std::abs(value - expected) <= 1e-6f;
                            });
        failures += !passed;
        std::cout << "activation=" << p.activationType << " fields=" << p.note
                  << " upper_bound=" << p.reluUpperBound << " scaling=" << p.geluScaling
                  << " expected_output=" << expected << " " << (passed ? "PASS" : "FAIL") << '\n';
    }
    std::cout << "Cases: " << cases.size() << ", failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
