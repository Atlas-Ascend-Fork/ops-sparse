/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "test/gtsv2_nopivot/gtsv2_nopivot_golden.h"
#include "test/gtsv2_nopivot/gtsv2_nopivot_param.h"
#include "verify.h"

using namespace sparse_test;

// Fused back substitution can retain a double-precision cancellation residual at x[0].
static bool matchesAnalyticSolution(const float* x, double scale)
{
    const double roundoff = 8.0 * std::numeric_limits<double>::epsilon() * scale;
    return std::abs(x[0]) <= roundoff && x[1] == static_cast<float>(scale / 3.0) && x[2] == 1.0f;
}

int main()
{
    int checks = 0;
    int failures = 0;
    auto check = [&](bool passed, const char* name) {
        ++checks;
        failures += !passed;
        std::cout << name << ": " << (passed ? "PASS" : "FAIL") << '\n';
    };

    // Analytic solution: x = [0, scale / 3, 1]. No rounded x[1] may feed x[0].
    for (float diagonal : {1.0f, 4.0f}) {
        for (float scale : {1.0f, 1000.0f, 100000.0f}) {
            std::vector<float> actual = {scale, scale, 4.0f};
            Gtsv2NopivotGolden({0, 0, 0}, {diagonal, 3, 4}, {3, 0, 0}, actual, 3, 1, 3);
            check(matchesAnalyticSolution(actual.data(), scale),
                  "FP64 cancellation across RHS scales");
        }
    }

    // Two independent RHS columns with ldb > m; padding is not part of the solution.
    std::vector<float> padded = {100000, 100000, 4, -17, -19, 1, 1, 4, -23, -29};
    Gtsv2NopivotGolden({0, 0, 0}, {4, 3, 4}, {3, 0, 0}, padded, 3, 2, 5);
    check(matchesAnalyticSolution(padded.data(), 100000) && matchesAnalyticSolution(padded.data() + 5, 1) &&
          padded[3] == -17 && padded[4] == -19 && padded[8] == -23 && padded[9] == -29,
          "multiple RHS and unchanged ldb padding");

    // Both sub- and super-diagonals participate; A * [1, 2, 3] = [6, 12, 14].
    std::vector<float> ordinary = {6, 12, 14};
    Gtsv2NopivotGolden({0, 1, 1}, {4, 4, 4}, {1, 1, 0}, ordinary, 3, 1, 3);
    check(ordinary == std::vector<float>({1, 2, 3}), "ordinary tridiagonal system");

    const auto cases = GetCasesFromCsv<Gtsv2NopivotParam>(
        "test/gtsv2_nopivot/arch35/gtsv2_nopivot_test.csv");
    const auto row = std::find_if(cases.begin(), cases.end(), [](const auto& p) {
        return p.case_name == "L0_3x1_diagdom";
    });
    if (row == cases.end()) {
        std::cerr << "Missing L0_3x1_diagdom precision configuration\n";
        return 1;
    }
    VerifyConfig cfg;
    cfg.SetMode(PrecisionMode::MERE_MARE).SetMERE(row->mere_threshold).SetMARE(row->mare_multiplier);
    for (float scale : {1.0f, 100000.0f}) {
        std::vector<float> golden = {scale, scale, 4};
        Gtsv2NopivotGolden({0, 0, 0}, {4, 3, 4}, {3, 0, 0}, golden, 3, 1, 3);
        const std::vector<float> expected = {0, static_cast<float>(scale / 3.0), 1};
        check(Verifier::verifyVector(expected, golden, cfg, "analytic_solution"),
              "existing MERE_MARE gate accepts analytic solution");
    }
    std::cout << "Checks: " << checks << ", failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
