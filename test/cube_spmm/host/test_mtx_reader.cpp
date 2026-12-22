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

#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "test/cube_spmm/mtx_reader.h"

using Entry = std::tuple<int32_t, int32_t, float>;

static bool CheckMtx(const std::string& path, const std::string& name, const std::string& contents, int64_t rows,
                     int64_t cols, std::vector<Entry> expected, bool supported)
{
    {
        std::ofstream file(path);
        file << contents;
        if (!file) {
            throw std::runtime_error("Cannot write fixture");
        }
    }
    int64_t m = 0, k = 0, nnz = 0;
    const auto result = sparse_test::ReadMtx(path, m, k, nnz);
    std::vector<Entry> actual;
    for (const auto& entry : result) {
        actual.emplace_back(entry.row, entry.col, aclsparse::Float16BitsToFloat32(entry.val));
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    const bool passed = supported ? (m == rows && k == cols && nnz == static_cast<int64_t>(expected.size()) &&
                                     actual == expected) :
                                    (nnz < 0 && result.empty());
    std::cout << name << ": nnz=" << nnz << " " << (passed ? "PASS" : "FAIL") << '\n';
    return passed;
}

template <typename Check>
static void CheckSupportedInputs(const Check& check)
{
    const std::vector<Entry> full = {{0, 0, 2}, {0, 1, 3}, {1, 0, 3}, {1, 1, 5}};
    check("real symmetric lower",
          "%%MatrixMarket matrix coordinate real symmetric\n% comment\n"
          "2 2 3\n1 1 2\n2 1 3\n2 2 5\n",
          2, 2, full);
    check("lowercase banner",
          "%%matrixmarket matrix coordinate real symmetric\n"
          "2 2 3\n1 1 2\n2 1 3\n2 2 5\n",
          2, 2, full);
    check("mixed-case unsupported type",
          "%%MATRIXmarket matrix coordinate complex general\n"
          "2 2 1\n1 1 2 3\n",
          0, 0, {}, false);
    check("mixed-case types",
          "%%MatrixMarket Matrix Coordinate REAL Symmetric\n"
          "2 2 3\n1 1 2\n2 1 3\n2 2 5\n",
          2, 2, full);
    check("legacy headerless coordinate input", "% comment\n2 2 2\n1 2 3\n2 1\n", 2, 2, {{0, 1, 3}, {1, 0, 1}});
    check("real symmetric upper",
          "%%MatrixMarket matrix coordinate real symmetric\n"
          "2 2 3\n1 1 2\n1 2 3\n2 2 5\n",
          2, 2, full);
    check("equivalent general",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 2 4\n1 1 2\n1 2 3\n2 1 3\n2 2 5\n",
          2, 2, full);
    check("integer symmetric",
          "%%MatrixMarket matrix coordinate integer symmetric\n"
          "2 2 3\n1 1 2\n2 1 3\n2 2 5\n",
          2, 2, full);
    check("pattern symmetric",
          "%%MatrixMarket matrix coordinate pattern symmetric\n"
          "2 2 2\n1 1\n2 1\n",
          2, 2, {{0, 0, 1}, {0, 1, 1}, {1, 0, 1}});
    check("rectangular general",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 3 2\n1 3 2\n2 1 3\n",
          2, 3, {{0, 2, 2}, {1, 0, 3}});
    check("diagonal not duplicated",
          "%%MatrixMarket matrix coordinate real symmetric\n"
          "2 2 2\n1 1 2\n2 2 5\n",
          2, 2, {{0, 0, 2}, {1, 1, 5}});
    check("empty general", "%%MatrixMarket matrix coordinate real general\n2 2 0\n", 2, 2, {});
}

template <typename Check>
static void CheckHeaderFields(const Check& check)
{
    check("fractional count", "2 2 1.5\n1 1 3\n", 0, 0, {}, false);
    check("joined dimensions", "2+2 1\n1 1 3\n", 0, 0, {}, false);
    check("extra size field", "2 2 1 2\n1 1 3\n", 0, 0, {}, false);
    check("extra type field", "%%MatrixMarket matrix coordinate real general extra\n2 2 1\n1 1 3\n", 0, 0, {}, false);
    check("header spacing", "%%MatrixMarket matrix coordinate real general  \r\n2\t2  1\r\n1 1 3\r\n", 2, 2,
          {{0, 0, 3}});
}

template <typename Check>
static void CheckEntryCountsAndInvalidInputs(const Check& check)
{
    check("fractional column", "2 2 1\n1 1.5\n", 0, 0, {}, false);
    check("joined indices", "2 2 1\n1+2 3\n", 0, 0, {}, false);
    check("numeric prefix only", "2 2 1\n1 2 3x\n", 0, 0, {}, false);
    check("extra value",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 2 1\n1 2 3 4\n",
          0, 0, {}, false);
    check("unexpected pattern value",
          "%%MatrixMarket matrix coordinate pattern general\n"
          "2 2 1\n1 2 3\n",
          0, 0, {}, false);
    check("signed exponent and tabs", "2 2 1\n1\t2\t-2.5e+1 \r\n", 2, 2, {{0, 1, -25}});
    check("invalid headerless value", "2 2 1\n2 1 missing\n", 0, 0, {}, false);
    check("omitted headerless value", "2 2 1\n2 1   \n", 2, 2, {{1, 0, 1}});
    check("entry after zero count",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 2 0\n1 1 7\n",
          0, 0, {}, false);
    check("entry after declared count",
          "%%MatrixMarket matrix coordinate integer general\n"
          "2 2 1\n1 1 7\n% trailing comment\n2 1 5\n",
          0, 0, {}, false);
    check("trailing whitespace and comment",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 2 1\n1 1 7\n \t\r\n% trailing comment\n",
          2, 2, {{0, 0, 7}});
    check("unsupported complex",
          "%%MatrixMarket matrix coordinate complex general\n"
          "2 2 1\n1 1 2 3\n",
          0, 0, {}, false);
    check("unsupported skew symmetry",
          "%%MatrixMarket matrix coordinate real skew-symmetric\n"
          "2 2 1\n2 1 3\n",
          0, 0, {}, false);
    check("unsupported array",
          "%%MatrixMarket matrix array real general\n"
          "2 2\n1\n2\n3\n4\n",
          0, 0, {}, false);
    check("row outside dimensions",
          "%%MatrixMarket matrix coordinate real symmetric\n"
          "2 2 1\n3 1 4\n",
          0, 0, {}, false);
    check("column below one",
          "%%MatrixMarket matrix coordinate real general\n"
          "2 2 1\n1 0 4\n",
          0, 0, {}, false);
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "Usage: test_mtx_reader <temporary-directory>\n";
        return 1;
    }
    const std::string path = std::string(argv[1]) + "/matrix.mtx";
    int checks = 0;
    int failures = 0;
    auto check = [&](const std::string& name, const std::string& contents, int64_t rows, int64_t cols,
                     std::vector<Entry> expected, bool supported = true) {
        ++checks;
        failures += !CheckMtx(path, name, contents, rows, cols, expected, supported);
    };
    CheckSupportedInputs(check);
    CheckHeaderFields(check);
    CheckEntryCountsAndInvalidInputs(check);
    std::cout << "Checks: " << checks << ", failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
