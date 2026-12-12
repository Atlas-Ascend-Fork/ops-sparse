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

/*!
 * \file cgtsv_interleaved_batch_param.h
 * \brief aclsparseCgtsvInterleavedBatch 测试参数（CSV 列名 = API 参数名）。
 */

#ifndef TEST_CGTSV_INTERLEAVED_BATCH_PARAM_H_
#define TEST_CGTSV_INTERLEAVED_BATCH_PARAM_H_

#include <cstdint>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "csv_loader.h"

namespace sparse_test {

// kind: how the batch of systems is built.
//   dominant         strictly diagonally dominant random complex systems (stable for every algo)
//   known_solution   bounded complex values, d = 2 + |dl| + |du| (+ small imag), b = A * x
//   pivot            known_solution with alternating row scalings (2^20 / 2^-20): |dl| > |d| on every other row,
//                    so partial pivoting really swaps (still well conditioned)
//   modulus_tie      |dl[i]| == |d[i-1]| on every row: the pivot comparison sits on its boundary
//   imaginary        purely real or purely imaginary coefficients: the Smith division takes its axis fast paths
//   scaled_large     known_solution multiplied by 2^100: |z|^2 overflows, the scaled paths are mandatory
//   scaled_tiny      known_solution multiplied by 2^-100: |z|^2 underflows to zero, the scaled paths are mandatory
//   zero_pivot       the first pivot is exactly zero: Thomas (algo=0) divides by zero, LU/QR recover
//   signed_zero      known_solution whose even solution rows are (-0, 0)
//   nan_rhs / inf_rhs / singular   batch 0 is poisoned, the other batches stay well defined
struct CgtsvInterleavedBatchParam : public SparseTestParamBase {
    std::string case_name;
    std::string level;
    int m = 0;
    int batch_count = 0;
    int algo = 0;
    std::string kind;
    uint32_t seed = 0;
    std::string expect_result;

    void fillCustom(const csv_map &row) override
    {
        case_name    = parseString(row, "case_name");
        level        = parseString(row, "level");
        m            = parseInt(row, "m");
        batch_count  = parseInt(row, "batch_count");
        algo         = parseInt(row, "algo");
        kind         = parseString(row, "kind");
        seed         = static_cast<uint32_t>(parseInt(row, "seed"));
        expect_result = parseString(row, "expect_result");
        if (m < 1 || batch_count < 1 || algo < 0 || algo > 2) {
            throw std::invalid_argument("Invalid cgtsv_interleaved_batch CSV row: " + case_name);
        }
    }

    std::string caseId() const override { return case_name; }
};

inline void PrintTo(const CgtsvInterleavedBatchParam &p, std::ostream *os)
{
    *os << p.case_name << " (m=" << p.m << " batch_count=" << p.batch_count << " algo=" << p.algo
        << " kind=" << p.kind << ")";
}

}  // namespace sparse_test

#endif  // TEST_CGTSV_INTERLEAVED_BATCH_PARAM_H_
