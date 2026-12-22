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

#ifndef TEST_CUBE_SPMM_MTX_READER_H_
#define TEST_CUBE_SPMM_MTX_READER_H_

#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "aclsparse_fp16_utils.h"

namespace sparse_test {

struct CooElem {
    int32_t row;
    int32_t col;
    uint16_t val;
};

struct MtxHeader {
    std::string field;
    std::string symmetry;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t stored = 0;
};

inline bool ParseMtxType(std::string line, MtxHeader& header)
{
    for (char& ch : line) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    std::string banner, object, format;
    std::istringstream types(line);
    if (!(types >> banner >> object >> format >> header.field >> header.symmetry) || !(types >> std::ws).eof()) {
        return false;
    }
    return banner == "%%matrixmarket" && object == "matrix" && format == "coordinate" &&
           (header.field == "real" || header.field == "integer" || header.field == "pattern") &&
           (header.symmetry == "general" || header.symmetry == "symmetric");
}

inline bool ReadMtxHeader(std::istream& file, MtxHeader& header)
{
    std::string line;
    while (std::getline(file, line)) {
        std::string banner = line.substr(0, sizeof("%%matrixmarket") - 1);
        for (char& ch : banner) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (banner == "%%matrixmarket" && !ParseMtxType(line, header)) {
            std::cerr << "Unsupported Matrix Market type: " << line << std::endl;
            return false;
        }
        if (line.empty() || line[0] == '%') {
            continue;
        }
        std::istringstream dims(line);
        if (!(dims >> header.rows) || !std::isspace(dims.peek()) || !(dims >> header.cols) ||
            !std::isspace(dims.peek()) || !(dims >> header.stored) || !(dims >> std::ws).eof()) {
            return false;
        }
        return header.rows > 0 && header.cols > 0 && header.stored >= 0 &&
               (header.symmetry != "symmetric" || header.rows == header.cols);
    }
    return false;
}

inline bool ReadMtxEntry(std::istream& file, const MtxHeader& header, CooElem& elem)
{
    std::string line;
    if (!std::getline(file, line)) {
        return false;
    }
    std::istringstream entry(line);
    int32_t row, col;
    // Numeric extraction alone can split "1.5" into column 1 and value .5.
    if (!(entry >> row) || !std::isspace(entry.peek()) || !(entry >> col) ||
        (!entry.eof() && !std::isspace(entry.peek())) || row < 1 || row > header.rows || col < 1 || col > header.cols) {
        return false;
    }
    float value = 1.0f;
    if (header.field != "pattern") {
        entry >> std::ws;
        // Only an omitted headerless value defaults to one.
        if (!(header.field.empty() && entry.eof()) && !(entry >> value)) {
            return false;
        }
    }
    entry >> std::ws;
    if (!entry.eof()) {
        return false;
    }
    elem = {row - 1, col - 1, aclsparse::Float32ToFloat16Bits(value)};
    return true;
}

// Returns expanded, zero-based COO; nnz == -1 indicates a read/format error.
inline std::vector<CooElem> ReadMtx(const std::string& path, int64_t& M, int64_t& K, int64_t& nnz)
{
    nnz = -1;
    std::ifstream file(path);
    MtxHeader header;
    if (!file || !ReadMtxHeader(file, header)) {
        std::cerr << "Failed to read Matrix Market header from " << path << std::endl;
        return {};
    }
    M = header.rows;
    K = header.cols;
    std::vector<CooElem> elems;
    elems.reserve(static_cast<size_t>(header.stored));
    for (int64_t i = 0; i < header.stored; ++i) {
        CooElem elem{};
        if (!ReadMtxEntry(file, header, elem)) {
            std::cerr << "Invalid Matrix Market entry " << i << std::endl;
            return {};
        }
        elems.push_back(elem);
        if (header.symmetry == "symmetric" && elem.row != elem.col) {
            elems.push_back({elem.col, elem.row, elem.val});
        }
    }
    std::string line;
    while (std::getline(file, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos && line[first] != '%') {
            std::cerr << "Unexpected Matrix Market entry after declared count" << std::endl;
            return {};
        }
    }
    nnz = static_cast<int64_t>(elems.size());
    return elems;
}

} // namespace sparse_test

#endif // TEST_CUBE_SPMM_MTX_READER_H_
