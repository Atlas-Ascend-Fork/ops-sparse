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
 * \file cgtsv_interleaved_batch_golden.h
 * \brief aclsparseCgtsvInterleavedBatch 的输入构造与独立 CPU golden（complex128 带状 Givens QR + 残差复核）。
 *
 * 布局：row-major interleaved，元素 (row, batch) 位于 row * batchCount + batch。
 * golden 与待测实现代码路径无关：矩阵按带宽 1 的通用带状存储（4 个列槽），逐列用复数
 * Givens 旋转消去次对角，回代求解上三角带（上带宽 2）。
 */

#ifndef TEST_CGTSV_INTERLEAVED_BATCH_GOLDEN_H_
#define TEST_CGTSV_INTERLEAVED_BATCH_GOLDEN_H_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cann_ops_sparse.h"
#include "cgtsv_interleaved_batch_param.h"

namespace sparse_test {

using C64 = aclsparseComplex64;
using High = std::complex<double>;

constexpr int kCgtsvBandedSlots = 4;  // column offsets -1, 0, +1, +2: the rotation fills a second super-diagonal

struct CgtsvBatch {
    int m = 0;
    int batchCount = 0;
    std::vector<C64> dl;   // [m * batchCount], dl[0][*] = 0
    std::vector<C64> d;    // [m * batchCount]
    std::vector<C64> du;   // [m * batchCount], du[m-1][*] = 0
    std::vector<C64> x;    // right-hand side on input
};

inline C64 operator+(C64 a, C64 b)
{
    return C64{a.real + b.real, a.imag + b.imag};
}

inline C64 operator*(C64 a, C64 b)
{
    return C64{a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

inline C64 operator*(float s, C64 a)
{
    return C64{s * a.real, s * a.imag};
}

inline High Promote(C64 a)
{
    return High(a.real, a.imag);
}

inline float Modulus(C64 a)
{
    return std::sqrt(a.real * a.real + a.imag * a.imag);
}

inline size_t At(int row, int batch, int batchCount)
{
    return static_cast<size_t>(row) * static_cast<size_t>(batchCount) + static_cast<size_t>(batch);
}

// A complex number with |z| < 1: z / (1 + |z|) of two uniform [-5, 5] draws.
inline C64 BoundedComplex(std::mt19937 &rng, float scale = 1.0f)
{
    std::uniform_real_distribution<float> u(-5.0f, 5.0f);
    const float re = u(rng);
    const float im = u(rng);
    const float n = 1.0f + std::sqrt(re * re + im * im);
    return C64{scale * re / n, scale * im / n};
}

// ---------------------------------------------------------------------------
// Input construction
// ---------------------------------------------------------------------------
// b = A * x for one batch, evaluated in complex32 on the rounded coefficients the device will see.
inline void MultiplyOut(CgtsvBatch &data, const std::vector<C64> &solution, int b)
{
    const int bc = data.batchCount;
    for (int row = 0; row < data.m; ++row) {
        C64 value = data.d[At(row, b, bc)] * solution[At(row, b, bc)];
        if (row > 0) {
            value = value + data.dl[At(row, b, bc)] * solution[At(row - 1, b, bc)];
        }
        if (row + 1 < data.m) {
            value = value + data.du[At(row, b, bc)] * solution[At(row + 1, b, bc)];
        }
        data.x[At(row, b, bc)] = value;
    }
}

// Bounded systems built from a known solution: d = 2 + |dl| + |du| (+ a small imaginary part), b = A * x.
// base is an exact power-of-two multiplier applied to every coefficient and to b (the solution is unchanged).
inline CgtsvBatch MakeKnownSolution(int m, int batchCount, uint32_t seed, float base = 1.0f)
{
    CgtsvBatch data;
    data.m = m;
    data.batchCount = batchCount;
    const size_t total = static_cast<size_t>(m) * static_cast<size_t>(batchCount);
    data.dl.assign(total, C64{0.0f, 0.0f});
    data.d.assign(total, C64{0.0f, 0.0f});
    data.du.assign(total, C64{0.0f, 0.0f});
    data.x.assign(total, C64{0.0f, 0.0f});
    std::mt19937 rng(seed);
    std::vector<C64> solution(total);
    for (int b = 0; b < batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            const C64 low = row > 0 ? BoundedComplex(rng, 0.25f) : C64{0.0f, 0.0f};
            const C64 high = row + 1 < m ? BoundedComplex(rng, 0.25f) : C64{0.0f, 0.0f};
            const float magnitude = Modulus(low) + Modulus(high);
            data.dl[At(row, b, batchCount)] = base * low;
            data.du[At(row, b, batchCount)] = base * high;
            data.d[At(row, b, batchCount)] = C64{base * (2.0f + magnitude), base * BoundedComplex(rng, 0.25f).imag};
            solution[At(row, b, batchCount)] = BoundedComplex(rng);
        }
        MultiplyOut(data, solution, b);
    }
    return data;
}

// Strictly diagonally dominant coefficients with a random right-hand side (no known solution involved).
inline CgtsvBatch MakeDominant(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    std::mt19937 rng(seed + 32452843u);
    for (size_t i = 0; i < data.x.size(); ++i) {
        data.x[i] = 5.0f * BoundedComplex(rng);
    }
    return data;
}

// Every odd row is multiplied by 2^20: |dl[i]| then exceeds |d[i-1]|, so partial pivoting swaps on those rows.
// Row scaling keeps the systems strictly diagonally dominant and the solutions unchanged.
inline CgtsvBatch MakePivot(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    for (int b = 0; b < batchCount; ++b) {
        for (int row = 1; row < m; row += 2) {
            const float factor = static_cast<float>(1u << 20);
            data.dl[At(row, b, batchCount)] = factor * data.dl[At(row, b, batchCount)];
            data.d[At(row, b, batchCount)] = factor * data.d[At(row, b, batchCount)];
            data.du[At(row, b, batchCount)] = factor * data.du[At(row, b, batchCount)];
            data.x[At(row, b, batchCount)] = factor * data.x[At(row, b, batchCount)];
        }
    }
    return data;
}

// |dl[i]| == |d[i-1]| exactly on every odd row (axis-aligned values), so the pivot comparison ties.
inline CgtsvBatch MakeModulusTie(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    std::vector<C64> solution(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    for (int b = 0; b < batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            std::mt19937 rowRng(seed + static_cast<uint32_t>(row));
            solution[At(row, b, batchCount)] = BoundedComplex(rowRng, 0.5f);
        }
        for (int row = 1; row < m; row += 2) {
            const float tie = data.d[At(row - 1, b, batchCount)].real + 1.0f;
            data.d[At(row - 1, b, batchCount)] = C64{tie, 0.0f};
            data.dl[At(row, b, batchCount)] = C64{0.0f, tie};
            data.d[At(row, b, batchCount)] = data.d[At(row, b, batchCount)] + C64{tie, 0.0f};
        }
        MultiplyOut(data, solution, b);
    }
    return data;
}

// Half of the batches have purely real coefficients, the other half purely imaginary ones.
inline CgtsvBatch MakeAxisAligned(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    std::vector<C64> solution(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    std::mt19937 rng(seed + 7919u);
    for (int b = 0; b < batchCount; ++b) {
        const bool imaginary = (b % 2 == 1);
        for (int row = 0; row < m; ++row) {
            C64 *coefficient[3] = {&data.dl[At(row, b, batchCount)], &data.d[At(row, b, batchCount)],
                &data.du[At(row, b, batchCount)]};
            for (C64 *value : coefficient) {
                if (imaginary) {
                    value->imag = std::fabs(value->real) + std::fabs(value->imag);
                    value->real = 0.0f;
                } else {
                    value->real = std::fabs(value->real) + std::fabs(value->imag);
                    value->imag = 0.0f;
                }
            }
            solution[At(row, b, batchCount)] = BoundedComplex(rng);
        }
        MultiplyOut(data, solution, b);
    }
    return data;
}

// The first pivot is exactly zero while the rest of the system stays diagonally dominant.
inline CgtsvBatch MakeZeroPivot(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    std::vector<C64> solution(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    std::mt19937 rng(seed + 104729u);
    for (int b = 0; b < batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            solution[At(row, b, batchCount)] = BoundedComplex(rng);
        }
        data.d[At(0, b, batchCount)] = C64{0.0f, 0.0f};
        MultiplyOut(data, solution, b);
    }
    return data;
}

// Even solution rows are exactly (-0, 0).
inline CgtsvBatch MakeSignedZero(int m, int batchCount, uint32_t seed)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    std::vector<C64> solution(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    std::mt19937 rng(seed + 15485863u);
    for (int b = 0; b < batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            solution[At(row, b, batchCount)] = (row % 2 == 0) ? C64{-0.0f, 0.0f} : BoundedComplex(rng);
        }
        MultiplyOut(data, solution, b);
    }
    return data;
}

// batch 0 is poisoned; batches >= 1 stay well defined. poison: 1 = NaN rhs, 2 = Inf rhs, 3 = singular.
inline CgtsvBatch MakeDiagnostic(int m, int batchCount, uint32_t seed, int poison)
{
    CgtsvBatch data = MakeKnownSolution(m, batchCount, seed);
    if (poison == 3) {
        for (int row = 0; row < m; ++row) {
            data.dl[At(row, 0, batchCount)] = C64{0.0f, 0.0f};
            data.d[At(row, 0, batchCount)] = C64{0.0f, 0.0f};
            data.du[At(row, 0, batchCount)] = C64{0.0f, 0.0f};
            data.x[At(row, 0, batchCount)] = C64{0.0f, 0.0f};
        }
        return data;
    }
    const float inf = std::numeric_limits<float>::infinity();
    data.x[At(m / 2, 0, batchCount)] = (poison == 1) ? C64{std::numeric_limits<float>::quiet_NaN(), 0.0f} : C64{inf, -inf};
    return data;
}

// Returns true for the kinds whose batch 0 is only diagnosed (never compared numerically).
inline bool IsDiagnosticKind(const std::string &kind)
{
    return kind == "nan_rhs" || kind == "inf_rhs" || kind == "singular";
}

// Returns true for the kind whose batch 0 has no defined Thomas solution (algo=0 divides by zero).
inline bool IsZeroPivotKind(const std::string &kind)
{
    return kind == "zero_pivot";
}

inline CgtsvBatch MakeCgtsvBatch(const CgtsvInterleavedBatchParam &p)
{
    const std::string &kind = p.kind;
    if (kind == "known_solution") {
        return MakeKnownSolution(p.m, p.batch_count, p.seed);
    }
    if (kind == "dominant") {
        return MakeDominant(p.m, p.batch_count, p.seed);
    }
    if (kind == "pivot") {
        return MakePivot(p.m, p.batch_count, p.seed);
    }
    if (kind == "modulus_tie") {
        return MakeModulusTie(p.m, p.batch_count, p.seed);
    }
    if (kind == "imaginary") {
        return MakeAxisAligned(p.m, p.batch_count, p.seed);
    }
    if (kind == "scaled_large") {
        return MakeKnownSolution(p.m, p.batch_count, p.seed, 0x1p100f);
    }
    if (kind == "scaled_tiny") {
        return MakeKnownSolution(p.m, p.batch_count, p.seed, 0x1p-100f);
    }
    if (kind == "zero_pivot") {
        return MakeZeroPivot(p.m, p.batch_count, p.seed);
    }
    if (kind == "signed_zero") {
        return MakeSignedZero(p.m, p.batch_count, p.seed);
    }
    if (kind == "nan_rhs" || kind == "inf_rhs" || kind == "singular") {
        return MakeDiagnostic(p.m, p.batch_count, p.seed, kind == "nan_rhs" ? 1 : (kind == "inf_rhs" ? 2 : 3));
    }
    throw std::invalid_argument("unknown cgtsv_interleaved_batch kind: " + kind);
}

// ---------------------------------------------------------------------------
// Independent golden: complex128 banded Givens QR (bandwidth 1), one system.
// ---------------------------------------------------------------------------
inline void RotatePair(std::vector<High> &band, std::vector<High> &b, int column, int row, int m)
{
    const High a = band[static_cast<size_t>(column) * kCgtsvBandedSlots + 1];
    const High lower = band[static_cast<size_t>(row) * kCgtsvBandedSlots];
    const double norm = std::hypot(std::abs(a), std::abs(lower));
    const double safeNorm = norm == 0.0 ? 1.0 : norm;
    const High alpha = std::abs(a) == 0.0 ? High(1.0, 0.0) : a / std::abs(a);
    double cosine = std::abs(a) / safeNorm;
    const High sine = alpha * std::conj(lower) / safeNorm;
    if (norm == 0.0) {
        cosine = 1.0;
    }
    const int last = std::min(m, column + 3);
    for (int j = column; j < last; ++j) {
        const int upperSlot = j - column + 1;
        const int lowerSlot = j - row + 1;
        const High upper = band[static_cast<size_t>(column) * kCgtsvBandedSlots + upperSlot];
        const High below = band[static_cast<size_t>(row) * kCgtsvBandedSlots + lowerSlot];
        band[static_cast<size_t>(column) * kCgtsvBandedSlots + upperSlot] = cosine * upper + sine * below;
        band[static_cast<size_t>(row) * kCgtsvBandedSlots + lowerSlot] = -std::conj(sine) * upper + cosine * below;
    }
    const High upperRhs = b[column];
    const High lowerRhs = b[row];
    b[column] = cosine * upperRhs + sine * lowerRhs;
    b[row] = -std::conj(sine) * upperRhs + cosine * lowerRhs;
}

inline std::vector<High> SolveGoldenSystem(const std::vector<High> &lo, const std::vector<High> &diag,
                                           const std::vector<High> &up, const std::vector<High> &rhs)
{
    const int m = static_cast<int>(diag.size());
    std::vector<High> band(static_cast<size_t>(m) * kCgtsvBandedSlots, High(0.0, 0.0));
    std::vector<High> b = rhs;
    std::vector<High> x(m, High(0.0, 0.0));
    for (int row = 0; row < m; ++row) {
        if (row > 0) {
            band[static_cast<size_t>(row) * kCgtsvBandedSlots] = lo[row];
        }
        band[static_cast<size_t>(row) * kCgtsvBandedSlots + 1] = diag[row];
        if (row + 1 < m) {
            band[static_cast<size_t>(row) * kCgtsvBandedSlots + 2] = up[row];
        }
    }
    for (int column = 0; column + 1 < m; ++column) {
        RotatePair(band, b, column, column + 1, m);
    }
    for (int row = m - 1; row >= 0; --row) {
        High value = b[row];
        const int last = std::min(m, row + 3);
        for (int j = row + 1; j < last; ++j) {
            value -= band[static_cast<size_t>(row) * kCgtsvBandedSlots + (j - row + 1)] * x[j];
        }
        x[row] = value / band[static_cast<size_t>(row) * kCgtsvBandedSlots + 1];
    }
    return x;
}

// Solution of every system in [firstBatch, batchCount) as interleaved (real, imag) doubles.
inline std::vector<double> CgtsvGolden(const CgtsvBatch &data, int firstBatch = 0)
{
    const int m = data.m;
    std::vector<High> lo(m), diag(m), up(m), rhs(m);
    std::vector<double> golden;
    for (int b = firstBatch; b < data.batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            lo[row] = row > 0 ? Promote(data.dl[At(row, b, data.batchCount)]) : High(0.0, 0.0);
            diag[row] = Promote(data.d[At(row, b, data.batchCount)]);
            up[row] = row + 1 < m ? Promote(data.du[At(row, b, data.batchCount)]) : High(0.0, 0.0);
            rhs[row] = Promote(data.x[At(row, b, data.batchCount)]);
        }
        const std::vector<High> x = SolveGoldenSystem(lo, diag, up, rhs);
        for (int row = 0; row < m; ++row) {
            golden.push_back(x[row].real());
            golden.push_back(x[row].imag());
        }
    }
    return golden;
}

// Relative residual max|A x - b| / (max|A| * max|x| + max|b|) over the systems in [firstBatch, batchCount).
inline double CgtsvMaxRelativeResidual(const CgtsvBatch &data, const std::vector<double> &solution, int firstBatch = 0)
{
    const int m = data.m;
    double worst = 0.0;
    for (int b = firstBatch; b < data.batchCount; ++b) {
        const size_t base = 2ULL * static_cast<size_t>(m) * static_cast<size_t>(b - firstBatch);
        double rowNormMax = 0.0;
        double xMax = 0.0;
        double bMax = 0.0;
        double residualMax = 0.0;
        for (int row = 0; row < m; ++row) {
            const High d0 = Promote(data.d[At(row, b, data.batchCount)]);
            const High l0 = row > 0 ? Promote(data.dl[At(row, b, data.batchCount)]) : High(0.0, 0.0);
            const High u0 = row + 1 < m ? Promote(data.du[At(row, b, data.batchCount)]) : High(0.0, 0.0);
            const auto component = [&](int r) {
                return High(solution[base + 2 * r], solution[base + 2 * r + 1]);
            };
            const High xr = component(row);
            const High xPrev = row > 0 ? component(row - 1) : High(0.0, 0.0);
            const High xNext = row + 1 < m ? component(row + 1) : High(0.0, 0.0);
            const High rhs = Promote(data.x[At(row, b, data.batchCount)]);
            residualMax = std::max(residualMax, std::abs(d0 * xr + l0 * xPrev + u0 * xNext - rhs));
            rowNormMax = std::max(rowNormMax, std::abs(d0) + std::abs(l0) + std::abs(u0));
            xMax = std::max(xMax, std::abs(xr));
            bMax = std::max(bMax, std::abs(rhs));
        }
        const double scale = rowNormMax * xMax + bMax;
        if (scale > 0.0) {
            worst = std::max(worst, residualMax / scale);
        }
    }
    return worst;
}

}  // namespace sparse_test

#endif  // TEST_CGTSV_INTERLEAVED_BATCH_GOLDEN_H_
