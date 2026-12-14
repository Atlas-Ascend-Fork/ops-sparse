/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_CGPSV_INTERLEAVED_BATCH_GOLDEN_H_
#define TEST_CGPSV_INTERLEAVED_BATCH_GOLDEN_H_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#include "cann_ops_sparse.h"

namespace sparse_test {

using Complex64 = aclsparseComplex64;
using Complex128 = std::complex<double>;

static_assert(std::is_standard_layout<Complex64>::value, "complex64 must stay a standard-layout struct");
static_assert(sizeof(Complex64) == 8 && sizeof(std::complex<float>) == 8,
              "aclsparseComplex64 and std::complex<float> must both be 8 bytes");
static_assert(offsetof(Complex64, real) == 0 && offsetof(Complex64, imag) == 4,
              "complex64 real/imaginary offsets must be 0/4");
static_assert(sizeof(aclsparseComplex) == sizeof(Complex64) && offsetof(aclsparseComplex, x) == 0 &&
                  offsetof(aclsparseComplex, y) == 4,
              "aclsparseComplex and aclsparseComplex64 share the complex64 layout");

inline Complex64 MakeComplex64(float real, float imag) { return Complex64{real, imag}; }

inline Complex64 ToComplex64(const Complex128& value)
{
    return Complex64{static_cast<float>(value.real()), static_cast<float>(value.imag())};
}

inline Complex128 ToComplex128(Complex64 value)
{
    return Complex128(value.real, value.imag);
}

// Interleaved layout: element (row, batch) sits at row * batchCount + batch.
inline size_t InterleavedIndex(int row, int batch, int batchCount)
{
    return static_cast<size_t>(row) * static_cast<size_t>(batchCount) + static_cast<size_t>(batch);
}

struct PentadiagMatrixC {
    int m = 0;
    int batchCount = 0;
    std::vector<Complex64> ds, dl, d, du, dw;
};

inline Complex64 RandomComplex(std::mt19937& rng, double lo, double hi)
{
    std::uniform_real_distribution<double> dist(lo, hi);
    return ToComplex64(Complex128(dist(rng), dist(rng)));
}

inline std::vector<Complex64> EmptyBands(size_t total)
{
    return std::vector<Complex64>(total, MakeComplex64(0.0f, 0.0f));
}

// An m x batchCount system whose five interleaved coefficient bands are zero.
inline PentadiagMatrixC NewPentadiagC(int m, int batchCount)
{
    PentadiagMatrixC a;
    a.m = m;
    a.batchCount = batchCount;
    const size_t total = static_cast<size_t>(m) * static_cast<size_t>(batchCount);
    for (std::vector<Complex64>* band : {&a.ds, &a.dl, &a.d, &a.du, &a.dw}) {
        *band = EmptyBands(total);
    }
    return a;
}

// Off-diagonals are random complex numbers inside [-radius, radius]^2 and the
// main diagonal exceeds the row sum of the off-diagonal magnitudes by `margin`.
// Every coefficient is then multiplied by `scale`.
inline PentadiagMatrixC makePentadiagC(int m, int batchCount, uint32_t seed, double radius, double margin,
                                       double scale = 1.0)
{
    PentadiagMatrixC a = NewPentadiagC(m, batchCount);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> phase(-0.5, 0.5);
    for (int b = 0; b < batchCount; ++b) {
        for (int i = 0; i < m; ++i) {
            const Complex64 ds = (i >= 2) ? RandomComplex(rng, -radius, radius) : MakeComplex64(0.0f, 0.0f);
            const Complex64 dl = (i >= 1) ? RandomComplex(rng, -radius, radius) : MakeComplex64(0.0f, 0.0f);
            const Complex64 du = (i + 1 < m) ? RandomComplex(rng, -radius, radius) : MakeComplex64(0.0f, 0.0f);
            const Complex64 dw = (i + 2 < m) ? RandomComplex(rng, -radius, radius) : MakeComplex64(0.0f, 0.0f);
            const double offSum = std::abs(ToComplex128(ds)) + std::abs(ToComplex128(dl)) +
                                  std::abs(ToComplex128(du)) + std::abs(ToComplex128(dw));
            const Complex128 main = Complex128(offSum + margin, margin * phase(rng));
            const size_t idx = InterleavedIndex(i, b, batchCount);
            a.ds[idx] = ToComplex64(ToComplex128(ds) * scale);
            a.dl[idx] = ToComplex64(ToComplex128(dl) * scale);
            a.du[idx] = ToComplex64(ToComplex128(du) * scale);
            a.dw[idx] = ToComplex64(ToComplex128(dw) * scale);
            a.d[idx] = ToComplex64(main * scale);
        }
    }
    return a;
}

inline PentadiagMatrixC makeIdentityPentadiagC(int m, int batchCount)
{
    PentadiagMatrixC a = NewPentadiagC(m, batchCount);
    a.d.assign(a.d.size(), MakeComplex64(1.0f, 0.0f));
    return a;
}

// Every diagonal entry is an independent random complex number in [lo, hi]^2
// (no diagonal dominance); the endpoint entries stay zero.
inline PentadiagMatrixC makeRandomPentadiagC(int m, int batchCount, uint32_t seed, double lo, double hi)
{
    PentadiagMatrixC a = NewPentadiagC(m, batchCount);
    std::mt19937 rng(seed);
    for (int b = 0; b < batchCount; ++b) {
        for (int i = 0; i < m; ++i) {
            const size_t idx = InterleavedIndex(i, b, batchCount);
            if (i >= 2) { a.ds[idx] = RandomComplex(rng, lo, hi); }
            if (i >= 1) { a.dl[idx] = RandomComplex(rng, lo, hi); }
            a.d[idx] = RandomComplex(rng, lo, hi);
            if (i + 1 < m) { a.du[idx] = RandomComplex(rng, lo, hi); }
            if (i + 2 < m) { a.dw[idx] = RandomComplex(rng, lo, hi); }
        }
    }
    return a;
}

inline PentadiagMatrixC ScalePentadiagC(const PentadiagMatrixC& a, double scale)
{
    PentadiagMatrixC out = a;
    std::vector<std::vector<Complex64>*> bands = {&out.ds, &out.dl, &out.d, &out.du, &out.dw};
    for (auto* band : bands) {
        for (Complex64& value : *band) {
            value = ToComplex64(ToComplex128(value) * scale);
        }
    }
    return out;
}

inline std::vector<Complex64> makeRandomRhsC(int m, int batchCount, uint32_t seed, double scale = 1.0)
{
    std::mt19937 rng(seed);
    std::vector<Complex64> rhs(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    for (Complex64& value : rhs) {
        value = ToComplex64(ToComplex128(RandomComplex(rng, -1.0, 1.0)) * scale);
    }
    return rhs;
}

// b = A * x in complex128, narrowed to complex64 (the input precision of the solver).
inline std::vector<Complex64> makeKnownSolutionRhsC(const PentadiagMatrixC& a, const std::vector<Complex64>& x)
{
    const int m = a.m;
    const int bc = a.batchCount;
    std::vector<Complex64> rhs(static_cast<size_t>(m) * static_cast<size_t>(bc));
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            Complex128 sum = ToComplex128(a.d[InterleavedIndex(i, b, bc)]) * ToComplex128(x[InterleavedIndex(i, b, bc)]);
            const struct { int offset; const std::vector<Complex64>* band; } terms[] = {
                {-2, &a.ds}, {-1, &a.dl}, {1, &a.du}, {2, &a.dw}};
            for (const auto& term : terms) {
                const int j = i + term.offset;
                if (j >= 0 && j < m) {
                    sum += ToComplex128((*term.band)[InterleavedIndex(i, b, bc)]) * ToComplex128(x[InterleavedIndex(j, b, bc)]);
                }
            }
            rhs[InterleavedIndex(i, b, bc)] = ToComplex64(sum);
        }
    }
    return rhs;
}

// ---------------------------------------------------------------------------
// Independent CPU golden: complex128 QR with Householder reflectors on the band
// (a different elimination than the Givens kernel), then back-substitution.
// ---------------------------------------------------------------------------
constexpr int kGoldenLower = 2;
constexpr int kGoldenUpper = 4;
constexpr int kGoldenWidth = kGoldenLower + kGoldenUpper + 1;
using GoldenBand = std::vector<Complex128>;

// Row `row` of the band keeps the columns row - kGoldenLower .. row + kGoldenUpper.
inline Complex128& GoldenBandAt(GoldenBand& band, int row, int col)
{
    return band[static_cast<size_t>(row) * kGoldenWidth + static_cast<size_t>(col - row + kGoldenLower)];
}

inline const Complex128& GoldenBandAt(const GoldenBand& band, int row, int col)
{
    return band[static_cast<size_t>(row) * kGoldenWidth + static_cast<size_t>(col - row + kGoldenLower)];
}

// Copy batch b of the interleaved complex64 coefficients into a complex128 band.
inline GoldenBand LoadGoldenBand(const PentadiagMatrixC& a, int b)
{
    GoldenBand band(static_cast<size_t>(a.m) * kGoldenWidth, Complex128(0.0, 0.0));
    const struct { int offset; const std::vector<Complex64>* values; } terms[] = {
        {-2, &a.ds}, {-1, &a.dl}, {0, &a.d}, {1, &a.du}, {2, &a.dw}};
    for (int i = 0; i < a.m; ++i) {
        for (const auto& term : terms) {
            const int col = i + term.offset;
            if (col >= 0 && col < a.m) {
                GoldenBandAt(band, i, col) = ToComplex128((*term.values)[InterleavedIndex(i, b, a.batchCount)]);
            }
        }
    }
    return band;
}

// Apply the reflector I - beta * v * v^H to rows i..last of columns i..i+kGoldenUpper and to q.
inline void ApplyGoldenReflector(GoldenBand& band, std::vector<Complex128>& q, int i, int last,
                                 const Complex128* v, double beta)
{
    const int m = static_cast<int>(q.size());
    for (int c = i; c <= std::min(i + kGoldenUpper, m - 1); ++c) {
        Complex128 dot(0.0, 0.0);
        for (int k = 0; i + k <= last; ++k) { dot += std::conj(v[k]) * GoldenBandAt(band, i + k, c); }
        for (int k = 0; i + k <= last; ++k) { GoldenBandAt(band, i + k, c) -= beta * v[k] * dot; }
    }
    Complex128 dotRhs(0.0, 0.0);
    for (int k = 0; i + k <= last; ++k) { dotRhs += std::conj(v[k]) * q[i + k]; }
    for (int k = 0; i + k <= last; ++k) { q[i + k] -= beta * v[k] * dotRhs; }
}

// Eliminate the lower band column by column; q becomes Q^H * b.
inline void HouseholderQrGolden(GoldenBand& band, std::vector<Complex128>& q)
{
    const int m = static_cast<int>(q.size());
    for (int i = 0; i < m; ++i) {
        const int last = std::min(i + kGoldenLower, m - 1);
        Complex128 v[kGoldenLower + 1] = {Complex128(0.0, 0.0), Complex128(0.0, 0.0), Complex128(0.0, 0.0)};
        double normSq = 0.0;
        for (int k = 0; i + k <= last; ++k) {
            v[k] = GoldenBandAt(band, i + k, i);
            normSq += std::norm(v[k]);
        }
        if (normSq == 0.0) { continue; }
        const double norm = std::sqrt(normSq);
        const Complex128 alpha = (std::abs(v[0]) == 0.0) ? Complex128(-norm, 0.0)
                                                         : -v[0] / std::abs(v[0]) * norm;
        v[0] -= alpha;
        double vNormSq = 0.0;
        for (int k = 0; i + k <= last; ++k) { vNormSq += std::norm(v[k]); }
        if (vNormSq == 0.0) { continue; }
        ApplyGoldenReflector(band, q, i, last, v, 2.0 / vNormSq);
        for (int k = 1; i + k <= last; ++k) { GoldenBandAt(band, i + k, i) = Complex128(0.0, 0.0); }
    }
}

// Solve R * x = q for batch b, where R is the upper band of width kGoldenUpper.
inline void BackSubstituteGolden(const GoldenBand& band, const std::vector<Complex128>& q, int b, int bc,
                                 std::vector<Complex128>& x)
{
    const int m = static_cast<int>(q.size());
    for (int i = m - 1; i >= 0; --i) {
        Complex128 sum = q[i];
        for (int c = i + 1; c <= std::min(i + kGoldenUpper, m - 1); ++c) {
            sum -= GoldenBandAt(band, i, c) * x[InterleavedIndex(c, b, bc)];
        }
        x[InterleavedIndex(i, b, bc)] = sum / GoldenBandAt(band, i, i);
    }
}

inline std::vector<Complex128> QrPentadiagSolveGoldenC(const PentadiagMatrixC& a, const std::vector<Complex64>& rhs)
{
    std::vector<Complex128> x(static_cast<size_t>(a.m) * static_cast<size_t>(a.batchCount));
    std::vector<Complex128> q(static_cast<size_t>(a.m));
    for (int b = 0; b < a.batchCount; ++b) {
        GoldenBand band = LoadGoldenBand(a, b);
        for (int i = 0; i < a.m; ++i) { q[i] = ToComplex128(rhs[InterleavedIndex(i, b, a.batchCount)]); }
        HouseholderQrGolden(band, q);
        BackSubstituteGolden(band, q, b, a.batchCount, x);
    }
    return x;
}

// The golden must reproduce a known solution of a diagonally dominant system.
inline bool PentadiagGoldenSelfTestC(int m, int batchCount, uint32_t seed)
{
    const PentadiagMatrixC a = makePentadiagC(m, batchCount, seed, 1.0, 2.0);
    std::vector<Complex64> xTrue(static_cast<size_t>(m) * static_cast<size_t>(batchCount));
    std::mt19937 rng(seed + 5000);
    for (Complex64& value : xTrue) { value = RandomComplex(rng, -2.0, 2.0); }
    const std::vector<Complex64> rhs = makeKnownSolutionRhsC(a, xTrue);
    const std::vector<Complex128> x = QrPentadiagSolveGoldenC(a, rhs);
    // The RHS is narrowed to complex64 first, so the known solution is only recovered to that precision.
    double maxError = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        maxError = std::max(maxError, std::abs(x[i] - ToComplex128(xTrue[i])) / (1.0 + std::abs(ToComplex128(xTrue[i]))));
    }
    if (maxError > 1e-5) {
        std::cerr << "[golden self-test] m=" << m << " batch=" << batchCount
                  << " max error " << maxError << "\n";
        return false;
    }
    return true;
}

struct ResidualC {
    double residualInf = 0.0;         // max_i |A * x - rhs|_inf
    double backwardError = 0.0;       // max_i |A * x - rhs|_i / (sum_j |A_ij| |x_j| + |rhs_i|)
};

inline ResidualC PentadiagResidualC(const PentadiagMatrixC& a, const std::vector<Complex64>& rhs,
                                    const std::vector<Complex128>& x)
{
    const int m = a.m;
    const int bc = a.batchCount;
    ResidualC result;
    for (int b = 0; b < bc; ++b) {
        for (int i = 0; i < m; ++i) {
            const size_t idx = InterleavedIndex(i, b, bc);
            Complex128 ax = ToComplex128(a.d[idx]) * x[idx];
            double rowSum = std::abs(ToComplex128(a.d[idx])) * std::abs(x[idx]);
            const struct { int offset; const std::vector<Complex64>* band; } terms[] = {
                {-2, &a.ds}, {-1, &a.dl}, {1, &a.du}, {2, &a.dw}};
            for (const auto& term : terms) {
                const int j = i + term.offset;
                if (j >= 0 && j < m) {
                    const Complex128 value = ToComplex128((*term.band)[idx]);
                    const Complex128 xj = x[InterleavedIndex(j, b, bc)];
                    ax += value * xj;
                    rowSum += std::abs(value) * std::abs(xj);
                }
            }
            const Complex128 r = ToComplex128(rhs[idx]);
            const double residual = std::abs(ax - r);
            result.residualInf = std::max(result.residualInf, residual);
            result.backwardError = std::max(result.backwardError, residual / (rowSum + std::abs(r) + 1e-300));
        }
    }
    return result;
}

}  // namespace sparse_test

#endif
