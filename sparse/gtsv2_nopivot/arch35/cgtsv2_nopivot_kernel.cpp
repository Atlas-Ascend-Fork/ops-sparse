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
 * \file cgtsv2_nopivot_kernel.cpp
 * \brief aclsparseCgtsv2_nopivot single-kernel Ascend 950 (arch35) device kernels.
 *
 * All paths execute in a SINGLE kernel launch per aclsparseCgtsv2_nopivot call:
 *   - Path 0 (m <= 32, nrhs <= cores):      pure register warp-shuffle PCR (1 warp/core)
 *   - Path 1 (m <= 32, nrhs > cores):       in-UB A-factorization + parallel RHS Thomas
 *   - Path 2 (33 <= m <= 256):              direct in-UB PCR (64 / 128 / 256 threads)
 *   - Path 3 (257 <= m <= 4096):            in-UB substructuring (P=128/256) + in-UB PCR
 *   - Path 4 (m > 4096):                    fused single-kernel A-factor + SyncAll + in-place RHS Thomas
 */

#include <cstdint>

#include "acl/acl_rt.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

#include "cgtsv2_nopivot_kernel.h"
#include "log/log.h"

namespace {

struct Complex {
    float real;
    float imag;
};
static_assert(sizeof(Complex) == 8U, "complex64 layout must be 8 bytes");

__simt_callee__ inline Complex ReadGm(__gm__ const Complex *ptr, int64_t idx)
{
    return {ptr[idx].real, ptr[idx].imag};
}

__simt_callee__ inline void WriteGm(__gm__ Complex *ptr, int64_t idx, Complex v)
{
    ptr[idx].real = v.real;
    ptr[idx].imag = v.imag;
}

__simt_callee__ inline Complex ReadUb(__ubuf__ const Complex *ptr, int32_t idx)
{
    return {ptr[idx].real, ptr[idx].imag};
}

__simt_callee__ inline void WriteUb(__ubuf__ Complex *ptr, int32_t idx, Complex v)
{
    ptr[idx].real = v.real;
    ptr[idx].imag = v.imag;
}

__simt_callee__ inline Complex Mul(Complex a, Complex b)
{
    return {
        fmaf(a.real, b.real, -a.imag * b.imag),
        fmaf(a.real, b.imag, a.imag * b.real)
    };
}

__simt_callee__ inline Complex NegMul(Complex a, Complex b)
{
    return {
        fmaf(-a.real, b.real, a.imag * b.imag),
        fmaf(-a.real, b.imag, -a.imag * b.real)
    };
}

__simt_callee__ inline Complex SubProduct(Complex value, Complex factor, Complex other)
{
    return {
        fmaf(-factor.real, other.real, fmaf(factor.imag, other.imag, value.real)),
        fmaf(-factor.real, other.imag, fmaf(-factor.imag, other.real, value.imag))
    };
}

__simt_callee__ inline uint32_t FloatToBits(float v)
{
    union {
        float f;
        uint32_t u;
    } x{v};
    return x.u;
}

__simt_callee__ inline float BitsToFloat(uint32_t u)
{
    union {
        uint32_t u;
        float f;
    } x{u};
    return x.f;
}

constexpr uint32_t kFp32ExpShift = 23U;
constexpr uint32_t kFp32ExpMask = 0xFFU;
constexpr int32_t kFp32ExpBias = 127;
constexpr uint32_t kFp32SignMask = 0x80000000U;
constexpr uint32_t kFp32InfBits = 0x7f800000U;
constexpr uint32_t kFp32QuietNanBits = 0x7fc00000U;

constexpr uint32_t kWarpLaneMask = cgtsv2_nopivot::kWarpSize - 1U;
constexpr uint32_t kWarpShift = 5U;
static_assert((1U << kWarpShift) == cgtsv2_nopivot::kWarpSize, "kWarpShift must match kWarpSize");

constexpr int32_t kSmallMMaxElems = cgtsv2_nopivot::kWarpPcrMaxM;
constexpr int32_t kSmallMWOffset = 0;
constexpr int32_t kSmallMDPrimeOffset = kSmallMMaxElems;
constexpr int32_t kSmallMDuOffset = 2 * kSmallMMaxElems;
constexpr uint32_t kSmallMComplexArrays = 3U;  // w, dPrime, du
constexpr int32_t kSmallMShiftOffset = static_cast<int32_t>(kSmallMComplexArrays) * kSmallMMaxElems;
constexpr uint32_t kSmallMShiftWords = static_cast<uint32_t>(kSmallMMaxElems) / 2U;
constexpr uint32_t kSmallMUbWords =
    kSmallMComplexArrays * static_cast<uint32_t>(kSmallMMaxElems) + kSmallMShiftWords;

constexpr uint32_t kUbPcrBankArrays = 4U;      // dl, d, du, b per bank
constexpr uint32_t kUbPcrBanks = 2U;
constexpr uint32_t kSubstructChunkArrays = 4U; // a, d/invD, du, b per chunk slot
constexpr uint32_t kSubstructPcrArrays = 4U;   // dl, d, du, b per PCR bank
constexpr uint32_t kSubstructPcrBanks = 2U;
constexpr uint32_t kSubstructScalarArrays = 3U;  // alphaS, gammaS, btildeS
constexpr uint32_t kSubstructFlagRegions = 2U;   // disjoint sweep-retry & reduced-PCR flag regions

template <uint32_t kThreads>
struct UbPcrUbLayout {
    static constexpr int32_t kStride = static_cast<int32_t>(kThreads);
    static constexpr int32_t kBank1Offset = static_cast<int32_t>(kUbPcrBankArrays) * kStride;
    static constexpr int32_t kFlagComplexOffset =
        static_cast<int32_t>(kUbPcrBanks * kUbPcrBankArrays) * kStride;
    static constexpr uint32_t kFlagWords = (kThreads / cgtsv2_nopivot::kWarpSize + 1U) / 2U;
    static constexpr uint32_t kTotalWords = static_cast<uint32_t>(kFlagComplexOffset) + kFlagWords;
};

template <uint32_t kParts, int32_t kMaxL>
struct SubstructUbLayout {
    static constexpr uint32_t kFlagComplexOffset =
        kSubstructChunkArrays * static_cast<uint32_t>(kMaxL) * kParts +
        (kSubstructPcrBanks * kSubstructPcrArrays + kSubstructScalarArrays) * kParts;
    static constexpr uint32_t kFlagWords = (kParts / cgtsv2_nopivot::kWarpSize + 1U) / 2U;
    static constexpr uint32_t kSweepFlagOffset = kFlagComplexOffset;
    static constexpr uint32_t kReducedFlagOffset = kFlagComplexOffset + kFlagWords;
    static constexpr uint32_t kTotalWords = kFlagComplexOffset + kSubstructFlagRegions * kFlagWords;
};

__simt_callee__ inline float DivideComponent(float num, float den)
{
    if (den != 0.0f) {
        return num / den;
    }
    if (num == 0.0f || isnan(num)) {
        return BitsToFloat(kFp32QuietNanBits);
    }
    const uint32_t sign = (FloatToBits(num) ^ FloatToBits(den)) & kFp32SignMask;
    return BitsToFloat(kFp32InfBits | sign);
}

constexpr float kHugeScaleThresh = 1.0e37f;  // < 2^124; keeps |denom| < 2^125 and 1/|denom| normal
constexpr float kScaleDownFactor = 0.0625f;  // exact 2^-4
constexpr float kScaleUpFactor = 16.0f;      // exact 2^4
constexpr float kPreScaleThresh = 1.0e32f;   // pre-elimination guard leaving > 2^16 headroom to FLT_MAX
constexpr float kPreScaleDown = 0.0000152587890625f;  // exact 2^-16
constexpr float kPreScaleUp = 65536.0f;               // exact 2^16
constexpr int32_t kPreScaleBits = 16;
constexpr int32_t kHugeExpThresh = 106;               // 2^106 ~= 8.1e31 < 1e32
constexpr int32_t kMaxNormShift = 120;
constexpr float kSubnormalLiftFactor = 16777216.0f;   // exact 2^24
constexpr int32_t kSubnormalLiftBits = 24;
constexpr int32_t kPcrNegInfExp = -1024;
constexpr int32_t kPcrSafePeakExp = 114;              // headroom to 2^128 for complex mul + 2 subs
constexpr int32_t kThomasSafeTarget = 112;            // minimal downscale ceiling for Thomas RHS
constexpr int32_t kFp32MinNormalExp = -126;
constexpr float kPcrFastMaxOp = 1.7592186e13f;        // exact 2^44; |num|,|op| < 2^44 & |den| >= 2^-24 => |w*op| < 2^112
constexpr float kPcrFastMinDen = 5.9604645e-8f;       // exact 2^-24

__simt_callee__ inline float MaxAbs(Complex v)
{
    const float ar = fabsf(v.real);
    const float ai = fabsf(v.imag);
    return (ar >= ai) ? ar : ai;
}

__simt_callee__ inline float Max3(float a, float b, float c)
{
    const float ab = (a >= b) ? a : b;
    return (ab >= c) ? ab : c;
}

__simt_callee__ inline bool IsHugeFinite(Complex v)
{
    const float m = MaxAbs(v);
    return m >= kPreScaleThresh && isfinite(m);
}

__simt_callee__ inline Complex Scale(Complex v, float s)
{
    return {v.real * s, v.imag * s};
}

__simt_callee__ inline float Pow2Float(int32_t shift)
{
    return BitsToFloat(static_cast<uint32_t>(kFp32ExpBias + shift) << kFp32ExpShift);
}

__simt_callee__ inline int32_t ExtractFp32Exp(float v)
{
    const uint32_t rawExp = (FloatToBits(v) >> kFp32ExpShift) & kFp32ExpMask;
    if (rawExp != 0U) {
        return static_cast<int32_t>(rawExp) - kFp32ExpBias;
    }
    const float lifted = v * kSubnormalLiftFactor;
    const uint32_t liftedExp = (FloatToBits(lifted) >> kFp32ExpShift) & kFp32ExpMask;
    return static_cast<int32_t>(liftedExp) - kFp32ExpBias - kSubnormalLiftBits;
}

__simt_callee__ inline Complex ScaleByPow2(Complex v, int32_t shift)
{
    if (shift == 0) {
        return v;
    }
    while (shift > kMaxNormShift) {
        v = Scale(v, Pow2Float(kMaxNormShift));
        shift -= kMaxNormShift;
    }
    while (shift < -kMaxNormShift) {
        v = Scale(v, Pow2Float(-kMaxNormShift));
        shift += kMaxNormShift;
    }
    return Scale(v, Pow2Float(shift));
}

__simt_callee__ inline int32_t FinitePosExp(Complex v)
{
    const float m = MaxAbs(v);
    return (m > 0.0f && isfinite(m)) ? ExtractFp32Exp(m) : kPcrNegInfExp;
}

__simt_callee__ inline int32_t MaxInt32(int32_t a, int32_t b)
{
    return (a >= b) ? a : b;
}

__simt_callee__ inline int32_t MinFiniteExp(int32_t curMin, int32_t cand)
{
    if (cand == kPcrNegInfExp) {
        return curMin;
    }
    if (curMin == kPcrNegInfExp) {
        return cand;
    }
    return (cand < curMin) ? cand : curMin;
}

// Per-row power-of-two normalization shift bringing max(|dl|,|d|,|du|) near [1, 2).
// Fast-paths rows already in [2^-4, 2^5), exact zeros, and non-finite entries to shift=0.
__simt_callee__ inline int32_t ComputeRowNormShift(Complex dl, Complex d, Complex du)
{
    const float maxA = Max3(MaxAbs(d), MaxAbs(dl), MaxAbs(du));
    if (maxA == 0.0f) {
        return 0;
    }
    const uint32_t rawExp = (FloatToBits(maxA) >> kFp32ExpShift) & kFp32ExpMask;
    if (rawExp == kFp32ExpMask) {
        return 0;
    }
    if (rawExp == 0U) {
        return kMaxNormShift;  // lift subnormal non-zero row into normal range
    }
    const int32_t exp = static_cast<int32_t>(rawExp) - kFp32ExpBias;
    if (exp >= -4 && exp <= 4) {
        return 0;
    }
    const int32_t shift = -exp;
    if (shift > kMaxNormShift) {
        return kMaxNormShift;
    }
    return (shift < -kMaxNormShift) ? -kMaxNormShift : shift;
}

__simt_callee__ inline bool IsScaledHugeFinite(Complex v, int32_t shift)
{
    const float m = MaxAbs(v);
    if (m == 0.0f || !isfinite(m)) {
        return false;
    }
    return (ExtractFp32Exp(m) + shift) >= kHugeExpThresh;
}

__simt_callee__ inline void ApplyPreDivideRecovery(Complex &num, Complex &den, bool scaleB)
{
    if (!scaleB) {
        return;
    }
    if (MaxAbs(num) < kPreScaleThresh) {
        num = Scale(num, kPreScaleUp);
    } else {
        den = Scale(den, kPreScaleDown);
    }
}

template <uint32_t kWarps>
__simt_callee__ inline bool ReadBlockAny(__ubuf__ const uint32_t *flags)
{
    uint32_t any = 0U;
    for (uint32_t w = 0U; w < kWarps; ++w) {
        any |= flags[w];
    }
    return any != 0U;
}

__simt_callee__ inline float ScaleForDivide(Complex &a, Complex &b)
{
    const float maxB = MaxAbs(b);
    if (maxB >= kHugeScaleThresh && isfinite(maxB)) {
        a = Scale(a, kScaleDownFactor);
        b = Scale(b, kScaleDownFactor);
        return 1.0f;
    }
    const float maxA = MaxAbs(a);
    if (maxA >= kHugeScaleThresh && isfinite(maxA)) {
        a = Scale(a, kScaleDownFactor);
        return kScaleUpFactor;
    }
    return 1.0f;
}

// Smith's complex division with power-of-two scaling for huge operands.
__simt_callee__ inline Complex Divide(Complex a, Complex b)
{
    const float postScale = ScaleForDivide(a, b);
    Complex q{};
    if (b.imag == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        q = {DivideComponent(a.real, b.real), DivideComponent(a.imag, b.real)};
    } else if (b.real == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        q = {DivideComponent(a.imag, b.imag), DivideComponent(-a.real, b.imag)};
    } else if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = b.imag / b.real;
        const float denom = fmaf(b.imag, ratio, b.real);
        q = {
            DivideComponent(fmaf(a.imag, ratio, a.real), denom),
            DivideComponent(fmaf(-a.real, ratio, a.imag), denom)
        };
    } else {
        const float ratio = b.real / b.imag;
        const float denom = fmaf(b.real, ratio, b.imag);
        q = {
            DivideComponent(fmaf(a.real, ratio, a.imag), denom),
            DivideComponent(fmaf(a.imag, ratio, -a.real), denom)
        };
    }
    return (postScale != 1.0f) ? Scale(q, postScale) : q;
}

__simt_callee__ inline Complex ScaledDivide(Complex num, Complex den, bool scaleB)
{
    ApplyPreDivideRecovery(num, den, scaleB);
    return Divide(num, den);
}

__simt_callee__ inline Complex SolveThomasBackSubRow(
    Complex bVal, Complex duVal, Complex xNext, Complex dpVal)
{
    if (IsHugeFinite(bVal) || IsHugeFinite(xNext)) {
        const Complex numScaled = SubProduct(Scale(bVal, kPreScaleDown), duVal, Scale(xNext, kPreScaleDown));
        return ScaledDivide(numScaled, dpVal, true);
    }
    return Divide(SubProduct(bVal, duVal, xNext), dpVal);
}

__simt_callee__ inline Complex UnscaleSolutionIf(Complex xScaled, bool scaleB)
{
    return scaleB ? Scale(xScaled, kPreScaleUp) : xScaled;
}

// ===========================================================================
// Path 0: m <= 32, nrhs <= aivCoreNum — Pure Register Warp-Shuffle PCR
// ===========================================================================
struct PcrRowState {
    Complex dl;
    Complex d;
    Complex du;
    Complex b;
};

__simt_callee__ inline int32_t PcrBranchPeakExp(
    Complex num, Complex den, Complex op0, Complex op1, Complex op2)
{
    const int32_t eNum = FinitePosExp(num);
    const int32_t eDen = FinitePosExp(den);
    if (eNum == kPcrNegInfExp || eDen == kPcrNegInfExp) {
        return kPcrNegInfExp;
    }
    const int32_t wExp = eNum - eDen;
    const int32_t opExp = MaxInt32(FinitePosExp(op0), MaxInt32(FinitePosExp(op1), FinitePosExp(op2)));
    return (opExp == kPcrNegInfExp) ? wExp : MaxInt32(wExp, wExp + opExp);
}

template <bool kFastDiv>
__simt_callee__ inline Complex PcrDivide(Complex num, Complex den);

template <>
__simt_callee__ inline Complex PcrDivide<false>(Complex num, Complex den)
{
    return Divide(num, den);
}

__simt_callee__ inline Complex FastDivide(Complex a, Complex b);

template <>
__simt_callee__ inline Complex PcrDivide<true>(Complex num, Complex den)
{
    return FastDivide(num, den);
}

template <bool kFastDiv>
__simt_callee__ inline Complex ComputeScaledPcrWeight(
    Complex num, Complex den, int32_t stepShift)
{
    if (stepShift == 0) {
        return PcrDivide<kFastDiv>(num, den);
    }
    const int32_t eDen = FinitePosExp(den);
    if (eDen == kPcrNegInfExp) {
        return PcrDivide<kFastDiv>(num, den);
    }
    const int32_t denShift = -eDen;
    return PcrDivide<kFastDiv>(ScaleByPow2(num, stepShift + denShift), ScaleByPow2(den, denShift));
}

__simt_callee__ inline bool PcrRowNeedsScaleCheck(
    const PcrRowState &row,
    bool hasLeft, const PcrRowState &leftRow,
    bool hasRight, const PcrRowState &rightRow)
{
    float maxVal = Max3(MaxAbs(row.d), MaxAbs(row.b), fmaxf(MaxAbs(row.dl), MaxAbs(row.du)));
    float minDen = 1.0f;
    if (hasLeft) {
        maxVal = fmaxf(maxVal, Max3(MaxAbs(leftRow.dl), MaxAbs(leftRow.du), MaxAbs(leftRow.b)));
        minDen = fminf(minDen, MaxAbs(leftRow.d));
    }
    if (hasRight) {
        maxVal = fmaxf(maxVal, Max3(MaxAbs(rightRow.dl), MaxAbs(rightRow.du), MaxAbs(rightRow.b)));
        minDen = fminf(minDen, MaxAbs(rightRow.d));
    }
    return !(maxVal < kPcrFastMaxOp) || !(minDen >= kPcrFastMinDen);
}

template <bool kFastDiv>
__simt_callee__ inline void PcrEliminateRow(
    PcrRowState &row,
    bool hasLeft, const PcrRowState &leftRow,
    bool hasRight, const PcrRowState &rightRow)
{
    int32_t stepShift = 0;
    if (PcrRowNeedsScaleCheck(row, hasLeft, leftRow, hasRight, rightRow)) {
        int32_t peakExp = MaxInt32(FinitePosExp(row.d), FinitePosExp(row.b));
        if (hasLeft) {
            peakExp = MaxInt32(peakExp, PcrBranchPeakExp(row.dl, leftRow.d, leftRow.dl, leftRow.du, leftRow.b));
        }
        if (hasRight) {
            peakExp = MaxInt32(peakExp, PcrBranchPeakExp(row.du, rightRow.d, rightRow.dl, rightRow.du, rightRow.b));
        }
        if (peakExp > kPcrSafePeakExp) {
            stepShift = kPcrSafePeakExp - peakExp;
        }
    }

    Complex newDl{0.0f, 0.0f};
    Complex newD = (stepShift == 0) ? row.d : ScaleByPow2(row.d, stepShift);
    Complex newDu{0.0f, 0.0f};
    Complex newB = (stepShift == 0) ? row.b : ScaleByPow2(row.b, stepShift);
    if (hasLeft) {
        const Complex wL = ComputeScaledPcrWeight<kFastDiv>(row.dl, leftRow.d, stepShift);
        newD = SubProduct(newD, wL, leftRow.du);
        newDl = NegMul(wL, leftRow.dl);
        newB = SubProduct(newB, wL, leftRow.b);
    }
    if (hasRight) {
        const Complex wR = ComputeScaledPcrWeight<kFastDiv>(row.du, rightRow.d, stepShift);
        newD = SubProduct(newD, wR, rightRow.dl);
        newDu = NegMul(wR, rightRow.du);
        newB = SubProduct(newB, wR, rightRow.b);
    }
    row = {newDl, newD, newDu, newB};
}

__simt_callee__ inline void WarpPcrStep(
    Complex &dl, Complex &d, Complex &du, Complex &b,
    int32_t tid, int32_t m, int32_t dist)
{
    const uint32_t udist = static_cast<uint32_t>(dist);
    const PcrRowState leftRow{
        {asc_shfl_up(dl.real, udist), asc_shfl_up(dl.imag, udist)},
        {asc_shfl_up(d.real, udist), asc_shfl_up(d.imag, udist)},
        {asc_shfl_up(du.real, udist), asc_shfl_up(du.imag, udist)},
        {asc_shfl_up(b.real, udist), asc_shfl_up(b.imag, udist)}
    };
    const PcrRowState rightRow{
        {asc_shfl_down(dl.real, udist), asc_shfl_down(dl.imag, udist)},
        {asc_shfl_down(d.real, udist), asc_shfl_down(d.imag, udist)},
        {asc_shfl_down(du.real, udist), asc_shfl_down(du.imag, udist)},
        {asc_shfl_down(b.real, udist), asc_shfl_down(b.imag, udist)}
    };
    if (tid >= m) {
        return;
    }
    PcrRowState row{dl, d, du, b};
    PcrEliminateRow<false>(row, tid >= dist, leftRow, tid + dist < m, rightRow);
    dl = row.dl;
    d = row.d;
    du = row.du;
    b = row.b;
}

__simt_callee__ inline void WriteWarpFlag(__ubuf__ uint32_t *flags, int32_t tid, bool localPred)
{
    const int32_t wAny = asc_any(localPred ? 1 : 0);
    const uint32_t utid = static_cast<uint32_t>(tid);
    if ((utid & kWarpLaneMask) == 0U) {
        flags[utid >> kWarpShift] = (wAny != 0) ? 1U : 0U;
    }
}

__simt_callee__ inline void LoadRowCoeffs(
    __gm__ const Complex *dlGm, __gm__ const Complex *dGm, __gm__ const Complex *duGm,
    int32_t tid, int32_t m, Complex &dl, Complex &d, Complex &du)
{
    dl = (tid > 0 && tid < m) ? ReadGm(dlGm, tid) : Complex{0.0f, 0.0f};
    d = (tid < m) ? ReadGm(dGm, tid) : Complex{1.0f, 0.0f};
    du = (tid + 1 < m) ? ReadGm(duGm, tid) : Complex{0.0f, 0.0f};
}

__simt_callee__ inline int32_t NormalizeRowCoeffs(bool active, Complex &dl, Complex &d, Complex &du)
{
    if (!active) {
        return 0;
    }
    const int32_t shift = ComputeRowNormShift(dl, d, du);
    if (shift != 0) {
        const float factor = Pow2Float(shift);
        dl = Scale(dl, factor);
        d = Scale(d, factor);
        du = Scale(du, factor);
    }
    return shift;
}

__simt_vf__ __aicore__ __launch_bounds__(cgtsv2_nopivot::kWarpSize) inline void
Cgtsv2WarpPcrSimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *bGm,
    int32_t m, int32_t nrhs, int32_t ldb, uint32_t numBlocks)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool active = (tid < m);
    Complex dlOrig{};
    Complex dOrig{};
    Complex duOrig{};
    LoadRowCoeffs(dlGm, dGm, duGm, tid, m, dlOrig, dOrig, duOrig);
    const int32_t rowShift = NormalizeRowCoeffs(active, dlOrig, dOrig, duOrig);

    for (uint32_t col = blockIdx.x; col < static_cast<uint32_t>(nrhs); col += numBlocks) {
        const int64_t colOff = static_cast<int64_t>(col) * ldb;
        Complex dl = dlOrig;
        Complex d = dOrig;
        Complex du = duOrig;
        const Complex bRaw = active ? ReadGm(bGm, colOff + tid) : Complex{0.0f, 0.0f};
        const bool scaleB = asc_any((active && IsScaledHugeFinite(bRaw, rowShift)) ? 1 : 0) != 0;
        const int32_t bShift = scaleB ? (rowShift - kPreScaleBits) : rowShift;
        Complex b = active ? ScaleByPow2(bRaw, bShift) : Complex{0.0f, 0.0f};
        for (int32_t dist = 1; dist < m; dist <<= 1) {
            WarpPcrStep(dl, d, du, b, tid, m, dist);
        }
        if (active) {
            WriteGm(bGm, colOff + tid, ScaledDivide(b, d, scaleB));
        }
    }
}

// ===========================================================================
// Path 1: m <= 32, nrhs > aivCoreNum — UB A-Factorization + Parallel RHS Thomas
// ===========================================================================
__simt_callee__ inline void FactorSmallMToUb(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __ubuf__ Complex *wUb,
    __ubuf__ Complex *dPrimeUb,
    __ubuf__ Complex *duUb,
    __ubuf__ int32_t *shiftUb,
    int32_t m)
{
    Complex dl0{0.0f, 0.0f};
    Complex dPrev = ReadGm(dGm, 0);
    Complex du0 = ReadGm(duGm, 0);
    shiftUb[0] = NormalizeRowCoeffs(true, dl0, dPrev, du0);
    WriteUb(wUb, 0, {0.0f, 0.0f});
    WriteUb(dPrimeUb, 0, dPrev);
    WriteUb(duUb, 0, du0);
    for (int32_t i = 1; i < m; ++i) {
        Complex dli = ReadGm(dlGm, i);
        Complex di = ReadGm(dGm, i);
        Complex dui = (i + 1 < m) ? ReadGm(duGm, i) : Complex{0.0f, 0.0f};
        shiftUb[i] = NormalizeRowCoeffs(true, dli, di, dui);
        const Complex wi = Divide(dli, dPrev);
        dPrev = SubProduct(di, wi, ReadUb(duUb, i - 1));
        WriteUb(wUb, i, wi);
        WriteUb(dPrimeUb, i, dPrev);
        WriteUb(duUb, i, dui);
    }
}

__simt_callee__ inline void RescaleColumnPrefix(
    __gm__ Complex *bGm, int64_t colOff, int32_t count, int32_t shift)
{
    for (int32_t k = 0; k < count; ++k) {
        WriteGm(bGm, colOff + k, ScaleByPow2(ReadGm(bGm, colOff + k), shift));
    }
}

__simt_callee__ inline int32_t ComputeThomasPrefixDelta(int32_t peak, int32_t minPrefixExp)
{
    const int32_t minNeeded = kThomasSafeTarget - peak;
    int32_t delta = (minNeeded < -kPreScaleBits) ? minNeeded : -kPreScaleBits;
    if (minPrefixExp != kPcrNegInfExp) {
        const int32_t normalFloorDelta = kFp32MinNormalExp - minPrefixExp;
        if (delta < normalFloorDelta) {
            delta = (normalFloorDelta < minNeeded) ? normalFloorDelta : minNeeded;
        }
    }
    return delta;
}

__simt_callee__ inline Complex LoadFirstThomasRhs(
    __gm__ Complex *bGm, int64_t colOff, int32_t rowShift,
    int32_t &colBShift, int32_t &minPrefixExp)
{
    const Complex bRaw = ReadGm(bGm, colOff);
    const int32_t eB = FinitePosExp(bRaw);
    const int32_t eShifted = (eB == kPcrNegInfExp) ? kPcrNegInfExp : (eB + rowShift);
    colBShift = (eShifted >= kPcrSafePeakExp) ? ComputeThomasPrefixDelta(eShifted, kPcrNegInfExp) : 0;
    const int32_t effShift = rowShift + colBShift;
    const Complex bPrev = ScaleByPow2(bRaw, effShift);
    if (effShift != 0) {
        WriteGm(bGm, colOff, bPrev);
    }
    minPrefixExp = FinitePosExp(bPrev);
    return bPrev;
}

__simt_callee__ inline Complex AdvanceThomasRhsRow(
    __gm__ Complex *bGm, int64_t colOff, int32_t row, Complex wi, Complex bPrev,
    int32_t rowShift, int32_t &colBShift, int32_t &minPrefixExp)
{
    const Complex bRaw = ReadGm(bGm, colOff + row);
    const int32_t eB = FinitePosExp(bRaw);
    const int32_t eBShifted = (eB == kPcrNegInfExp) ? kPcrNegInfExp : (eB + rowShift + colBShift);
    const int32_t ePrev = FinitePosExp(bPrev);
    const int32_t eW = FinitePosExp(wi);
    const int32_t eProd = (eW == kPcrNegInfExp || ePrev == kPcrNegInfExp) ? kPcrNegInfExp : (eW + ePrev);
    const int32_t peak = MaxInt32(eBShifted, MaxInt32(ePrev, eProd));
    if (peak >= kPcrSafePeakExp) {
        const int32_t delta = ComputeThomasPrefixDelta(peak, minPrefixExp);
        RescaleColumnPrefix(bGm, colOff, row, delta);
        bPrev = ScaleByPow2(bPrev, delta);
        colBShift += delta;
        if (minPrefixExp != kPcrNegInfExp) {
            minPrefixExp += delta;
        }
    }
    const Complex bi = ScaleByPow2(bRaw, rowShift + colBShift);
    const Complex bCur = SubProduct(bi, wi, bPrev);
    WriteGm(bGm, colOff + row, bCur);
    minPrefixExp = MinFiniteExp(minPrefixExp, FinitePosExp(bCur));
    return bCur;
}

__simt_vf__ __aicore__ __launch_bounds__(cgtsv2_nopivot::kLargeRhsThreads) inline void
Cgtsv2SmallMManyRhsSimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *bGm,
    __ubuf__ Complex *ub,
    int32_t m, int32_t nrhs, int32_t ldb, uint32_t numBlocks)
{
    // UB layout derived from kSmallM* constants: w, dPrime, du, shift
    __ubuf__ Complex *wUb = ub + kSmallMWOffset;
    __ubuf__ Complex *dPrimeUb = ub + kSmallMDPrimeOffset;
    __ubuf__ Complex *duUb = ub + kSmallMDuOffset;
    __ubuf__ int32_t *shiftUb = reinterpret_cast<__ubuf__ int32_t *>(ub + kSmallMShiftOffset);

    if (threadIdx.x == 0U) {
        FactorSmallMToUb(dlGm, dGm, duGm, wUb, dPrimeUb, duUb, shiftUb, m);
    }
    asc_syncthreads();

    const uint32_t stride = numBlocks * cgtsv2_nopivot::kLargeRhsThreads;
    const uint32_t start = blockIdx.x * cgtsv2_nopivot::kLargeRhsThreads + threadIdx.x;
    for (uint32_t col = start; col < static_cast<uint32_t>(nrhs); col += stride) {
        const int64_t colOff = static_cast<int64_t>(col) * ldb;
        int32_t colBShift = 0;
        int32_t minPrefixExp = kPcrNegInfExp;
        Complex bPrev = LoadFirstThomasRhs(bGm, colOff, shiftUb[0], colBShift, minPrefixExp);
        for (int32_t i = 1; i < m; ++i) {
            bPrev = AdvanceThomasRhsRow(
                bGm, colOff, i, ReadUb(wUb, i), bPrev, shiftUb[i], colBShift, minPrefixExp);
        }
        Complex xNext = Divide(bPrev, ReadUb(dPrimeUb, m - 1));
        WriteGm(bGm, colOff + (m - 1), ScaleByPow2(xNext, -colBShift));
        for (int32_t i = m - 2; i >= 0; --i) {
            xNext = SolveThomasBackSubRow(
                ReadGm(bGm, colOff + i), ReadUb(duUb, i), xNext, ReadUb(dPrimeUb, i));
            WriteGm(bGm, colOff + i, ScaleByPow2(xNext, -colBShift));
        }
    }
}

// ===========================================================================
// Path 2: 33 <= m <= 256 — Direct In-UB PCR (kThreads = 64 / 128 / 256)
// ===========================================================================
template <int32_t kStride>
__simt_callee__ inline PcrRowState ReadUbPcrRow(__ubuf__ const Complex *src, int32_t idx)
{
    return {
        ReadUb(src, idx),
        ReadUb(src, kStride + idx),
        ReadUb(src, 2 * kStride + idx),
        ReadUb(src, 3 * kStride + idx)
    };
}

template <int32_t kStride>
__simt_callee__ inline void WriteUbPcrRow(__ubuf__ Complex *dst, int32_t idx, const PcrRowState &row)
{
    WriteUb(dst, idx, row.dl);
    WriteUb(dst, kStride + idx, row.d);
    WriteUb(dst, 2 * kStride + idx, row.du);
    WriteUb(dst, 3 * kStride + idx, row.b);
}

template <int32_t kStride>
__simt_callee__ inline void UbPcrStep(
    __ubuf__ const Complex *src,
    __ubuf__ Complex *dst,
    int32_t tid,
    int32_t m,
    int32_t dist)
{
    if (tid >= m) {
        return;
    }
    PcrRowState row = ReadUbPcrRow<kStride>(src, tid);
    const bool hasLeft = (tid >= dist);
    const bool hasRight = (tid + dist < m);
    const PcrRowState leftRow = hasLeft ? ReadUbPcrRow<kStride>(src, tid - dist) : PcrRowState{};
    const PcrRowState rightRow = hasRight ? ReadUbPcrRow<kStride>(src, tid + dist) : PcrRowState{};
    PcrEliminateRow<false>(row, hasLeft, leftRow, hasRight, rightRow);
    WriteUbPcrRow<kStride>(dst, tid, row);
}

template <int32_t kStride, uint32_t kWarps>
__simt_callee__ inline bool LoadUbPcrColumn(
    __ubuf__ Complex *bank0, __ubuf__ uint32_t *flagBuf,
    Complex dlOrig, Complex dOrig, Complex duOrig, Complex bRaw,
    int32_t rowShift, int32_t tid, int32_t m)
{
    const bool active = (tid < m);
    const bool localHugeB = active && IsScaledHugeFinite(bRaw, rowShift);
    if (active) {
        WriteUb(bank0, tid, dlOrig);
        WriteUb(bank0, kStride + tid, dOrig);
        WriteUb(bank0, 2 * kStride + tid, duOrig);
        WriteUb(bank0, 3 * kStride + tid, ScaleByPow2(bRaw, rowShift));
    }
    WriteWarpFlag(flagBuf, tid, localHugeB);
    asc_syncthreads();
    const bool scaleB = ReadBlockAny<kWarps>(flagBuf);
    if (scaleB) {
        if (active) {
            WriteUb(bank0, 3 * kStride + tid, ScaleByPow2(bRaw, rowShift - kPreScaleBits));
        }
        asc_syncthreads();
    }
    return scaleB;
}

template <uint32_t kThreads>
__simt_vf__ __aicore__ __launch_bounds__(kThreads) inline void
Cgtsv2UbPcrSimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *bGm,
    __ubuf__ Complex *ub,
    int32_t m, int32_t nrhs, int32_t ldb, uint32_t numBlocks)
{
    constexpr int32_t kStride = UbPcrUbLayout<kThreads>::kStride;
    constexpr uint32_t kWarps = kThreads / cgtsv2_nopivot::kWarpSize;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool active = (tid < m);
    __ubuf__ Complex *bank0 = ub;
    __ubuf__ Complex *bank1 = ub + UbPcrUbLayout<kThreads>::kBank1Offset;
    __ubuf__ uint32_t *flagB =
        reinterpret_cast<__ubuf__ uint32_t *>(ub + UbPcrUbLayout<kThreads>::kFlagComplexOffset);

    Complex dlOrig{};
    Complex dOrig{};
    Complex duOrig{};
    LoadRowCoeffs(dlGm, dGm, duGm, tid, m, dlOrig, dOrig, duOrig);
    const int32_t rowShift = NormalizeRowCoeffs(active, dlOrig, dOrig, duOrig);

    for (uint32_t col = blockIdx.x; col < static_cast<uint32_t>(nrhs); col += numBlocks) {
        const int64_t colOff = static_cast<int64_t>(col) * ldb;
        const Complex bRaw = active ? ReadGm(bGm, colOff + tid) : Complex{0.0f, 0.0f};
        const bool scaleB = LoadUbPcrColumn<kStride, kWarps>(
            bank0, flagB, dlOrig, dOrig, duOrig, bRaw, rowShift, tid, m);

        uint32_t parity = 0U;
        for (int32_t dist = 1; dist < m; dist <<= 1) {
            __ubuf__ const Complex *src = (parity == 0U) ? bank0 : bank1;
            __ubuf__ Complex *dst = (parity == 0U) ? bank1 : bank0;
            UbPcrStep<kStride>(src, dst, tid, m, dist);
            asc_syncthreads();
            parity = 1U - parity;
        }

        __ubuf__ const Complex *finalBank = (parity == 0U) ? bank0 : bank1;
        if (active) {
            const Complex x = ScaledDivide(
                ReadUb(finalBank, 3 * kStride + tid), ReadUb(finalBank, kStride + tid), scaleB);
            WriteGm(bGm, colOff + tid, x);
        }
        asc_syncthreads();
    }
}

// Fast branch-light Smith reciprocal & division for substructuring domain (m > 256),
// with power-of-two scaling to prevent denom/numerator overflow on huge operands.
__simt_callee__ inline Complex FastReciprocal(Complex b)
{
    const float maxB = MaxAbs(b);
    float postScale = 1.0f;
    if (maxB >= kHugeScaleThresh && isfinite(maxB)) {
        b = Scale(b, kScaleDownFactor);
        postScale = kScaleDownFactor;
    }
    Complex inv{};
    if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = b.imag / b.real;
        const float invDen = 1.0f / fmaf(b.imag, ratio, b.real);
        inv = {invDen, -ratio * invDen};
    } else {
        const float ratio = b.real / b.imag;
        const float invDen = 1.0f / fmaf(b.real, ratio, b.imag);
        inv = {ratio * invDen, -invDen};
    }
    return (postScale != 1.0f) ? Scale(inv, postScale) : inv;
}

__simt_callee__ inline Complex FastDivide(Complex a, Complex b)
{
    const float postScale = ScaleForDivide(a, b);
    Complex q{};
    if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = b.imag / b.real;
        const float invDen = 1.0f / fmaf(b.imag, ratio, b.real);
        q = {
            fmaf(a.imag, ratio, a.real) * invDen,
            fmaf(-a.real, ratio, a.imag) * invDen
        };
    } else {
        const float ratio = b.real / b.imag;
        const float invDen = 1.0f / fmaf(b.real, ratio, b.imag);
        q = {
            fmaf(a.real, ratio, a.imag) * invDen,
            fmaf(a.imag, ratio, -a.real) * invDen
        };
    }
    return (postScale != 1.0f) ? Scale(q, postScale) : q;
}

__simt_callee__ inline Complex ScaledFastDivide(Complex num, Complex den, bool scaleB)
{
    ApplyPreDivideRecovery(num, den, scaleB);
    return FastDivide(num, den);
}

struct ReducedRowB {
    Complex bRaw;
    int32_t shift;
};

struct SubstructUbViews {
    __ubuf__ Complex *aUb;
    __ubuf__ Complex *dUb;
    __ubuf__ Complex *duUb;
    __ubuf__ Complex *bUb;
    __ubuf__ Complex *pcr0;
    __ubuf__ Complex *pcr1;
    __ubuf__ Complex *alphaS;
    __ubuf__ Complex *gammaS;
    __ubuf__ Complex *btildeS;
};

struct SubstructChunkEnd {
    Complex aPrev;
    Complex dPrev;
    Complex duPrev;
    Complex bPrev;
};

__simt_callee__ inline void NormalizeSubstructRow(
    SubstructChunkEnd &row, int32_t bScaleShift, bool &hugeRhsRisk)
{
    int32_t shift = ComputeRowNormShift(row.aPrev, row.dPrev, row.duPrev);
    const float maxB = MaxAbs(row.bPrev);
    if (maxB > 0.0f && isfinite(maxB)) {
        const int32_t expB = ExtractFp32Exp(maxB);
        if (expB + bScaleShift + shift >= kHugeExpThresh) {
            hugeRhsRisk = true;
            shift = kHugeExpThresh - 1 - (expB + bScaleShift);
        }
    }
    if (shift != 0) {
        row.aPrev = ScaleByPow2(row.aPrev, shift);
        row.dPrev = ScaleByPow2(row.dPrev, shift);
        row.duPrev = ScaleByPow2(row.duPrev, shift);
    }
    const int32_t totalBShift = shift + bScaleShift;
    if (totalBShift != 0) {
        row.bPrev = ScaleByPow2(row.bPrev, totalBShift);
    }
}

template <int32_t kPartCount>
__simt_callee__ inline SubstructChunkEnd SubstructForwardSweep(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ const Complex *bGm,
    const SubstructUbViews &ubViews,
    int32_t partIdx, int32_t chunkStart, int32_t chunkLen, int32_t m, int64_t colOff,
    int32_t bScaleShift, bool &hugeRhsRisk)
{
    SubstructChunkEnd endState{
        (chunkStart > 0) ? ReadGm(dlGm, chunkStart) : Complex{0.0f, 0.0f},
        ReadGm(dGm, chunkStart),
        ReadGm(duGm, chunkStart),
        ReadGm(bGm, colOff + chunkStart)
    };
    NormalizeSubstructRow(endState, bScaleShift, hugeRhsRisk);
    Complex invD = FastReciprocal(endState.dPrev);
    WriteUb(ubViews.aUb, partIdx, endState.aPrev);
    WriteUb(ubViews.dUb, partIdx, invD);
    WriteUb(ubViews.duUb, partIdx, endState.duPrev);
    WriteUb(ubViews.bUb, partIdx, endState.bPrev);

    for (int32_t k = 1; k < chunkLen; ++k) {
        const int32_t row = chunkStart + k;
        const int32_t ubIdx = k * kPartCount + partIdx;
        SubstructChunkEnd cur{
            ReadGm(dlGm, row),
            ReadGm(dGm, row),
            (row + 1 < m) ? ReadGm(duGm, row) : Complex{0.0f, 0.0f},
            ReadGm(bGm, colOff + row)
        };
        NormalizeSubstructRow(cur, bScaleShift, hugeRhsRisk);

        const Complex w = Mul(cur.aPrev, invD);
        endState.dPrev = SubProduct(cur.dPrev, w, endState.duPrev);
        endState.aPrev = NegMul(w, endState.aPrev);
        endState.bPrev = SubProduct(cur.bPrev, w, endState.bPrev);
        endState.duPrev = cur.duPrev;

        Complex dStored = endState.dPrev;
        if (k + 1 < chunkLen) {
            NormalizeSubstructRow(endState, 0, hugeRhsRisk);
            invD = FastReciprocal(endState.dPrev);
            dStored = invD;
        }
        WriteUb(ubViews.aUb, ubIdx, endState.aPrev);
        WriteUb(ubViews.dUb, ubIdx, dStored);
        WriteUb(ubViews.duUb, ubIdx, endState.duPrev);
        WriteUb(ubViews.bUb, ubIdx, endState.bPrev);
    }
    if (IsHugeFinite(endState.bPrev) || !isfinite(MaxAbs(endState.bPrev))) {
        hugeRhsRisk = true;
    }
    return endState;
}

template <int32_t kPartCount>
__simt_callee__ inline bool SubstructBackwardSweep(
    const SubstructUbViews &ubViews, int32_t partIdx, int32_t chunkLen)
{
    // ubViews.dUb stores pivot reciprocals (1 / d'_k) for interior rows 0 .. chunkLen - 2.
    const int32_t lastIntIdx = (chunkLen - 2) * kPartCount + partIdx;
    const Complex lastInteriorInvPivot = ReadUb(ubViews.dUb, lastIntIdx);
    Complex alpha = Mul(ReadUb(ubViews.aUb, lastIntIdx), lastInteriorInvPivot);
    Complex gamma = Mul(ReadUb(ubViews.duUb, lastIntIdx), lastInteriorInvPivot);
    Complex btilde = Mul(ReadUb(ubViews.bUb, lastIntIdx), lastInteriorInvPivot);
    bool btildeHuge = IsHugeFinite(btilde) || !isfinite(MaxAbs(btilde));
    for (int32_t k = chunkLen - 3; k >= 0; --k) {
        const int32_t ubIdx = k * kPartCount + partIdx;
        const Complex u = ReadUb(ubViews.duUb, ubIdx);
        const Complex rowInvPivot = ReadUb(ubViews.dUb, ubIdx);
        alpha = Mul(SubProduct(ReadUb(ubViews.aUb, ubIdx), u, alpha), rowInvPivot);
        gamma = Mul(NegMul(u, gamma), rowInvPivot);
        btilde = Mul(SubProduct(ReadUb(ubViews.bUb, ubIdx), u, btilde), rowInvPivot);
        btildeHuge = btildeHuge || IsHugeFinite(btilde) || !isfinite(MaxAbs(btilde));
    }
    WriteUb(ubViews.alphaS, partIdx, alpha);
    WriteUb(ubViews.gammaS, partIdx, gamma);
    WriteUb(ubViews.btildeS, partIdx, btilde);
    return btildeHuge;
}

template <int32_t kPartCount>
__simt_callee__ inline ReducedRowB SubstructAssembleReduced(
    const SubstructUbViews &ubViews, const SubstructChunkEnd &endState, int32_t partIdx,
    __ubuf__ uint32_t *flagB)
{
    Complex dlR = endState.aPrev;
    Complex dR = endState.dPrev;
    Complex duR{0.0f, 0.0f};
    Complex bR = endState.bPrev;
    if (partIdx + 1 < kPartCount) {
        const Complex u = endState.duPrev;
        dR = SubProduct(dR, u, ReadUb(ubViews.alphaS, partIdx + 1));
        duR = NegMul(u, ReadUb(ubViews.gammaS, partIdx + 1));
        bR = SubProduct(bR, u, ReadUb(ubViews.btildeS, partIdx + 1));
    }
    const int32_t rowShift = NormalizeRowCoeffs(true, dlR, dR, duR);
    WriteUb(ubViews.pcr0, partIdx, dlR);
    WriteUb(ubViews.pcr0, kPartCount + partIdx, dR);
    WriteUb(ubViews.pcr0, 2 * kPartCount + partIdx, duR);
    WriteUb(ubViews.pcr0, 3 * kPartCount + partIdx, ScaleByPow2(bR, rowShift));
    WriteWarpFlag(flagB, partIdx, IsScaledHugeFinite(bR, rowShift));
    return {bR, rowShift};
}

template <int32_t kPartCount>
__simt_callee__ inline void SubstructReducedPcrStep(
    __ubuf__ const Complex *src, __ubuf__ Complex *dst, int32_t partIdx, int32_t dist)
{
    PcrRowState row = ReadUbPcrRow<kPartCount>(src, partIdx);
    const bool hasLeft = (partIdx >= dist);
    const bool hasRight = (partIdx + dist < kPartCount);
    const PcrRowState leftRow = hasLeft ? ReadUbPcrRow<kPartCount>(src, partIdx - dist) : PcrRowState{};
    const PcrRowState rightRow = hasRight ? ReadUbPcrRow<kPartCount>(src, partIdx + dist) : PcrRowState{};
    PcrEliminateRow<true>(row, hasLeft, leftRow, hasRight, rightRow);
    WriteUbPcrRow<kPartCount>(dst, partIdx, row);
}

__simt_callee__ inline Complex ComputeSubstructRowSol(
    Complex bVal, Complex aVal, Complex duVal, Complex invDVal,
    Complex xLeft, Complex xNext, bool colScaledB)
{
    if (!colScaledB && (IsHugeFinite(bVal) || IsHugeFinite(xLeft) || IsHugeFinite(xNext))) {
        Complex num = SubProduct(Scale(bVal, kPreScaleDown), aVal, Scale(xLeft, kPreScaleDown));
        num = SubProduct(num, duVal, Scale(xNext, kPreScaleDown));
        return Scale(Mul(num, invDVal), kPreScaleUp);
    }
    Complex num = SubProduct(bVal, aVal, xLeft);
    num = SubProduct(num, duVal, xNext);
    return Mul(num, invDVal);
}

template <int32_t kPartCount>
__simt_callee__ inline void SubstructBackSubstitute(
    __gm__ Complex *bGm,
    const SubstructUbViews &ubViews,
    int32_t partIdx, int32_t chunkStart, int32_t chunkEnd, int32_t chunkLen,
    int64_t colOff, Complex xSelf, bool colScaledB)
{
    const Complex xLeft = (partIdx > 0) ? ReadUb(ubViews.alphaS, partIdx - 1) : Complex{0.0f, 0.0f};
    Complex xNext = xSelf;
    WriteGm(bGm, colOff + chunkEnd, UnscaleSolutionIf(xNext, colScaledB));
    for (int32_t k = chunkLen - 2; k >= 0; --k) {
        const int32_t ubIdx = k * kPartCount + partIdx;
        xNext = ComputeSubstructRowSol(
            ReadUb(ubViews.bUb, ubIdx), ReadUb(ubViews.aUb, ubIdx),
            ReadUb(ubViews.duUb, ubIdx), ReadUb(ubViews.dUb, ubIdx),
            xLeft, xNext, colScaledB);
        WriteGm(bGm, colOff + (chunkStart + k), UnscaleSolutionIf(xNext, colScaledB));
    }
}

template <int32_t kPartCount, uint32_t kWarps>
__simt_callee__ inline bool ApplyReducedPcrScale(
    const SubstructUbViews &ubViews, __ubuf__ const uint32_t *flagB, const ReducedRowB &rb, int32_t partIdx)
{
    const bool scaleB = ReadBlockAny<kWarps>(flagB);
    if (scaleB) {
        WriteUb(ubViews.pcr0, 3 * kPartCount + partIdx, ScaleByPow2(rb.bRaw, rb.shift - kPreScaleBits));
        asc_syncthreads();
    }
    return scaleB;
}

template <int32_t kPartCount>
__simt_callee__ inline SubstructUbViews MakeSubstructUbViews(__ubuf__ Complex *ub, int32_t chunkElems)
{
    __ubuf__ Complex *pcrBase = ub + static_cast<int32_t>(kSubstructChunkArrays) * chunkElems;
    __ubuf__ Complex *scalarBase = pcrBase + static_cast<int32_t>(kSubstructPcrBanks * kSubstructPcrArrays) * kPartCount;
    return {
        ub,
        ub + chunkElems,
        ub + 2 * chunkElems,
        ub + 3 * chunkElems,
        pcrBase,
        pcrBase + static_cast<int32_t>(kSubstructPcrArrays) * kPartCount,
        scalarBase,
        scalarBase + kPartCount,
        scalarBase + 2 * kPartCount
    };
}

template <int32_t kPartCount, uint32_t kWarps>
__simt_callee__ inline SubstructChunkEnd RunSubstructChunkSweeps(
    __gm__ const Complex *dlGm, __gm__ const Complex *dGm, __gm__ const Complex *duGm,
    __gm__ Complex *bGm, const SubstructUbViews &ubViews, __ubuf__ uint32_t *flagB,
    int32_t partIdx, int32_t chunkStart, int32_t chunkLen, int32_t m, int64_t colOff,
    bool &colScaledB)
{
    bool hugeRhsRisk = false;
    SubstructChunkEnd endState = SubstructForwardSweep<kPartCount>(
        dlGm, dGm, duGm, bGm, ubViews, partIdx, chunkStart, chunkLen, m, colOff, 0, hugeRhsRisk);
    const bool btildeHuge = SubstructBackwardSweep<kPartCount>(ubViews, partIdx, chunkLen);
    WriteWarpFlag(flagB, partIdx, hugeRhsRisk || btildeHuge);
    asc_syncthreads();
    colScaledB = ReadBlockAny<kWarps>(flagB);
    if (colScaledB) {
        bool retryRisk = false;
        endState = SubstructForwardSweep<kPartCount>(
            dlGm, dGm, duGm, bGm, ubViews, partIdx, chunkStart, chunkLen, m, colOff, -kPreScaleBits, retryRisk);
        (void)SubstructBackwardSweep<kPartCount>(ubViews, partIdx, chunkLen);
        asc_syncthreads();
    }
    return endState;
}

// ===========================================================================
// Path 3: 257 <= m <= 4096 — Bank-Conflict-Free In-UB Substructuring + PCR
//   Layout: [k * kPartCount + partIdx] so all lanes in a warp access contiguous
//   8-byte slots with ZERO UB bank conflicts; direct GM read/write saves syncs.
// ===========================================================================
template <uint32_t kParts, int32_t kMaxL>
__simt_vf__ __aicore__ __launch_bounds__(kParts) inline void
Cgtsv2UbSubstructSimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *bGm,
    __ubuf__ Complex *ub,
    int32_t m, int32_t nrhs, int32_t ldb, uint32_t numBlocks)
{
    constexpr int32_t kPartCount = static_cast<int32_t>(kParts);
    constexpr int32_t kChunkElems = kMaxL * kPartCount;
    constexpr uint32_t kWarps = kParts / cgtsv2_nopivot::kWarpSize;
    const int32_t partIdx = static_cast<int32_t>(threadIdx.x);
    const SubstructUbViews ubViews = MakeSubstructUbViews<kPartCount>(ub, kChunkElems);
    __ubuf__ uint32_t *sweepFlag =
        reinterpret_cast<__ubuf__ uint32_t *>(ub + SubstructUbLayout<kParts, kMaxL>::kSweepFlagOffset);
    __ubuf__ uint32_t *reducedFlag =
        reinterpret_cast<__ubuf__ uint32_t *>(ub + SubstructUbLayout<kParts, kMaxL>::kReducedFlagOffset);

    const int32_t chunkStart = (partIdx * m) / kPartCount;
    const int32_t chunkEnd = ((partIdx + 1) * m) / kPartCount - 1;
    const int32_t chunkLen = chunkEnd - chunkStart + 1;

    for (uint32_t col = blockIdx.x; col < static_cast<uint32_t>(nrhs); col += numBlocks) {
        const int64_t colOff = static_cast<int64_t>(col) * ldb;
        bool colScaledB = false;
        const SubstructChunkEnd endState = RunSubstructChunkSweeps<kPartCount, kWarps>(
            dlGm, dGm, duGm, bGm, ubViews, sweepFlag, partIdx, chunkStart, chunkLen, m, colOff, colScaledB);

        const ReducedRowB rb = SubstructAssembleReduced<kPartCount>(ubViews, endState, partIdx, reducedFlag);
        asc_syncthreads();
        const bool reducedScaledB = ApplyReducedPcrScale<kPartCount, kWarps>(ubViews, reducedFlag, rb, partIdx);

        uint32_t parity = 0U;
        for (int32_t dist = 1; dist < kPartCount; dist <<= 1) {
            __ubuf__ const Complex *src = (parity == 0U) ? ubViews.pcr0 : ubViews.pcr1;
            __ubuf__ Complex *dst = (parity == 0U) ? ubViews.pcr1 : ubViews.pcr0;
            SubstructReducedPcrStep<kPartCount>(src, dst, partIdx, dist);
            asc_syncthreads();
            parity = 1U - parity;
        }

        __ubuf__ const Complex *finalPcr = (parity == 0U) ? ubViews.pcr0 : ubViews.pcr1;
        const Complex xSelf = ScaledFastDivide(
            ReadUb(finalPcr, 3 * kPartCount + partIdx), ReadUb(finalPcr, kPartCount + partIdx), reducedScaledB);
        WriteUb(ubViews.alphaS, partIdx, xSelf);
        asc_syncthreads();

        SubstructBackSubstitute<kPartCount>(
            bGm, ubViews, partIdx, chunkStart, chunkEnd, chunkLen, colOff, xSelf, colScaledB);
        if (col + numBlocks < static_cast<uint32_t>(nrhs)) {
            asc_syncthreads();
        }
    }
}

// ===========================================================================
// Path 4: m > 4096 — Fused Single-Kernel Thomas (A-factor once + SyncAll + RHS)
// ===========================================================================
__simt_callee__ inline int32_t ComputeLargeRowShift(
    __gm__ const Complex *dlGm, __gm__ const Complex *dGm, __gm__ const Complex *duGm,
    int32_t row, int32_t m)
{
    const Complex dl = (row > 0) ? ReadGm(dlGm, row) : Complex{0.0f, 0.0f};
    const Complex du = (row + 1 < m) ? ReadGm(duGm, row) : Complex{0.0f, 0.0f};
    return ComputeRowNormShift(dl, ReadGm(dGm, row), du);
}

__simt_vf__ __aicore__ __launch_bounds__(1) inline void
Cgtsv2LargeFactorASimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *wsGm,
    int32_t m)
{
    if (blockIdx.x != 0U) {
        return;
    }
    __gm__ Complex *wGm = wsGm;
    __gm__ Complex *dPrimeGm = wsGm + static_cast<int64_t>(m);

    Complex dl0{0.0f, 0.0f};
    Complex dPrev = ReadGm(dGm, 0);
    Complex duPrev = ReadGm(duGm, 0);
    bool anyRowScaled = (NormalizeRowCoeffs(true, dl0, dPrev, duPrev) != 0);
    WriteGm(dPrimeGm, 0, dPrev);
    for (int32_t i = 1; i < m; ++i) {
        Complex dli = ReadGm(dlGm, i);
        Complex di = ReadGm(dGm, i);
        Complex dui = (i + 1 < m) ? ReadGm(duGm, i) : Complex{0.0f, 0.0f};
        if (NormalizeRowCoeffs(true, dli, di, dui) != 0) {
            anyRowScaled = true;
        }
        const Complex wi = Divide(dli, dPrev);
        dPrev = SubProduct(di, wi, duPrev);
        duPrev = dui;
        WriteGm(wGm, i, wi);
        WriteGm(dPrimeGm, i, dPrev);
    }
    WriteGm(wGm, 0, {anyRowScaled ? 1.0f : 0.0f, 0.0f});
}

__simt_vf__ __aicore__ __launch_bounds__(cgtsv2_nopivot::kLargeRhsThreads) inline void
Cgtsv2LargeSolveRhsSimt(
    __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm,
    __gm__ const Complex *duGm,
    __gm__ Complex *bGm,
    __gm__ const Complex *wsGm,
    int32_t m, int32_t nrhs, int32_t ldb, uint32_t numBlocks)
{
    __gm__ const Complex *wGm = wsGm;
    __gm__ const Complex *dPrimeGm = wsGm + static_cast<int64_t>(m);
    const bool anyRowScaled = (ReadGm(wGm, 0).real != 0.0f);
    const uint32_t stride = numBlocks * cgtsv2_nopivot::kLargeRhsThreads;
    const uint32_t start = blockIdx.x * cgtsv2_nopivot::kLargeRhsThreads + threadIdx.x;

    for (uint32_t col = start; col < static_cast<uint32_t>(nrhs); col += stride) {
        const int64_t colOff = static_cast<int64_t>(col) * ldb;
        int32_t colBShift = 0;
        int32_t minPrefixExp = kPcrNegInfExp;
        const int32_t firstRowShift = anyRowScaled ? ComputeLargeRowShift(dlGm, dGm, duGm, 0, m) : 0;
        Complex bPrev = LoadFirstThomasRhs(bGm, colOff, firstRowShift, colBShift, minPrefixExp);
        for (int32_t i = 1; i < m; ++i) {
            const int32_t rowShift = anyRowScaled ? ComputeLargeRowShift(dlGm, dGm, duGm, i, m) : 0;
            bPrev = AdvanceThomasRhsRow(
                bGm, colOff, i, ReadGm(wGm, i), bPrev, rowShift, colBShift, minPrefixExp);
        }
        Complex xNext = Divide(bPrev, ReadGm(dPrimeGm, m - 1));
        WriteGm(bGm, colOff + (m - 1), ScaleByPow2(xNext, -colBShift));
        for (int32_t i = m - 2; i >= 0; --i) {
            const int32_t rowShift = anyRowScaled ? ComputeLargeRowShift(dlGm, dGm, duGm, i, m) : 0;
            const Complex duVal = ScaleByPow2(ReadGm(duGm, i), rowShift);
            xNext = SolveThomasBackSubRow(
                ReadGm(bGm, colOff + i), duVal, xNext, ReadGm(dPrimeGm, i));
            WriteGm(bGm, colOff + i, ScaleByPow2(xNext, -colBShift));
        }
    }
}

}  // namespace

// ===========================================================================
// __global__ AIV Entry Points (one kernel per path, always 1 launch per call)
// ===========================================================================

extern "C" __global__ __aicore__ void cgtsv2_nopivot_warp_pcr_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Cgtsv2WarpPcrSimt>(
        dim3{cgtsv2_nopivot::kWarpSize},
        reinterpret_cast<__gm__ const Complex *>(dl),
        reinterpret_cast<__gm__ const Complex *>(d),
        reinterpret_cast<__gm__ const Complex *>(du),
        reinterpret_cast<__gm__ Complex *>(B),
        tiling.m, tiling.nrhs, tiling.ldb, tiling.numBlocks);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_small_m_many_rhs_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint64_t ubRaw[kSmallMUbWords];
    auto *ub = reinterpret_cast<__ubuf__ Complex *>(ubRaw);
    asc_vf_call<Cgtsv2SmallMManyRhsSimt>(
        dim3{cgtsv2_nopivot::kLargeRhsThreads},
        reinterpret_cast<__gm__ const Complex *>(dl),
        reinterpret_cast<__gm__ const Complex *>(d),
        reinterpret_cast<__gm__ const Complex *>(du),
        reinterpret_cast<__gm__ Complex *>(B),
        ub, tiling.m, tiling.nrhs, tiling.ldb, tiling.numBlocks);
}

template <uint32_t kThreads>
__aicore__ inline void RunUbPcrKernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    const Cgtsv2NopivotTilingData &tiling)
{
    __ubuf__ uint64_t ubRaw[UbPcrUbLayout<kThreads>::kTotalWords];
    auto *ub = reinterpret_cast<__ubuf__ Complex *>(ubRaw);
    asc_vf_call<Cgtsv2UbPcrSimt<kThreads>>(
        dim3{kThreads},
        reinterpret_cast<__gm__ const Complex *>(dl),
        reinterpret_cast<__gm__ const Complex *>(d),
        reinterpret_cast<__gm__ const Complex *>(du),
        reinterpret_cast<__gm__ Complex *>(B),
        ub, tiling.m, tiling.nrhs, tiling.ldb, tiling.numBlocks);
}

template <uint32_t kParts, int32_t kMaxL>
__aicore__ inline void RunSubstructKernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    const Cgtsv2NopivotTilingData &tiling)
{
    __ubuf__ uint64_t ubRaw[SubstructUbLayout<kParts, kMaxL>::kTotalWords];
    auto *ub = reinterpret_cast<__ubuf__ Complex *>(ubRaw);
    asc_vf_call<Cgtsv2UbSubstructSimt<kParts, kMaxL>>(
        dim3{kParts},
        reinterpret_cast<__gm__ const Complex *>(dl),
        reinterpret_cast<__gm__ const Complex *>(d),
        reinterpret_cast<__gm__ const Complex *>(du),
        reinterpret_cast<__gm__ Complex *>(B),
        ub, tiling.m, tiling.nrhs, tiling.ldb, tiling.numBlocks);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_ub_pcr64_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunUbPcrKernel<cgtsv2_nopivot::kPcr64Threads>(dl, d, du, B, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_ub_pcr128_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunUbPcrKernel<cgtsv2_nopivot::kPcr128Threads>(dl, d, du, B, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_ub_pcr256_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunUbPcrKernel<cgtsv2_nopivot::kPcr256Threads>(dl, d, du, B, tiling);
}

constexpr int32_t kSubstruct128MaxChunkLen = 4;
constexpr int32_t kSubstruct256MaxChunkLen = 4;
constexpr int32_t kSubstruct512MaxChunkLen = 8;

extern "C" __global__ __aicore__ void cgtsv2_nopivot_substruct128_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSubstructKernel<cgtsv2_nopivot::kSubstruct128Parts, kSubstruct128MaxChunkLen>(dl, d, du, B, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_substruct256_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSubstructKernel<cgtsv2_nopivot::kSubstruct256Parts, kSubstruct256MaxChunkLen>(dl, d, du, B, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_nopivot_substruct512_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSubstructKernel<cgtsv2_nopivot::kSubstruct512Parts, kSubstruct512MaxChunkLen>(dl, d, du, B, tiling);
}

extern "C" __schedmode__(1) __global__ __aicore__ void cgtsv2_nopivot_large_m_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B, GM_ADDR workspace,
    Cgtsv2NopivotTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t coreId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (coreId == 0U) {
        asc_vf_call<Cgtsv2LargeFactorASimt>(
            dim3{1U},
            reinterpret_cast<__gm__ const Complex *>(dl),
            reinterpret_cast<__gm__ const Complex *>(d),
            reinterpret_cast<__gm__ const Complex *>(du),
            reinterpret_cast<__gm__ Complex *>(workspace),
            tiling.m);
    }
    if (tiling.numBlocks > 1U) {
        AscendC::SyncAll<true>();
    }
    asc_vf_call<Cgtsv2LargeSolveRhsSimt>(
        dim3{cgtsv2_nopivot::kLargeRhsThreads},
        reinterpret_cast<__gm__ const Complex *>(dl),
        reinterpret_cast<__gm__ const Complex *>(d),
        reinterpret_cast<__gm__ const Complex *>(du),
        reinterpret_cast<__gm__ Complex *>(B),
        reinterpret_cast<__gm__ const Complex *>(workspace),
        tiling.m, tiling.nrhs, tiling.ldb, tiling.numBlocks);
}

namespace {

void LaunchCgtsv2ByPath(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B, GM_ADDR workspace,
    const Cgtsv2NopivotTilingData &tiling, void *stream)
{
    switch (tiling.pathMode) {
        case cgtsv2_nopivot::PATH_WARP_PCR:
            cgtsv2_nopivot_warp_pcr_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_SMALL_M_MANY_RHS:
            cgtsv2_nopivot_small_m_many_rhs_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_UB_PCR_64:
            cgtsv2_nopivot_ub_pcr64_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_UB_PCR_128:
            cgtsv2_nopivot_ub_pcr128_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_UB_PCR_256:
            cgtsv2_nopivot_ub_pcr256_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_SUBSTRUCT_128:
            cgtsv2_nopivot_substruct128_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_SUBSTRUCT_256:
            cgtsv2_nopivot_substruct256_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_SUBSTRUCT_512:
            cgtsv2_nopivot_substruct512_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, tiling);
            break;
        case cgtsv2_nopivot::PATH_LARGE_M:
        default:
            cgtsv2_nopivot_large_m_kernel<<<tiling.numBlocks, nullptr, stream>>>(dl, d, du, B, workspace, tiling);
            break;
    }
}

}  // namespace

aclsparseStatus_t cgtsv2_nopivot_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR B,
    GM_ADDR workspace,
    const Cgtsv2NopivotTilingData &tiling,
    void *stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    LaunchCgtsv2ByPath(dl, d, du, B, workspace, tiling, stream);
    const aclError enqueueStatus = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (enqueueStatus != ACL_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT("aclsparseCgtsv2_nopivot",
                               "kernel enqueue failed: err=%d, path=%u, m=%d, nrhs=%d",
                               static_cast<int>(enqueueStatus), tiling.pathMode, tiling.m, tiling.nrhs);
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}
