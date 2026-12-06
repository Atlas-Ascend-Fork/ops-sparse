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

/**
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text.
 */
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "../spmv_op_kernel.h"
#include "../../common/arch22/spmv_arithmetic.h"

namespace {
constexpr uint32_t kTile = 4096;
constexpr uint32_t kXWindow = 24576;
constexpr uint32_t kRows = 128;
constexpr uint32_t kVectorTile = 2048;
constexpr uint32_t kLongRowMin = 128;
// 129 KiB native X + 47 KiB live scratch = 176 KiB, leaving UB headroom.
constexpr uint32_t kNativeXBytes = 129 * 1024;
// A windowed native cache also needs the 8 KiB gathered-X merge buffer.
constexpr uint32_t kNativeWindowBytes = kNativeXBytes - kVectorTile * sizeof(float);
__aicore__ inline bool SpmvOpFinite(float value)
{
    constexpr float maxFinite = 0x1.fffffep127f;
    return value >= -maxFinite && value <= maxFinite;
}
// Native full-X: <=129 KiB X + 47 KiB scratch; native windowed-X:
// 121 KiB X + 55 KiB scratch. Both are <=176 KiB, leaving 16 KiB UB
// headroom. FP32 and narrow-matrix converted caches stay below this bound.

template <typename T, typename RowT, bool Binned>
class SpmvOpVector {
public:
    __aicore__ inline void Init(GM_ADDR rp, GM_ADDR ci, GM_ADDR av, GM_ADDR xv,
        GM_ADDR yv, GM_ADDR zv, GM_ADDR reorder, GM_ADDR bins, const SpmvOpTilingData &t)
    {
        t_ = t;
        rp_.SetGlobalBuffer((__gm__ RowT *)rp);
        ci_.SetGlobalBuffer((__gm__ int32_t *)ci);
        av_.SetGlobalBuffer((__gm__ T *)av);
        x_.SetGlobalBuffer((__gm__ T *)xv);
        y_.SetGlobalBuffer((__gm__ T *)yv);
        z_.SetGlobalBuffer((__gm__ T *)zv);
        (void)reorder; // Preprocess preserves an identity row map for workspace compatibility.
        bins_.SetGlobalBuffer((__gm__ int32_t *)bins);
        alpha_ = t.alpha;
        beta_ = t.beta;
        if (t.alphaPtr != 0 && t.betaPtr != 0) {
            AscendC::GlobalTensor<float> a, b;
            a.SetGlobalBuffer((__gm__ float *)t.alphaPtr);
            b.SetGlobalBuffer((__gm__ float *)t.betaPtr);
            alpha_ = a.GetValue(0);
            beta_ = b.GetValue(0);
        }
        nativeWide_ = !std::is_same_v<T, float> && t.n > kXWindow;
        nativeX_ = nativeWide_ && t.n <= static_cast<int64_t>(kNativeXBytes / sizeof(T));
        const uint32_t nativeBytes = nativeX_ ?
            (static_cast<uint32_t>(t.n) * sizeof(T) + 31U) / 32U * 32U : kNativeWindowBytes;
        const uint32_t xBytes = nativeWide_ ? nativeBytes : kXWindow * sizeof(float);
        pipe_.InitBuffer(xbuf_, xBytes);
        pipe_.InitBuffer(cbuf_, kTile * sizeof(int32_t));
        pipe_.InitBuffer(vbuf_, (nativeX_ ? kVectorTile : kTile) * sizeof(float));
        const uint32_t rawBytes = nativeWide_ ? kVectorTile * sizeof(T) :
            (t.n <= kXWindow ? kTile * sizeof(T) : kVectorTile * sizeof(float));
        pipe_.InitBuffer(raw_, rawBytes);
        pipe_.InitBuffer(hi_, kRows * sizeof(float));
        pipe_.InitBuffer(lo_, kRows * sizeof(float));
        pipe_.InitBuffer(ybuf_, kRows * sizeof(float));
        pipe_.InitBuffer(yraw_, kRows * sizeof(T));
        pipe_.InitBuffer(out_, kRows * sizeof(T));
        pipe_.InitBuffer(prod_, kVectorTile * sizeof(float));
        pipe_.InitBuffer(prodLo_, kVectorTile * sizeof(float));
        pipe_.InitBuffer(reduce_, 1024);
    }

    __aicore__ inline void Process()
    {
        int64_t first = static_cast<int64_t>(AscendC::GetBlockIdx()) * t_.rowsPerBlock;
        int64_t last = first + t_.rowsPerBlock;
        if (last > t_.m) { last = t_.m; }
        if constexpr (Binned) {
            first = bins_.GetValue(AscendC::GetBlockIdx());
            last = bins_.GetValue(AscendC::GetBlockIdx() + 1);
        }
        if (nativeX_ && first < last) { LoadNativeWindow(0, static_cast<uint32_t>(t_.n)); }
        for (int64_t group = first; group < last; group += kRows) {
            uint32_t count = static_cast<uint32_t>(last - group);
            if (count > kRows) { count = kRows; }
            auto hi = hi_.Get<float>();
            auto lo = lo_.Get<float>();
            AscendC::Duplicate(hi, 0.0f, count);
            AscendC::Duplicate(lo, 0.0f, count);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (t_.n > kXWindow) {
                ProcessOrderedGroup(static_cast<int32_t>(group), count);
                Finalize(static_cast<int32_t>(group), count);
                continue;
            }
            // Bound X storage; matrices with many columns are scanned in windows.
            // X is retained across all rows in a group, as in ordinary arch22 SpMV.
            for (int64_t win = 0; win < t_.n;) {
                uint32_t wn = static_cast<uint32_t>(t_.n - win < kXWindow ? t_.n - win : kXWindow);
                LoadX(win, wn);
                for (uint32_t r = 0; r < count; ++r) {
                    const int32_t row = static_cast<int32_t>(group + r);
                    const RowT begin = rp_.GetValue(row) - static_cast<RowT>(t_.indexBase);
                    const RowT end = rp_.GetValue(static_cast<int64_t>(row) + 1) - static_cast<RowT>(t_.indexBase);
                    float h = hi.GetValue(r), l = lo.GetValue(r);
                    for (RowT p = begin; p < end;) {
                        constexpr uint32_t rowTile = std::is_same_v<T, float> ? kTile : kVectorTile;
                        const uint32_t valid = static_cast<uint32_t>(end - p < rowTile ? end - p : rowTile);
                        Accumulate(p, valid, win, wn, h, l);
                        p += static_cast<RowT>(valid);
                    }
                    hi.SetValue(r, h);
                    lo.SetValue(r, l);
                }
                win += wn;
            }
            Finalize(static_cast<int32_t>(group), count);
        }
    }

private:
    __aicore__ inline void Load(AscendC::GlobalTensor<T> &src, int64_t offset,
        const AscendC::LocalTensor<float> &dst, uint32_t count)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPad(dst, src[offset], cp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            auto raw = raw_.Get<T>();
            AscendC::DataCopyPad(raw, src[offset], cp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            SpmvConvertVals<float, T, false>(raw, dst, count, raw_.Get<half>());
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void LoadX(int64_t offset, uint32_t count)
    {
        auto xb = xbuf_.Get<float>();
        if (t_.n <= kXWindow) {
            // Preserve the established narrow-matrix buffer layout and copies.
            for (uint32_t p = 0; p < count; p += kTile) {
                const uint32_t valid = count - p < kTile ? count - p : kTile;
                Load(x_, offset + p, xb[p], valid);
            }
            return;
        }
        if constexpr (std::is_same_v<T, float>) {
            Load(x_, offset, xb, count);
        } else {
            // Wide 16-bit inputs use native caching. Keep this conversion
            // fallback bounded by the smallest conversion staging allocation.
            constexpr uint32_t batch = kVectorTile;
            for (uint32_t p = 0; p < count; p += batch) {
                const uint32_t valid = count - p < batch ? count - p : batch;
                Load(x_, offset + p, xb[p], valid);
            }
        }
    }
    __aicore__ inline void Accumulate(RowT p, uint32_t count, int64_t win,
        uint32_t wn, float &hi, float &lo)
    {
        auto cols = cbuf_.Get<int32_t>();
        auto vals = vbuf_.Get<float>();
        auto xb = xbuf_.Get<float>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(cols, ci_[static_cast<int64_t>(p)], cp, pad);
        Load(av_, static_cast<int64_t>(p), vals, count);
        __ubuf__ int32_t *c = reinterpret_cast<__ubuf__ int32_t *>(cols.GetPhyAddr());
        __ubuf__ float *v = reinterpret_cast<__ubuf__ float *>(vals.GetPhyAddr());
        __ubuf__ float *x = reinterpret_cast<__ubuf__ float *>(xb.GetPhyAddr());
        if constexpr (!std::is_same_v<T, float>) {
            if (count >= kLongRowMin) {
                if (AccumulateExactProducts(count, win, wn, hi, lo)) { return; }
                // The vector attempt changes colIdx into byte offsets. Its guarded
                // fallback reads the original indices saved in the dead raw buffer.
                c = reinterpret_cast<__ubuf__ int32_t *>(raw_.Get<int32_t>().GetPhyAddr());
            }
        }
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(c[j]) - t_.indexBase;
            if (col >= win && col < win + wn) {
                AccumulateScalar(v[j], x[col - win], hi, lo);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <bool Guarded = true>
    __aicore__ inline void AccumulateScalar(float value, float x, float &hi, float &lo)
    {
        float prod, err, sum, carry;
        SpmvTwoProdSel<Guarded>(value, x, prod, err);
        if constexpr (!std::is_same_v<T, float>) {
            // Error-free transforms assume finite intermediates. Preserve
            // ordinary FP32 overflow/NaN propagation instead of letting
            // TwoSum(0, Inf)'s residual turn an infinity into a NaN.
            if (!SpmvOpFinite(prod) || !SpmvOpFinite(hi)) {
                hi = hi + prod;
                lo = 0.0f;
                return;
            }
        }
        SpmvTwoSum(hi, prod, sum, carry);
        if constexpr (!std::is_same_v<T, float>) {
            if (!SpmvOpFinite(sum)) {
                hi = sum;
                lo = 0.0f;
                return;
            }
        }
        lo += carry + err;
        hi = sum;
    }

    __aicore__ inline void LoadNativeWindow(int64_t offset, uint32_t size)
    {
        auto cache = xbuf_.Get<T>();
        constexpr uint32_t batch = 4 * kTile;
        for (uint32_t p = 0; p < size; p += batch) {
            const uint32_t count = size - p < batch ? size - p : batch;
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(cache[p], x_[offset + p], cp, pad);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void GatherNativeX(uint32_t count, int64_t win, uint32_t wn)
    {
        const uint32_t vectorCount = (count + 63U) / 64U * 64U;
        auto cols = cbuf_.Get<int32_t>();
        auto original = cols[kVectorTile];
        auto products = prod_.Get<float>();
        AscendC::Adds(original, cols, 0, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = count; j < vectorCount; ++j) { original.SetValue(j, -1); }
        AscendC::Adds(cols, original, -t_.indexBase, vectorCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(cols, cols, -static_cast<int32_t>(win), vectorCount);
        AscendC::PipeBarrier<PIPE_V>();
        auto beforeClamp = products.template ReinterpretCast<int32_t>();
        AscendC::Adds(beforeClamp, cols, 0, vectorCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(cols, cols, 0, vectorCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(cols, cols, static_cast<int32_t>(wn) - 1, vectorCount);
        AscendC::PipeBarrier<PIPE_V>();
        auto mask = reduce_.Get<uint8_t>();
        AscendC::Compare(mask, beforeClamp, cols, AscendC::CMPMODE::EQ, vectorCount);
        AscendC::Muls(cols, cols, static_cast<int32_t>(sizeof(T)), vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        // Gather the original 16-bit storage bits, then convert the gathered tile.
        AscendC::Gather(raw_.Get<uint16_t>(), xbuf_.Get<uint16_t>(),
            cols.template ReinterpretCast<uint32_t>(), 0, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        SpmvConvertVals<float, T, false>(raw_.Get<T>(), products, vectorCount, raw_.Get<half>());
        AscendC::Select(products, mask, products, 0.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vectorCount);
        AscendC::Adds(cols, original, 0, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool AccumulateBoundedFp32(uint32_t count, float &hi, float &lo)
    {
        if (count < kLongRowMin) { return false; }
        const uint32_t vectorCount = (count + 63U) / 64U * 64U;
        auto vals = vbuf_.Get<float>();
        for (uint32_t j = count; j < vectorCount; ++j) { vals.SetValue(j, 0.0f); }
        AscendC::PipeBarrier<PIPE_ALL>();
        // |a|,|x| <= 2^60 implies |a*x| <= 2^120: both guards in
        // SpmvTwoProd are inactive. The existing guard-free primitive then
        // performs exactly the same operations, including underflow behavior.
        if (!ProductRange(vals, vectorCount, 0.0f, 0x1p60f) ||
            !ProductRange(prod_.Get<float>(), vectorCount, 0.0f, 0x1p60f)) { return false; }
        __ubuf__ const int32_t *c = reinterpret_cast<__ubuf__ const int32_t *>(cbuf_.Get<int32_t>().GetPhyAddr());
        __ubuf__ const float *v = reinterpret_cast<__ubuf__ const float *>(vals.GetPhyAddr());
        __ubuf__ const float *x = reinterpret_cast<__ubuf__ const float *>(prod_.Get<float>().GetPhyAddr());
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(c[j]) - t_.indexBase;
            if (col >= 0 && col < t_.n) { AccumulateScalar<false>(v[j], x[j], hi, lo); }
        }
        return true;
    }

    __aicore__ inline int64_t OrderedColumnRange(uint32_t count, int64_t &last)
    {
        auto original = cbuf_.Get<int32_t>()[kVectorTile];
        __ubuf__ const int32_t *indices = reinterpret_cast<__ubuf__ const int32_t *>(original.GetPhyAddr());
        int64_t first = t_.n;
        last = -1;
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(indices[j]) - t_.indexBase;
            if (col >= 0 && col < t_.n) {
                first = col < first ? col : first;
                last = col > last ? col : last;
            }
        }
        return first;
    }

    __aicore__ inline int64_t NextOrderedColumn(uint32_t count, int64_t from)
    {
        if (from >= t_.n) { return t_.n; }
        auto original = cbuf_.Get<int32_t>()[kVectorTile];
        __ubuf__ const int32_t *indices = reinterpret_cast<__ubuf__ const int32_t *>(original.GetPhyAddr());
        int64_t next = t_.n;
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(indices[j]) - t_.indexBase;
            if (col >= from && col < next) { next = col; }
        }
        return next;
    }

    __aicore__ inline void GatherOrderedWindow(uint32_t count, uint32_t vectorCount,
        int64_t win, uint32_t wn, int64_t &loadedWindow)
    {
        if (loadedWindow != win) {
            if (nativeWide_) { LoadNativeWindow(win, wn); }
            else { LoadX(win, wn); }
            loadedWindow = win;
        }
        auto cols = cbuf_.Get<int32_t>();
        AscendC::Adds(cols, cols[kVectorTile], 0, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (nativeWide_) { GatherNativeX(count, win, wn); }
        else { GatherWindowProducts(vectorCount, win, wn); }
    }

    __aicore__ inline void GatherOrderedX(uint32_t count, int64_t &loadedWindow)
    {
        const uint32_t vectorCount = (count + 63U) / 64U * 64U;
        auto cols = cbuf_.Get<int32_t>();
        auto original = cols[kVectorTile];
        AscendC::Adds(original, cols, 0, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = count; j < vectorCount; ++j) { original.SetValue(j, -1); }
        int64_t last;
        int64_t next = OrderedColumnRange(count, last);
        if (next == t_.n) {
            AscendC::Duplicate(prod_.Get<float>(), 0.0f, vectorCount);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        const uint32_t window = nativeWide_ ? kNativeWindowBytes / sizeof(T) : kXWindow;
        const int64_t firstWin = next / window * window;
        const uint32_t firstCount = static_cast<uint32_t>(t_.n - firstWin < window ? t_.n - firstWin : window);
        if (last < firstWin + firstCount) {
            // Gather already preserves CSR positions and masks the aligned tail.
            // A single matching window needs neither an intermediate merge nor
            // another column scan; the subsequent arithmetic remains unchanged.
            GatherOrderedWindow(count, vectorCount, firstWin, firstCount, loadedWindow);
            AscendC::Adds(cols, original, 0, vectorCount);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        auto gathered = vbuf_.Get<float>()[kVectorTile];
        AscendC::Duplicate(gathered, 0.0f, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        while (next < t_.n) {
            const int64_t win = next / window * window;
            const uint32_t wn = static_cast<uint32_t>(t_.n - win < window ? t_.n - win : window);
            GatherOrderedWindow(count, vectorCount, win, wn, loadedWindow);
            // Cross-window data movement still merges into original CSR positions.
            AscendC::Select(gathered, reduce_.Get<uint8_t>(), prod_.Get<float>(), gathered,
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vectorCount);
            AscendC::PipeBarrier<PIPE_ALL>();
            next = NextOrderedColumn(count, win + wn);
        }
        AscendC::Adds(cols, original, 0, vectorCount);
        AscendC::DataCopy(prod_.Get<float>(), gathered, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void SumOrderedProducts(uint32_t count, float &hi, float &lo)
    {
        __ubuf__ const int32_t *cols = reinterpret_cast<__ubuf__ const int32_t *>(cbuf_.Get<int32_t>().GetPhyAddr());
        __ubuf__ const float *p = reinterpret_cast<__ubuf__ const float *>(prod_.Get<float>().GetPhyAddr());
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(cols[j]) - t_.indexBase;
            if (col >= 0 && col < t_.n) {
                float sum, carry;
                SpmvTwoSum(hi, p[j], sum, carry);
                lo += carry;
                hi = sum;
            }
        }
    }

    __aicore__ inline bool AccumulateOrderedProducts(uint32_t count, float &hi, float &lo)
    {
        if constexpr (std::is_same_v<T, float>) { return AccumulateBoundedFp32(count, hi, lo); }
        if (count < kLongRowMin ||
            !(SpmvAbsF(hi) <= 0x1p120f && SpmvAbsF(lo) <= 0x1p120f)) { return false; }
        const uint32_t vectorCount = (count + 63U) / 64U * 64U;
        auto vals = vbuf_.Get<float>();
        auto products = prod_.Get<float>();
        for (uint32_t j = count; j < vectorCount; ++j) { vals.SetValue(j, 0.0f); }
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            if (!ProductRange(vals, vectorCount, 0x1p-60f, 0x1p55f) ||
                !ProductRange(products, vectorCount, 0x1p-60f, 0x1p55f)) { return false; }
        } else {
            if (!ProductRange(vals, vectorCount, 0.0f, 65504.0f) ||
                !ProductRange(products, vectorCount, 0.0f, 65504.0f)) { return false; }
        }
        AscendC::Mul(products, products, vals, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        SumOrderedProducts(count, hi, lo);
        return true;
    }

    __aicore__ inline void AccumulateOrderedFallback(uint32_t count, float &hi, float &lo)
    {
        __ubuf__ const int32_t *c = reinterpret_cast<__ubuf__ const int32_t *>(cbuf_.Get<int32_t>().GetPhyAddr());
        __ubuf__ const float *v = reinterpret_cast<__ubuf__ const float *>(vbuf_.Get<float>().GetPhyAddr());
        __ubuf__ const float *x = reinterpret_cast<__ubuf__ const float *>(prod_.Get<float>().GetPhyAddr());
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(c[j]) - t_.indexBase;
            if (col >= 0 && col < t_.n) { AccumulateScalar(v[j], x[j], hi, lo); }
        }
    }

    __aicore__ inline void ProcessOrderedGroup(int32_t group, uint32_t count)
    {
        int64_t loadedWindow = -1;
        for (uint32_t r = 0; r < count; ++r) {
            const int32_t row = static_cast<int32_t>(group + r);
            const RowT begin = rp_.GetValue(row) - static_cast<RowT>(t_.indexBase);
            const RowT end = rp_.GetValue(static_cast<int64_t>(row) + 1) - static_cast<RowT>(t_.indexBase);
            float hi = 0.0f, lo = 0.0f;
            for (RowT p = begin; p < end;) {
                const uint32_t valid = static_cast<uint32_t>(end - p < kVectorTile ? end - p : kVectorTile);
                auto cols = cbuf_.Get<int32_t>();
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(valid * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                AscendC::DataCopyPad(cols, ci_[static_cast<int64_t>(p)], cp, pad);
                Load(av_, static_cast<int64_t>(p), vbuf_.Get<float>(), valid);
                // X-window order changes loads only, never the arithmetic order.
                if (nativeX_) { GatherNativeX(valid, 0, static_cast<uint32_t>(t_.n)); }
                else { GatherOrderedX(valid, loadedWindow); }
                if (!AccumulateOrderedProducts(valid, hi, lo)) {
                    AccumulateOrderedFallback(valid, hi, lo);
                }
                p += static_cast<RowT>(valid);
            }
            hi_.Get<float>().SetValue(r, hi);
            lo_.Get<float>().SetValue(r, lo);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Restrict BF16 products to an exact, normal FP32 range. Zeros are
    // replaced by one only for the bound reduction; actual operands stay intact.
    __aicore__ inline bool ProductRange(const AscendC::LocalTensor<float> &src,
        uint32_t count, float minAbs, float maxAbs)
    {
        auto abs = prodLo_.Get<float>();
        auto mask = reduce_.Get<uint8_t>();
        auto scratch = reduce_.Get<float>();
        AscendC::Abs(abs, src, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compares(mask, abs, 0.0f, AscendC::CMPMODE::NE, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(abs, mask, abs, 1.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        AscendC::PipeBarrier<PIPE_V>();
        // Ordered <= rejects NaNs explicitly; replace them with a finite large
        // sentinel so reduction NaN propagation rules cannot admit the fast path.
        AscendC::Compares(mask, abs, maxAbs, AscendC::CMPMODE::LE, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(abs, mask, abs, 0x1p127f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::ReduceMin<float>(scratch, abs, scratch[8], count, false);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float mn = scratch.GetValue(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::ReduceMax<float>(scratch, abs, scratch[8], count, false);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float mx = scratch.GetValue(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        // 2048 * (2^55)^2 <= 2^121, leaving ample FP32 range for the
        // CSR-order sum. Products >= 2^-120 are normal and exactly stored.
        return mn >= minAbs && mx <= maxAbs;
    }

    __aicore__ inline void GatherWindowProducts(uint32_t count, int64_t win, uint32_t wn)
    {
        auto cols = cbuf_.Get<int32_t>();
        auto prod = prod_.Get<float>();
        // Reuse ordinary SpMV's clamped window Gather: never form an out-of-UB
        // offset, and zero all nonmatching lanes before multiplication.
        AscendC::Adds(cols, cols, -t_.indexBase, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(cols, cols, -static_cast<int32_t>(win), count);
        AscendC::PipeBarrier<PIPE_V>();
        auto beforeClamp = prod.template ReinterpretCast<int32_t>();
        AscendC::Adds(beforeClamp, cols, 0, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(cols, cols, 0, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(cols, cols, static_cast<int32_t>(wn) - 1, count);
        AscendC::PipeBarrier<PIPE_V>();
        auto inWindow = reduce_.Get<uint8_t>();
        AscendC::Compare(inWindow, beforeClamp, cols, AscendC::CMPMODE::EQ, count);
        AscendC::Muls(cols, cols, static_cast<int32_t>(sizeof(float)), count);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(prod, xbuf_.Get<float>(), cols.template ReinterpretCast<uint32_t>(), 0, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Select(prod, inWindow, prod, 0.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool AccumulateExactProducts(uint32_t count, int64_t win,
        uint32_t wn, float &hi, float &lo)
    {
        auto cols = cbuf_.Get<int32_t>();
        auto original = raw_.Get<int32_t>();
        auto vals = vbuf_.Get<float>();
        auto prod = prod_.Get<float>();
        // This copy permits an unchanged guarded Dot2 fallback on extreme BF16.
        AscendC::Adds(original, cols, 0, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (win > INT32_MAX) { return true; } // I32 columns cannot reach this window.
        if (!(SpmvAbsF(hi) <= 0x1p120f && SpmvAbsF(lo) <= 0x1p120f)) { return false; }
        // Front-n Compare/Compares require 256-byte input extents (64 floats).
        // Padded lanes are nonmatching zeroes and never enter the CSR-order sum.
        const uint32_t vectorCount = (count + 63U) / 64U * 64U;
        for (uint32_t j = count; j < vectorCount; ++j) {
            cols.SetValue(j, -1);
            vals.SetValue(j, 0.0f);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        GatherWindowProducts(vectorCount, win, wn);
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            if (!ProductRange(vals, vectorCount, 0x1p-60f, 0x1p55f) ||
                !ProductRange(prod, vectorCount, 0x1p-60f, 0x1p55f)) { return false; }
        } else {
            // Every finite FP16 product is exactly representable in FP32:
            // <=22 significand bits, and exponent range [-48,32].
            if (!ProductRange(vals, vectorCount, 0.0f, 65504.0f) ||
                !ProductRange(prod, vectorCount, 0.0f, 65504.0f)) { return false; }
        }
        AscendC::Mul(prod, prod, vals, vectorCount);
        AscendC::PipeBarrier<PIPE_ALL>();
        // Low-precision products admitted above are exact FP32 values. Retain
        // the original CSR-order compensated summation instead of a tree:
        // reordering (hi,lo) nodes can lose a tiny term when large residuals
        // cancel later. Only the per-element Dekker product is replaced.
        __ubuf__ const int32_t *originalCols =
            reinterpret_cast<__ubuf__ const int32_t *>(original.GetPhyAddr());
        __ubuf__ const float *products =
            reinterpret_cast<__ubuf__ const float *>(prod.GetPhyAddr());
        for (uint32_t j = 0; j < count; ++j) {
            const int64_t col = static_cast<int64_t>(originalCols[j]) - t_.indexBase;
            if (col >= win && col < win + wn) {
                float sum, carry;
                SpmvTwoSum(hi, products[j], sum, carry);
                lo += carry;
                hi = sum;
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return true;
    }

    __aicore__ inline void Finalize(int32_t group, uint32_t count)
    {
        auto hi = hi_.Get<float>();
        auto lo = lo_.Get<float>();
        auto yy = ybuf_.Get<float>();
        if (beta_ != 0.0f) {
            // Both ALG1 and the binned ALG2 now own contiguous original rows.
            Load(y_, group, yy, count);
        }
        for (uint32_t r = 0; r < count; ++r) {
            if constexpr (!std::is_same_v<T, float>) {
                const float dotHi = hi.GetValue(r);
                const float dotLo = lo.GetValue(r);
                const float aDot = alpha_ * dotHi;
                const float bY = beta_ == 0.0f ? 0.0f : beta_ * yy.GetValue(r);
                const float ordinary = aDot + bY;
                if (!SpmvOpFinite(dotHi) || !SpmvOpFinite(dotLo) ||
                    !SpmvOpFinite(aDot) || !SpmvOpFinite(bY) || !SpmvOpFinite(ordinary)) {
                    // Retain the FP32 intermediate-range contract. In particular,
                    // opposite overflowing products still combine as Inf + -Inf.
                    hi.SetValue(r, ordinary);
                    continue;
                }
            }
            float h, l;
            SpmvTwoProd(alpha_, hi.GetValue(r), h, l);
            l += alpha_ * lo.GetValue(r);
            if (beta_ != 0.0f) {
                float by, be, sum, carry;
                SpmvTwoProd(beta_, yy.GetValue(r), by, be);
                SpmvTwoSum(h, by, sum, carry);
                h = sum;
                l += carry + be;
            }
            hi.SetValue(r, h + l);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same_v<T, float>) {
            Write(hi, group, count);
        } else {
            auto out = out_.Get<T>();
            AscendC::Cast<T, float>(out, hi, AscendC::RoundMode::CAST_RINT, count);
            AscendC::PipeBarrier<PIPE_ALL>();
            Write(out, group, count);
        }
    }
    __aicore__ inline void Write(const AscendC::LocalTensor<T> &out, int32_t group, uint32_t count)
    {
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(z_[group], out, cp);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    SpmvOpTilingData t_{};
    float alpha_{}, beta_{};
    bool nativeX_ = false;
    bool nativeWide_ = false;
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xbuf_, cbuf_, vbuf_, raw_, hi_, lo_, ybuf_, yraw_, out_, prod_, prodLo_, reduce_;
    AscendC::GlobalTensor<RowT> rp_;
    AscendC::GlobalTensor<int32_t> ci_, bins_;
    AscendC::GlobalTensor<T> av_, x_, y_, z_;
};

template <typename T, typename RowT>
__aicore__ inline void RunRows(GM_ADDR rp, GM_ADDR ci, GM_ADDR av, GM_ADDR x,
    GM_ADDR y, GM_ADDR z, GM_ADDR order, GM_ADDR bins, const SpmvOpTilingData &t)
{
    if (t.algType == SPMV_OP_ALG_TYPE_2) {
        SpmvOpVector<T, RowT, true> op;
        op.Init(rp, ci, av, x, y, z, order, bins, t);
        op.Process();
    } else {
        SpmvOpVector<T, RowT, false> op;
        op.Init(rp, ci, av, x, y, z, order, bins, t);
        op.Process();
    }
}
template <typename T>
__aicore__ inline void RunType(GM_ADDR rp, GM_ADDR ci, GM_ADDR av, GM_ADDR x,
    GM_ADDR y, GM_ADDR z, GM_ADDR order, GM_ADDR bins, const SpmvOpTilingData &t)
{
    if (t.rowOffsetType == SPMV_OP_IDX_RT_I32) {
        RunRows<T, int32_t>(rp, ci, av, x, y, z, order, bins, t);
    } else {
        RunRows<T, int64_t>(rp, ci, av, x, y, z, order, bins, t);
    }
}
} // namespace

extern "C" __global__ __aicore__ void spmv_op_kernel(GM_ADDR rp, GM_ADDR ci, GM_ADDR av,
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR order, GM_ADDR bins, const SpmvOpTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.storageType == SPMV_OP_STORAGE_FP32) { RunType<float>(rp, ci, av, x, y, z, order, bins, t); }
    else if (t.storageType == SPMV_OP_STORAGE_FP16) { RunType<half>(rp, ci, av, x, y, z, order, bins, t); }
    else if (t.storageType == SPMV_OP_STORAGE_BF16) { RunType<bfloat16_t>(rp, ci, av, x, y, z, order, bins, t); }
}
extern "C" void spmv_op_kernel_do(GM_ADDR rp, GM_ADDR ci, GM_ADDR av, GM_ADDR x,
    GM_ADDR y, GM_ADDR z, GM_ADDR order, GM_ADDR bins, const SpmvOpTilingData &t,
    uint32_t blocks, void *stream)
{
    spmv_op_kernel<<<blocks, nullptr, stream>>>(rp, ci, av, x, y, z, order, bins, t);
}

namespace {
template <typename T>
__aicore__ inline void BetaOnly(GM_ADDR yp, GM_ADDR zp, const SpmvOpTilingData &t)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuf, floatBuf, outBuf;
    pipe.InitBuffer(rawBuf, kRows * sizeof(T));
    pipe.InitBuffer(floatBuf, kRows * sizeof(float));
    pipe.InitBuffer(outBuf, kRows * sizeof(T));
    auto raw = rawBuf.Get<T>();
    auto ff = floatBuf.Get<float>();
    auto out = outBuf.Get<T>();
    AscendC::GlobalTensor<T> y, z;
    y.SetGlobalBuffer((__gm__ T *)yp);
    z.SetGlobalBuffer((__gm__ T *)zp);
    float beta = t.beta;
    if (t.betaPtr != 0) {
        AscendC::GlobalTensor<float> b;
        b.SetGlobalBuffer((__gm__ float *)t.betaPtr);
        beta = b.GetValue(0);
    }
    int64_t first = static_cast<int64_t>(AscendC::GetBlockIdx()) * t.rowsPerBlock;
    int64_t last = first + t.rowsPerBlock;
    if (last > t.m) { last = t.m; }
    for (int64_t row = first; row < last; row += kRows) {
        uint32_t count = static_cast<uint32_t>(last - row);
        if (count > kRows) { count = kRows; }
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        if (beta == 0.0f) {
            AscendC::Duplicate(ff, 0.0f, count);
        } else {
            if constexpr (std::is_same_v<T, float>) {
                AscendC::DataCopyPad(ff, y[row], cp, pad);
            } else {
                AscendC::DataCopyPad(raw, y[row], cp, pad);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast<float, T>(ff, raw, AscendC::RoundMode::CAST_NONE, count);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Muls(ff, ff, beta, count);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPad(z[row], ff, cp);
        } else {
            AscendC::Cast<T, float>(out, ff, AscendC::RoundMode::CAST_RINT, count);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(z[row], out, cp);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
} // namespace
extern "C" __global__ __aicore__ void spmv_op_beta_y_kernel(GM_ADDR y, GM_ADDR z,
    const SpmvOpTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.storageType == SPMV_OP_STORAGE_FP32) { BetaOnly<float>(y, z, t); }
    else if (t.storageType == SPMV_OP_STORAGE_FP16) { BetaOnly<half>(y, z, t); }
    else if (t.storageType == SPMV_OP_STORAGE_BF16) { BetaOnly<bfloat16_t>(y, z, t); }
}
extern "C" void spmv_op_beta_y_kernel_do(GM_ADDR y, GM_ADDR z,
    const SpmvOpTilingData &t, uint32_t blocks, void *stream)
{
    spmv_op_beta_y_kernel<<<blocks, nullptr, stream>>>(y, z, t);
}
