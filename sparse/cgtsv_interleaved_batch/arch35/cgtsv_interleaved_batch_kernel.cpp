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
 * \file cgtsv_interleaved_batch_kernel.cpp
 * \brief aclsparseCgtsvInterleavedBatch SIMT kernel (complex64, interleaved layout).
 *
 * 层次结构：kernel_do → kernel<<<>>> → asc_vf_call<CgtsvInterleavedBatchVf>
 *
 * SIMT 模型：每个 thread 独立处理若干个 batch（系统），逐行串行递推。
 * 行间状态（主元行、上带、变换后的右端项）驻留寄存器；每行的中间量写入线程私有
 * scratch 槽，供回代使用。dl/d/du 只读；b' 原位覆写 x，回代结果再写回 x。
 *
 * 数据通路：正向与回代都是两行软件流水——处理第 r 行时，第 r+2 行的四个输入
 * 已在寄存器中，第 r+3 行的加载先于本行计算发出。编译器不会自行把加载提到
 * 使用点之前（950PR 实测：按源顺序逐个发射时每次加载暴露约 230 ns），所以
 * 预取必须显式写成命名变量。
 *
 * Data layout: row-major interleaved, element(row, batch) = row * batchCount + batch.
 * 0x1p-60f ~ 0x1p+60f 是"直接成形 |z|^2 不溢出/不下溢"的安全窗口；窗口外回退 Smith
 * 分情况缩放（复数除法）或缩放求模。
 */

#include "kernel_operator.h"
#include "cgtsv_interleaved_batch_complex.h"
#include "cgtsv_interleaved_batch_kernel.h"

namespace {

using namespace cgtsv_interleaved_batch::detail;

struct BackRow {
    Complex b;
    Complex du;
    Complex q;
};

__simt_callee__ inline BackRow LoadBackRow(const System &sys, int64_t index, int32_t row)
{
    BackRow back;
    back.b = LoadComplex(sys.x, index);
    back.du = LoadComplex(sys.du, index);
    back.q = LoadComplex(sys.scratch, row * sys.scratchStride);
    return back;
}

__simt_callee__ inline Complex ThomasTailFactor(Complex low, Complex &pivot, int32_t row, int32_t &split)
{
    Complex reciprocal;
    if (row <= split && TryReciprocal(pivot, reciprocal)) {
        pivot = reciprocal;
        return Mul(low, pivot);
    }
    if (row <= split) {
        split = row - 1;
    }
    return ApplyPivot(low, pivot);
}

// Store reciprocals before split and raw pivots from split onward. The RHS is updated in place.
// On return q = d'[m-1] and bp = b'[m-1], where the back substitution starts.
__simt_callee__ inline void ThomasForward(const System &sys, int64_t base, Complex &q, Complex &bp, int32_t &split)
{
    q = LoadComplex(sys.d, base);
    bp = LoadComplex(sys.x, base);
    Complex duPrev = LoadComplex(sys.du, base);
    if (sys.m > 1) {
        Row cur = LoadRow(sys, base + sys.step);
        Row nxt{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        if (sys.m > 2) {
            nxt = LoadRow(sys, base + 2 * sys.step);
        }
        int32_t row = 1;
        for (; row + 2 < sys.m; ++row) {
            Row nn = LoadRow(sys, base + static_cast<int64_t>(row + 2) * sys.step);
            Complex reciprocal;
            if (!TryReciprocal(q, reciprocal)) {
                split = row - 1;
                break;
            }
            const Complex w = Mul(cur.dl, reciprocal);
            const Complex dn = Sub(cur.d, Mul(w, duPrev));
            bp = Sub(cur.x, Mul(w, bp));
            StoreComplex(sys.scratch, (row - 1) * sys.scratchStride, reciprocal);
            q = dn;
            duPrev = cur.du;
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, bp);
            cur = nxt;
            nxt = nn;
        }
        for (; row < sys.m; ++row) {
            if (row - 1 > split) {
                cur = LoadRow(sys, base + static_cast<int64_t>(row) * sys.step);
            }
            const Complex w = ThomasTailFactor(cur.dl, q, row, split);
            const Complex dn = Sub(cur.d, Mul(w, duPrev));
            bp = Sub(cur.x, Mul(w, bp));
            StoreComplex(sys.scratch, (row - 1) * sys.scratchStride, q);
            q = dn;
            duPrev = cur.du;
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, bp);
            cur = nxt;
        }
    }
}

// Back substitution of Thomas (two-row software pipeline): x[i] = (b'[i] - du[i] * x[i+1]) / d'[i].
template <bool Mixed>
__simt_callee__ inline void ThomasBackSubstitute(const System &sys, int64_t base, const Complex &q,
    const Complex &bp, int32_t split)
{
    Complex xn = ApplyPivot(bp, q);
    const int64_t last = base + static_cast<int64_t>(sys.m - 1) * sys.step;
    StoreComplex(sys.x, last, xn);
    if (sys.m > 2) {
        BackRow cur = LoadBackRow(sys, last - sys.step, sys.m - 2);
        BackRow nxt = LoadBackRow(sys, last - 2 * sys.step, sys.m - 3);
        int32_t row = sys.m - 2;
        for (; row - 2 >= 0; --row) {
            BackRow nn = LoadBackRow(sys, base + static_cast<int64_t>(row - 2) * sys.step, row - 2);
            xn = BackDivide<Mixed>(row, split, Sub(cur.b, Mul(cur.du, xn)), cur.q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            cur = nxt;
            nxt = nn;
        }
        for (; row >= 0; --row) {
            xn = BackDivide<Mixed>(row, split, Sub(cur.b, Mul(cur.du, xn)), cur.q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            cur = nxt;
        }
    } else if (sys.m == 2) {
        xn = BackDivide<Mixed>(0, split, Sub(LoadComplex(sys.x, base), Mul(LoadComplex(sys.du, base), xn)),
            LoadComplex(sys.scratch, 0));
        StoreComplex(sys.x, base, xn);
    }
}

__simt_callee__ inline void SolveThomas(const System &sys, int64_t batch)
{
    const int64_t base = batch;
    Complex q;
    Complex bp;
    int32_t split = sys.m - 1;
    ThomasForward(sys, base, q, bp, split);
    if (split == sys.m - 1) {
        ThomasBackSubstitute<false>(sys, base, q, bp, split);
    } else {
        ThomasBackSubstitute<true>(sys, base, q, bp, split);
    }
}

// LU and QR back substitution (2-row software pipeline):
//   x[i] = (b'[i] - U1[i] * x[i+1] - U2[i] * x[i+2]) / D[i]. Cache 1/D before split, D otherwise.
// b'[m-1] is already in x; scratch layout per slot: [q][U1][U2], m values each.
struct BackRow4 {
    Complex b;
    Complex u1;
    Complex u2;
    Complex q;
};

__simt_callee__ inline BackRow4 LoadBackRow4(const System &sys, int64_t index, int32_t row)
{
    const int64_t rows = sys.m;
    BackRow4 back;
    back.b = LoadComplex(sys.x, index);
    back.u1 = LoadComplex(sys.scratch, (rows + row) * sys.scratchStride);
    back.u2 = LoadComplex(sys.scratch, (2 * rows + row) * sys.scratchStride);
    back.q = LoadComplex(sys.scratch, row * sys.scratchStride);
    return back;
}

template <bool Mixed>
__simt_callee__ inline Complex BackStep(int32_t row, int32_t split, const BackRow4 &cur, const Complex &x1,
    const Complex &x2)
{
    return BackDivide<Mixed>(row, split, Sub(cur.b, Add(Mul(cur.u1, x1), Mul(cur.u2, x2))), cur.q);
}

template <bool Mixed>
__simt_callee__ inline void BackSubstitute(const System &sys, int64_t base, int32_t split)
{
    const int64_t last = static_cast<int64_t>(sys.m - 1);
    Complex x2{0.0f, 0.0f};
    Complex x1 = ApplyPivot(LoadComplex(sys.x, base + last * sys.step), LoadComplex(sys.scratch,
        last * sys.scratchStride));
    StoreComplex(sys.x, base + last * sys.step, x1);
    if (sys.m > 2) {
        BackRow4 cur = LoadBackRow4(sys, base + (last - 1) * sys.step, sys.m - 2);
        BackRow4 nxt = LoadBackRow4(sys, base + (last - 2) * sys.step, sys.m - 3);
        int32_t row = sys.m - 2;
        for (; row - 2 >= 0; --row) {
            BackRow4 nn = LoadBackRow4(sys, base + static_cast<int64_t>(row - 2) * sys.step, row - 2);
            const Complex xn = BackStep<Mixed>(row, split, cur, x1, x2);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            x2 = x1;
            x1 = xn;
            cur = nxt;
            nxt = nn;
        }
        for (; row >= 0; --row) {
            const Complex xn = BackStep<Mixed>(row, split, cur, x1, x2);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            x2 = x1;
            x1 = xn;
            cur = nxt;
        }
    } else if (sys.m == 2) {
        x1 = BackStep<Mixed>(0, split, LoadBackRow4(sys, base, 0), x1, x2);
        StoreComplex(sys.x, base, x1);
    }
}

// algo=1: LU with partial pivoting (LAPACK zgttrf semantics).
// Rows i and i+1 are swapped when |dl[i+1]| > |a|; both cases reduce to
//   mult = o0 * (1 / pa);  next row = (o1 - mult * pu, o2 - mult * pu2, 0, ob - mult * pb)
// which keeps the pivot decision free of divergent branches.
__simt_callee__ inline void LuStep(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
    Complex &u, Complex &u2,
                                   Complex &bb, int32_t &split)
{
    const int64_t rows = sys.m;
    float square;
    const bool swap = SwapPivot(nx.dl, a, square);
    Complex q = swap ? nx.dl : a;
    const Complex pu = swap ? nx.d : u;
    const Complex pu2 = swap ? nx.du : u2;
    const Complex pb = swap ? nx.x : bb;
    Row other{swap ? a : nx.dl, swap ? u : nx.d, swap ? u2 : nx.du, swap ? bb : nx.x};
    const Complex mult = LuFactor(other, q, square, row, split);
    a = Sub(other.d, Mul(mult, pu));
    u = Sub(other.du, Mul(mult, pu2));
    u2 = Complex{0.0f, 0.0f};
    bb = Sub(other.x, Mul(mult, pb));
    StoreComplex(sys.scratch, row * sys.scratchStride, q);
    StoreComplex(sys.scratch, (rows + row) * sys.scratchStride, pu);
    StoreComplex(sys.scratch, (2 * rows + row) * sys.scratchStride, pu2);
    StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, pb);
}

// LU and QR share one elimination driver; the algorithm is selected by the step type.
struct LuElimination {
    __simt_callee__ inline void operator()(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
                                           Complex &u, Complex &u2, Complex &bb, int32_t &split) const
    {
        LuStep(sys, base, row, nx, a, u, u2, bb, split);
    }
};

// Shared driver of LU and QR: the step eliminates row from the data of row + 1 with a two-row software
// pipeline, then the last row is stored and the shared back substitution solves the system.
// State carried across the steps: a (diagonal), u (first super-diagonal), u2 (second super-diagonal).
template <typename Step>
__simt_callee__ inline void Eliminate(const System &sys, int64_t base, Complex &a, Complex &u, Complex &u2, Complex &bb)
{
    const int64_t rows = sys.m;
    int32_t split = sys.m - 1;
    if (sys.m > 1) {
        Row cur = LoadRow(sys, base + sys.step);
        Row nxt{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        if (sys.m > 2) {
            nxt = LoadRow(sys, base + 2 * sys.step);
        }
        int32_t row = 0;
        // row is solved from the data of row + 1 (cur); nxt and nn are the two rows prefetched ahead.
        for (; row + 3 < sys.m; ++row) {
            Row nn = LoadRow(sys, base + static_cast<int64_t>(row + 3) * sys.step);
            Step{}(sys, base, row, cur, a, u, u2, bb, split);
            cur = nxt;
            nxt = nn;
        }
        for (; row + 1 < sys.m; ++row) {
            if (row + 2 == sys.m) {
                // The last row has no super-diagonal: du[m-1] is outside the band and is not used.
                cur.du = Complex{0.0f, 0.0f};
            }
            Step{}(sys, base, row, cur, a, u, u2, bb, split);
            cur = nxt;
        }
    }
    const int64_t last = static_cast<int64_t>(sys.m - 1);
    StoreComplex(sys.scratch, last * sys.scratchStride, a);
    StoreComplex(sys.scratch, (rows + last) * sys.scratchStride, u);
    StoreComplex(sys.scratch, (2 * rows + last) * sys.scratchStride, u2);
    StoreComplex(sys.x, base + last * sys.step, bb);
    if (split == last) {
        BackSubstitute<false>(sys, base, split);
    } else {
        BackSubstitute<true>(sys, base, split);
    }
}

__simt_callee__ inline void SolveLu(const System &sys, int64_t batch)
{
    Complex a = LoadComplex(sys.d, batch);
    Complex u = LoadComplex(sys.du, batch);
    Complex u2{0.0f, 0.0f};
    Complex bb = LoadComplex(sys.x, batch);
    Eliminate<LuElimination>(sys, batch, a, u, u2, bb);
}

// algo=2: QR by complex Givens rotations. For column i with a (row i) and l (row i+1):
//   r = hypot(|a|, |l|);  alpha = a / |a| (1 when a = 0);  c = |a| / r;  s = alpha * conj(l) / r
//   row i   <- (alpha * r, c * r1 + s * d, c * r2 + s * du, c * b + s * rhs)
//   row i+1 <- (-conj(s) * r1 + c * d, -conj(s) * r2 + c * du, 0, -conj(s) * b + c * rhs)
// A zero column pair is an identity rotation.
__simt_callee__ inline void QrStep(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
    Complex &r1, Complex &r2,
                                   Complex &bb)
{
    const int64_t rows = sys.m;
    Row next = nx;
    const Givens rotation = MakeGivens(a, next.dl, next.d, next.du, next.x, r1, r2, bb);
    const float cosine = rotation.cosine;
    const Complex sine = rotation.sine;
    const Complex conjSine = Conj(sine);
    StoreComplex(sys.scratch, row * sys.scratchStride, rotation.pivot);
    StoreComplex(sys.scratch, (rows + row) * sys.scratchStride, Add(Scale(cosine, r1), Mul(sine, next.d)));
    StoreComplex(sys.scratch, (2 * rows + row) * sys.scratchStride, Add(Scale(cosine, r2), Mul(sine, next.du)));
    StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, Add(Scale(cosine, bb), Mul(sine, next.x)));
    a = Sub(Scale(cosine, next.d), Mul(conjSine, r1));
    r1 = Sub(Scale(cosine, next.du), Mul(conjSine, r2));
    r2 = Complex{0.0f, 0.0f};
    bb = Sub(Scale(cosine, next.x), Mul(conjSine, bb));
}

struct QrElimination {
    __simt_callee__ inline void operator()(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
                                           Complex &r1, Complex &r2, Complex &bb, int32_t &split) const
    {
        split = 0;
        QrStep(sys, base, row, nx, a, r1, r2, bb);
    }
};

__simt_callee__ inline void SolveQr(const System &sys, int64_t batch)
{
    Complex a = LoadComplex(sys.d, batch);
    Complex r1 = LoadComplex(sys.du, batch);
    Complex r2{0.0f, 0.0f};
    Complex bb = LoadComplex(sys.x, batch);
    Eliminate<QrElimination>(sys, batch, a, r1, r2, bb);
}

__simt_vf__ __aicore__ __launch_bounds__(kCgtsvInterleavedBatchMaxThreads) inline void CgtsvInterleavedBatchVf(
    const __gm__ Complex *dl, const __gm__ Complex *d, const __gm__ Complex *du, __gm__ Complex *x,
    __gm__ Complex *scratch, int32_t algo, int32_t m, int32_t batchCount, int32_t activeThreads, int32_t blockId)
{
    const int32_t rank = static_cast<int32_t>(blockDim.x) * blockId + static_cast<int32_t>(threadIdx.x);
    // One in-flight system per active thread; rank >= activeThreads has no work and no slot.
    if (rank < activeThreads) {
        const System sys{dl, d, du, x, scratch + rank, batchCount, m, activeThreads};
        if (algo == 0) {
            for (int64_t batch = rank; batch < batchCount; batch += activeThreads) {
                SolveThomas(sys, batch);
            }
        } else if (algo == 1) {
            for (int64_t batch = rank; batch < batchCount; batch += activeThreads) {
                SolveLu(sys, batch);
            }
        } else {
            for (int64_t batch = rank; batch < batchCount; batch += activeThreads) {
                SolveQr(sys, batch);
            }
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void cgtsv_interleaved_batch_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x, GM_ADDR workspace,
    const CgtsvInterleavedBatchTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const dim3 dim{tiling.threads};
    const int32_t blockId = static_cast<int32_t>(AscendC::GetBlockIdx());
    asc_vf_call<CgtsvInterleavedBatchVf>(dim,
        reinterpret_cast<const __gm__ Complex *>(dl), reinterpret_cast<const __gm__ Complex *>(d),
        reinterpret_cast<const __gm__ Complex *>(du), reinterpret_cast<__gm__ Complex *>(x),
        reinterpret_cast<__gm__ Complex *>(workspace), tiling.algo, tiling.m, tiling.batchCount,
        tiling.activeThreads, blockId);
}

void cgtsv_interleaved_batch_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x, GM_ADDR workspace,
    const CgtsvInterleavedBatchTilingData &tiling, void *stream)
{
    cgtsv_interleaved_batch_kernel<<<tiling.blocks, nullptr, stream>>>(dl, d, du, x, workspace, tiling);
}
