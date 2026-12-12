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
    back.q = LoadComplex(sys.scratch, row);
    return back;
}

// Forward sweep of Thomas (two-row software pipeline): q[i] = 1 / d'[i] goes to scratch, b'[i] to x.
// On return q = 1 / d'[m-1] and bp = b'[m-1], where the back substitution starts.
__simt_callee__ inline void ThomasForward(const System &sys, int64_t base, Complex &q, Complex &bp)
{
    q = Reciprocal(LoadComplex(sys.d, base));
    bp = LoadComplex(sys.x, base);
    Complex duPrev = LoadComplex(sys.du, base);
    StoreComplex(sys.scratch, 0, q);
    if (sys.m > 1) {
        Row cur = LoadRow(sys, base + sys.step);
        Row nxt{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        if (sys.m > 2) {
            nxt = LoadRow(sys, base + 2 * sys.step);
        }
        int32_t row = 1;
        for (; row + 2 < sys.m; ++row) {
            Row nn = LoadRow(sys, base + static_cast<int64_t>(row + 2) * sys.step);
            const Complex w = Mul(cur.dl, q);
            const Complex dn = Sub(cur.d, Mul(w, duPrev));
            bp = Sub(cur.x, Mul(w, bp));
            q = Reciprocal(dn);
            duPrev = cur.du;
            StoreComplex(sys.scratch, row, q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, bp);
            cur = nxt;
            nxt = nn;
        }
        for (; row < sys.m; ++row) {
            const Complex w = Mul(cur.dl, q);
            const Complex dn = Sub(cur.d, Mul(w, duPrev));
            bp = Sub(cur.x, Mul(w, bp));
            q = Reciprocal(dn);
            duPrev = cur.du;
            StoreComplex(sys.scratch, row, q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, bp);
            cur = nxt;
        }
    }
}

// Back substitution of Thomas (two-row software pipeline): x[i] = (b'[i] - du[i] * x[i+1]) * q[i].
__simt_callee__ inline void ThomasBackSubstitute(const System &sys, int64_t base, const Complex &q, const Complex &bp)
{
    Complex xn = Mul(bp, q);
    const int64_t last = base + static_cast<int64_t>(sys.m - 1) * sys.step;
    StoreComplex(sys.x, last, xn);
    if (sys.m > 2) {
        BackRow cur = LoadBackRow(sys, last - sys.step, sys.m - 2);
        BackRow nxt = LoadBackRow(sys, last - 2 * sys.step, sys.m - 3);
        int32_t row = sys.m - 2;
        for (; row - 2 >= 0; --row) {
            BackRow nn = LoadBackRow(sys, base + static_cast<int64_t>(row - 2) * sys.step, row - 2);
            xn = Mul(Sub(cur.b, Mul(cur.du, xn)), cur.q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            cur = nxt;
            nxt = nn;
        }
        for (; row >= 0; --row) {
            xn = Mul(Sub(cur.b, Mul(cur.du, xn)), cur.q);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            cur = nxt;
        }
    } else if (sys.m == 2) {
        xn = Mul(Sub(LoadComplex(sys.x, base), Mul(LoadComplex(sys.du, base), xn)), LoadComplex(sys.scratch, 0));
        StoreComplex(sys.x, base, xn);
    }
}

__simt_callee__ inline void SolveThomas(const System &sys, int64_t batch)
{
    const int64_t base = batch;
    Complex q;
    Complex bp;
    ThomasForward(sys, base, q, bp);
    ThomasBackSubstitute(sys, base, q, bp);
}

// LU (algo=1) and QR (algo=2) share this back substitution (2-row software pipeline):
//   x[i] = (b'[i] - U1[i] * x[i+1] - U2[i] * x[i+2]) * q[i],  q[i] = 1 / D[i]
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
    back.u1 = LoadComplex(sys.scratch, rows + row);
    back.u2 = LoadComplex(sys.scratch, 2 * rows + row);
    back.q = LoadComplex(sys.scratch, row);
    return back;
}

__simt_callee__ inline Complex BackStep(const BackRow4 &cur, const Complex &x1, const Complex &x2)
{
    return Mul(Sub(cur.b, Add(Mul(cur.u1, x1), Mul(cur.u2, x2))), cur.q);
}

__simt_callee__ inline void BackSubstitute(const System &sys, int64_t base)
{
    const int64_t last = static_cast<int64_t>(sys.m - 1);
    Complex x2{0.0f, 0.0f};
    Complex x1 = Mul(LoadComplex(sys.x, base + last * sys.step), LoadComplex(sys.scratch, last));
    StoreComplex(sys.x, base + last * sys.step, x1);
    if (sys.m > 2) {
        BackRow4 cur = LoadBackRow4(sys, base + (last - 1) * sys.step, sys.m - 2);
        BackRow4 nxt = LoadBackRow4(sys, base + (last - 2) * sys.step, sys.m - 3);
        int32_t row = sys.m - 2;
        for (; row - 2 >= 0; --row) {
            BackRow4 nn = LoadBackRow4(sys, base + static_cast<int64_t>(row - 2) * sys.step, row - 2);
            const Complex xn = BackStep(cur, x1, x2);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            x2 = x1;
            x1 = xn;
            cur = nxt;
            nxt = nn;
        }
        for (; row >= 0; --row) {
            const Complex xn = BackStep(cur, x1, x2);
            StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, xn);
            x2 = x1;
            x1 = xn;
            cur = nxt;
        }
    } else if (sys.m == 2) {
        x1 = BackStep(LoadBackRow4(sys, base, 0), x1, x2);
        StoreComplex(sys.x, base, x1);
    }
}

// algo=1: LU with partial pivoting (LAPACK zgttrf semantics).
// Rows i and i+1 are swapped when |dl[i+1]| > |a|; both cases reduce to
//   mult = o0 * (1 / pa);  next row = (o1 - mult * pu, o2 - mult * pu2, 0, ob - mult * pb)
// which keeps the pivot decision free of divergent branches.
__simt_callee__ inline void LuStep(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a, Complex &u, Complex &u2,
                                   Complex &bb)
{
    const int64_t rows = sys.m;
    const bool swap = Modulus(nx.dl) > Modulus(a);
    const Complex pa = swap ? nx.dl : a;
    const Complex pu = swap ? nx.d : u;
    const Complex pu2 = swap ? nx.du : u2;
    const Complex pb = swap ? nx.x : bb;
    const Complex q = Reciprocal(pa);
    const Complex mult = Mul(swap ? a : nx.dl, q);
    a = Sub(swap ? u : nx.d, Mul(mult, pu));
    u = Sub(swap ? u2 : nx.du, Mul(mult, pu2));
    u2 = Complex{0.0f, 0.0f};
    bb = Sub(swap ? bb : nx.x, Mul(mult, pb));
    StoreComplex(sys.scratch, row, q);
    StoreComplex(sys.scratch, rows + row, pu);
    StoreComplex(sys.scratch, 2 * rows + row, pu2);
    StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, pb);
}

// LU and QR share one elimination driver; the algorithm is selected by the step type.
struct LuElimination {
    __simt_callee__ inline void operator()(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
                                           Complex &u, Complex &u2, Complex &bb) const
    {
        LuStep(sys, base, row, nx, a, u, u2, bb);
    }
};

// Shared driver of LU and QR: the step eliminates row from the data of row + 1 with a two-row software
// pipeline, then the last row is stored and the shared back substitution solves the system.
// State carried across the steps: a (diagonal), u (first super-diagonal), u2 (second super-diagonal).
template <typename Step>
__simt_callee__ inline void Eliminate(const System &sys, int64_t base, Complex &a, Complex &u, Complex &u2, Complex &bb)
{
    const int64_t rows = sys.m;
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
            Step{}(sys, base, row, cur, a, u, u2, bb);
            cur = nxt;
            nxt = nn;
        }
        for (; row + 1 < sys.m; ++row) {
            if (row + 2 == sys.m) {
                // The last row has no super-diagonal: du[m-1] is outside the band and is not used.
                cur.du = Complex{0.0f, 0.0f};
            }
            Step{}(sys, base, row, cur, a, u, u2, bb);
            cur = nxt;
        }
    }
    const int64_t last = static_cast<int64_t>(sys.m - 1);
    StoreComplex(sys.scratch, last, Reciprocal(a));
    StoreComplex(sys.scratch, rows + last, u);
    StoreComplex(sys.scratch, 2 * rows + last, u2);
    StoreComplex(sys.x, base + last * sys.step, bb);
    BackSubstitute(sys, base);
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
__simt_callee__ inline void QrStep(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a, Complex &r1, Complex &r2,
                                   Complex &bb)
{
    const int64_t rows = sys.m;
    const float na = Modulus(a);
    const float norm = Modulus(Complex{na, Modulus(nx.dl)});
    const bool nonzero = norm > 0.0f;
    const float inverse = nonzero ? 1.0f / norm : 0.0f;
    const float cosine = nonzero ? na * inverse : 1.0f;
    Complex alpha{1.0f, 0.0f};
    if (na > 0.0f) {
        alpha = Scale(1.0f / na, a);
    }
    const Complex sine = Scale(inverse, Mul(alpha, Conj(nx.dl)));
    const Complex conjSine = Conj(sine);
    StoreComplex(sys.scratch, row, Reciprocal(Scale(norm, alpha)));
    StoreComplex(sys.scratch, rows + row, Add(Scale(cosine, r1), Mul(sine, nx.d)));
    StoreComplex(sys.scratch, 2 * rows + row, Add(Scale(cosine, r2), Mul(sine, nx.du)));
    StoreComplex(sys.x, base + static_cast<int64_t>(row) * sys.step, Add(Scale(cosine, bb), Mul(sine, nx.x)));
    a = Sub(Scale(cosine, nx.d), Mul(conjSine, r1));
    r1 = Sub(Scale(cosine, nx.du), Mul(conjSine, r2));
    r2 = Complex{0.0f, 0.0f};
    bb = Sub(Scale(cosine, nx.x), Mul(conjSine, bb));
}

struct QrElimination {
    __simt_callee__ inline void operator()(const System &sys, int64_t base, int32_t row, const Row &nx, Complex &a,
                                           Complex &r1, Complex &r2, Complex &bb) const
    {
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
        const int64_t arrays = algo == 0 ? 1 : 3;
        const System sys{dl, d, du, x, scratch + static_cast<int64_t>(rank) * arrays * m, batchCount, m};
        // The increment after the last batch can exceed the public int32_t batch count.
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
