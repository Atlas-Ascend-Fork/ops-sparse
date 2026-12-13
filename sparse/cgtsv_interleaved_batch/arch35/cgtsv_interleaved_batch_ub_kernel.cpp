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
 * \file cgtsv_interleaved_batch_ub_kernel.cpp
 * \brief aclsparseCgtsvInterleavedBatch 的 UB 驻留路径（中小 m）。
 *
 * 层次结构：ub_kernel_do → ub_kernel<<<>>> → asc_vf_call<CgtsvInterleavedBatchUbVf>
 *
 * 一个 block 的 T 个线程负责 T 个系统：先把这组系统的四条输入搬进静态 UB（协作拷贝，
 * 相邻线程读相邻 batch → 合并访存），分解与回代全程只读写 UB，最后由各线程把自己那一列
 * 的解写回 x。逐行关键路径上没有任何 GM 访问——GM 路径的行时间主要由每行 8~12 次
 * GM 访问决定（950PR 实测：单线程串行 GM 访问约 184 ns/次，编译器不跨语句重排加载）。
 *
 * UB 布局：7 个平面 [dl][d][du][x][q][U1][U2]，每个平面 m × T 个 complex64，列 t 属于线程 t。
 * 静态数组总量 120 KB，低于 SIMT 栈区 128 KB 红线；线程数 = 系统数 T ≤ 64。
 */

#include "kernel_operator.h"
#include "simt_api/device_sync_functions.h"
#include "cgtsv_interleaved_batch_complex.h"
#include "cgtsv_interleaved_batch_kernel.h"

namespace {

using namespace cgtsv_interleaved_batch::detail;

constexpr int32_t kUbArenaWords = 15360;  // 120 KB static arena (uint64 words), below the 128 KB stack red line
constexpr int32_t kUbPlanes = 7;          // dl, d, du, x, q, U1, U2
constexpr int32_t kUbDl = 0;
constexpr int32_t kUbD = 1;
constexpr int32_t kUbDu = 2;
constexpr int32_t kUbX = 3;
constexpr int32_t kUbQ = 4;
constexpr int32_t kUbU1 = 5;
constexpr int32_t kUbU2 = 6;

struct UbArena {
    __ubuf__ uint64_t *words;
    int32_t stride;  // systems per block == block width
    int32_t plane;   // complex values per plane == m * stride
    int32_t m;
};

__simt_callee__ inline Complex UbLoad(const UbArena &ub, int32_t planeId, int32_t row, int32_t t)
{
    ComplexBits v;
    v.bits = ub.words[planeId * ub.plane + row * ub.stride + t];
    return v.value;
}

__simt_callee__ inline void UbStore(const UbArena &ub, int32_t planeId, int32_t row, int32_t t, Complex value)
{
    ComplexBits v;
    v.value = value;
    ub.words[planeId * ub.plane + row * ub.stride + t] = v.bits;
}

__simt_callee__ inline void CopyRowToUb(const UbArena &ub, int32_t row, int32_t t, const Row &r)
{
    UbStore(ub, kUbDl, row, t, r.dl);
    UbStore(ub, kUbD, row, t, r.d);
    UbStore(ub, kUbDu, row, t, r.du);
    UbStore(ub, kUbX, row, t, r.x);
}

// Thread t copies column t of the group. Two rows of four arrays are loaded before anything is
// stored, so eight independent GM loads are in flight per thread.
__simt_callee__ inline void CopyGroupIn(const UbArena &ub, const System &sys, int64_t firstBatch)
{
    const int32_t t = static_cast<int32_t>(threadIdx.x);
    int64_t index = firstBatch + t;
    int32_t row = 0;
    for (; row + 1 < ub.m; row += 2) {
        const Row r0 = LoadRow(sys, index);
        const Row r1 = LoadRow(sys, index + sys.step);
        CopyRowToUb(ub, row, t, r0);
        CopyRowToUb(ub, row + 1, t, r1);
        index += 2 * sys.step;
    }
    if (row < ub.m) {
        CopyRowToUb(ub, row, t, LoadRow(sys, index));
    }
    // dl[0] and du[m-1] lie outside the tridiagonal band and are never referenced by the solvers: zeros are
    // staged for them, so the elimination never depends on what the caller left in those positions.
    UbStore(ub, kUbDl, 0, t, Complex{0.0f, 0.0f});
    UbStore(ub, kUbDu, ub.m - 1, t, Complex{0.0f, 0.0f});
}

// Thread t writes column t of the solution plane back to x (in place, coalesced across threads).
__simt_callee__ inline void CopyGroupOut(const UbArena &ub, __gm__ Complex *x, int64_t firstBatch, int64_t step)
{
    const int32_t t = static_cast<int32_t>(threadIdx.x);
    int64_t index = firstBatch + t;
    for (int32_t row = 0; row < ub.m; row += 2) {
        const Complex x0 = UbLoad(ub, kUbX, row, t);
        StoreComplex(x, index, x0);
        if (row + 1 < ub.m) {
            const Complex x1 = UbLoad(ub, kUbX, row + 1, t);
            StoreComplex(x, index + step, x1);
        }
        index += 2 * step;
    }
}

template <bool Mixed>
__simt_callee__ inline void ThomasBackUb(const UbArena &ub, int32_t t, int32_t split, Complex bp, Complex q)
{
    const int32_t m = ub.m;
    Complex xn = ApplyPivot(bp, q);
    UbStore(ub, kUbX, m - 1, t, xn);
    for (int32_t row = m - 2; row >= 0; --row) {
        xn = BackDivide<Mixed>(row, split, Sub(UbLoad(ub, kUbX, row, t), Mul(UbLoad(ub, kUbDu, row, t), xn)),
            UbLoad(ub, kUbQ, row, t));
        UbStore(ub, kUbX, row, t, xn);
    }
}

// algo=0: Thomas, pivot formulation, entirely in UB.
__simt_callee__ inline void SolveThomasUb(const UbArena &ub, int32_t t)
{
    const int32_t m = ub.m;
    Complex q = UbLoad(ub, kUbD, 0, t);
    Complex bp = UbLoad(ub, kUbX, 0, t);
    Complex duPrev = UbLoad(ub, kUbDu, 0, t);
    int32_t row = 1;
    for (; row < m; ++row) {
        Complex reciprocal;
        if (!TryReciprocal(q, reciprocal)) {
            break;
        }
        const Complex w = Mul(UbLoad(ub, kUbDl, row, t), reciprocal);
        UbStore(ub, kUbQ, row - 1, t, reciprocal);
        const Complex dn = Sub(UbLoad(ub, kUbD, row, t), Mul(w, duPrev));
        bp = Sub(UbLoad(ub, kUbX, row, t), Mul(w, bp));
        q = dn;
        duPrev = UbLoad(ub, kUbDu, row, t);
        UbStore(ub, kUbX, row, t, bp);
    }
    // Keep raw pivots only in the suffix beginning at the first exceptional row.
    const int32_t split = row - 1;
    for (; row < m; ++row) {
        const Complex w = ApplyPivot(UbLoad(ub, kUbDl, row, t), q);
        UbStore(ub, kUbQ, row - 1, t, q);
        const Complex dn = Sub(UbLoad(ub, kUbD, row, t), Mul(w, duPrev));
        bp = Sub(UbLoad(ub, kUbX, row, t), Mul(w, bp));
        q = dn;
        duPrev = UbLoad(ub, kUbDu, row, t);
        UbStore(ub, kUbX, row, t, bp);
    }
    if (split == m - 1) {
        ThomasBackUb<false>(ub, t, split, bp, q);
    } else {
        ThomasBackUb<true>(ub, t, split, bp, q);
    }
}

// LU and QR back substitution: x = (b' - U1 x1 - U2 x2) / D. Cache 1/D before split, D otherwise.
template <bool Mixed>
__simt_callee__ inline void BackSubstituteUb(const UbArena &ub, int32_t t, int32_t split)
{
    const int32_t last = ub.m - 1;
    Complex x2{0.0f, 0.0f};
    Complex x1 = ApplyPivot(UbLoad(ub, kUbX, last, t), UbLoad(ub, kUbQ, last, t));
    UbStore(ub, kUbX, last, t, x1);
    for (int32_t row = last - 1; row >= 0; --row) {
        const Complex upper = Add(Mul(UbLoad(ub, kUbU1, row, t), x1), Mul(UbLoad(ub, kUbU2, row, t), x2));
        const Complex rhs = Sub(UbLoad(ub, kUbX, row, t), upper);
        const Complex xn = BackDivide<Mixed>(row, split, rhs, UbLoad(ub, kUbQ, row, t));
        x2 = x1;
        x1 = xn;
        UbStore(ub, kUbX, row, t, xn);
    }
}

// algo=1: one elimination step; both pivot outcomes reduce to one formula (no divergent branch).
template <bool Fast>
__simt_callee__ inline bool LuStepUb(const UbArena &ub, int32_t t, int32_t row, Complex &a, Complex &u, Complex &u2,
                                     Complex &bb, int32_t &split)
{
    const Complex low = UbLoad(ub, kUbDl, row + 1, t);
    const Complex nextDiag = UbLoad(ub, kUbD, row + 1, t);
    const Complex nextUp = UbLoad(ub, kUbDu, row + 1, t);
    const Complex nextRhs = UbLoad(ub, kUbX, row + 1, t);
    float square;
    bool swap;
    if constexpr (Fast) {
        const float dl = fmaf(low.real, low.real, low.imag * low.imag);
        const float da = fmaf(a.real, a.real, a.imag * a.imag);
        const float sum = da + dl;
        if (!(sum >= 0x1p-110f && sum <= 0x1p+120f)) {
            return false;
        }
        swap = __sqrtf(dl) > __sqrtf(da);
        square = swap ? dl : da;
    } else {
        swap = SwapPivot(low, a, square);
    }
    Complex q = swap ? low : a;
    const Complex pu = swap ? nextDiag : u;
    const Complex pu2 = swap ? nextUp : u2;
    const Complex pb = swap ? nextRhs : bb;
    Row other{swap ? a : low, swap ? u : nextDiag, swap ? u2 : nextUp, swap ? bb : nextRhs};
    Complex mult;
    if constexpr (Fast) {
        q = Scale(1.0f / square, Conj(q));
        mult = Mul(other.dl, q);
    } else {
        mult = LuFactor(other, q, square, row, split);
    }
    a = Sub(other.d, Mul(mult, pu));
    u = Sub(other.du, Mul(mult, pu2));
    u2 = Complex{0.0f, 0.0f};
    bb = Sub(other.x, Mul(mult, pb));
    UbStore(ub, kUbQ, row, t, q);
    UbStore(ub, kUbU1, row, t, pu);
    UbStore(ub, kUbU2, row, t, pu2);
    UbStore(ub, kUbX, row, t, pb);
    return true;
}

__simt_callee__ inline void SolveLuUb(const UbArena &ub, int32_t t)
{
    const int32_t last = ub.m - 1;
    Complex a = UbLoad(ub, kUbD, 0, t);
    Complex u = UbLoad(ub, kUbDu, 0, t);
    Complex u2{0.0f, 0.0f};
    Complex bb = UbLoad(ub, kUbX, 0, t);
    int32_t split = last;
    int32_t row = 0;
    for (; row < last; ++row) {
        if (!LuStepUb<true>(ub, t, row, a, u, u2, bb, split)) {
            break;
        }
    }
    for (; row < last; ++row) {
        LuStepUb<false>(ub, t, row, a, u, u2, bb, split);
    }
    UbStore(ub, kUbQ, last, t, a);
    UbStore(ub, kUbU1, last, t, u);
    UbStore(ub, kUbU2, last, t, u2);
    UbStore(ub, kUbX, last, t, bb);
    if (split == last) {
        BackSubstituteUb<false>(ub, t, split);
    } else {
        BackSubstituteUb<true>(ub, t, split);
    }
}

// algo=2: one complex Givens rotation. A zero (diagonal, sub-diagonal) pair is an identity rotation.
__simt_callee__ inline void QrStepUb(const UbArena &ub, int32_t t, int32_t row, Complex &a, Complex &r1, Complex &r2,
                                     Complex &bb)
{
    Complex low = UbLoad(ub, kUbDl, row + 1, t);
    Complex nextDiag = UbLoad(ub, kUbD, row + 1, t);
    Complex nextUp = UbLoad(ub, kUbDu, row + 1, t);
    Complex nextRhs = UbLoad(ub, kUbX, row + 1, t);
    const Givens rotation = MakeGivens(a, low, nextDiag, nextUp, nextRhs, r1, r2, bb);
    const float cosine = rotation.cosine;
    const Complex sine = rotation.sine;
    const Complex conjSine = Conj(sine);
    UbStore(ub, kUbQ, row, t, rotation.pivot);
    UbStore(ub, kUbU1, row, t, Add(Scale(cosine, r1), Mul(sine, nextDiag)));
    UbStore(ub, kUbU2, row, t, Add(Scale(cosine, r2), Mul(sine, nextUp)));
    UbStore(ub, kUbX, row, t, Add(Scale(cosine, bb), Mul(sine, nextRhs)));
    a = Sub(Scale(cosine, nextDiag), Mul(conjSine, r1));
    r1 = Sub(Scale(cosine, nextUp), Mul(conjSine, r2));
    r2 = Complex{0.0f, 0.0f};
    bb = Sub(Scale(cosine, nextRhs), Mul(conjSine, bb));
}

__simt_callee__ inline void SolveQrUb(const UbArena &ub, int32_t t)
{
    const int32_t last = ub.m - 1;
    Complex a = UbLoad(ub, kUbD, 0, t);
    Complex r1 = UbLoad(ub, kUbDu, 0, t);
    Complex r2{0.0f, 0.0f};
    Complex bb = UbLoad(ub, kUbX, 0, t);
    for (int32_t row = 0; row + 1 < ub.m; ++row) {
        QrStepUb(ub, t, row, a, r1, r2, bb);
    }
    UbStore(ub, kUbQ, last, t, a);
    UbStore(ub, kUbU1, last, t, r1);
    UbStore(ub, kUbU2, last, t, r2);
    UbStore(ub, kUbX, last, t, bb);
    BackSubstituteUb<true>(ub, t, 0);
}

__simt_callee__ inline void SolveUb(const UbArena &ub, int32_t t, int32_t algo)
{
    if (algo == 0) {
        SolveThomasUb(ub, t);
    } else if (algo == 1) {
        SolveLuUb(ub, t);
    } else {
        SolveQrUb(ub, t);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCgtsvInterleavedBatchUbMaxThreads) inline void CgtsvInterleavedBatchUbVf(
    const __gm__ Complex *dl, const __gm__ Complex *d, const __gm__ Complex *du, __gm__ Complex *x,
    __ubuf__ uint64_t *arena, int32_t algo, int32_t m, int32_t batchCount, int32_t stride, int32_t blocks,
    int32_t blockId)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const UbArena ub{arena, stride, m * stride, m};
    const System sys{dl, d, du, x, nullptr, batchCount, m};
    // Groups of `stride` systems are dealt round-robin to the blocks; the arena is reused per group.
    for (int32_t group = blockId; group * stride < batchCount; group += blocks) {
        const int32_t first = group * stride;
        const int32_t count = batchCount - first < stride ? batchCount - first : stride;
        if (tid < count) {
            CopyGroupIn(ub, sys, first);
        }
        asc_threadfence_block();
        asc_syncthreads();
        if (tid < count) {
            SolveUb(ub, tid, algo);
            CopyGroupOut(ub, x, first, sys.step);
        }
        // Every thread must be through with the arena before the next group overwrites it.
        asc_threadfence_block();
        asc_syncthreads();
    }
}

}  // namespace

extern "C" __global__ __aicore__ void cgtsv_interleaved_batch_ub_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x, const CgtsvInterleavedBatchTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ __align__(32) uint64_t arena[kUbArenaWords];
    const dim3 dim{tiling.threads};
    const int32_t blockId = static_cast<int32_t>(AscendC::GetBlockIdx());
    asc_vf_call<CgtsvInterleavedBatchUbVf>(dim,
        reinterpret_cast<const __gm__ Complex *>(dl), reinterpret_cast<const __gm__ Complex *>(d),
        reinterpret_cast<const __gm__ Complex *>(du), reinterpret_cast<__gm__ Complex *>(x), arena, tiling.algo,
        tiling.m, tiling.batchCount, tiling.systemsPerBlock, static_cast<int32_t>(tiling.blocks), blockId);
}

void cgtsv_interleaved_batch_ub_kernel_do(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR x,
    const CgtsvInterleavedBatchTilingData &tiling, void *stream)
{
    cgtsv_interleaved_batch_ub_kernel<<<tiling.blocks, nullptr, stream>>>(dl, d, du, x, tiling);
}
