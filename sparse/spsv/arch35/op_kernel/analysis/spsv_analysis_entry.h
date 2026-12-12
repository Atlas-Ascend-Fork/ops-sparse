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

#ifndef OP_KERNEL_ANALYSIS_SPSV_ANALYSIS_ENTRY_H_
#define OP_KERNEL_ANALYSIS_SPSV_ANALYSIS_ENTRY_H_

// Dispatch macros for asc_vf_call. Kept as macros (not inline template
// functions) because asc_vf_call requires the VF function template to be
// spelled out as a non-type template argument, and the SIMT compiler does
// not support forwarding this through an intermediate template wrapper.
#define SPSV_CALL_ANALYSIS(RowPtrT, ColIndT, PermT, Func, rp, ci, val, ws, t)                                    \
    asc_vf_call<Func<RowPtrT, ColIndT, PermT>>(                                                                  \
        dim3{t.nthreads, 1, 1}, (__gm__ const RowPtrT*)rp, (__gm__ const ColIndT*)ci, (__gm__ const float*)val,  \
        (__gm__ uint8_t*)ws, t.m, t.nnz, t.fillMode, t.opA, t.levelPtrOffset, t.levelRowOffset, t.diagPtrOffset, \
        t.validCountOffset, t.csrRowPtrOffset, t.csrColIndOffset, t.csrValuesOffset, t.permOffset,               \
        t.transRowPtrOffset, t.transColIndOffset, t.transValuesOffset, t.transPermOffset, t.format, t.numSlices, \
        t.sliceWidth, t.permType, t.idxBase)

#define SPSV_CALL_ANALYSIS_PAR(RowPtrT, ColIndT, PermT, rp, ci, ws, t)                                                 \
    asc_vf_call<SpsvAnalysisParallelPhase<RowPtrT, ColIndT, PermT>>(                                                   \
        dim3{t.nthreads, 1, 1}, (__gm__ const RowPtrT*)rp, (__gm__ const ColIndT*)ci, (__gm__ uint8_t*)ws, t.m,        \
        t.fillMode, t.opA, t.levelPtrOffset, t.levelRowOffset, t.diagPtrOffset, t.validCountOffset, t.csrRowPtrOffset, \
        t.csrColIndOffset, t.transRowPtrOffset, t.transColIndOffset, t.format, static_cast<int32_t>(t.numBlocks),      \
        t.idxBase)

// Dedicated complex64 analysis path.  The legacy analysis helpers use float
// value pointers for FP32 and therefore cannot safely materialize an 8-byte
// complex value into CSR/transpose workspace.  This path performs the same
// structural analysis while copying values as interleaved {real, imag} pairs.

// SLICED_ELL -> workspace CSR for complex values.  Mirrors
// SpsvBuildCsrFromSlicedEll.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline void SpsvBuildCsrFromSlicedEllComplex(
    __gm__ const RowPtrT* slicePtr, __gm__ const ColIndT* sellColInd, __gm__ const SpsvComplex64* sellValues,
    __gm__ RowPtrT* wsRowPtr, __gm__ ColIndT* wsColInd, __gm__ SpsvComplex64* wsValues, __gm__ PermT* perm, int64_t m,
    int32_t numSlices, int32_t sliceWidth, int32_t idxBase)
{
    int64_t nnzCounter = 0;
    for (int64_t i = 0; i < m; i++) {
        wsRowPtr[i] = static_cast<RowPtrT>(nnzCounter);
        for (int32_t sl = 0; sl < numSlices; sl++) {
            int64_t sliceStart = static_cast<int64_t>(slicePtr[sl]);
            for (int32_t k = 0; k < sliceWidth; k++) {
                int64_t p = sliceStart + i * sliceWidth + k;
                if (sellColInd[p] >= 0) {
                    wsColInd[nnzCounter] = sellColInd[p] - static_cast<ColIndT>(idxBase);
                    wsValues[nnzCounter].real = sellValues[p].real;
                    wsValues[nnzCounter].imag = sellValues[p].imag;
                    perm[nnzCounter] = static_cast<PermT>(p);
                    nnzCounter++;
                }
            }
        }
    }
    wsRowPtr[m] = static_cast<RowPtrT>(nnzCounter);
}

// COO and SLICED_ELL carry their own layout and are normalised into the
// workspace CSR; 1-based CSR/CSC only needs the index shift.  conjValues
// covers CSC with CONJUGATE_TRANSPOSE: the host rewrites that to a plain
// solve on the conjugate of the stored matrix, and the conjugation has
// nowhere else to happen because that path builds no transpose.  Returns
// whether the workspace copy is now the one to read.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline bool SpsvComplexNormaliseToCsr(__gm__ const RowPtrT* rowPtr, __gm__ const ColIndT* colInd,
                                                      __gm__ const SpsvComplex64* values, __gm__ RowPtrT* csrRp,
                                                      __gm__ ColIndT* csrCi, __gm__ SpsvComplex64* csrVal,
                                                      __gm__ PermT* perm, __gm__ PermT* diagPtr, int64_t m, int64_t nnz,
                                                      int32_t format, int32_t numSlices, int32_t sliceWidth,
                                                      int32_t conjValues, int32_t idxBase)
{
    bool converted = false;
    if (format == 2) {
        SpsvBuildCsrFromCoo<RowPtrT, ColIndT, PermT>(rowPtr, colInd, values, csrRp, csrCi, csrVal, perm, diagPtr, m,
                                                     nnz, idxBase);
        converted = true;
    } else if (format == 3) {
        SpsvBuildCsrFromSlicedEllComplex<RowPtrT, ColIndT, PermT>(rowPtr, colInd, values, csrRp, csrCi, csrVal, perm, m,
                                                                  numSlices, sliceWidth, idxBase);
        converted = true;
    } else if (idxBase == 1 || conjValues != 0) {
        for (int64_t i = 0; i <= m; ++i) {
            csrRp[i] = rowPtr[i] - static_cast<RowPtrT>(idxBase);
        }
        for (int64_t i = 0; i < nnz; ++i) {
            csrCi[i] = colInd[i] - static_cast<ColIndT>(idxBase);
            csrVal[i].real = values[i].real;
            csrVal[i].imag = values[i].imag;
            perm[i] = static_cast<PermT>(i);
        }
        converted = true;
    }
    if (converted) {
        if (conjValues != 0) {
            int64_t effNnz = static_cast<int64_t>(csrRp[m]);
            for (int64_t i = 0; i < effNnz; ++i) {
                csrVal[i].imag = -csrVal[i].imag;
            }
        }
    }
    return converted;
}

// op(A) materialised into the transpose workspace, conjugated for H.  The
// per-column cursors are accumulated in diagPtr, which the level pass
// overwrites immediately afterwards, so they need no workspace of their own.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline void SpsvComplexBuildTranspose(__gm__ const RowPtrT* srcRp, __gm__ const ColIndT* srcCi,
                                                      __gm__ const SpsvComplex64* srcVal, __gm__ RowPtrT* trRp,
                                                      __gm__ ColIndT* trCi, __gm__ SpsvComplex64* trVal,
                                                      __gm__ PermT* trPerm, __gm__ PermT* perm, __gm__ PermT* diagPtr,
                                                      int64_t m, int64_t nnz, int32_t opA, bool converted)
{
    for (int64_t i = 0; i <= m; ++i)
        trRp[i] = 0;
    for (int64_t i = 0; i < m; ++i) {
        RowPtrT rs = srcRp[i];
        RowPtrT re = srcRp[i + 1];
        for (int64_t p = static_cast<int64_t>(rs); p < re; ++p) {
            ColIndT c = srcCi[p];
            if (c >= 0 && c < static_cast<ColIndT>(m))
                trRp[c + 1]++;
        }
    }
    for (int64_t i = 0; i < m; ++i)
        trRp[i + 1] += trRp[i];
    for (int64_t i = 0; i < m; ++i)
        diagPtr[i] = 0;
    for (int64_t i = 0; i < m; ++i) {
        RowPtrT rs = srcRp[i];
        RowPtrT re = srcRp[i + 1];
        for (int64_t p = static_cast<int64_t>(rs); p < re; ++p) {
            ColIndT c = srcCi[p];
            if (c < 0 || c >= static_cast<ColIndT>(m))
                continue;
            RowPtrT pos = trRp[c] + static_cast<RowPtrT>(diagPtr[c]++);
            trCi[pos] = static_cast<ColIndT>(i);
            trVal[pos].real = srcVal[p].real;
            trVal[pos].imag = srcVal[p].imag;
            if (opA == 2)
                trVal[pos].imag = -trVal[pos].imag;
            trPerm[pos] = static_cast<PermT>(p);
        }
    }
    if (converted) {
        SpsvComposeTransPerm<PermT>(trPerm, perm, static_cast<int64_t>(trRp[m]), nnz);
    }
}

// One row's level: one past the deepest level among the dependencies that
// are already ordered, which for a lower triangle are the columns before the
// diagonal and for an upper one the columns after it.  [lo, hi] says which.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline int32_t SpsvComplexRowLevel(__gm__ const RowPtrT* effRp, __gm__ const ColIndT* effCi,
                                                   __gm__ const PermT* diagPtr, int64_t i, int32_t lo, int32_t hi)
{
    int32_t lvl = 0;
    for (int64_t p = static_cast<int64_t>(effRp[i]); p < effRp[i + 1]; ++p) {
        int32_t c = static_cast<int32_t>(effCi[p]);
        if (c < lo || c > hi)
            continue;
        int32_t d = static_cast<int32_t>(diagPtr[c]) + 1;
        if (d > lvl)
            lvl = d;
    }
    return lvl;
}

// Each row's level: one past the deepest level among the dependencies it
// has already-ordered.  Walking forward for a lower triangle and backward for
// an upper one means every dependency is settled before it is read.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline void SpsvComplexAssignLevels(__gm__ const RowPtrT* effRp, __gm__ const ColIndT* effCi,
                                                    __gm__ PermT* diagPtr, int64_t m, bool forward)
{
    for (int64_t i = 0; i < m; ++i)
        diagPtr[i] = 0;
    if (forward) {
        for (int64_t i = 0; i < m; ++i) {
            diagPtr[i] = static_cast<PermT>(
                SpsvComplexRowLevel<RowPtrT, ColIndT, PermT>(effRp, effCi, diagPtr, i, 0, static_cast<int32_t>(i) - 1));
        }
    } else {
        for (int64_t ii = m; ii > 0; --ii) {
            int64_t i = ii - 1;
            diagPtr[i] = static_cast<PermT>(SpsvComplexRowLevel<RowPtrT, ColIndT, PermT>(
                effRp, effCi, diagPtr, i, static_cast<int32_t>(i) + 1, static_cast<int32_t>(m) - 1));
        }
    }
}

// The three things solve reads: which level each row belongs to, where the
// diagonal sits in each row, and how many of the row's dependencies are
// already ordered before it.  Returns the number of levels.
template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ inline int32_t SpsvComplexBuildLevels(__gm__ const RowPtrT* effRp, __gm__ const ColIndT* effCi,
                                                      __gm__ PermT* diagPtr, __gm__ int32_t* levelPtr,
                                                      __gm__ int32_t* levelRow, __gm__ int32_t* validCount, int64_t m,
                                                      bool forward)
{
    SpsvComplexAssignLevels<RowPtrT, ColIndT, PermT>(effRp, effCi, diagPtr, m, forward);

    int32_t numLevels = SpsvBuildLevelHistogram<PermT>(diagPtr, levelPtr, m);
    // Use validCount as temporary bucket cursors so levelPtr remains the
    // immutable prefix-sum consumed by solve.
    for (int32_t k = 0; k < numLevels; ++k)
        validCount[k] = levelPtr[k];
    for (int64_t i = 0; i < m; ++i) {
        int32_t lvl = static_cast<int32_t>(diagPtr[i]);
        levelRow[validCount[lvl]++] = static_cast<int32_t>(i);
    }
    for (int64_t i = 0; i < m; ++i) {
        diagPtr[i] = static_cast<PermT>(-1);
        for (int64_t p = static_cast<int64_t>(effRp[i]); p < effRp[i + 1]; ++p) {
            if (effCi[p] == static_cast<ColIndT>(i)) {
                diagPtr[i] = static_cast<PermT>(p);
                break;
            }
        }
        int32_t vc = 0;
        if (forward) {
            for (int64_t p = static_cast<int64_t>(effRp[i]); p < effRp[i + 1] && effCi[p] < static_cast<ColIndT>(i);
                 ++p)
                ++vc;
        } else if (effRp[i + 1] > effRp[i]) {
            for (int64_t p = static_cast<int64_t>(effRp[i + 1]) - 1;
                 p >= effRp[i] && effCi[p] > static_cast<ColIndT>(i); --p)
                ++vc;
        }
        validCount[i] = vc;
    }
    return numLevels;
}

template <typename RowPtrT, typename ColIndT, typename PermT>
__simt_callee__ __attribute__((always_inline)) inline void SpsvBuildComplexAnalysisLevels(
    __gm__ const RowPtrT* effRp, __gm__ const ColIndT* effCi, __gm__ PermT* diagPtr, __gm__ int32_t* levelPtr,
    __gm__ int32_t* levelRow, __gm__ int32_t* validCount, __gm__ uint8_t* workspace, int64_t m, int32_t fillMode,
    int32_t opA, int32_t numBlocks)
{
    int32_t effFill = fillMode;
    if (opA != 0)
        effFill = (effFill == 0) ? 1 : 0;
    bool forward = (effFill == 0);
    if (numBlocks > 1) {
        // the levelRow scatter, diagPtr and validCount are the shared
        // parallel phase's work; this leaves it the levels in diagPtr
        SpsvComplexAssignLevels<RowPtrT, ColIndT, PermT>(effRp, effCi, diagPtr, m, forward);
    } else {
        __gm__ SpsvTilingData* tw = (__gm__ SpsvTilingData*)workspace;
        tw->numLevels = SpsvComplexBuildLevels<RowPtrT, ColIndT, PermT>(effRp, effCi, diagPtr, levelPtr, levelRow,
                                                                        validCount, m, forward);
    }
}

template <typename PermT>
__simt_callee__ __attribute__((always_inline)) inline void SpsvFinishComplexAnalysisHistogram(
    __gm__ uint8_t* workspace, int64_t diagPtrOffset, int64_t levelPtrOffset, int64_t m, int32_t numBlocks)
{
    if (numBlocks > 1) {
        // Publish thread 0's GM levels before the histogram's block barrier.
        asc_threadfence_block();
        // collective, so the handles are taken again out here rather than
        // reaching into thread 0's scope
        SpsvBuildLevelHistogramParallel<PermT>((__gm__ PermT*)(workspace + diagPtrOffset),
                                               (__gm__ int32_t*)(workspace + levelPtrOffset),
                                               (__gm__ SpsvTilingData*)workspace, m);
    }
}

template <typename RowPtrT, typename ColIndT, typename PermT>

__simt_vf__ __aicore__ __launch_bounds__(kSimtMaxThreads) inline void SpsvAnalysisComplexSimtCompute(
    __gm__ const RowPtrT* rowPtr, __gm__ const ColIndT* colInd, __gm__ const SpsvComplex64* values,
    __gm__ uint8_t* workspace, int64_t m, int64_t nnz, int32_t fillMode, int32_t opA, int32_t format, int32_t numSlices,
    int32_t sliceWidth, int32_t conjValues, int64_t levelPtrOffset, int64_t levelRowOffset, int64_t diagPtrOffset,
    int64_t validCountOffset, int64_t csrRowPtrOffset, int64_t csrColIndOffset, int64_t csrValuesOffset,
    int64_t permOffset, int64_t transRowPtrOffset, int64_t transColIndOffset, int64_t transValuesOffset,
    int64_t transPermOffset, int32_t idxBase, int32_t numBlocks)
{
    // Thread 0 does the structure: the level chain is sequential and the
    // conversion is kept deterministic.  The histogram below is collective,
    // so the block's other threads fall through to it instead of returning.
    if (threadIdx.x == 0) {
        __gm__ RowPtrT* csrRp = (__gm__ RowPtrT*)(workspace + csrRowPtrOffset);
        __gm__ ColIndT* csrCi = (__gm__ ColIndT*)(workspace + csrColIndOffset);
        __gm__ SpsvComplex64* csrVal = (__gm__ SpsvComplex64*)(workspace + csrValuesOffset);
        __gm__ RowPtrT* trRp = (__gm__ RowPtrT*)(workspace + transRowPtrOffset);
        __gm__ ColIndT* trCi = (__gm__ ColIndT*)(workspace + transColIndOffset);
        __gm__ SpsvComplex64* trVal = (__gm__ SpsvComplex64*)(workspace + transValuesOffset);
        __gm__ PermT* perm = (__gm__ PermT*)(workspace + permOffset);
        __gm__ PermT* trPerm = (__gm__ PermT*)(workspace + transPermOffset);
        __gm__ PermT* diagPtr = (__gm__ PermT*)(workspace + diagPtrOffset);
        __gm__ int32_t* levelPtr = (__gm__ int32_t*)(workspace + levelPtrOffset);
        __gm__ int32_t* levelRow = (__gm__ int32_t*)(workspace + levelRowOffset);
        __gm__ int32_t* validCount = (__gm__ int32_t*)(workspace + validCountOffset);

        __gm__ const RowPtrT* srcRp = rowPtr;
        __gm__ const ColIndT* srcCi = colInd;
        __gm__ const SpsvComplex64* srcVal = values;
        bool converted = SpsvComplexNormaliseToCsr<RowPtrT, ColIndT, PermT>(rowPtr, colInd, values, csrRp, csrCi,
                                                                            csrVal, perm, diagPtr, m, nnz, format,
                                                                            numSlices, sliceWidth, conjValues, idxBase);
        if (converted) {
            srcRp = csrRp;
            srcCi = csrCi;
            srcVal = csrVal;
        }

        __gm__ const RowPtrT* effRp = srcRp;
        __gm__ const ColIndT* effCi = srcCi;
        if (opA != 0) {
            SpsvComplexBuildTranspose<RowPtrT, ColIndT, PermT>(srcRp, srcCi, srcVal, trRp, trCi, trVal, trPerm, perm,
                                                               diagPtr, m, nnz, opA, converted);
            effRp = trRp;
            effCi = trCi;
        }

        SpsvBuildComplexAnalysisLevels(effRp, effCi, diagPtr, levelPtr, levelRow, validCount, workspace, m, fillMode,
                                       opA, numBlocks);
    }
    SpsvFinishComplexAnalysisHistogram<PermT>(workspace, diagPtrOffset, levelPtrOffset, m, numBlocks);
}

extern "C" __global__ __aicore__ void spsv_analysis_complex_kernel(GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values,
                                                                   GM_ADDR workspace, const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Single block: this is the serial phase.  The structural conversion
    // stays deterministic here, and the levelRow scatter and
    // diagPtr/validCount go to the shared multi-block parallel phase.
    if (tiling.indexType == 0 && tiling.colIndType == 0) {
        if (tiling.permType == 0) {
            asc_vf_call<SpsvAnalysisComplexSimtCompute<int32_t, int32_t, int32_t>>(
                dim3{tiling.nthreads, 1, 1}, (__gm__ const int32_t*)rowPtr, (__gm__ const int32_t*)colInd,
                (__gm__ const SpsvComplex64*)values, (__gm__ uint8_t*)workspace, tiling.m, tiling.nnz, tiling.fillMode,
                tiling.opA, tiling.format, tiling.numSlices, tiling.sliceWidth, tiling.conjValues,
                tiling.levelPtrOffset, tiling.levelRowOffset, tiling.diagPtrOffset, tiling.validCountOffset,
                tiling.csrRowPtrOffset, tiling.csrColIndOffset, tiling.csrValuesOffset, tiling.permOffset,
                tiling.transRowPtrOffset, tiling.transColIndOffset, tiling.transValuesOffset, tiling.transPermOffset,
                tiling.idxBase, tiling.numBlocks);
        }
    }
}

#define SPSV_CALL_SOLVE(RowPtrT, ColIndT, PermT, FWD, NU, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1, e2, nt) \
    asc_vf_call<Func<RowPtrT, ColIndT, FWD, NU, PermT>>(                                                            \
        dim3{nt, 1, 1}, (__gm__ const RowPtrT*)rp, (__gm__ const ColIndT*)ci, (__gm__ const float*)val,             \
        (__gm__ const float*)vx, (__gm__ float*)vy, yLow, lp, lr, dp, vc, a, e1, e2)

#define SPSV_CALL_SOLVE_COMPLEX(RowPtrT, ColIndT, PermT, FWD, NU, SR, rp, ci, val, vx, vy, yw, lp, lr, dp, vc, a, e1, \
                                e2, nt)                                                                               \
    asc_vf_call<SpsvSolveComplexSimtCompute<RowPtrT, ColIndT, FWD, NU, PermT, SR>>(                                   \
        dim3{nt, 1, 1}, (__gm__ const RowPtrT*)rp, (__gm__ const ColIndT*)ci, (__gm__ const SpsvComplex64*)val,       \
        (__gm__ const SpsvComplex64*)vx, (__gm__ SpsvComplex64*)vy, yw, lp, lr, dp, vc, a, 0, e2)

#define SPSV_DISPATCH_SOLVE(RowPtrT, ColIndT, PermT, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1, e2, nt, fwd,    \
                            nonUnit)                                                                                   \
    do {                                                                                                               \
        if (fwd && nonUnit) {                                                                                          \
            SPSV_CALL_SOLVE(RowPtrT, ColIndT, PermT, true, true, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1, e2, \
                            nt);                                                                                       \
        } else if (fwd) {                                                                                              \
            SPSV_CALL_SOLVE(RowPtrT, ColIndT, PermT, true, false, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1,    \
                            e2, nt);                                                                                   \
        } else if (nonUnit) {                                                                                          \
            SPSV_CALL_SOLVE(RowPtrT, ColIndT, PermT, false, true, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1,    \
                            e2, nt);                                                                                   \
        } else {                                                                                                       \
            SPSV_CALL_SOLVE(RowPtrT, ColIndT, PermT, false, false, Func, rp, ci, val, vx, vy, lp, lr, dp, vc, a, e1,   \
                            e2, nt);                                                                                   \
        }                                                                                                              \
    } while (0)

// Single-core analysis path: one block runs the whole analysis (format
// conversion, level computation, scatter, diag/validCount, finalize) using
// block-level asc_syncthreads. The multi-core path is split into three
// separate host-side kernel launches (serial / parallel / final) below.
extern "C" __global__ __aicore__ void spsv_analysis_kernel(GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values,
                                                           GM_ADDR workspace, const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // Dispatch on (indexType, colIndType, permType):
    //   I32 ptr + I32 col + permType=0: PermT int32.
    //   I32 ptr + I32 col + permType=1: PermT int64 (SPSV_FORCE_PERMT_64=1).
    //   I64 ptr + I32 col + permType=0: PermT int32.
    //   I64 ptr + I32 col + permType=1: PermT int64 (nnz > INT32_MAX).
    //   I64 ptr + I64 col + permType=0: PermT int32.
    //   I64 ptr + I64 col + permType=1: PermT int64.
    if (tiling.indexType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int32_t, int32_t, int32_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int32_t, int32_t, int64_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        }
    } else if (tiling.colIndType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int64_t, int32_t, int32_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int64_t, int32_t, int64_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        }
    } else {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int64_t, int64_t, int32_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int64_t, int64_t, int64_t, SpsvAnalysisSimtCompute, rowPtr, colInd, values, workspace,
                               tiling);
        }
    }
}

// Multi-core analysis, phase 1 (serial): single-block launch. Performs format
// conversion, sequential level computation, histogram and prefix-sum. Stream
// ordering relative to the next launch provides cross-kernel GM visibility,
// replacing the in-kernel SyncAll the old single-launch design relied on.
extern "C" __global__ __aicore__ void spsv_analysis_serial_kernel(GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values,
                                                                  GM_ADDR workspace, const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (tiling.indexType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int32_t, int32_t, int32_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int32_t, int32_t, int64_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        }
    } else if (tiling.colIndType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int64_t, int32_t, int32_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int64_t, int32_t, int64_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        }
    } else {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS(int64_t, int64_t, int32_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        } else {
            SPSV_CALL_ANALYSIS(int64_t, int64_t, int64_t, SpsvAnalysisSerialPhase, rowPtr, colInd, values, workspace,
                               tiling);
        }
    }
}

// Multi-core analysis, phase 2 (parallel): launched with numBlocks blocks.
// Scatter (levelRow fill), diagonal-index and validCount computation. Each
// block works on a disjoint row partition with no cross-block data dependency,
// so no barrier is needed within this kernel.
extern "C" __global__ __aicore__ void spsv_analysis_parallel_kernel(GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR workspace,
                                                                    const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (tiling.indexType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS_PAR(int32_t, int32_t, int32_t, rowPtr, colInd, workspace, tiling);
        } else {
            SPSV_CALL_ANALYSIS_PAR(int32_t, int32_t, int64_t, rowPtr, colInd, workspace, tiling);
        }
    } else if (tiling.colIndType == 0) {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS_PAR(int64_t, int32_t, int32_t, rowPtr, colInd, workspace, tiling);
        } else {
            SPSV_CALL_ANALYSIS_PAR(int64_t, int32_t, int64_t, rowPtr, colInd, workspace, tiling);
        }
    } else {
        if (tiling.permType == 0) {
            SPSV_CALL_ANALYSIS_PAR(int64_t, int64_t, int32_t, rowPtr, colInd, workspace, tiling);
        } else {
            SPSV_CALL_ANALYSIS_PAR(int64_t, int64_t, int64_t, rowPtr, colInd, workspace, tiling);
        }
    }
    if (tiling.transposePlanUnits != 0) {
        // Base-one CSR already has a zero-based source copy after phase 1.
        if (tiling.csrRowPtrOffset >= 0) {
            rowPtr = workspace + tiling.csrRowPtrOffset;
            colInd = workspace + tiling.csrColIndOffset;
        }
        asc_vf_call<SpsvAnalyzeTransposeRows>(dim3{tiling.nthreads, 1, 1},
            (__gm__ const int32_t*)rowPtr, (__gm__ const int32_t*)colInd,
            (__gm__ const int32_t*)(workspace + tiling.transRowPtrOffset),
            (__gm__ SpsvTransposePlan*)(workspace + SpsvTransposePlanOffset(tiling.transposePlanUnits)),
            static_cast<int32_t>(tiling.m), tiling.nnz, tiling.fillMode != 0);
    }
}

// Multi-core analysis, phase 3 (final): single-block launch. Restores the
// levelPtr prefix-sum (right-shift) and writes numLevels.
extern "C" __global__ __aicore__ void spsv_analysis_final_kernel(GM_ADDR workspace, const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    asc_vf_call<SpsvAnalysisFinalPhase>(dim3{tiling.nthreads, 1, 1}, (__gm__ uint8_t*)workspace,
        tiling.levelPtrOffset, SpsvTransposePlanOffset(tiling.transposePlanUnits), tiling.transRowPtrOffset,
        static_cast<int32_t>(tiling.m), tiling.nnz, tiling.fillMode != 0);
}

#endif // OP_KERNEL_ANALYSIS_SPSV_ANALYSIS_ENTRY_H_
