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
 * \file axpyi_kernel.cpp
 * \brief aclsparseAxpyi SIMT kernel（arch35）：y[idx[i]] += alpha * x[i]。
 *
 * 256-thread SIMT blocks iterate over entries with a grid-stride loop. Every
 * entry is a single read-modify-write on y; indices are distinct by contract,
 * so no atomics are needed. Loads bypass the per-core data cache (asc_ldcg)
 * and the FP32 -> 2-byte stores use bit-level round-to-nearest-even helpers.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"

#define AXPYI_DEVICE_TU 1
#include "axpyi_tiling_data.h"
#include "axpyi_kernel.h"

namespace {

// ---------------------------------------------------------------------------
// SIMT helpers: coherent loads and bit-exact FP32 <-> half/bf16 conversions.
// ---------------------------------------------------------------------------

__simt_callee__ inline uint16_t LoadU16(const __gm__ uint16_t *p)
{
    return asc_ldcg(const_cast<__gm__ uint16_t *>(p));
}

__simt_callee__ inline float ReadValue(__gm__ float *p)
{
    return asc_ldcg(p);
}

// Indices use the same cache-global load as values and destinations so data
// written by a previous kernel or the copy engine is always visible.
template <typename IDX>
__simt_callee__ inline IDX ReadIndex(__gm__ IDX *p)
{
    return asc_ldcg(p);
}

// Exact half conversion including subnormals and ties-to-even.
__simt_callee__ inline float ReadValue(__gm__ half *p)
{
    uint32_t bits = LoadU16(reinterpret_cast<__gm__ uint16_t *>(p));
    uint32_t mag = bits & 0x7fffu;
    if (mag < 1024u) {
        return static_cast<float>(mag) * ((bits & 0x8000u) ? -0x1p-24f : 0x1p-24f);
    }
    uint32_t v = ((bits & 0x8000u) << 16) | ((mag << 13) +
                 ((mag >= 0x7c00u) ? 0x70000000u : 0x38000000u));
    return *reinterpret_cast<float *>(&v);
}

__simt_callee__ inline float ReadValue(__gm__ bfloat16_t *p)
{
    uint32_t v = static_cast<uint32_t>(LoadU16(reinterpret_cast<__gm__ uint16_t *>(p))) << 16;
    return *reinterpret_cast<float *>(&v);
}

__simt_callee__ inline void WriteValue(__gm__ float *p, float x)
{
    *p = x;
}

// FP32 -> half with round-to-nearest-even (bit-level, no out-of-line cast).
__simt_callee__ inline void WriteValue(__gm__ half *p, float x)
{
    uint32_t bits = *reinterpret_cast<uint32_t *>(&x);
    uint32_t mag = bits & 0x7fffffffu;
    uint32_t v;
    if (mag < 0x38800000u) {
        // fp32 spacing above 0.5 equals the half subnormal unit.
        float shifted = *reinterpret_cast<float *>(&mag) + 0.5f;
        v = *reinterpret_cast<uint32_t *>(&shifted) - 0x3f000000u;
    } else if (mag >= 0x477ff000u) {
        v = mag > 0x7f800000u ? 0x7e00u : 0x7c00u;
    } else {
        v = (mag - 0x38000000u + 0xfffu + ((mag >> 13) & 1u)) >> 13;
    }
    *reinterpret_cast<__gm__ uint16_t *>(p) = ((bits >> 16) & 0x8000u) | v;
}

__simt_callee__ inline uint16_t SBF16Bits(float v)
{
    uint32_t f = *reinterpret_cast<uint32_t *>(&v);
    if ((f & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN must stay a non-zero NaN: the rounding bias would otherwise carry
        // a payload near 0x7FFFFFFF into 0x8000 (-0.0) or 0x0000 (+0.0).
        return static_cast<uint16_t>((f >> 16) | 0x0040u);
    }
    const uint32_t lsb = (f >> 16) & 1u;
    return static_cast<uint16_t>((f + 0x7FFFu + lsb) >> 16);
}

__simt_callee__ inline void WriteValue(__gm__ bfloat16_t *p, float v)
{
    *reinterpret_cast<__gm__ uint16_t *>(p) = SBF16Bits(v);
}

// ---------------------------------------------------------------------------
// SIMT kernel body and dispatch.
// ---------------------------------------------------------------------------

template <typename X, typename Y, typename IDX>
__simt_vf__ __aicore__ __launch_bounds__(kAxpyiThreadsPerBlock) inline void AxpyiSimt(
    uint64_t nnz, __gm__ X *xval, __gm__ IDX *xind, __gm__ Y *y, float alpha, uint32_t idxBase)
{
    // 64-bit start, stride and loop counter: with nnz up to UINT32_MAX a
    // 32-bit counter could wrap and revisit entries (or never reach UINT32_MAX).
    const uint64_t stride = AxpyiGridStride(gridDim.x, blockDim.x);
    const uint64_t start = AxpyiThreadStart(blockIdx.x, blockDim.x, threadIdx.x);
    for (uint64_t i = start; i < nnz; i += stride) {
        const int64_t off = static_cast<int64_t>(ReadIndex(&xind[i])) - static_cast<int64_t>(idxBase);
        WriteValue(&y[off], ReadValue(&y[off]) + alpha * ReadValue(&xval[i]));
    }
}

template <typename X, typename Y, typename IDX>
__aicore__ inline void AxpyiSimtProc(GM_ADDR xval, GM_ADDR xind, GM_ADDR y, uint64_t nnz,
                                     float alpha, uint32_t idxBase)
{
    asc_vf_call<AxpyiSimt<X, Y, IDX>>(dim3{kAxpyiThreadsPerBlock}, nnz, (__gm__ X *)xval,
                                      (__gm__ IDX *)xind, (__gm__ Y *)y, alpha, idxBase);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename IDX>
__aicore__ inline void DispatchByType(GM_ADDR xval, GM_ADDR xind, GM_ADDR y,
                                      const AxpyiTilingData &tiling)
{
    const uint64_t nnz = tiling.nnz;
    const uint32_t idxBase = static_cast<uint32_t>(tiling.idxBase);
    if (tiling.yValType == AXPYI_VAL_FP32) {
        if (tiling.xValType == AXPYI_VAL_FP16) {
            AxpyiSimtProc<half, float, IDX>(xval, xind, y, nnz, tiling.alpha, idxBase);
        } else if (tiling.xValType == AXPYI_VAL_BF16) {
            AxpyiSimtProc<bfloat16_t, float, IDX>(xval, xind, y, nnz, tiling.alpha, idxBase);
        } else {
            AxpyiSimtProc<float, float, IDX>(xval, xind, y, nnz, tiling.alpha, idxBase);
        }
    } else if (tiling.xValType == AXPYI_VAL_FP16) {
        AxpyiSimtProc<half, half, IDX>(xval, xind, y, nnz, tiling.alpha, idxBase);
    } else {
        AxpyiSimtProc<bfloat16_t, bfloat16_t, IDX>(xval, xind, y, nnz, tiling.alpha, idxBase);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void axpyi_kernel(GM_ADDR xval, GM_ADDR xind, GM_ADDR y,
                                                   AxpyiTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.nnz == 0) {
        return;
    }
    if (tiling.idxIs64 != 0) {
        DispatchByType<int64_t>(xval, xind, y, tiling);
    } else {
        DispatchByType<int32_t>(xval, xind, y, tiling);
    }
}

void axpyi_kernel_do(GM_ADDR xval, GM_ADDR xind, GM_ADDR y, const AxpyiTilingData &tiling,
                     void *stream)
{
    axpyi_kernel<<<tiling.numBlocks, nullptr, stream>>>(xval, xind, y, tiling);
}
