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
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "scatter_reduce_kernel.h"
#include "../../spsv/arch35/op_kernel/math/spsv_binary64.h"

namespace {

template <typename T>
struct FloatingSum {
    using Storage = T;
    using Accumulator = float;

    __simt_callee__ static void Add(Accumulator& sum, T value)
    {
        sum += static_cast<float>(value);
    }

    __simt_callee__ static T Finish(Accumulator sum, uint32_t denominator)
    {
        return static_cast<T>(sum / static_cast<float>(denominator));
    }
};

struct Binary64Sum {
    using Storage = uint64_t;
    using Accumulator = uint64_t;

    __simt_callee__ static void Add(Accumulator& sum, Storage value)
    {
        sum = spsv_soft::Add(sum, value);
    }

    __simt_callee__ static Storage Finish(Accumulator sum, uint32_t denominator)
    {
        if (denominator == 1) {
            return sum;
        }
        const uint32_t exponent = 31U - __clz(static_cast<int32_t>(denominator));
        const auto significand = static_cast<uint64_t>(denominator) << (52U - exponent);
        const auto divisor = (static_cast<uint64_t>(exponent + 1023U) << 52U) |
                             (significand & spsv_soft::Fraction);
        return spsv_soft::Div(sum, divisor);
    }
};

struct BoolSum {
    using Storage = uint8_t;
    using Accumulator = uint8_t;

    __simt_callee__ static void Add(Accumulator& sum, Storage value)
    {
        sum = static_cast<uint8_t>(sum != 0 || value != 0);
    }

    __simt_callee__ static Storage Finish(Accumulator sum, uint32_t)
    {
        return sum;
    }
};

template <typename Component>
struct ComplexPair {
    Component real;
    Component imag;
};

template <typename T>
__simt_callee__ inline T LoadValue(__gm__ const T* data, uint64_t offset)
{
    return data[offset];
}

template <typename T>
__simt_callee__ inline ComplexPair<T> LoadValue(__gm__ const ComplexPair<T>* data, uint64_t offset)
{
    return {data[offset].real, data[offset].imag};
}

template <typename T>
__simt_callee__ inline void StoreValue(__gm__ T* data, uint64_t offset, T value)
{
    data[offset] = value;
}

template <typename T>
__simt_callee__ inline void StoreValue(__gm__ ComplexPair<T>* data, uint64_t offset, ComplexPair<T> value)
{
    data[offset].real = value.real;
    data[offset].imag = value.imag;
}

template <typename Math>
struct ComplexSum {
    using Storage = ComplexPair<typename Math::Storage>;
    using Accumulator = ComplexPair<typename Math::Accumulator>;

    __simt_callee__ static void Add(Accumulator& sum, Storage value)
    {
        Math::Add(sum.real, value.real);
        Math::Add(sum.imag, value.imag);
    }

    __simt_callee__ static Storage Finish(Accumulator sum, uint32_t denominator)
    {
        return {Math::Finish(sum.real, denominator), Math::Finish(sum.imag, denominator)};
    }
};

template <typename T>
struct IntegerSum {
    using Storage = T;
    using Accumulator = uint64_t;

    __simt_callee__ static void Add(Accumulator& sum, T value)
    {
        sum += static_cast<uint64_t>(value);
    }

    __simt_callee__ static T Finish(Accumulator sum, uint32_t denominator)
    {
        const auto narrowed = static_cast<int64_t>(static_cast<T>(sum));
        // PyTorch accumulates both the sum and the hit count in the result dtype.
        const auto wrappedCount = static_cast<int64_t>(static_cast<T>(denominator));
        const auto divisor = wrappedCount == 0 ? 1 : wrappedCount;
        const auto quotient = narrowed / divisor;
        const auto remainder = narrowed % divisor;
        return static_cast<T>(quotient - (remainder != 0 && ((remainder < 0) != (divisor < 0))));
    }
};

struct OutputPosition {
    uint64_t selfOffset = 0;
    uint64_t outOffset = 0;
    uint64_t indexOffset = 0;
    uint64_t srcOffset = 0;
    uint64_t group = 0;
    bool inIndexRegion = false;
};

__simt_callee__ inline OutputPosition LocateOutput(uint64_t remaining, const ScatterReduceTiling& tiling)
{
    OutputPosition point{};
    point.inIndexRegion = tiling.indexElements != 0;
    for (uint32_t n = tiling.rank; n > 0; --n) {
        const uint32_t d = n - 1;
        const auto& axis = tiling.axes[d];
        const uint64_t position = remaining % axis.selfSize;
        remaining /= axis.selfSize;
        point.selfOffset += position * axis.selfStride;
        point.outOffset += position * axis.outStride;
        if (d == tiling.dim) {
            point.group = position;
        } else {
            point.inIndexRegion = point.inIndexRegion && position < axis.indexSize;
            point.indexOffset += position * axis.indexStride;
            point.srcOffset += position * axis.srcStride;
        }
    }
    return point;
}

template <typename Math>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void ReduceByOutput(
    __gm__ const typename Math::Storage* self, __gm__ const int64_t* index,
    __gm__ const typename Math::Storage* src, __gm__ typename Math::Storage* output,
    const ScatterReduceTiling tiling)
{
    const uint64_t globalThread = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t threadCount = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto& reduction = tiling.axes[tiling.dim];
    for (uint64_t q = globalThread; q < tiling.selfElements; q += threadCount) {
        const auto point = LocateOutput(q, tiling);
        const auto original = LoadValue(self, point.selfOffset);
        if (!point.inIndexRegion) {
            StoreValue(output, point.outOffset, original);
            continue;
        }
        typename Math::Accumulator sum{};
        if (tiling.includeSelf) {
            Math::Add(sum, original);
        }
        uint32_t count = 0;
        for (uint64_t row = 0; row < reduction.indexSize; ++row) {
            const auto target = static_cast<uint64_t>(index[point.indexOffset + row * reduction.indexStride]);
            if (target >= reduction.selfSize) {
                __trap();
                return;
            }
            if (target == point.group) {
                Math::Add(sum, LoadValue(src, point.srcOffset + row * reduction.srcStride));
                ++count;
            }
        }
        StoreValue(output, point.outOffset, count == 0 ? original :
            Math::Finish(sum, tiling.mean ? count + static_cast<uint32_t>(tiling.includeSelf) : 1));
    }
}

template <typename Math>
__aicore__ inline void Dispatch(GM_ADDR self, GM_ADDR index, GM_ADDR src, GM_ADDR output,
                                const ScatterReduceTiling& tiling)
{
    using T = typename Math::Storage;
    asc_vf_call<ReduceByOutput<Math>>(dim3{kScatterReduceThreads}, (__gm__ const T*)self,
        (__gm__ const int64_t*)index, (__gm__ const T*)src, (__gm__ T*)output, tiling);
}

__simt_callee__ inline void FlushPair(__gm__ float* sums, __gm__ uint32_t* counts,
                                     uint64_t dst, float sum, uint32_t count)
{
    (void)asc_atomic_add(sums + dst, sum);
    (void)asc_atomic_add(counts + dst, count);
}

__simt_callee__ inline uint32_t DivideByInnerSize(uint32_t value, uint32_t inner, uint32_t reciprocal)
{
    if (inner == 1) {
        return value;
    }
    const uint32_t quotient = static_cast<uint32_t>((static_cast<uint64_t>(value) * reciprocal) >> 32U);
    return quotient + (value - quotient * inner >= inner);
}

struct MatrixAccumulation {
    ScatterReduceAxis rows;
    ScatterReduceAxis columns;
    uint32_t elements;
    uint32_t reciprocal;
};

template <typename T, bool ColumnReduction, bool Coalesce>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void AccumulateMatrix(
    __gm__ const int64_t* index, __gm__ const T* src, __gm__ float* sums,
    __gm__ uint32_t* counts, const MatrixAccumulation tiling)
{
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const auto& outer = tiling.rows;
    const auto& inner = tiling.columns;
    const auto indexInner = static_cast<uint32_t>(inner.indexSize);
    const uint64_t groups = ColumnReduction ? outer.selfSize : inner.selfSize;
    uint64_t last = 0;
    uint32_t count = 0;
    float sum = 0.0f;
    for (uint64_t linear = first; linear < tiling.elements; linear += stride) {
        const auto p = static_cast<uint32_t>(linear);
        const uint32_t row = DivideByInnerSize(p, indexInner, tiling.reciprocal);
        const uint32_t col = p - row * indexInner;
        const uint64_t group = static_cast<uint64_t>(index[row * outer.indexStride + col * inner.indexStride]);
        if (group >= groups) {
            __trap();
            return;
        }
        const uint64_t dst = ColumnReduction ? group * inner.selfSize + col : row * inner.selfSize + group;
        const float value = static_cast<float>(src[row * outer.srcStride + col * inner.srcStride]);
        if constexpr (Coalesce) {
            if (count != 0 && last != dst) {
                FlushPair(sums, counts, last, sum, count);
                count = 0;
                sum = 0.0f;
            }
            last = dst;
            sum += value;
            ++count;
        } else {
            FlushPair(sums, counts, dst, value, 1U);
        }
    }
    if constexpr (Coalesce) {
        if (count != 0) {
            FlushPair(sums, counts, last, sum, count);
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void AccumulateByIndex(
    __gm__ const int64_t* index, __gm__ const T* src, __gm__ float* sums,
    __gm__ uint32_t* counts, const ScatterReduceTiling tiling)
{
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto& reduction = tiling.axes[tiling.dim];
    for (uint64_t p = first; p < tiling.indexElements; p += stride) {
        uint64_t remaining = p;
        uint64_t indexOffset = 0;
        uint64_t srcOffset = 0;
        uint64_t dst = 0;
        uint64_t groupStride = 1;
        uint64_t dstStride = 1;
        for (uint32_t n = tiling.rank; n > 0; --n) {
            const uint32_t d = n - 1;
            const auto& axis = tiling.axes[d];
            const uint64_t position = remaining % axis.indexSize;
            remaining /= axis.indexSize;
            indexOffset += position * axis.indexStride;
            srcOffset += position * axis.srcStride;
            if (d == tiling.dim) {
                groupStride = dstStride;
            } else {
                dst += position * dstStride;
            }
            dstStride *= axis.selfSize;
        }
        const uint64_t group = static_cast<uint64_t>(index[indexOffset]);
        if (group >= reduction.selfSize) {
            __trap();
            return;
        }
        dst += group * groupStride;
        FlushPair(sums, counts, dst, static_cast<float>(src[srcOffset]), 1U);
    }
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void WriteReducedOutput(
    __gm__ const T* self, __gm__ const float* sums, __gm__ const uint32_t* counts,
    __gm__ T* output, const ScatterReduceTiling tiling)
{
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t q = first; q < tiling.selfElements; q += stride) {
        uint64_t remaining = q;
        uint64_t selfOffset = 0;
        uint64_t outOffset = 0;
        if (tiling.rank == 2 && tiling.selfElements <= UINT32_MAX) {
            const auto& outer = tiling.axes[0];
            const auto& inner = tiling.axes[1];
            const auto linear = static_cast<uint32_t>(q);
            const auto innerSize = static_cast<uint32_t>(inner.selfSize);
            const auto row = DivideByInnerSize(linear, innerSize, tiling.selfInnerReciprocal);
            const auto col = linear - row * innerSize;
            selfOffset = row * outer.selfStride + col * inner.selfStride;
            outOffset = row * outer.outStride + col * inner.outStride;
        } else {
            for (uint32_t n = tiling.rank; n > 0; --n) {
                const auto& axis = tiling.axes[n - 1];
                const uint64_t position = remaining % axis.selfSize;
                remaining /= axis.selfSize;
                selfOffset += position * axis.selfStride;
                outOffset += position * axis.outStride;
            }
        }
        const uint32_t count = counts[q];
        if (count == 0) {
            output[outOffset] = self[selfOffset];
            continue;
        }
        const float initial = tiling.includeSelf ? static_cast<float>(self[selfOffset]) : 0.0f;
        const float sum = sums[q] + initial;
        const uint32_t divisor = tiling.mean ? count + static_cast<uint32_t>(tiling.includeSelf) : 1;
        output[outOffset] = FloatingSum<T>::Finish(sum, divisor);
    }
}

template <typename T>
__aicore__ inline void Accumulate(GM_ADDR index, GM_ADDR src, GM_ADDR workspace, const ScatterReduceTiling& tiling)
{
    auto sums = (__gm__ float*)workspace;
    auto counts = (__gm__ uint32_t*)(sums + tiling.selfElements);
    const dim3 threads{kScatterReduceThreads};
    const auto* indices = (__gm__ const int64_t*)index;
    const auto* values = (__gm__ const T*)src;
    if (tiling.rank == 2 && tiling.indexElements <= UINT32_MAX) {
        const MatrixAccumulation matrix{tiling.axes[0], tiling.axes[1], static_cast<uint32_t>(tiling.indexElements),
                                        tiling.indexInnerReciprocal};
        if (tiling.dim == 0 && (tiling.blocks * kScatterReduceThreads) % tiling.axes[1].indexSize == 0) {
            // A lane visits the same column on each iteration and can merge repeated destinations.
            asc_vf_call<AccumulateMatrix<T, true, true>>(threads, indices, values, sums, counts, matrix);
        } else if (tiling.dim == 0) {
            asc_vf_call<AccumulateMatrix<T, true, false>>(threads, indices, values, sums, counts, matrix);
        } else {
            asc_vf_call<AccumulateMatrix<T, false, false>>(threads, indices, values, sums, counts, matrix);
        }
    } else {
        asc_vf_call<AccumulateByIndex<T>>(threads, indices, values, sums, counts, tiling);
    }
}

template <typename T>
__aicore__ inline void WriteOutput(GM_ADDR self, GM_ADDR output, GM_ADDR workspace, const ScatterReduceTiling& tiling)
{
    auto sums = (__gm__ const float*)workspace;
    auto counts = (__gm__ const uint32_t*)(sums + tiling.selfElements);
    asc_vf_call<WriteReducedOutput<T>>(dim3{kScatterReduceThreads}, (__gm__ const T*)self, sums,
        counts, (__gm__ T*)output, tiling);
}

template <typename T, uint32_t Tile>
__simt_callee__ inline bool AccumulateLocalGroups(uint64_t base, const ScatterReduceAxis& parallel,
    const ScatterReduceAxis& reduced, __gm__ const int64_t* index, __gm__ const T* src,
    __ubuf__ float* sums, __ubuf__ uint32_t* counts)
{
    for (uint64_t point = threadIdx.x; point < reduced.indexSize * Tile; point += blockDim.x) {
        const uint64_t outer = base + point % Tile;
        if (Tile > 1 && outer >= parallel.indexSize) {
            continue;
        }
        const uint64_t inner = point / Tile;
        const auto group = static_cast<uint64_t>(index[outer * parallel.indexStride + inner * reduced.indexStride]);
        if (group >= reduced.selfSize) {
            __trap();
            return false;
        }
        const uint64_t target = group * Tile + point % Tile;
        const float value = static_cast<float>(src[outer * parallel.srcStride + inner * reduced.srcStride]);
        (void)asc_atomic_add(sums + target, value);
        (void)asc_atomic_add(counts + target, 1U);
    }
    return true;
}

template <typename T, uint32_t NonReducedAxis, uint32_t Tile>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void ReduceIndependentGroups(
    __gm__ const T* self, __gm__ const int64_t* index, __gm__ const T* src, __gm__ T* output,
    __ubuf__ float* sums, __ubuf__ uint32_t* counts, const ScatterReduceTiling tiling)
{
    const auto& parallel = tiling.axes[NonReducedAxis];
    const auto& reduced = tiling.axes[1U - NonReducedAxis];
    const uint64_t workspaceElements = reduced.selfSize * Tile;
    for (uint64_t base = blockIdx.x * Tile; base < parallel.selfSize; base += gridDim.x * Tile) {
        for (uint64_t slot = threadIdx.x; slot < workspaceElements; slot += blockDim.x) {
            sums[slot] = 0.0f;
            counts[slot] = 0;
        }
        asc_syncthreads();
        if (base < parallel.indexSize && !AccumulateLocalGroups<T, Tile>(base, parallel, reduced, index, src, sums, counts)) {
            return;
        }
        asc_syncthreads();
        for (uint64_t slot = threadIdx.x; slot < workspaceElements; slot += blockDim.x) {
            const uint64_t outer = base + slot % Tile;
            if (Tile > 1 && outer >= parallel.selfSize) {
                continue;
            }
            const uint64_t group = slot / Tile;
            const auto original = self[outer * parallel.selfStride + group * reduced.selfStride];
            const auto outOffset = outer * parallel.outStride + group * reduced.outStride;
            const uint32_t count = counts[slot];
            if (count == 0) {
                output[outOffset] = original;
            } else {
                const float initial = tiling.includeSelf ? static_cast<float>(original) : 0.0f;
                const uint32_t divisor = tiling.mean ? count + static_cast<uint32_t>(tiling.includeSelf) : 1;
                output[outOffset] = FloatingSum<T>::Finish(sums[slot] + initial, divisor);
            }
        }
        asc_syncthreads();
    }
}

template <typename T>
__aicore__ inline void DispatchLocalReduction(GM_ADDR self, GM_ADDR index, GM_ADDR src, GM_ADDR output,
                                             __ubuf__ float* sums, __ubuf__ uint32_t* counts,
                                             const ScatterReduceTiling& tiling)
{
    if (tiling.dim == 1) {
        asc_vf_call<ReduceIndependentGroups<T, 0, 1>>(dim3{kScatterReduceThreads}, (__gm__ const T*)self,
            (__gm__ const int64_t*)index, (__gm__ const T*)src, (__gm__ T*)output, sums, counts, tiling);
    } else {
        asc_vf_call<ReduceIndependentGroups<T, 1, kScatterColumnTile>>(dim3{kScatterReduceThreads},
            (__gm__ const T*)self, (__gm__ const int64_t*)index, (__gm__ const T*)src, (__gm__ T*)output,
            sums, counts, tiling);
    }
}

template <typename T>
__simt_callee__ inline bool AccumulateLocalGradients(uint64_t outer, const ScatterReduceAxis& parallel,
    const ScatterReduceAxis& reduced, __gm__ const int64_t* index, __gm__ T* gradSelf, __gm__ T* gradSrc,
    __ubuf__ uint32_t* counts, __ubuf__ const T* scaled, bool mean)
{
    for (uint64_t inner = threadIdx.x; inner < reduced.indexSize; inner += blockDim.x) {
        const auto group = static_cast<uint64_t>(index[outer * parallel.indexStride + inner * reduced.indexStride]);
        if (group >= reduced.selfSize) {
            __trap();
            return false;
        }
        if (mean) {
            (void)asc_atomic_add(counts + group, 1U);
        } else {
            if (gradSelf != nullptr) {
                (void)asc_atomic_exch(counts + group, 1U);
            }
            if (gradSrc != nullptr) {
                gradSrc[outer * parallel.srcStride + inner * reduced.srcStride] = scaled[group];
            }
        }
    }
    return true;
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterGatherThreads) inline void ReduceLocalGradients(
    __gm__ const T* grad, __gm__ const int64_t* index, __gm__ T* gradSelf, __gm__ T* gradSrc,
    __ubuf__ uint32_t* counts, __ubuf__ T* scaled, const ScatterReduceTiling tiling)
{
    const auto& parallel = tiling.axes[1U - tiling.dim];
    const auto& reduced = tiling.axes[tiling.dim];
    for (uint64_t outer = blockIdx.x; outer < parallel.selfSize; outer += gridDim.x) {
        for (uint64_t group = threadIdx.x; group < reduced.selfSize; group += blockDim.x) {
            counts[group] = 0;
            if (!tiling.mean && gradSrc != nullptr) {
                scaled[group] = grad[outer * parallel.selfStride + group * reduced.selfStride];
            }
        }
        asc_syncthreads();
        if (outer < parallel.indexSize &&
            !AccumulateLocalGradients(outer, parallel, reduced, index, gradSelf, gradSrc, counts, scaled, tiling.mean)) {
            return;
        }
        asc_syncthreads();
        for (uint64_t group = threadIdx.x; group < reduced.selfSize; group += blockDim.x) {
            const uint32_t count = counts[group];
            const T value = grad[outer * parallel.selfStride + group * reduced.selfStride];
            T result = value;
            if (tiling.mean && count != 0) {
                const auto divisor = static_cast<T>(static_cast<float>(count + uint32_t(tiling.includeSelf)));
                result = static_cast<T>(static_cast<float>(value) / static_cast<float>(divisor));
            }
            if (tiling.mean && gradSrc != nullptr) {
                scaled[group] = result;
            }
            if (gradSelf != nullptr) {
                gradSelf[outer * parallel.outStride + group * reduced.outStride] =
                    !tiling.includeSelf && count != 0 ? static_cast<T>(0) : result;
            }
        }
        asc_syncthreads();
        if (tiling.mean && gradSrc != nullptr && outer < parallel.indexSize) {
            for (uint64_t inner = threadIdx.x; inner < reduced.indexSize; inner += blockDim.x) {
                const auto group = static_cast<uint64_t>(index[outer * parallel.indexStride + inner * reduced.indexStride]);
                gradSrc[outer * parallel.srcStride + inner * reduced.srcStride] = scaled[group];
            }
        }
        asc_syncthreads();
    }
}

enum class MatrixUpdate { Mark, Clear, Add };

template <MatrixUpdate Update>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void UpdateMatrixDestinations(
    __gm__ const int64_t* index, __gm__ const float* src, GM_ADDR data, const ScatterReduceTiling tiling)
{
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t pitch = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const auto inner = static_cast<uint32_t>(cols.indexSize);
    for (uint64_t i = first; i < tiling.indexElements; i += pitch) {
        const uint32_t row = DivideByInnerSize(static_cast<uint32_t>(i), inner, tiling.indexInnerReciprocal);
        const uint32_t col = static_cast<uint32_t>(i) - row * inner;
        const auto group = static_cast<uint64_t>(index[row * rows.indexStride + col * cols.indexStride]);
        if (group >= tiling.axes[tiling.dim].selfSize) {
            __trap();
            return;
        }
        const uint64_t targetRow = tiling.dim == 0 ? group : row;
        const uint64_t targetCol = tiling.dim == 0 ? col : group;
        if constexpr (Update == MatrixUpdate::Mark) {
            (void)asc_atomic_exch((__gm__ uint32_t*)data + targetRow * cols.selfSize + targetCol, 1U);
        } else {
            const uint64_t dst = targetRow * rows.outStride + targetCol * cols.outStride;
            if constexpr (Update == MatrixUpdate::Add) {
                (void)asc_atomic_add((__gm__ float*)data + dst, src[row * rows.srcStride + col * cols.srcStride]);
            } else {
                (void)asc_atomic_exch((__gm__ uint32_t*)data + dst, 0U);
            }
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterGatherThreads) inline void GatherMatrixColumns(
    __gm__ const T* input, __gm__ const int64_t* index, __gm__ T* output, const ScatterReduceTiling tiling)
{
    constexpr uint32_t unroll = 4;
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t pitch = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const auto inner = static_cast<uint32_t>(cols.indexSize);
    const bool constantColumn = pitch % inner == 0;
    const auto firstRow = DivideByInnerSize(static_cast<uint32_t>(first), inner, tiling.indexInnerReciprocal);
    const uint32_t fixedColumn = static_cast<uint32_t>(first) - firstRow * inner;
    const uint64_t rowJump = pitch / inner;
    for (uint64_t base = first, firstRowOfTile = firstRow; base < tiling.indexElements;
         base += pitch * unroll, firstRowOfTile += rowJump * unroll) {
#pragma unroll
        for (uint32_t u = 0; u < unroll; ++u) {
            const uint64_t pos = base + u * pitch;
            if (pos >= tiling.indexElements) {
                continue;
            }
            const uint64_t row = constantColumn ? firstRowOfTile + u * rowJump :
                DivideByInnerSize(static_cast<uint32_t>(pos), inner, tiling.indexInnerReciprocal);
            const uint64_t col = constantColumn ? fixedColumn : pos - row * inner;
            const auto group = static_cast<uint64_t>(index[row * rows.indexStride + col * cols.indexStride]);
            if (group >= tiling.axes[tiling.dim].selfSize) {
                __trap();
                return;
            }
            const bool columns = tiling.dim == 0;
            const uint64_t srcOffset = columns ? group * rows.selfStride + col * cols.selfStride :
                row * rows.selfStride + group * cols.selfStride;
            output[row * rows.srcStride + col * cols.srcStride] = input[srcOffset];
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void GatherSmallMatrix(
    __gm__ const T* input, __gm__ const int64_t* index, __gm__ T* output, const ScatterReduceTiling tiling)
{
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x * blockDim.x;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const auto inner = static_cast<uint32_t>(cols.indexSize);
    const bool columns = tiling.dim == 0;
    const uint64_t groups = tiling.axes[tiling.dim].selfSize;
    for (uint32_t i = first; i < tiling.indexElements; i += pitch) {
        const uint32_t row = DivideByInnerSize(i, inner, tiling.indexInnerReciprocal);
        const uint32_t col = i - row * inner;
        const auto group = static_cast<uint64_t>(index[row * rows.indexStride + col * cols.indexStride]);
        if (group >= groups) {
            __trap();
            return;
        }
        const uint64_t source = columns ? group * rows.selfStride + col * cols.selfStride :
            row * rows.selfStride + group * cols.selfStride;
        output[row * rows.srcStride + col * cols.srcStride] = input[source];
    }
}

struct LinearFloatGather {
    uint32_t elements;
    uint32_t groups;
    uint32_t columns;
    uint32_t indexStride;
    uint32_t inputRowStride;
    uint32_t inputColumnStride;
};

struct MatrixCopyShape {
    uint32_t elements;
    uint32_t columns;
    uint32_t reciprocal;
    uint32_t inputRowStride;
    uint32_t inputColumnStride;
    uint32_t outputRowStride;
    uint32_t outputColumnStride;
};

template <typename T, bool Linear>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void CopyMatrix(
    __gm__ const T* input, __gm__ T* output, MatrixCopyShape shape)
{
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x * blockDim.x;
    for (uint32_t i = first; i < shape.elements; i += pitch) {
        if constexpr (Linear) {
            output[i * shape.outputColumnStride] = input[i * shape.inputColumnStride];
        } else {
            const uint32_t row = DivideByInnerSize(i, shape.columns, shape.reciprocal);
            const uint32_t col = i - row * shape.columns;
            output[row * shape.outputRowStride + col * shape.outputColumnStride] =
                input[row * shape.inputRowStride + col * shape.inputColumnStride];
        }
    }
}

template <typename T>
__aicore__ inline void DispatchMatrixCopy(GM_ADDR input, GM_ADDR output, MatrixCopyShape shape)
{
    if (shape.inputRowStride == static_cast<uint64_t>(shape.columns) * shape.inputColumnStride &&
        shape.outputRowStride == static_cast<uint64_t>(shape.columns) * shape.outputColumnStride) {
        asc_vf_call<CopyMatrix<T, true>>(dim3{kScatterReduceThreads}, (__gm__ T*)input, (__gm__ T*)output, shape);
    } else {
        asc_vf_call<CopyMatrix<T, false>>(dim3{kScatterReduceThreads}, (__gm__ T*)input, (__gm__ T*)output, shape);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kScatterGatherThreads) inline void GatherLinearFloatColumns(
    __gm__ const uint32_t* input, __gm__ const int64_t* index, __gm__ uint32_t* out, LinearFloatGather shape)
{
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x * blockDim.x;
    const uint32_t columnMask = shape.columns - 1;
    for (uint32_t i = first; i < shape.elements; i += pitch) {
        const auto group = static_cast<uint64_t>(index[i * shape.indexStride]);
        if (group >= shape.groups) {
            __trap();
            return;
        }
        out[i] = input[static_cast<uint32_t>(group) * shape.inputRowStride +
                       (i & columnMask) * shape.inputColumnStride];
    }
}

constexpr uint32_t kPackedGatherThreads = 512;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterGatherThreads) inline void GatherCachedRows(
    __gm__ const T* input, __gm__ const int64_t* index, __gm__ T* output,
    __ubuf__ T* values, const ScatterReduceTiling tiling)
{
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    for (uint64_t row = blockIdx.x; row < rows.indexSize; row += gridDim.x) {
        for (uint64_t col = threadIdx.x; col < cols.selfSize; col += blockDim.x) {
            values[col] = input[row * rows.selfStride + col * cols.selfStride];
        }
        asc_syncthreads();
        for (uint64_t col = threadIdx.x; col < cols.indexSize; col += blockDim.x) {
            const auto group = static_cast<uint64_t>(index[row * rows.indexStride + col * cols.indexStride]);
            if (group >= cols.selfSize) {
                __trap();
                return;
            }
            output[row * rows.srcStride + col * cols.srcStride] = values[group];
        }
        asc_syncthreads();
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kPackedGatherThreads) inline void GatherPackedHalfColumns(
    __gm__ const uint16_t* input, __gm__ const int64_t* index, __gm__ uint32_t* output,
    const ScatterReduceTiling tiling)
{
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x * blockDim.x;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const uint32_t inner = static_cast<uint32_t>(cols.indexSize);
    const uint32_t rowStride = static_cast<uint32_t>(rows.selfStride);
    const uint32_t pairCount = static_cast<uint32_t>(tiling.indexElements / 2);
    const bool powerOfTwo = (inner & (inner - 1)) == 0;
    const bool sameColumn = (2 * pitch) % inner == 0;
    const uint32_t firstColumn = (2 * first) % inner;
    constexpr uint32_t unroll = 2;
    for (uint32_t base = first; base < pairCount; base += unroll * pitch) {
#pragma unroll
        for (uint32_t lane = 0; lane < unroll; ++lane) {
            const uint32_t i = base + lane * pitch;
            if (i >= pairCount) {
                continue;
            }
            const uint32_t offset = 2 * i;
            uint32_t col = firstColumn;
            if (!sameColumn) {
                col = powerOfTwo ? offset & (inner - 1) :
                    offset - DivideByInnerSize(offset, inner, tiling.indexInnerReciprocal) * inner;
            }
            const auto group0 = static_cast<uint64_t>(index[offset]);
            const auto group1 = static_cast<uint64_t>(index[offset + 1]);
            if (group0 >= rows.selfSize || group1 >= rows.selfSize) {
                __trap();
                return;
            }
            const uint32_t value0 = input[static_cast<uint32_t>(group0) * rowStride + col];
            const uint32_t value1 = input[static_cast<uint32_t>(group1) * rowStride + col + 1];
            output[i] = value0 | (value1 << 16);
        }
    }
}

constexpr uint32_t kMaskTile = 2;
constexpr uint32_t kMaxLocalMaskGroups = 512;
constexpr uint32_t kMaxCachedGatherWidth = 1024;
static_assert(kScatterMaxLocalColumnHeight * kScatterColumnTile <= kScatterMaxLocalRowWidth);

__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void ZeroFromLocalMask(
    __gm__ const uint32_t* self, __gm__ const int64_t* index, __gm__ uint32_t* output,
    __ubuf__ uint32_t* touched, const ScatterReduceTiling tiling)
{
    const auto& reduction = tiling.axes[tiling.dim];
    const auto& parallel = tiling.axes[1U - tiling.dim];
    const uint32_t maskSize = static_cast<uint32_t>(reduction.selfSize) * kMaskTile;
    const uint32_t indexSize = static_cast<uint32_t>(reduction.indexSize) * kMaskTile;
    for (uint64_t start = blockIdx.x * kMaskTile; start < parallel.selfSize; start += gridDim.x * kMaskTile) {
        for (uint32_t i = threadIdx.x; i < maskSize; i += blockDim.x) {
            touched[i] = 0;
        }
        asc_syncthreads();
        for (uint32_t i = threadIdx.x; i < indexSize; i += blockDim.x) {
            const uint64_t outer = start + i % kMaskTile;
            if (outer < parallel.indexSize) {
                const auto target = static_cast<uint64_t>(
                    index[outer * parallel.indexStride + (i / kMaskTile) * reduction.indexStride]);
                if (target >= reduction.selfSize) {
                    __trap();
                    return;
                }
                (void)asc_atomic_exch(touched + target * kMaskTile + i % kMaskTile, 1U);
            }
        }
        asc_syncthreads();
        for (uint32_t i = threadIdx.x; i < maskSize; i += blockDim.x) {
            const uint64_t outer = start + i % kMaskTile;
            const uint32_t group = i / kMaskTile;
            if (outer < parallel.selfSize) {
                output[outer * parallel.outStride + group * reduction.outStride] =
                    touched[i] ? 0U : self[outer * parallel.selfStride + group * reduction.selfStride];
            }
        }
        asc_syncthreads();
    }
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kScatterReduceThreads) inline void ApplyMatrixZeroMask(
    __gm__ const T* self, __gm__ const uint32_t* touched, __gm__ T* output, const ScatterReduceTiling tiling)
{
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t pitch = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    for (uint64_t i = first; i < tiling.selfElements; i += pitch) {
        const uint64_t row = i / cols.selfSize;
        const uint64_t col = i - row * cols.selfSize;
        output[row * rows.outStride + col * cols.outStride] = touched != nullptr && touched[i] ? static_cast<T>(0) :
            self[row * rows.selfStride + col * cols.selfStride];
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kScatterFastSumThreads) inline void AddFloatColumns(
    __gm__ const int64_t* index, __gm__ const float* src, __gm__ float* output, const ScatterReduceTiling tiling)
{
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const auto inner = static_cast<uint32_t>(cols.indexSize);
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x * blockDim.x;
    const uint32_t firstRow = DivideByInnerSize(first, inner, tiling.indexInnerReciprocal);
    const uint32_t firstCol = first - firstRow * inner;
    const bool fixedColumn = pitch % inner == 0;
    const uint32_t rowsPerStep = pitch / inner;
    for (uint32_t pos = first, row = firstRow; pos < tiling.indexElements; pos += pitch, row += rowsPerStep) {
        const uint32_t inputRow = fixedColumn ? row : DivideByInnerSize(pos, inner, tiling.indexInnerReciprocal);
        const uint32_t inputCol = fixedColumn ? firstCol : pos - inputRow * inner;
        const auto group = static_cast<uint64_t>(index[inputRow * rows.indexStride + inputCol * cols.indexStride]);
        if (group >= rows.selfSize) {
            __trap();
            return;
        }
        const auto value = src[inputRow * rows.srcStride + inputCol * cols.srcStride];
        (void)asc_atomic_add(output + group * rows.outStride + inputCol * cols.outStride, value);
    }
}

__simd_vf__ inline void InitializeFloatPartials(__ubuf__ float* sums, uint32_t slots)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
    auto full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> negativeZero;
    Duplicate<float>(negativeZero, -0.0f, full);
    uint32_t remaining = slots;
    for (uint32_t offset = 0; offset < slots; offset += lanes) {
        auto mask = UpdateMask<float>(remaining);
        StoreAlign(sums + offset, negativeZero, mask);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kScatterFastSumThreads) inline void SumFloatColumnPartials(
    __gm__ const int64_t* index, __gm__ const float* src, __ubuf__ float* sums, const ScatterReduceTiling tiling)
{
    constexpr uint32_t width = kScatterPartialColumns;
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    const auto columnCount = static_cast<uint32_t>(cols.selfSize);
    const uint32_t columnTiles = columnCount / width;
    const uint32_t part = blockIdx.x / columnTiles;
    const uint32_t tile = blockIdx.x % columnTiles;
    const uint32_t columnBase = tile * width;
    const uint32_t first = static_cast<uint32_t>(rows.indexSize * part / tiling.partials) * width;
    const uint32_t last = static_cast<uint32_t>(rows.indexSize * (part + 1) / tiling.partials) * width;
    for (uint32_t i = first + threadIdx.x; i < last; i += blockDim.x) {
        const uint32_t col = columnBase + i % width;
        const uint32_t row = i / width;
        const auto group = static_cast<uint64_t>(index[row * rows.indexStride + col * cols.indexStride]);
        if (group >= rows.selfSize) {
            __trap();
            return;
        }
        (void)asc_atomic_add(sums + group * width + i % width, src[row * rows.srcStride + col * cols.srcStride]);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kScatterFastSumThreads) inline void MergeFloatColumnPartials(
    __gm__ const float* self, __gm__ const float* partials, __gm__ float* out, const ScatterReduceTiling tiling)
{
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    constexpr uint32_t width = kScatterPartialColumns;
    const uint32_t tiles = static_cast<uint32_t>(cols.selfSize) / width;
    const uint32_t slots = static_cast<uint32_t>(rows.selfSize) * width;
    const uint32_t tile = blockIdx.x % tiles;
    const uint32_t first = blockIdx.x / tiles * blockDim.x + threadIdx.x;
    const uint32_t pitch = gridDim.x / tiles * blockDim.x;
    const auto* tileInput = partials + tile * tiling.partials * slots;
    for (uint32_t i = first; i < slots; i += pitch) {
        float sum = -0.0f;
        for (uint32_t p = 0; p < tiling.partials; ++p) {
            sum += tileInput[p * slots + i];
        }
        const uint32_t row = i / width;
        const uint32_t col = tile * width + i % width;
        out[row * rows.outStride + col * cols.outStride] = self[row * rows.selfStride + col * cols.selfStride] + sum;
    }
}

}  // namespace

extern "C" __global__ __aicore__ void scatter_reduce_clear_output(
    GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<UpdateMatrixDestinations<MatrixUpdate::Clear>>(dim3{kScatterReduceThreads},
        (__gm__ const int64_t*)index, (__gm__ const float*)nullptr, output, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_add_to_output(
    GM_ADDR index, GM_ADDR src, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<UpdateMatrixDestinations<MatrixUpdate::Add>>(dim3{kScatterReduceThreads},
        (__gm__ const int64_t*)index, (__gm__ const float*)src, output, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_add_float_columns(
    GM_ADDR index, GM_ADDR src, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<AddFloatColumns>(dim3{kScatterFastSumThreads}, (__gm__ int64_t*)index,
        (__gm__ float*)src, (__gm__ float*)output, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_sum_float_column_partials(
    GM_ADDR index, GM_ADDR src, GM_ADDR partials, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto slots = static_cast<uint32_t>(tiling.axes[0].selfSize) * kScatterPartialColumns;
    const auto tiles = static_cast<uint32_t>(tiling.axes[1].selfSize) / kScatterPartialColumns;
    const auto block = AscendC::GetBlockIdx();
    const auto part = block / tiles;
    const auto tile = block % tiles;
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> allocator;
    auto sums = allocator.Alloc<float>(slots);
    auto* sumAddress = (__ubuf__ float*)sums.GetPhyAddr();
    asc_vf_call<InitializeFloatPartials>(sumAddress, slots);
    asc_vf_call<SumFloatColumnPartials>(dim3{kScatterFastSumThreads}, (__gm__ int64_t*)index,
        (__gm__ float*)src, sumAddress, tiling);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::GlobalTensor<float> result;
    result.SetGlobalBuffer((__gm__ float*)partials + (tile * tiling.partials + part) * slots);
    AscendC::DataCopy(result, sums, slots);
}

extern "C" __global__ __aicore__ void scatter_reduce_merge_float_column_partials(
    GM_ADDR self, GM_ADDR partials, GM_ADDR out, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<MergeFloatColumnPartials>(dim3{kScatterFastSumThreads}, (__gm__ float*)self,
        (__gm__ float*)partials, (__gm__ float*)out, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_gather_matrix(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.type == ScatterReduceType::Float32) {
        asc_vf_call<GatherMatrixColumns<uint32_t>>(dim3{kScatterGatherThreads}, (__gm__ uint32_t*)self,
            (__gm__ int64_t*)index, (__gm__ uint32_t*)output, tiling);
    } else {
        asc_vf_call<GatherMatrixColumns<uint16_t>>(dim3{kScatterGatherThreads}, (__gm__ uint16_t*)self,
            (__gm__ int64_t*)index, (__gm__ uint16_t*)output, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_gather_small_matrix(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.type == ScatterReduceType::Float32) {
        asc_vf_call<GatherSmallMatrix<uint32_t>>(dim3{kScatterReduceThreads}, (__gm__ uint32_t*)self,
            (__gm__ int64_t*)index, (__gm__ uint32_t*)output, tiling);
    } else {
        asc_vf_call<GatherSmallMatrix<uint16_t>>(dim3{kScatterReduceThreads}, (__gm__ uint16_t*)self,
            (__gm__ int64_t*)index, (__gm__ uint16_t*)output, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_gather_linear_float_columns(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, LinearFloatGather shape)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<GatherLinearFloatColumns>(dim3{kScatterGatherThreads}, (__gm__ uint32_t*)self,
        (__gm__ int64_t*)index, (__gm__ uint32_t*)output, shape);
}

extern "C" __global__ __aicore__ void scatter_reduce_copy_matrix(
    GM_ADDR input, GM_ADDR output, MatrixCopyShape shape, bool float32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (float32) {
        DispatchMatrixCopy<uint32_t>(input, output, shape);
    } else {
        DispatchMatrixCopy<uint16_t>(input, output, shape);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_gather_packed_half_columns(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<GatherPackedHalfColumns>(dim3{kPackedGatherThreads}, (__gm__ uint16_t*)self,
        (__gm__ int64_t*)index, (__gm__ uint32_t*)output, tiling);
}

template <typename T>
__global__ __aicore__ void scatter_reduce_gather_cached_rows(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ T local[kMaxCachedGatherWidth];
    asc_vf_call<GatherCachedRows<T>>(dim3{kScatterGatherThreads}, (__gm__ const T*)self,
        (__gm__ const int64_t*)index, (__gm__ T*)output, local, tiling);
}

template <typename T>
__global__ __aicore__ void scatter_reduce_backward_local(
    GM_ADDR grad, GM_ADDR index, GM_ADDR gradSelf, GM_ADDR gradSrc, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint32_t counts[kScatterMaxLocalRowWidth];
    __ubuf__ T scaled[kScatterMaxLocalRowWidth];
    asc_vf_call<ReduceLocalGradients<T>>(dim3{kScatterGatherThreads}, (__gm__ const T*)grad,
        (__gm__ const int64_t*)index, (__gm__ T*)gradSelf, (__gm__ T*)gradSrc, counts, scaled, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_zero_from_local_mask(
    GM_ADDR self, GM_ADDR index, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ uint32_t local[kMaxLocalMaskGroups * kMaskTile];
    asc_vf_call<ZeroFromLocalMask>(dim3{kScatterReduceThreads}, (__gm__ uint32_t*)self,
        (__gm__ int64_t*)index, (__gm__ uint32_t*)output, local, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_mark_zero_matrix(
    GM_ADDR index, GM_ADDR workspace, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<UpdateMatrixDestinations<MatrixUpdate::Mark>>(dim3{kScatterReduceThreads},
        (__gm__ const int64_t*)index, (__gm__ const float*)nullptr, workspace, tiling);
}

extern "C" __global__ __aicore__ void scatter_reduce_apply_zero_matrix(
    GM_ADDR self, GM_ADDR workspace, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.type == ScatterReduceType::Float32) {
        asc_vf_call<ApplyMatrixZeroMask<uint32_t>>(dim3{kScatterReduceThreads}, (__gm__ uint32_t*)self,
            (__gm__ uint32_t*)workspace, (__gm__ uint32_t*)output, tiling);
    } else {
        asc_vf_call<ApplyMatrixZeroMask<uint16_t>>(dim3{kScatterReduceThreads}, (__gm__ uint16_t*)self,
            (__gm__ uint32_t*)workspace, (__gm__ uint16_t*)output, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_local(
    GM_ADDR self, GM_ADDR index, GM_ADDR src, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ float sums[kScatterMaxLocalRowWidth];
    __ubuf__ uint32_t counts[kScatterMaxLocalRowWidth];
    if (tiling.type == ScatterReduceType::Float32) {
        DispatchLocalReduction<float>(self, index, src, output, sums, counts, tiling);
    } else if (tiling.type == ScatterReduceType::Float16) {
        DispatchLocalReduction<half>(self, index, src, output, sums, counts, tiling);
    } else {
        DispatchLocalReduction<bfloat16_t>(self, index, src, output, sums, counts, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_accumulate(
    GM_ADDR index, GM_ADDR src, GM_ADDR workspace, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.type == ScatterReduceType::Float32) {
        Accumulate<float>(index, src, workspace, tiling);
    } else if (tiling.type == ScatterReduceType::Float16) {
        Accumulate<half>(index, src, workspace, tiling);
    } else {
        Accumulate<bfloat16_t>(index, src, workspace, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_write_output(
    GM_ADDR self, GM_ADDR output, GM_ADDR workspace, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.type == ScatterReduceType::Float32) {
        WriteOutput<float>(self, output, workspace, tiling);
    } else if (tiling.type == ScatterReduceType::Float16) {
        WriteOutput<half>(self, output, workspace, tiling);
    } else {
        WriteOutput<bfloat16_t>(self, output, workspace, tiling);
    }
}

extern "C" __global__ __aicore__ void scatter_reduce_by_output(
    GM_ADDR self, GM_ADDR index, GM_ADDR src, GM_ADDR output, const ScatterReduceTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    switch (tiling.type) {
        case ScatterReduceType::Float32:
            Dispatch<FloatingSum<float>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Float16:
            Dispatch<FloatingSum<half>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::BFloat16:
            Dispatch<FloatingSum<bfloat16_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Float64:
            Dispatch<Binary64Sum>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::UInt8:
            Dispatch<IntegerSum<uint8_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Int8:
            Dispatch<IntegerSum<int8_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Int16:
            Dispatch<IntegerSum<int16_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Int32:
            Dispatch<IntegerSum<int32_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Int64:
            Dispatch<IntegerSum<int64_t>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Bool:
            Dispatch<BoolSum>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Complex64:
            Dispatch<ComplexSum<FloatingSum<float>>>(self, index, src, output, tiling);
            break;
        case ScatterReduceType::Complex128:
            Dispatch<ComplexSum<Binary64Sum>>(self, index, src, output, tiling);
            break;
    }
}

static void ClearScatterLaunchError()
{
    // Attribute the runtime's thread-local status to this sequence of submissions.
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

static aclError ScatterLaunchError()
{
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

aclError LaunchScatterReduce(const void* self, const void* index, const void* src, void* output,
                         const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    if (tiling.indexElements == 0 && tiling.rank == 2 && tiling.selfElements <= (1U << 20U) &&
        (tiling.type == ScatterReduceType::Float32 || tiling.type == ScatterReduceType::Float16 ||
         tiling.type == ScatterReduceType::BFloat16)) {
        const auto& rows = tiling.axes[0];
        const auto& cols = tiling.axes[1];
        if (rows.selfStride <= UINT32_MAX / rows.selfSize && rows.outStride <= UINT32_MAX / rows.selfSize &&
            cols.selfStride <= (UINT32_MAX - rows.selfStride * rows.selfSize) / cols.selfSize &&
            cols.outStride <= (UINT32_MAX - rows.outStride * rows.selfSize) / cols.selfSize) {
            const MatrixCopyShape shape{static_cast<uint32_t>(tiling.selfElements), static_cast<uint32_t>(cols.selfSize),
                tiling.selfInnerReciprocal, static_cast<uint32_t>(rows.selfStride), static_cast<uint32_t>(cols.selfStride),
                static_cast<uint32_t>(rows.outStride), static_cast<uint32_t>(cols.outStride)};
            scatter_reduce_copy_matrix<<<tiling.blocks, nullptr, stream>>>(
                (GM_ADDR)self, (GM_ADDR)output, shape, tiling.type == ScatterReduceType::Float32);
            return ScatterLaunchError();
        }
    }
    scatter_reduce_by_output<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)output, tiling);
    return ScatterLaunchError();
}

aclError LaunchScatterReduceAtomic(const void* self, const void* index, const void* src, void* output,
                               const ScatterReduceTiling& tiling, void* workspace, void* stream)
{
    ClearScatterLaunchError();
    scatter_reduce_accumulate<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)workspace, tiling);
    const auto status = ScatterLaunchError();
    if (status != ACL_SUCCESS) {
        return status;
    }
    scatter_reduce_write_output<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)output, (GM_ADDR)workspace, tiling);
    return ScatterLaunchError();
}

static uint32_t AlignedUbBytes(uint64_t bytes)
{
    constexpr uint32_t alignment = 32;
    return static_cast<uint32_t>((bytes + alignment - 1) / alignment * alignment);
}

aclError LaunchScatterReduceLocal(const void* self, const void* index, const void* src, void* output,
                             const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    scatter_reduce_local<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)output, tiling);
    return ScatterLaunchError();
}

static bool CanGatherLinearFloatColumns(const ScatterReduceTiling& tiling)
{
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    return tiling.type == ScatterReduceType::Float32 && tiling.dim == 0 && tiling.indexElements <= (1U << 20U) &&
        (cols.indexSize & (cols.indexSize - 1)) == 0 && cols.indexStride <= UINT32_MAX / tiling.indexElements &&
        rows.indexStride == cols.indexStride * cols.indexSize && rows.srcStride == cols.indexSize &&
        cols.srcStride == 1 && rows.selfStride <= UINT32_MAX / rows.selfSize &&
        cols.selfStride <= (UINT32_MAX - rows.selfStride * rows.selfSize) / cols.selfSize &&
        rows.selfSize <= UINT32_MAX;
}

static bool CanGatherPackedHalfColumns(const ScatterReduceTiling& tiling, const void* output)
{
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    return tiling.type != ScatterReduceType::Float32 && tiling.dim == 0 && cols.indexSize % 2 == 0 &&
        cols.selfStride == 1 && cols.indexStride == 1 && cols.srcStride == 1 &&
        rows.indexStride == cols.indexSize && rows.srcStride == cols.indexSize &&
        rows.selfStride <= (UINT32_MAX - cols.indexSize) / rows.selfSize &&
        reinterpret_cast<uintptr_t>(output) % alignof(uint32_t) == 0;
}

aclError LaunchScatterGather(const void* self, const void* index, void* output,
                         const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    const auto& rows = tiling.axes[0];
    const auto& cols = tiling.axes[1];
    if (CanGatherLinearFloatColumns(tiling)) {
        const LinearFloatGather shape{static_cast<uint32_t>(tiling.indexElements), static_cast<uint32_t>(rows.selfSize),
            static_cast<uint32_t>(cols.indexSize), static_cast<uint32_t>(cols.indexStride),
            static_cast<uint32_t>(rows.selfStride), static_cast<uint32_t>(cols.selfStride)};
        scatter_reduce_gather_linear_float_columns<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, shape);
        return ScatterLaunchError();
    }
    if (tiling.indexElements <= 4096) {
        scatter_reduce_gather_small_matrix<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
        return ScatterLaunchError();
    }
    if (tiling.dim == 1 && tiling.indexElements >= 65536 && cols.selfSize <= kMaxCachedGatherWidth) {
        const uint32_t blocks = rows.indexSize < tiling.blocks ?
            static_cast<uint32_t>(rows.indexSize) : tiling.blocks;
        if (tiling.type == ScatterReduceType::Float32) {
            scatter_reduce_gather_cached_rows<uint32_t><<<blocks, nullptr, stream>>>(
                (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
        } else {
            scatter_reduce_gather_cached_rows<uint16_t><<<blocks, nullptr, stream>>>(
                (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
        }
        return ScatterLaunchError();
    }
    if (CanGatherPackedHalfColumns(tiling, output)) {
        scatter_reduce_gather_packed_half_columns<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
        return ScatterLaunchError();
    }
    scatter_reduce_gather_matrix<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
    return ScatterLaunchError();
}

aclError LaunchScatterZero(const void* self, const void* index, void* output,
                       const ScatterReduceTiling& tiling, void* workspace, void* stream)
{
    ClearScatterLaunchError();
    if (workspace == nullptr) {
        if ((tiling.indexElements <= 65536 && tiling.axes[tiling.dim].selfSize <= 64) ||
            (tiling.dim == 1 && tiling.axes[1].selfSize <= kMaxLocalMaskGroups && tiling.axes[1].indexSize <= 8192)) {
            const uint64_t tiles = (tiling.axes[1U - tiling.dim].selfSize + kMaskTile - 1) / kMaskTile;
            const uint32_t blocks = tiles < tiling.blocks ? static_cast<uint32_t>(tiles) : tiling.blocks;
            scatter_reduce_zero_from_local_mask<<<blocks, nullptr, stream>>>(
                (GM_ADDR)self, (GM_ADDR)index, (GM_ADDR)output, tiling);
            return ScatterLaunchError();
        }
        scatter_reduce_apply_zero_matrix<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)self, nullptr, (GM_ADDR)output, tiling);
        const auto status = ScatterLaunchError();
        if (status != ACL_SUCCESS || tiling.indexElements == 0) {
            return status;
        }
        scatter_reduce_clear_output<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)index, (GM_ADDR)output, tiling);
        return ScatterLaunchError();
    }
    if (tiling.indexElements != 0) {
        scatter_reduce_mark_zero_matrix<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)index, (GM_ADDR)workspace, tiling);
        const auto status = ScatterLaunchError();
        if (status != ACL_SUCCESS) {
            return status;
        }
    }
    scatter_reduce_apply_zero_matrix<<<tiling.blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)workspace, (GM_ADDR)output, tiling);
    return ScatterLaunchError();
}

aclError LaunchScatterReduceBackward(const void* gradOutput, const void* index, void* gradSelf, void* gradSrc,
                                 const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    if (tiling.type == ScatterReduceType::Float32) {
        scatter_reduce_backward_local<float><<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)gradOutput, (GM_ADDR)index, (GM_ADDR)gradSelf, (GM_ADDR)gradSrc, tiling);
    } else if (tiling.type == ScatterReduceType::Float16) {
        scatter_reduce_backward_local<half><<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)gradOutput, (GM_ADDR)index, (GM_ADDR)gradSelf, (GM_ADDR)gradSrc, tiling);
    } else {
        scatter_reduce_backward_local<bfloat16_t><<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)gradOutput, (GM_ADDR)index, (GM_ADDR)gradSelf, (GM_ADDR)gradSrc, tiling);
    }
    return ScatterLaunchError();
}

aclError LaunchScatterSumDirect(const void* self, const void* index, const void* src, void* output,
                             const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    if (tiling.includeSelf) {
        if (self != output) {
            scatter_reduce_apply_zero_matrix<<<tiling.blocks, nullptr, stream>>>(
                (GM_ADDR)self, nullptr, (GM_ADDR)output, tiling);
            const auto status = ScatterLaunchError();
            if (status != ACL_SUCCESS) {
                return status;
            }
        }
    } else {
        const auto status = LaunchScatterZero(self, index, output, tiling, nullptr, stream);
        if (status != ACL_SUCCESS) {
            return status;
        }
    }
    if (tiling.indexElements <= (1U << 20U)) {
        scatter_reduce_add_float_columns<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)output, tiling);
    } else {
        scatter_reduce_add_to_output<<<tiling.blocks, nullptr, stream>>>(
            (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)output, tiling);
    }
    return ScatterLaunchError();
}

aclError LaunchScatterSumPartials(const void* self, const void* index, const void* src, void* output, void* workspace,
                               const ScatterReduceTiling& tiling, void* stream)
{
    ClearScatterLaunchError();
    const auto bytes = AlignedUbBytes(tiling.axes[0].selfSize * kScatterPartialColumns * sizeof(float));
    scatter_reduce_sum_float_column_partials<<<tiling.blocks, bytes, stream>>>(
        (GM_ADDR)index, (GM_ADDR)src, (GM_ADDR)workspace, tiling);
    const auto status = ScatterLaunchError();
    if (status != ACL_SUCCESS) {
        return status;
    }
    const uint32_t tiles = static_cast<uint32_t>(tiling.axes[1].selfSize) / kScatterPartialColumns;
    const uint32_t slots = static_cast<uint32_t>(tiling.axes[0].selfSize) * kScatterPartialColumns;
    const uint32_t blocksPerTile = (slots + kScatterFastSumThreads - 1) / kScatterFastSumThreads;
    // ConfigureSplitSum assigns at least two partials to each nonempty tile.
    const uint32_t blocks = tiles * (blocksPerTile < tiling.partials ? blocksPerTile : tiling.partials);
    scatter_reduce_merge_float_column_partials<<<blocks, nullptr, stream>>>(
        (GM_ADDR)self, (GM_ADDR)workspace, (GM_ADDR)output, tiling);
    return ScatterLaunchError();
}
