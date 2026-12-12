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
#include "simt_api/asc_fp16.h"
#include "simt_api/common_functions.h"
#include "simt_api/cooperative_groups.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/math_functions.h"
#include "spvv_kernel.h"

namespace {
enum class SpvvCompletion { Original, Stamps, Batch };
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kLargeThreads = 512;
constexpr uint32_t kWideThreads = 1024;
constexpr uint64_t kWideSingleCoreNnz = 2048;
constexpr uint64_t kLargeVectorNnz = 32768;
constexpr uint64_t kWideVectorNnz = 131072;

template <typename T>
__aicore__ __simt_callee__ inline float ToFloat(T value)
{
    return static_cast<float>(value);
}

template <>
__aicore__ __simt_callee__ inline float ToFloat(half value)
{
    return __half2float(value);
}

template <>
__aicore__ __simt_callee__ inline float ToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result;
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
}

struct PartialSum {
    float high;
    float low;
};

__aicore__ __simt_callee__ inline PartialSum AddPartial(PartialSum a, PartialSum b)
{
    const float high = a.high + b.high;
    if (!isfinite(high)) {
        return {high, 0.0F};
    }
    const float bHigh = high - a.high;
    const float roundoff = (a.high - (high - bHigh)) + (b.high - bHigh);
    return {high, (a.low + b.low) + roundoff};
}

template <uint32_t Lanes = kWarpSize>
__aicore__ __simt_callee__ inline PartialSum WarpSum(PartialSum value)
{
    for (uint32_t offset = Lanes / 2; offset > 0; offset /= 2) {
        const PartialSum other{asc_shfl_down(value.high, offset), asc_shfl_down(value.low, offset)};
        value = AddPartial(value, other);
    }
    return value;
}

// The gather loads are independent. Keep the compensated additions in input
// order even when issuing two gathers ahead of the additions.
template <typename I, typename T, typename Position>
__aicore__ __simt_callee__ inline bool LoadSpvvProduct(__gm__ const I *indices,
    __gm__ const T *values, __gm__ const T *dense, Position position,
    uint64_t denseSize, uint32_t indexBase, float &product)
{
    if constexpr (sizeof(I) == sizeof(int32_t)) {
        const uint32_t index = static_cast<uint32_t>(indices[position]) - indexBase;
        const uint64_t indexCount = (uint64_t{1} << 31) - indexBase;
        const uint32_t limit = static_cast<uint32_t>(denseSize < indexCount ? denseSize : indexCount);
        const float x = ToFloat(values[position]);
        const bool valid = index < limit;
        const float y = ToFloat(dense[valid ? index : 0U]);
        product = x * y;
        return valid;
    } else {
        const uint64_t index = static_cast<uint64_t>(indices[position]) - indexBase;
        if (index < denseSize) {
            product = ToFloat(values[position]) * ToFloat(dense[index]);
            return true;
        }
    }
    return false;
}

__aicore__ __simt_callee__ inline void AccumulateSpvvProduct(float product, float &sum, float &error)
{
    const float corrected = product - error;
    const float next = sum + corrected;
    error = isfinite(next) ? (next - sum) - corrected : 0.0F;
    sum = next;
}

template <typename I, typename T, typename Position>
__aicore__ __simt_callee__ inline PartialSum SumSpvvWide(__gm__ const I *indices,
    __gm__ const T *values, __gm__ const T *dense, Position position, Position stop,
    uint64_t denseSize, uint32_t indexBase)
{
    float sum = 0.0F;
    float error = 0.0F;
    for (; position < stop && stop - position > kWideThreads; position += 2 * kWideThreads) {
        float first = 0.0F;
        float second = 0.0F;
        const bool firstValid = LoadSpvvProduct(indices, values, dense, position, denseSize, indexBase, first);
        const bool secondValid =
            LoadSpvvProduct(indices, values, dense, position + kWideThreads, denseSize, indexBase, second);
        if (firstValid) {
            AccumulateSpvvProduct(first, sum, error);
        }
        if (secondValid) {
            AccumulateSpvvProduct(second, sum, error);
        }
    }
    if (position < stop) {
        float product = 0.0F;
        if (LoadSpvvProduct(indices, values, dense, position, denseSize, indexBase, product)) {
            AccumulateSpvvProduct(product, sum, error);
        }
    }
    return {sum, -error};
}

// Every warp has at most 128 finite words to sum. Limbs avoid emulated 64-bit shuffles.
__aicore__ __simt_callee__ inline int64_t SumSpvvWarp(int64_t value)
{
    const uint64_t bits = static_cast<uint64_t>(value);
    const int64_t high = asc_reduce_add(static_cast<int32_t>(bits >> 32));
    const int64_t middle = asc_reduce_add(static_cast<uint32_t>(bits >> 16) & 0xffffU);
    const int64_t low = asc_reduce_add(static_cast<uint32_t>(bits) & 0xffffU);
    return high * (int64_t{1} << 32) + middle * (int64_t{1} << 16) + low;
}

__aicore__ __simt_callee__ inline float RoundSpvvExact(uint32_t (&words)[9], int64_t carry, uint32_t special)
{
    words[8] = static_cast<uint32_t>(carry);
    const uint32_t sign = carry < 0 ? 0x80000000U : 0;
    if (sign != 0) {
        uint64_t complement = 1;
        for (auto &word : words) {
            complement += ~word;
            word = static_cast<uint32_t>(complement);
            complement >>= 32;
        }
    }
    int32_t top = 8;
    while (top > 0 && words[top] == 0) --top;
    uint32_t bits = words[0];
    if (top > 0 || bits >= 0x800000U) {
        uint64_t head = words[top];
        if (top > 0) head = (head << 32) | words[top - 1];
        for (int32_t i = 0; i < top - 1; ++i) head |= (words[i] != 0);
        const uint32_t rounded = __float_as_uint(__ull2float_rn(head));
        const int32_t exponent = static_cast<int32_t>(rounded >> 23) - 149 + (top > 0 ? 32 * (top - 1) : 0);
        bits = exponent >= 255 ? 0x7f800000U : (static_cast<uint32_t>(exponent) << 23) | (rounded & 0x7fffffU);
    }
    if (special != 0) bits = special == 1 ? 0x7f800000U : special == 2 ? 0xff800000U : 0x7fc00000U;
    return __uint_as_float(special == 0 ? sign | bits : bits);
}

// At most 128 FP32 words are folded in units of 2^-149, with each bin below 2^62 in magnitude.
__aicore__ __simt_callee__ inline void FoldSpvvExact(
    __gm__ float *result, __gm__ float2 *pairs, uint32_t blocks)
{
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t component = threadIdx.x / 32;
    int64_t bins[8]{};
    uint32_t special = 0;
    for (uint32_t block = lane; block < blocks; block += 32) {
        const auto pair = asc_ldcg(pairs + block * kSpvvPairsPerBlock + component);
        const float terms[] = {pair.x, pair.y};
        for (float value : terms) {
            const uint32_t bits = __float_as_uint(value);
            const uint32_t exp = (bits >> 23) & 255;
            const uint32_t fraction = bits & 0x7fffffU;
            const bool neg = (bits >> 31) != 0;
            if (exp == 255) {
                special |= fraction ? 4U : (neg ? 2U : 1U);
            } else {
                const uint32_t shift = exp ? exp - 1 : 0;
                const int64_t word = static_cast<int64_t>(fraction | (exp ? 0x800000U : 0U)) << (shift % 32);
                bins[shift / 32] += neg ? -word : word;
            }
        }
    }
    uint32_t words[9];
    int64_t carry = 0;
    for (uint32_t offset = 16; offset != 0; offset >>= 1) special |= asc_shfl_down(special, offset);
    for (uint32_t i = 0; i < 8; ++i) {
        const int64_t bucket = SumSpvvWarp(bins[i]) + carry;
        words[i] = static_cast<uint32_t>(bucket);
        carry = (bucket - words[i]) / (int64_t{1} << 32);
    }
    if (lane != 0) return;
    asc_stcg(result + component, RoundSpvvExact(words, carry, special));
}

__simt_vf__ __aicore__ __launch_bounds__(64) inline void ReduceSpvv(
    __gm__ float *result, __gm__ float2 *pairs, uint32_t blocks)
{
    FoldSpvvExact(result, pairs, blocks);
}

__aicore__ __simt_callee__ inline uint32_t RoundSpvvWindow(int64_t value, uint32_t quantum)
{
    const uint32_t sign = value < 0 ? 0x80000000U : 0U;
    const uint64_t magnitude = static_cast<uint64_t>(value < 0 ? -value : value);
    if (magnitude == 0) return 0;
    if (quantum < 23 && magnitude < (uint64_t{1} << (23 - quantum))) {
        return sign | static_cast<uint32_t>(magnitude << quantum);
    }
    const uint32_t rounded = __float_as_uint(__ull2float_rn(magnitude));
    const int32_t exponent = static_cast<int32_t>(rounded >> 23) + static_cast<int32_t>(quantum) - 149;
    if (exponent >= 255) return sign | 0x7f800000U;
    return sign | (static_cast<uint32_t>(exponent) << 23) | (rounded & 0x7fffffU);
}

// No warp intrinsic occurs while individual input words take different decode paths.
__aicore__ __simt_callee__ inline int64_t DecodeSpvvWindow(
    uint32_t bits, uint32_t quantum, uint32_t &discarded)
{
    const uint32_t exponent = (bits >> 23) & 255U;
    const uint32_t shift = exponent != 0 ? exponent - 1 : 0;
    const uint32_t finiteMantissa = (bits & 0x7fffffU) | (exponent != 0 ? 0x800000U : 0U);
    const uint32_t mantissa = exponent != 255 ? finiteMantissa : 0;
    const uint32_t left = (shift - quantum) & 31U;
    const uint32_t distance = quantum - shift;
    const uint32_t right = distance < 24 ? distance : 24;
    const uint32_t truncated = mantissa >> right;
    const bool useLeft = shift >= quantum;
    const uint64_t magnitude = useLeft ? static_cast<uint64_t>(mantissa) << left : truncated;
    discarded += !useLeft && (truncated << right) != mantissa;
    return (bits >> 31) != 0 ? -static_cast<int64_t>(magnitude) : static_cast<int64_t>(magnitude);
}

// A window contains fewer than 2^52 integer units in absolute value.
// Low parts sum below 2^31; the signed high sum lies in [-2^26, 2^26).
__aicore__ __simt_callee__ inline int64_t SumSpvvWindowWarp(int64_t value)
{
    constexpr int64_t radix = int64_t{1} << 26;
    const uint32_t low = static_cast<uint32_t>(value) & 0x3ffffffU;
    const int32_t high = static_cast<int32_t>(value / radix - (value < 0 && low != 0));
    const int64_t highSum = asc_reduce_add(high);
    const int64_t lowSum = asc_reduce_add(low);
    return highSum * radix + lowSum;
}

// Every active warp executes all collectives, including when it will reject a nonfinite input.
__simt_vf__ __aicore__ __launch_bounds__(64) inline void ReduceSpvvWindow(
    __gm__ float *result, __gm__ float2 *pairs, uint32_t blocks, uint32_t components)
{
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t component = threadIdx.x / kWarpSize;
    if (component >= components) return;
    const bool firstPresent = lane < blocks;
    const bool secondPresent = lane + kWarpSize < blocks;
    const uint32_t firstBlock = firstPresent ? lane : 0;
    const uint32_t secondBlock = secondPresent ? lane + kWarpSize : 0;
    const auto first = asc_ldcg(pairs + firstBlock * kSpvvPairsPerBlock + component);
    const auto second = asc_ldcg(pairs + secondBlock * kSpvvPairsPerBlock + component);
    const uint32_t firstHigh = firstPresent ? __float_as_uint(first.x) : 0;
    const uint32_t firstLow = firstPresent ? __float_as_uint(first.y) : 0;
    const uint32_t secondHigh = secondPresent ? __float_as_uint(second.x) : 0;
    const uint32_t secondLow = secondPresent ? __float_as_uint(second.y) : 0;
    const uint32_t firstHighExponent = (firstHigh >> 23) & 255U;
    const uint32_t firstLowExponent = (firstLow >> 23) & 255U;
    const uint32_t secondHighExponent = (secondHigh >> 23) & 255U;
    const uint32_t secondLowExponent = (secondLow >> 23) & 255U;
    const uint32_t firstPeak = firstHighExponent > firstLowExponent ? firstHighExponent : firstLowExponent;
    const uint32_t secondPeak = secondHighExponent > secondLowExponent ? secondHighExponent : secondLowExponent;
    uint32_t peak = asc_reduce_max(firstPeak > secondPeak ? firstPeak : secondPeak);
    peak = asc_shfl(peak, 0);
    const uint32_t finitePeak = peak < 255 ? peak : 254;
    const uint32_t quantum = finitePeak > 22 ? finitePeak - 22 : 0;
    uint32_t discarded = 0;
    int64_t local = DecodeSpvvWindow(firstHigh, quantum, discarded);
    local += DecodeSpvvWindow(firstLow, quantum, discarded);
    local += DecodeSpvvWindow(secondHigh, quantum, discarded);
    local += DecodeSpvvWindow(secondLow, quantum, discarded);
    const int64_t sum = SumSpvvWindowWarp(local);
    const uint32_t uncertainty = asc_reduce_add(discarded);
    uint32_t accepted = 0;
    uint32_t rounded = 0;
    if (lane == 0) {
        rounded = RoundSpvvWindow(sum - uncertainty, quantum);
        accepted = peak != 255 && rounded == RoundSpvvWindow(sum + uncertainty, quantum);
    }
    accepted = asc_shfl(accepted, 0);
    if (accepted != 0) {
        if (lane == 0) asc_stcg(result + component, __uint_as_float(rounded));
        return;
    }
    FoldSpvvExact(result, pairs, blocks);
}

// Pair stores precede a per-block stamp, and the warp scans only after publication.
__aicore__ __simt_callee__ inline bool ArriveSpvv(__gm__ float2 *partials, uint64_t task, uint32_t thread)
{
    auto *stamps = reinterpret_cast<__gm__ uint64_t *>(partials + kSpvvPairsPerBlock * kSpvvMaxFusedBlocks);
    const uint64_t phase = task & ~kSpvvBlockCountMask;
    if (thread >= kWarpSize) return false;
    const auto warp = cooperative_groups::coalesced_threads();
    if (thread == 0) {
        asc_threadfence();
        asc_stcg(stamps + blockIdx.x, phase);
        asc_threadfence();
    }
    warp.sync();
    const uint32_t blocks = task & kSpvvBlockCountMask;
    const auto marks = asc_ldcg(reinterpret_cast<__gm__ ulonglong2 *>(stamps) + thread);
    const bool pending = (2 * thread < blocks && marks.x != phase) ||
        (2 * thread + 1 < blocks && marks.y != phase);
    return asc_ballot(pending) == 0 && thread == 0 && asc_atomic_max(stamps + kSpvvMaxFusedBlocks, phase) < phase;
}

template <SpvvCompletion Completion>
__aicore__ inline void FinishSpvv(__gm__ float *result, AscendC::LocalTensor<float> winner,
    const SpvvArch35Tiling &tiling, uint32_t components, AscendC::TPipe &pipe)
{
    if constexpr (Completion != SpvvCompletion::Original) {
        // Finish the local VF (including its GM publication fence) before completing the reduction.
        const auto ready = pipe.FetchEventID(AscendC::HardEvent::V_S);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(ready);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(ready);
        if constexpr (Completion == SpvvCompletion::Batch) {
            AscendC::SyncAll<true>();
            if (AscendC::GetBlockIdx() == 0) {
                asc_vf_call<ReduceSpvvWindow>(dim3{64}, result,
                    reinterpret_cast<__gm__ float2 *>(tiling.partials), AscendC::GetBlockNum(), components);
            }
        } else if (winner.GetValue(0) != 0.0F) {
            asc_vf_call<ReduceSpvv>(dim3{components * kWarpSize}, result,
                reinterpret_cast<__gm__ float2 *>(tiling.partials), AscendC::GetBlockNum());
        }
    }
}

template <SpvvCompletion Completion>
__aicore__ __simt_callee__ inline void PublishSpvvResult(PartialSum partial, __gm__ float *result,
    __ubuf__ float *warpSums, uint64_t completionTask, __gm__ float2 *partials, uint32_t thread)
{
    if constexpr (Completion != SpvvCompletion::Original) {
        if (thread == 0) {
            asc_stcg(partials + kSpvvPairsPerBlock * blockIdx.x, float2{partial.high, partial.low});
        }
        if constexpr (Completion == SpvvCompletion::Stamps) {
            const bool winner = ArriveSpvv(partials, completionTask, thread);
            if (thread == 0) warpSums[0] = winner;
        } else if (thread == 0) {
            asc_threadfence();
        }
    } else if (thread == 0 && completionTask == 1) {
        *result = partial.high + partial.low;
    } else if (thread == 0) {
        asc_atomic_add(result, partial.high + partial.low);
    }
}

template <typename I, typename T, uint32_t Threads>
__aicore__ __simt_callee__ inline PartialSum SumSpvv(__gm__ const I *indices,
    __gm__ const T *values, __gm__ const T *dense, uint64_t position, uint64_t stop,
    uint64_t denseSize, uint32_t indexBase)
{
    float sum = 0.0F;
    float error = 0.0F;
    for (uint64_t i = position; i < stop; i += Threads) {
        const uint64_t index = static_cast<uint64_t>(indices[i]) - indexBase;
        if (index >= denseSize) {
            continue;
        }
        const float x = ToFloat(values[i]);
        const float y = ToFloat(dense[index]);
        const float product = x * y;
        AccumulateSpvvProduct(product, sum, error);
    }
    return {sum, -error};
}

template <typename I, typename T, uint32_t Threads, bool LoadAhead, SpvvCompletion Completion>
__simt_vf__ __aicore__ __launch_bounds__(Threads) inline void SpvvSimt(
    __gm__ const I *indices, __gm__ const T *values, __gm__ const T *dense, __gm__ float *result,
    __ubuf__ float *warpSums, uint64_t denseSize, uint32_t indexBase,
    uint64_t start, uint64_t stop, uint64_t completionTask, __gm__ float2 *partials)
{
    const uint32_t thread = threadIdx.x;
    if constexpr (Threads == kWarpSize) {
        if (stop == 1) {
            if (thread == 0) {
                const uint64_t index = static_cast<uint64_t>(indices[0]) - indexBase;
                *result = index < denseSize ? ToFloat(values[0]) * ToFloat(dense[index]) : 0.0F;
            }
            return;
        }
    }
    const uint32_t lane = thread % kWarpSize;
    PartialSum partial{0.0F, 0.0F};
    if constexpr (LoadAhead) {
        const uint64_t position = start + thread;
        partial = stop <= UINT32_MAX - 2 * Threads ?
            SumSpvvWide(indices, values, dense, static_cast<uint32_t>(position),
                static_cast<uint32_t>(stop), denseSize, indexBase) :
            SumSpvvWide(indices, values, dense, position, stop, denseSize, indexBase);
    } else {
        partial = SumSpvv<I, T, Threads>(indices, values, dense, start + thread, stop, denseSize, indexBase);
    }
    partial = WarpSum(partial);
    if constexpr (Threads > kWarpSize) {
        if (lane == 0) {
            warpSums[thread / kWarpSize * 2] = partial.high;
            warpSums[thread / kWarpSize * 2 + 1] = partial.low;
        }
        asc_syncthreads();
        if (thread < kWarpSize) {
            const auto value = thread < Threads / kWarpSize ?
                PartialSum{warpSums[thread * 2], warpSums[thread * 2 + 1]} : PartialSum{0.0F, 0.0F};
            partial = WarpSum<Threads / kWarpSize>(value);
        }
    }
    PublishSpvvResult<Completion>(partial, result, warpSums, completionTask, partials, thread);
}
// Keep the product residual as well as the addition residual. In a complex
// product, two nearly equal products can cancel within a single element.
__aicore__ __simt_callee__ inline PartialSum ComplexProductTerm(float a, float b)
{
    const float product = a * b;
    return {product, isfinite(product) ? fmaf(a, b, -product) : 0.0F};
}

__aicore__ __simt_callee__ inline int32_t ComplexExponent(float value)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    const int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xFFU);
    return exponent == 0 ? -126 : exponent - 127;
}

// A complex component can be finite even when one of its two products
// overflows FP32. Align normalised products before restoring their exponent.
__aicore__ __simt_callee__ inline PartialSum AccumulateComplexComponent(
    PartialSum sum, float a, float b, float c, float d)
{
    const PartialSum first = ComplexProductTerm(a, b);
    const PartialSum second = ComplexProductTerm(c, d);
    if ((!isfinite(first.high) || !isfinite(second.high)) &&
        isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)) {
        const int32_t aExponent = ComplexExponent(a);
        const int32_t bExponent = ComplexExponent(b);
        const int32_t cExponent = ComplexExponent(c);
        const int32_t dExponent = ComplexExponent(d);
        const int32_t firstExponent = aExponent + bExponent;
        const int32_t secondExponent = cExponent + dExponent;
        const int32_t exponent = firstExponent > secondExponent ? firstExponent : secondExponent;
        const PartialSum firstScaled = ComplexProductTerm(ldexpf(a, -aExponent), ldexpf(b, -bExponent));
        const PartialSum secondScaled = ComplexProductTerm(ldexpf(c, -cExponent), ldexpf(d, -dExponent));
        const PartialSum component = AddPartial(
            {ldexpf(firstScaled.high, firstExponent - exponent),
                ldexpf(firstScaled.low, firstExponent - exponent)},
            {ldexpf(secondScaled.high, secondExponent - exponent),
                ldexpf(secondScaled.low, secondExponent - exponent)});
        return AddPartial(sum, {ldexpf(component.high + component.low, exponent), 0.0F});
    }
    return AddPartial(AddPartial(sum, first), second);
}

template <SpvvCompletion Completion>
__aicore__ __simt_callee__ inline void PublishSpvvComplexResult(PartialSum real, PartialSum imag,
    __gm__ aclsparseComplex *result, __ubuf__ float *warpSums, uint64_t completionTask,
    __gm__ float2 *partials, uint32_t thread)
{
    if constexpr (Completion != SpvvCompletion::Original) {
        if (thread == 0) {
            auto *slot = partials + kSpvvPairsPerBlock * blockIdx.x;
            asc_stcg(slot, float2{real.high, real.low});
            asc_stcg(slot + 1, float2{imag.high, imag.low});
        }
        if constexpr (Completion == SpvvCompletion::Stamps) {
            const bool winner = ArriveSpvv(partials, completionTask, thread);
            if (thread == 0) warpSums[0] = winner;
        } else if (thread == 0) {
            asc_threadfence();
        }
    } else if (thread == 0 && completionTask == 1) {
        result->x = real.high + real.low;
        result->y = imag.high + imag.low;
    } else if (thread == 0) {
        asc_atomic_add(&result->x, real.high + real.low);
        asc_atomic_add(&result->y, imag.high + imag.low);
    }
}

template <typename I, uint32_t Threads, SpvvCompletion Completion>
__simt_vf__ __aicore__ __launch_bounds__(Threads) inline void SpvvComplexSimt(
    __gm__ const I *indices, __gm__ const aclsparseComplex *values,
    __gm__ const aclsparseComplex *dense, __gm__ aclsparseComplex *result, __ubuf__ float *warpSums,
    uint64_t denseSize, uint32_t indexBase, uint32_t conjugate, uint64_t start, uint64_t stop,
    uint64_t completionTask, __gm__ float2 *partials)
{
    const uint32_t thread = threadIdx.x;
    PartialSum real{0.0F, 0.0F};
    PartialSum imag{0.0F, 0.0F};
    for (uint64_t i = start + thread; i < stop; i += Threads) {
        const uint64_t index = static_cast<uint64_t>(indices[i]) - indexBase;
        if (index >= denseSize) {
            continue;
        }
        const float xr = values[i].x;
        const float xi = conjugate != 0 ? -values[i].y : values[i].y;
        const float yr = dense[index].x;
        const float yi = dense[index].y;
        real = AccumulateComplexComponent(real, xr, yr, -xi, yi);
        imag = AccumulateComplexComponent(imag, xr, yi, xi, yr);
    }
    real = WarpSum(real);
    imag = WarpSum(imag);
    if constexpr (Threads > kWarpSize) {
        if (thread % kWarpSize == 0) {
            const uint32_t offset = thread / kWarpSize * 4;
            warpSums[offset] = real.high;
            warpSums[offset + 1] = real.low;
            warpSums[offset + 2] = imag.high;
            warpSums[offset + 3] = imag.low;
        }
        asc_syncthreads();
        if (thread < kWarpSize) {
            real = thread < Threads / kWarpSize ?
                PartialSum{warpSums[thread * 4], warpSums[thread * 4 + 1]} : PartialSum{0.0F, 0.0F};
            imag = thread < Threads / kWarpSize ?
                PartialSum{warpSums[thread * 4 + 2], warpSums[thread * 4 + 3]} : PartialSum{0.0F, 0.0F};
            real = WarpSum<Threads / kWarpSize>(real);
            imag = WarpSum<Threads / kWarpSize>(imag);
        }
    }
    PublishSpvvComplexResult<Completion>(real, imag, result, warpSums, completionTask, partials, thread);
}
} // namespace

template <typename I, uint32_t Threads, SpvvCompletion Completion>
__aicore__ inline void RunComplexSpvv(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result,
    SpvvArch35Tiling tiling)
{
    auto indexPtr = reinterpret_cast<__gm__ const I *>(indices);
    auto valuePtr = reinterpret_cast<__gm__ const aclsparseComplex *>(values);
    auto densePtr = reinterpret_cast<__gm__ const aclsparseComplex *>(dense);
    auto resultPtr = reinterpret_cast<__gm__ aclsparseComplex *>(result);
    if constexpr (Threads == kWarpSize) {
        asc_vf_call<SpvvComplexSimt<I, Threads, Completion>>(dim3{Threads}, indexPtr, valuePtr,
            densePtr, resultPtr, static_cast<__ubuf__ float *>(nullptr), tiling.denseSize,
            tiling.indexBase, tiling.conjugate, uint64_t{0}, tiling.nnz, 1U, static_cast<__gm__ float2 *>(nullptr));
    } else {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
        pipe.InitBuffer(scratch, Threads / kWarpSize * 4 * sizeof(float));
        auto warpSums = reinterpret_cast<__ubuf__ float *>(scratch.Get<float>().GetPhyAddr());
        const uint64_t start = AscendC::GetBlockIdx() * tiling.nnzPerCore;
        const uint64_t end = start + tiling.nnzPerCore;
        const uint64_t stop = end < tiling.nnz ? end : tiling.nnz;
        const uint64_t completionTask = tiling.epochPrefix | AscendC::GetBlockNum();
        asc_vf_call<SpvvComplexSimt<I, Threads, Completion>>(dim3{Threads}, indexPtr, valuePtr,
            densePtr, resultPtr, warpSums, tiling.denseSize, tiling.indexBase,
            tiling.conjugate, start, stop, completionTask, reinterpret_cast<__gm__ float2 *>(tiling.partials));
        FinishSpvv<Completion>(reinterpret_cast<__gm__ float *>(result), scratch.Get<float>(), tiling, 2, pipe);
    }
}

template <typename I, uint32_t Threads, SpvvCompletion Completion>
__global__ __aicore__ void SpvvComplexArch35Kernel(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result,
    SpvvArch35Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunComplexSpvv<I, Threads, Completion>(indices, values, dense, result, tiling);
}

template <typename I>
__schedmode__(1) __global__ __aicore__ void SpvvComplexBatchKernel(GM_ADDR indices, GM_ADDR values, GM_ADDR dense,
    GM_ADDR result, SpvvArch35Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    RunComplexSpvv<I, kThreads, SpvvCompletion::Batch>(indices, values, dense, result, tiling);
}

template <typename I, SpvvCompletion Completion>
void LaunchComplexSpvv(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result,
    SpvvArch35Tiling tiling, uint32_t blocks, aclrtStream stream)
{
    if constexpr (Completion == SpvvCompletion::Batch) {
        SpvvComplexBatchKernel<I><<<blocks, nullptr, stream>>>(indices, values, dense, result, tiling);
    } else if (tiling.nnz <= kWarpSize) {
        SpvvComplexArch35Kernel<I, kWarpSize, SpvvCompletion::Original><<<blocks, nullptr, stream>>>(
            indices, values, dense, result, tiling);
    } else if (tiling.nnz >= kWideSingleCoreNnz && tiling.nnz <= kSpvvSingleCoreLimit) {
        SpvvComplexArch35Kernel<I, kWideThreads, Completion><<<blocks, nullptr, stream>>>(
            indices, values, dense, result, tiling);
    } else {
        SpvvComplexArch35Kernel<I, kThreads, Completion><<<blocks, nullptr, stream>>>(
            indices, values, dense, result, tiling);
    }
}

template <typename I, typename T, uint32_t Threads, bool LoadAhead, SpvvCompletion Completion>
__aicore__ inline void RunSpvv(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result,
    SpvvArch35Tiling tiling)
{
    auto indexPtr = reinterpret_cast<__gm__ const I *>(indices);
    auto valuePtr = reinterpret_cast<__gm__ const T *>(values);
    auto densePtr = reinterpret_cast<__gm__ const T *>(dense);
    auto resultPtr = reinterpret_cast<__gm__ float *>(result);
    if constexpr (Threads == kWarpSize) {
        asc_vf_call<SpvvSimt<I, T, Threads, LoadAhead, Completion>>(dim3{Threads}, indexPtr, valuePtr,
            densePtr, resultPtr, static_cast<__ubuf__ float *>(nullptr),
            tiling.denseSize, tiling.indexBase, uint64_t{0}, tiling.nnz, 1U, static_cast<__gm__ float2 *>(nullptr));
    } else {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
        pipe.InitBuffer(scratch, Threads / kWarpSize * 2 * sizeof(float));
        auto warpSums = reinterpret_cast<__ubuf__ float *>(scratch.Get<float>().GetPhyAddr());
        const uint64_t start = AscendC::GetBlockIdx() * tiling.nnzPerCore;
        const uint64_t end = start + tiling.nnzPerCore;
        const uint64_t stop = end < tiling.nnz ? end : tiling.nnz;
        const uint64_t completionTask = tiling.epochPrefix | AscendC::GetBlockNum();
        asc_vf_call<SpvvSimt<I, T, Threads, LoadAhead, Completion>>(dim3{Threads}, indexPtr, valuePtr,
            densePtr, resultPtr, warpSums, tiling.denseSize, tiling.indexBase, start, stop,
            completionTask, reinterpret_cast<__gm__ float2 *>(tiling.partials));
        FinishSpvv<Completion>(resultPtr, scratch.Get<float>(), tiling, 1, pipe);
    }
}

template <typename I, typename T, uint32_t Threads, bool LoadAhead, SpvvCompletion Completion>
__global__ __aicore__ void SpvvArch35Kernel(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result,
    SpvvArch35Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSpvv<I, T, Threads, LoadAhead, Completion>(indices, values, dense, result, tiling);
}

template <typename I, typename T, uint32_t Threads, bool LoadAhead>
__schedmode__(1) __global__ __aicore__ void SpvvBatchKernel(GM_ADDR indices, GM_ADDR values, GM_ADDR dense,
    GM_ADDR result, SpvvArch35Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    RunSpvv<I, T, Threads, LoadAhead, SpvvCompletion::Batch>(indices, values, dense, result, tiling);
}

__simt_vf__ __aicore__ __launch_bounds__(1) inline void ClearSpvvResult(__gm__ float *result)
{
    result[0] = 0.0F;
}

template <typename T>
__schedmode__(1) __global__ __aicore__ void SpvvFusedResetKernel(
    GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    auto resultPtr = reinterpret_cast<__gm__ float *>(result);
    if (AscendC::GetBlockIdx() == 0) {
        asc_vf_call<ClearSpvvResult>(dim3{1}, resultPtr);
    }
    // Make the result clear visible before any core issues its atomic add.
    AscendC::SyncAll<true>();

    RunSpvv<int32_t, T, kThreads, false, SpvvCompletion::Original>(indices, values, dense, result, tiling);
}

template <typename I, typename T, uint32_t Threads, bool LoadAhead, SpvvCompletion Completion>
void LaunchSpvvMode(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling,
    uint32_t blocks, aclrtStream stream)
{
    if constexpr (Completion == SpvvCompletion::Batch) {
        SpvvBatchKernel<I, T, Threads, LoadAhead><<<blocks, nullptr, stream>>>(indices, values, dense, result, tiling);
    } else {
        SpvvArch35Kernel<I, T, Threads, LoadAhead, Completion><<<blocks, nullptr, stream>>>(indices, values, dense,
            result, tiling);
    }
}

template <typename I, typename T, SpvvCompletion Completion>
void LaunchBySize(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling,
    uint32_t blocks, aclrtStream stream)
{
    if (tiling.nnz <= kWarpSize) {
        SpvvArch35Kernel<I, T, kWarpSize, false, SpvvCompletion::Original><<<blocks, nullptr, stream>>>(
            indices, values, dense, result, tiling);
    } else if (tiling.nnz >= kWideVectorNnz) {
        LaunchSpvvMode<I, T, kWideThreads, true, Completion>(indices, values, dense, result, tiling, blocks, stream);
    } else if (tiling.nnz >= kWideSingleCoreNnz && tiling.nnz <= kSpvvSingleCoreLimit) {
        LaunchSpvvMode<I, T, kWideThreads, false, Completion>(indices, values, dense, result, tiling, blocks, stream);
    } else if (tiling.nnz >= kLargeVectorNnz) {
        LaunchSpvvMode<I, T, kLargeThreads, false, Completion>(indices, values, dense, result, tiling, blocks, stream);
    } else {
        LaunchSpvvMode<I, T, kThreads, false, Completion>(indices, values, dense, result, tiling, blocks, stream);
    }
}

template <typename I, SpvvCompletion Completion>
void LaunchByValueType(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling,
    uint32_t blocks, aclDataType valueType, aclrtStream stream)
{
    switch (valueType) {
        case ACL_FLOAT:
            LaunchBySize<I, float, Completion>(indices, values, dense, result, tiling, blocks, stream);
            break;
        case ACL_FLOAT16:
            LaunchBySize<I, half, Completion>(indices, values, dense, result, tiling, blocks, stream);
            break;
        case ACL_BF16:
            LaunchBySize<I, uint16_t, Completion>(indices, values, dense, result, tiling, blocks, stream);
            break;
        case ACL_COMPLEX64:
            LaunchComplexSpvv<I, Completion>(indices, values, dense, result, tiling, blocks, stream);
            break;
        default:
            break;
    }
}

template <SpvvCompletion Completion>
void LaunchByIndexType(GM_ADDR indices, GM_ADDR values, GM_ADDR dense,
    GM_ADDR result, SpvvArch35Tiling tiling, uint32_t blocks, aclDataType valueType,
    aclsparseIndexType_t indexType, aclrtStream stream)
{
    if (indexType == ACL_SPARSE_INDEX_32I) {
        LaunchByValueType<int32_t, Completion>(indices, values, dense, result, tiling, blocks, valueType, stream);
    } else {
        LaunchByValueType<int64_t, Completion>(indices, values, dense, result, tiling, blocks, valueType, stream);
    }
}

void LaunchSpvvArch35(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling,
    uint32_t blocks, aclDataType valueType, aclsparseIndexType_t indexType, aclrtStream stream, bool fusedZero)
{
    if (fusedZero && !tiling.partials) {
        if (valueType == ACL_FLOAT) {
            SpvvFusedResetKernel<float><<<blocks, nullptr, stream>>>(indices, values, dense, result, tiling);
        } else {
            SpvvFusedResetKernel<half><<<blocks, nullptr, stream>>>(indices, values, dense, result, tiling);
        }
        return;
    }
    if (tiling.partials == nullptr) {
        LaunchByIndexType<SpvvCompletion::Original>(indices, values, dense, result, tiling, blocks, valueType,
            indexType, stream);
    } else if (tiling.batch) {
        LaunchByIndexType<SpvvCompletion::Batch>(indices, values, dense, result, tiling, blocks, valueType,
            indexType, stream);
    } else {
        LaunchByIndexType<SpvvCompletion::Stamps>(indices, values, dense, result, tiling, blocks, valueType,
            indexType, stream);
    }
}
