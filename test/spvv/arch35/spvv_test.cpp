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

#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
template <class T> void Check(T status, const char *call)
{
    if (static_cast<int>(status) != 0) {
        throw std::runtime_error(std::string(call) + ": " + std::to_string(status));
    }
}
#define SPVV_CHECK(call) Check((call), #call)

enum class Values {
    Random, Cancellation, StrongCancellation, Infinity, OppositeInfinities, NaN,
    WideCancellation, WideOverflow, WideResidual
};
enum class Distribution { Uniform, Dense, Band, Clustered, Strided };

struct Case {
    const char *name;
    int64_t nnz;
    int64_t size;
    Values values = Values::Random;
    Distribution distribution = Distribution::Uniform;
    bool arch35Only = false;
};
// Alignment/tile tails and very sparse gathers use the same table on both SoCs.
const Case cases[] = {
    {"empty-size", 0, 0}, {"empty", 0, 256}, {"singleton", 1, 17},
    {"tail-7", 7, 31}, {"tail-31", 31, 257}, {"boundary-32", 32, 257},
    {"tail-33", 33, 257}, {"tail-255", 255, 4099},
    {"boundary-256", 256, 4099}, {"tail-257", 257, 4099},
    {"tail-1025", 1025, 8191}, {"cancel", 4096, 8192, Values::Cancellation},
    {"sparse-1M", 100, 1000000}, {"large-tail", 100003, 1000003},
    {"cancel-warp", 3, 17, Values::StrongCancellation},
    {"cancel-cross-warp", 64, 257, Values::StrongCancellation},
    {"infinity", 257, 4099, Values::Infinity},
    {"opposite-infinities", 257, 4099, Values::OppositeInfinities},
    {"nan", 257, 4099, Values::NaN},
    {"dense-511", 511, 511, Values::Random, Distribution::Dense},
    {"dense-512", 512, 512, Values::Random, Distribution::Dense},
    {"dense-513", 513, 513, Values::Random, Distribution::Dense},
    {"dense-4097", 4097, 4097, Values::Random, Distribution::Dense},
    {"dense-65537", 65537, 65537, Values::Random, Distribution::Dense},
    {"band-1023", 1023, 1048579, Values::Random, Distribution::Band},
    {"band-1024", 1024, 1048579, Values::Random, Distribution::Band},
    {"band-1025", 1025, 1048579, Values::Random, Distribution::Band},
    {"cluster-4095", 4095, 1048579, Values::Random, Distribution::Clustered},
    {"cluster-4096", 4096, 1048579, Values::Random, Distribution::Clustered},
    {"cluster-4097", 4097, 1048579, Values::Random, Distribution::Clustered},
    {"stride-31", 31, 1048579, Values::Random, Distribution::Strided},
    {"stride-32", 32, 1048579, Values::Random, Distribution::Strided},
    {"stride-33", 33, 1048579, Values::Random, Distribution::Strided},
    {"stride-8193", 8193, 1048579, Values::Random, Distribution::Strided},
    {"sparse-16M", 257, 16777219},
    {"large-262143", 262143, 1048579},
    {"large-262144", 262144, 1048579},
    {"large-262145", 262145, 1048579},
    {"cancel-band", 8192, 1048579, Values::Cancellation, Distribution::Band},
    {"cancel-cluster", 65536, 1048579, Values::Cancellation, Distribution::Clustered},
    {"cancel-cross-tile", 4097, 65539, Values::StrongCancellation},
    {"wide-131071", 131071, 524291, Values::Random, Distribution::Uniform, true},
    {"wide-131072", 131072, 524291, Values::Random, Distribution::Clustered, true},
    {"wide-131073", 131073, 524291, Values::Random, Distribution::Uniform, true},
    {"wide-infinity", 524289, 1048579, Values::Infinity, Distribution::Uniform, true},
    {"wide-cancellation", 1048577, 1048579, Values::WideCancellation, Distribution::Uniform, true},
    {"wide-finite-overflow", 1048577, 1048579, Values::WideOverflow, Distribution::Uniform, true},
    {"wide-residual", 1048577, 1048579, Values::WideResidual, Distribution::Uniform, true},
};

bool HasNonfiniteValues(const Case &c)
{
    return c.values == Values::Infinity || c.values == Values::OppositeInfinities || c.values == Values::NaN;
}

bool IsCommonCase(const Case &c)
{
    return !c.arch35Only && !HasNonfiniteValues(c) && c.values != Values::StrongCancellation;
}

// Fixed xorshift32 and modulo sampling avoid STL-dependent distribution/shuffle.
uint32_t Next(uint32_t &state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

struct Input {
    std::vector<int64_t> indices;
    std::vector<float> x, y;
    double golden = 0;
};

int64_t StructuredIndex(const Case &c, int64_t i)
{
    if (c.distribution == Distribution::Dense) return i;
    if (c.distribution == Distribution::Band) return (c.size - c.nnz) / 2 + i;
    if (c.distribution == Distribution::Strided) return i * (c.size - 1) / (c.nnz - 1);
    // Four contiguous clusters span the full dense vector.
    const int64_t clusterWidth = (c.nnz + 3) / 4;
    return (i / clusterWidth) * ((c.size - clusterWidth) / 3) + i % clusterWidth;
}

void GenerateIndices(Input &data, const Case &c, bool sorted, uint32_t &state)
{
    data.indices.resize(static_cast<size_t>(c.size));
    std::iota(data.indices.begin(), data.indices.end(), int64_t{0});
    for (int64_t i = 0; i < c.nnz; ++i) {
        const int64_t j = i + Next(state) % (c.size - i);
        std::swap(data.indices[i], data.indices[j]);
    }
    data.indices.resize(static_cast<size_t>(c.nnz));
    if (c.distribution != Distribution::Uniform) {
        // Build unique structured positions, then use the same fixed shuffle
        // for the arch35 unsorted matrix. Common comparisons sort both sides.
        for (int64_t i = 0; i < c.nnz; ++i) {
            data.indices[i] = StructuredIndex(c, i);
        }
        for (int64_t i = c.nnz - 1; i > 0; --i) {
            std::swap(data.indices[i], data.indices[Next(state) % (i + 1)]);
        }
    }
    if (sorted) std::sort(data.indices.begin(), data.indices.end());
}

void GenerateValues(Input &data, const Case &c, uint32_t &state)
{
    data.x.resize(static_cast<size_t>(c.nnz));
    data.y.resize(static_cast<size_t>(c.size));
    // Every value is exactly representable in FP32, FP16 and BF16. Thus the
    // double golden is computed from the actual stored operands for all types.
    for (float &value : data.y) {
        value = static_cast<float>(static_cast<int>(Next(state) % 255) - 127) / 128;
    }
    for (int64_t i = 0; i < c.nnz; ++i) {
        data.x[i] = static_cast<float>(static_cast<int>(Next(state) % 255) - 127) / 128;
        if (c.values == Values::Cancellation) {
            // Exact pairs of large opposite products leave a small nonzero
            // remainder: relative-error-only checks would be unsuitable here.
            data.y[data.indices[i]] = 1;
            data.x[i] = i % 4 == 0 ? 64.0f : i % 4 == 1 ? 1.0f / 128 :
                        i % 4 == 2 ? -64.0f : -1.0f / 128;
        }
    }
    if (c.values == Values::Cancellation) {
        data.x.back() = 0;
    }
}

void SetSpecialValues(Input &data, const Case &c)
{
    if (c.values == Values::StrongCancellation) {
        std::fill(data.x.begin(), data.x.end(), 0.0F);
        std::fill(data.y.begin(), data.y.end(), 1.0F);
        data.x.front() = 32768.0F;
        data.x[c.nnz / 2] = -32768.0F;
        data.x.back() = 1.0F / 1024;
    }
    if (HasNonfiniteValues(c)) {
        std::fill(data.x.begin(), data.x.end(), 1.0F);
        std::fill(data.y.begin(), data.y.end(), 1.0F);
        data.x.front() = c.values == Values::NaN ? std::nanf("") : INFINITY;
        if (c.values == Values::OppositeInfinities) {
            data.x.back() = -INFINITY;
        }
    }
}

void SetWideValues(Input &data, Values values, aclDataType dtype)
{
    // The nonzero products land in one core tile and one 1024-thread lane.
    constexpr size_t laneStride = 1024;
    std::fill(data.x.begin(), data.x.end(), 0.0F);
    std::fill(data.y.begin(), data.y.end(), 1.0F);
    if (values == Values::WideCancellation) {
        const float magnitude = dtype == ACL_FLOAT16 ? 0x1p15F : 0x1p25F;
        data.x[0] = -magnitude;
        data.x[laneStride] = -1.0F;
        data.x[2 * laneStride] = -1.0F;
        data.x[3 * laneStride] = magnitude;
    } else if (values == Values::WideOverflow) {
        const float magnitude = dtype == ACL_FLOAT16 ? 0x1p15F : 0x1p127F;
        data.x[0] = magnitude;
        data.x[laneStride] = -magnitude;
        data.x[2 * laneStride] = magnitude;
        data.x[3 * laneStride] = -magnitude;
    } else {
        const float low = dtype == ACL_FLOAT16 ? 0x1p6F : 0x1p24F;
        const float high = dtype == ACL_FLOAT16 ? 0x1p15F : 0x1p48F;
        data.x[0] = low;
        data.x[laneStride] = -low;
        data.x[2 * laneStride] = high;
        data.x[3 * laneStride] = -high;
        data.x[4 * laneStride] = 7.0F;
    }
}

Input Generate(const Case &c, bool sorted, aclDataType dtype)
{
    Input data;
    uint32_t state = 0x53505656u;
    GenerateIndices(data, c, sorted, state);
    GenerateValues(data, c, state);
    SetSpecialValues(data, c);
    if (c.values == Values::WideCancellation || c.values == Values::WideOverflow || c.values == Values::WideResidual) {
        SetWideValues(data, c.values, dtype);
    }
    for (int64_t i = 0; i < c.nnz; ++i) {
        data.golden += static_cast<double>(data.x[i]) * data.y[data.indices[i]];
    }
    return data;
}

std::vector<uint8_t> Encode(const std::vector<float> &values, aclDataType dtype)
{
    const size_t width = dtype == ACL_FLOAT ? 4 : 2;
    std::vector<uint8_t> bytes;
    if (values.size() > bytes.max_size() / width) throw std::length_error("encoded values too large");
    bytes.resize(values.size() * width);
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t bits;
        const auto *source = reinterpret_cast<const unsigned char *>(&values[i]);
        std::copy_n(source, sizeof(bits), reinterpret_cast<unsigned char *>(&bits));
        if (dtype == ACL_FLOAT) {
            std::copy_n(source, sizeof(bits), bytes.data() + 4 * i);
        } else {
            // Inputs are exact normal dyadics (or zero), not arbitrary floats.
            const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
            uint16_t word = static_cast<uint16_t>(bits >> 16);
            if (dtype == ACL_FLOAT16) {
                if (!std::isfinite(values[i])) {
                    word = sign | (std::isnan(values[i]) ? 0x7e00 : 0x7c00);
                } else {
                    word = values[i] == 0 ? sign : static_cast<uint16_t>(sign |
                        ((((bits >> 23) & 255) - 112) << 10) | ((bits >> 13) & 1023));
                }
            }
            const auto *encoded = reinterpret_cast<const unsigned char *>(&word);
            std::copy_n(encoded, sizeof(word), bytes.data() + 2 * i);
        }
    }
    return bytes;
}

struct Runtime {
    bool initialized = false;
    bool device = false;
    ~Runtime()
    {
        if (device) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

struct Resources {
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, stop = nullptr;
    aclsparseHandle_t handle = nullptr;
    aclsparseSpVecDescr_t x = nullptr;
    aclsparseDnVecDescr_t y = nullptr;
    std::vector<void *> buffers;
    ~Resources()
    {
        if (stream) aclrtSynchronizeStream(stream);
        if (start) aclrtDestroyEvent(start);
        if (stop) aclrtDestroyEvent(stop);
        if (x) aclsparseDestroySpVec(x);
        if (y) aclsparseDestroyDnVec(y);
        if (handle) aclsparseDestroy(handle);
        for (void *buffer : buffers) aclrtFree(buffer);
        if (stream) aclrtDestroyStream(stream);
    }
    void *Upload(const void *host, size_t bytes)
    {
        void *device = nullptr;
        SPVV_CHECK(aclrtMalloc(&device, std::max<size_t>(bytes, 4), ACL_MEM_MALLOC_HUGE_FIRST));
        buffers.push_back(device);
        if (bytes) SPVV_CHECK(aclrtMemcpy(device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return device;
    }
};

void Verify(float actual, double golden, const char *phase)
{
    if (!std::isfinite(golden)) {
        if ((std::isnan(actual) && std::isnan(golden)) || static_cast<double>(actual) == golden) {
            return;
        }
        throw std::runtime_error("SpVV nonfinite classification or infinity sign mismatch");
    }
    // Output/compute dtype is FP32 for all inputs. float_compute.md standard:
    // A scalar must pass individually and satisfy the dynamic absolute cap.
    const double error = std::abs(static_cast<double>(actual) - golden);
    const double limit = std::ldexp(1.0, -16) + std::ldexp(1.0, -10) * std::abs(golden);
    const float magnitude = std::abs(static_cast<float>(golden));
    const double ulp = static_cast<double>(std::nextafter(magnitude, INFINITY)) - magnitude;
    if (!std::isfinite(actual) || error > limit || error > std::max(0.01, 32 * ulp)) {
        std::fprintf(stderr, "%s actual=%.9g golden=%.17g abs_error=%.9g mixed_limit=%.9g\n",
                     phase, actual, golden, error, limit);
        throw std::runtime_error("SpVV precision failure");
    }
}

bool IsComplexCase(const Case &c)
{
    const std::string_view name(c.name);
    return name == "empty-size" || name == "empty" || name == "singleton" || name == "tail-33" ||
        name == "tail-257" || name == "cancel-cross-tile" || name == "stride-8193" || name == "large-tail";
}

struct ComplexInput {
    std::vector<int32_t> indices32;
    std::vector<int64_t> indices64;
    std::vector<aclsparseComplex> x, y;
    std::complex<double> ordinary{}, conjugated{};
};

ComplexInput GenerateComplex(const Case &c, int base)
{
    Input real = Generate(c, false, ACL_FLOAT);
    ComplexInput data;
    data.indices64 = std::move(real.indices);
    data.indices32.resize(data.indices64.size());
    data.x.resize(real.x.size());
    data.y.resize(real.y.size());
    uint32_t state = 0x434F4D50U;
    const auto imag = [&]() { return static_cast<float>(static_cast<int>(Next(state) % 255) - 127) / 128; };
    for (size_t i = 0; i < data.y.size(); ++i) {
        data.y[i] = {real.y[i], c.values == Values::StrongCancellation ? 0.5F : imag()};
    }
    const bool productCancellation = c.nnz == 33;
    const bool productOverflow = c.nnz == 1 && base == 1;
    if (productCancellation) {
        data.y[data.indices64.front()] = {4097.0F, 4098.0F};
    }
    if (productOverflow) {
        data.y[data.indices64.front()] = {0x1p64F, 0x1p62F};
    }
    for (size_t i = 0; i < data.x.size(); ++i) {
        auto &value = data.x[i];
        value = {real.x[i], c.values == Values::StrongCancellation ? -0.5F * real.x[i] : imag()};
        if (productCancellation) {
            // The exact first real component is 4097^2 - 4096*4098 = 1.
            value = i == 0 ? aclsparseComplex{4097.0F, 4096.0F} : aclsparseComplex{};
        }
        if (productOverflow) {
            // The exact real component fits in FP32 although 2^128 does not.
            value = {0x1p64F, 0x1p62F};
        }
        const auto &dense = data.y[data.indices64[i]];
        const std::complex<double> a(value.x, value.y), b(dense.x, dense.y);
        data.ordinary += a * b;
        data.conjugated += std::conj(a) * b;
        data.indices64[i] += base;
        data.indices32[i] = static_cast<int32_t>(data.indices64[i]);
    }
    return data;
}

double ComplexGoldenComponent(double value)
{
    // Round to infinity at the FP32 overflow threshold, including the midpoint.
    constexpr double overflow = 0x1.ffffffp127;
    if (std::abs(value) >= overflow) return std::copysign(INFINITY, value);
    constexpr double largest = std::numeric_limits<float>::max();
    return std::clamp(value, -largest, largest);
}

size_t RunComplex(const Case &c, bool index64, int base, bool conjugateOnly)
{
    const auto data = GenerateComplex(c, base);
    Resources r;
    void *indices = index64 ? r.Upload(data.indices64.data(), data.indices64.size() * sizeof(int64_t)) :
                              r.Upload(data.indices32.data(), data.indices32.size() * sizeof(int32_t));
    void *sparse = r.Upload(data.x.data(), data.x.size() * sizeof(aclsparseComplex));
    void *dense = r.Upload(data.y.data(), data.y.size() * sizeof(aclsparseComplex));
    const aclsparseComplex sentinel[] = {{12345.0F, -12345.0F}, {42.0F, -42.0F}};
    void *result = r.Upload(sentinel, sizeof(sentinel));
    SPVV_CHECK(aclrtCreateStream(&r.stream));
    SPVV_CHECK(aclsparseCreate(&r.handle));
    SPVV_CHECK(aclsparseSetStream(r.handle, r.stream));
    SPVV_CHECK(aclsparseCreateSpVec(&r.x, c.size, c.nnz, c.nnz ? indices : nullptr,
        c.nnz ? sparse : nullptr, index64 ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I,
        base ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO, ACL_COMPLEX64));
    SPVV_CHECK(aclsparseCreateDnVec(&r.y, c.size, dense, ACL_COMPLEX64));
    if (aclsparseSpvv(r.handle, ACL_SPARSE_OP_NON_TRANSPOSE, r.x, r.y, result, ACL_FLOAT) !=
        ACL_SPARSE_STATUS_NOT_SUPPORTED) {
        throw std::runtime_error("complex64 SpVV accepted an FP32 output type");
    }
    for (auto op : {ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_CONJUGATE_TRANSPOSE}) {
        if (conjugateOnly && op == ACL_SPARSE_OP_NON_TRANSPOSE) continue;
        SPVV_CHECK(aclsparseSpvv(r.handle, op, r.x, r.y, result, ACL_COMPLEX64));
        SPVV_CHECK(aclrtSynchronizeStream(r.stream));
        aclsparseComplex actual[2];
        SPVV_CHECK(aclrtMemcpy(actual, sizeof(actual), result, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST));
        const auto golden = op == ACL_SPARSE_OP_NON_TRANSPOSE ? data.ordinary : data.conjugated;
        Verify(actual[0].x, ComplexGoldenComponent(golden.real()), "complex64 real");
        Verify(actual[0].y, ComplexGoldenComponent(golden.imag()), "complex64 imaginary");
        if (actual[1].x != sentinel[1].x || actual[1].y != sentinel[1].y) {
            throw std::runtime_error("complex64 SpVV wrote past its output scalar");
        }
    }
    return conjugateOnly ? 1 : 2;
}

void PrepareRealResources(Resources &r, Input &data, const Case &c, aclDataType dtype,
                          bool index64, int base, void *&x, void *&result)
{
    auto xb = Encode(data.x, dtype), yb = Encode(data.y, dtype);
    std::vector<int32_t> i32;
    for (int64_t &index : data.indices) {
        index += base;
        i32.push_back(static_cast<int32_t>(index));
    }
    void *indices = index64 ? r.Upload(data.indices.data(), data.indices.size() * 8) :
                              r.Upload(i32.data(), i32.size() * 4);
    x = r.Upload(xb.data(), xb.size());
    void *y = r.Upload(yb.data(), yb.size());
    float sentinel = 12345;
    result = r.Upload(&sentinel, sizeof(sentinel));
    SPVV_CHECK(aclrtCreateStream(&r.stream));
    SPVV_CHECK(aclsparseCreate(&r.handle));
    SPVV_CHECK(aclsparseSetStream(r.handle, r.stream));
    SPVV_CHECK(aclsparseCreateSpVec(&r.x, c.size, c.nnz, c.nnz ? indices : nullptr,
        c.nnz ? x : nullptr, index64 ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I,
        base ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO, dtype));
    SPVV_CHECK(aclsparseCreateDnVec(&r.y, c.size, y, dtype));
}

template <class Launch> float MeasureBatch(Resources &r, int batchSize, Launch launch)
{
    if (batchSize <= 0) throw std::runtime_error("invalid timing counts");
    SPVV_CHECK(aclrtRecordEvent(r.start, r.stream));
    for (int j = 0; j < batchSize; ++j) launch();
    SPVV_CHECK(aclrtRecordEvent(r.stop, r.stream));
    SPVV_CHECK(aclrtSynchronizeEvent(r.stop));
    float ms = 0;
    SPVV_CHECK(aclrtEventElapsedTime(&ms, r.start, r.stop));
    return ms * 1000 / std::max(batchSize, 1);
}

void PrintTimings(const Case &c, aclDataType dtype, bool index64, int base, bool conjugate,
                  bool sorted, int iterations, int warmup, int batchSize,
                  std::vector<float> &timings, double golden)
{
    if (iterations <= 0 || timings.empty()) throw std::runtime_error("invalid timing counts");
    std::sort(timings.begin(), timings.end());
    double total = std::accumulate(timings.begin(), timings.end(), 0.0);
    std::printf("%s,%lld,%lld,%s,i%d,%d,%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.17g,PASS\n",
        c.name, static_cast<long long>(c.nnz), static_cast<long long>(c.size),
        dtype == ACL_FLOAT ? "fp32" : dtype == ACL_FLOAT16 ? "fp16" : "bf16",
        index64 ? 64 : 32, base, conjugate ? "conjugate" : "nontranspose",
        sorted ? "sorted" : "unsorted", warmup, iterations, batchSize,
        timings.front(), timings[timings.size() / 2], total / std::max(iterations, 1), golden);
}

void ReadRealResult(Resources &r, void *result, const char *phase, double golden)
{
    SPVV_CHECK(aclrtSynchronizeStream(r.stream));
    float actual;
    SPVV_CHECK(aclrtMemcpy(&actual, sizeof(actual), result, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST));
    Verify(actual, golden, phase);
}

void PrepareReplay(Input &data, aclDataType dtype, void *x, void *result)
{
    // Mutate completed operands to catch stale output and result accumulation.
    if (!data.x.empty()) {
        for (float &value : data.x) value = -value;
        auto changed = Encode(data.x, dtype);
        SPVV_CHECK(aclrtMemcpy(x, changed.size(), changed.data(), changed.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    }
    const float sentinel = 12345;
    SPVV_CHECK(aclrtMemcpy(result, sizeof(sentinel), &sentinel, sizeof(sentinel), ACL_MEMCPY_HOST_TO_DEVICE));
}

void Run(const Case &c, aclDataType dtype, bool index64, int base,
         bool conjugate, bool sorted, int iterations, int warmup, int batchSize,
         int primeIterations, bool &suitePrimed)
{
    Input data = Generate(c, sorted, dtype);
    Resources r;
    void *x = nullptr, *result = nullptr;
    PrepareRealResources(r, data, c, dtype, index64, base, x, result);
    const auto op = conjugate ? ACL_SPARSE_OP_CONJUGATE_TRANSPOSE : ACL_SPARSE_OP_NON_TRANSPOSE;
    auto launch = [&]() {
        SPVV_CHECK(aclsparseSpvv(r.handle, op, r.x, r.y, result, ACL_FLOAT));
    };
    launch(); // No warmup: validate first dispatch, including zero-nnz output.
    ReadRealResult(r, result, "first-use", data.golden);
    PrepareReplay(data, dtype, x, result);
    launch();
    ReadRealResult(r, result, "current-input", -data.golden);
    for (int i = 0; i < warmup; ++i) launch();
    SPVV_CHECK(aclrtSynchronizeStream(r.stream));
    SPVV_CHECK(aclrtCreateEvent(&r.start));
    SPVV_CHECK(aclrtCreateEvent(&r.stop));
    // Prime empty/nonempty event/dispatch paths per dtype/index/base suite, after
    // cold first-use correctness checks. Both architectures use this protocol.
    // Discard only these explicitly identified priming samples, never a case.
    if (!suitePrimed) {
        for (int i = 0; i < primeIterations; ++i) MeasureBatch(r, batchSize, launch);
        ReadRealResult(r, result, "suite-prime", -data.golden);
        suitePrimed = true;
    }
    std::vector<float> timings;
    if (iterations <= 0) throw std::runtime_error("invalid timing counts");
    for (int i = 0; i < iterations; ++i) {
        timings.push_back(MeasureBatch(r, batchSize, launch));
    }
    ReadRealResult(r, result, "replay", -data.golden);
    PrintTimings(c, dtype, index64, base, conjugate, sorted, iterations, warmup, batchSize, timings, -data.golden);
}

struct Options {
    bool common = false, conjugate = false, smoke = false;
    int iterations = 20, warmup = 5, batchSize = 1, primeIterations = 5;
    std::vector<std::string> selectedCases;
};

bool IsSelected(const Case &c, const Options &options)
{
    const auto &selected = options.selectedCases;
    return selected.empty() || std::find(selected.begin(), selected.end(), c.name) != selected.end();
}

bool IsIncluded(const Case &c, const Options &options)
{
    return !(options.smoke && c.size > 8192) && !(options.common && !IsCommonCase(c)) &&
        !(options.conjugate && !IsComplexCase(c));
}

void ValidateOptions(const Options &options)
{
    if (options.iterations <= 0 || options.warmup < 0 || options.batchSize <= 0 || options.primeIterations < 0) {
        throw std::runtime_error("invalid timing counts");
    }
    if (options.common && options.conjugate) throw std::runtime_error("arch22 common subset requires NON_TRANSPOSE");
    for (const auto &name : options.selectedCases) {
        const auto found = std::find_if(std::begin(cases), std::end(cases),
            [&](const Case &c) { return name == c.name; });
        if (found == std::end(cases)) throw std::runtime_error("unknown case: " + name);
        if (!IsIncluded(*found, options)) {
            throw std::runtime_error("selected case excluded by suite options: " + name);
        }
    }
}

Options ParseOptions(int argc, char **argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--arch22-common") options.common = true;
        else if (arg == "--conjugate") options.conjugate = true;
        else if (arg == "--smoke") options.smoke = true;
        else if (arg == "--iterations" && i + 1 < argc) options.iterations = std::stoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) options.warmup = std::stoi(argv[++i]);
        else if (arg == "--batch-size" && i + 1 < argc) options.batchSize = std::stoi(argv[++i]);
        else if (arg == "--prime-iterations" && i + 1 < argc) options.primeIterations = std::stoi(argv[++i]);
        else if (arg == "--case" && i + 1 < argc) options.selectedCases.emplace_back(argv[++i]);
        else throw std::runtime_error("unknown/incomplete option: " + arg);
    }
    const char *presmoke = std::getenv("SPARSE_TEST_PRESMOKE");
    options.smoke = options.smoke || (presmoke && std::strcmp(presmoke, "1") == 0);
    ValidateOptions(options);
    return options;
}

void RunRealSuite(const Options &options, aclDataType dtype, bool index64, int base)
{
    bool suitePrimed[2] = {false, false};
    for (const auto &c : cases) {
        if (!IsSelected(c, options) || !IsIncluded(c, options)) continue;
        Run(c, dtype, index64, base, false, options.common, options.iterations, options.warmup,
            options.batchSize, options.primeIterations, suitePrimed[c.nnz != 0]);
    }
}

void RunRealSuites(const Options &options)
{
    if (options.conjugate) return;
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        if (options.common && dtype == ACL_BF16) continue;
        for (int index64 = 0; index64 <= (options.common ? 0 : 1); ++index64) {
            for (int base = 0; base <= (options.common ? 0 : 1); ++base) {
                RunRealSuite(options, dtype, index64 != 0, base);
            }
        }
    }
}

void RunComplexSuites(const Options &options)
{
    if (options.common) return;
    size_t complexChecks = 0;
    for (const auto &c : cases) {
        if (!IsComplexCase(c) || !IsIncluded(c, options) || !IsSelected(c, options)) continue;
        for (int index64 = 0; index64 <= 1; ++index64) {
            for (int base = 0; base <= 1; ++base) {
                complexChecks += RunComplex(c, index64 != 0, base, options.conjugate);
            }
        }
    }
    std::fprintf(stderr, "SpVV complex64 checks passed: %zu\n", complexChecks);
}
} // namespace

int main(int argc, char **argv)
{
    try {
        // Default arch35 matrix; --arch22-common uses only the shared legacy ABI subset.
        const Options options = ParseOptions(argc, argv);
        Runtime runtime;
        SPVV_CHECK(aclInit(nullptr));
        runtime.initialized = true;
        SPVV_CHECK(aclrtSetDevice(0));
        runtime.device = true;
        std::fprintf(stderr, "SpVV suite priming: %d event batches per empty/nonempty dtype/index/base path, "
                     "batch_size=%d\n", options.primeIterations, options.batchSize);
        std::puts("case,nnz,size,dtype,index,base,op,order,warmup,iterations,batch_size,"
                  "min_us,median_us,mean_us,golden,status");
        RunRealSuites(options);
        RunComplexSuites(options);
        return EXIT_SUCCESS;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SpVV fixture failed: %s\n", error.what());
        return EXIT_FAILURE;
    }
}
