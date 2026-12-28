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

// Functional test for aclsparseAxpyi (arch35, Ascend 950PR/950DT).
//
//   1. dtype coverage: FP32 / FP16 / BF16
//   2. index coverage: INDEX_32I / INDEX_64I, index base ZERO / ONE
//   3. shape coverage: tiny, unaligned tails, multi-core, large scale
//   4. degenerate inputs: nnz = 0, alpha = 0, negative alpha, size = 1
//   5. error contract: null handle/alpha, dtype mismatch, size overflow
//   6. grid-stride boundary: nnz up to UINT32_MAX, coverage and loop exit
//
// Reference: FP64 accumulation, rounded once to the stored dtype — the kernel
// does its arithmetic in FP32 and rounds once, so this matches bit-for-bit up
// to one ulp.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <numeric>

#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include "../../../sparse/axpyi/arch35/axpyi_tiling_data.h"
#include "../../../sparse/axpyi/torch_extension/csrc/axpyi_alpha.h"
#include "../../frame/presmoke.h"

namespace {

// Handle 绑定的执行 stream；RunCase 里的同步必须等这一条，而不是默认流。
aclrtStream g_stream = nullptr;

inline float BitsToFloat(uint32_t bits)
{
    return *reinterpret_cast<const float *>(&bits);
}

inline uint32_t FloatToBits(float value)
{
    return *reinterpret_cast<const uint32_t *>(&value);
}

// ---------------------------------------------------------------------------
// Element conversions (same rounding rules as the kernel / the ACL converters)
// ---------------------------------------------------------------------------

uint32_t ElemBytes(aclDataType type)
{
    if (type == ACL_FLOAT) {
        return 4;
    }
    if (type == ACL_FLOAT16 || type == ACL_BF16) {
        return 2;
    }
    return 0;
}

float F16ToF32(uint16_t bits)
{
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
    const uint32_t exponent = (static_cast<uint32_t>(bits) & 0x7C00u) >> 10;
    const uint32_t mantissa = static_cast<uint32_t>(bits) & 0x03FFu;
    float value = 0.0f;
    if (exponent == 0x1Fu) {
        const uint32_t wide = sign | 0x7F800000u | (mantissa << 13);
        value = BitsToFloat(wide);
    } else if (exponent == 0) {
        value = static_cast<float>(mantissa) * 5.96046448e-8f;
        value = ((bits & 0x8000u) != 0) ? -value : value;
    } else {
        const uint32_t wide = sign | ((exponent + 112u) << 23) | (mantissa << 13);
        value = BitsToFloat(wide);
    }
    return value;
}

uint16_t F32ToF16(float value)
{
    const uint32_t bits = FloatToBits(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    if (absBits > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
    }
    if (absBits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absBits < 0x38800000u) {
        // Subnormal half: scale by 2^24 and round to nearest even.
        const float scaled = BitsToFloat(absBits) * 16777216.0f;
        uint32_t v = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(v);
        if (frac > 0.5f || (frac == 0.5f && (v & 1u) != 0u)) {
            ++v;
        }
        v = v > 0x400u ? 0x400u : v;
        return static_cast<uint16_t>(sign | v);
    }
    uint32_t mant = (absBits & 0x7FFFFFu) + 0x0FFFu + ((absBits >> 13) & 1u);
    uint32_t exp = (absBits >> 23) - 112u;
    if ((mant & 0x800000u) != 0u) {
        mant = 0;
        exp += 1u;
    }
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

float BF16ToF32(uint16_t bits)
{
    return BitsToFloat(static_cast<uint32_t>(bits) << 16);
}

uint16_t F32ToBF16(float value)
{
    const uint32_t bits = FloatToBits(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // keep NaN non-zero
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

void StoreElem(aclDataType type, float value, void* dst)
{
    switch (type) {
        case ACL_FLOAT:
            *reinterpret_cast<float*>(dst) = value;
            break;
        case ACL_FLOAT16:
            *reinterpret_cast<uint16_t*>(dst) = F32ToF16(value);
            break;
        default:
            *reinterpret_cast<uint16_t*>(dst) = F32ToBF16(value);
            break;
    }
}

float LoadElem(aclDataType type, const void* src)
{
    switch (type) {
        case ACL_FLOAT:
            return *reinterpret_cast<const float*>(src);
        case ACL_FLOAT16:
            return F16ToF32(*reinterpret_cast<const uint16_t*>(src));
        default:
            return BF16ToF32(*reinterpret_cast<const uint16_t*>(src));
    }
}

// Task-book tolerances.
void Tolerance(aclDataType type, double* atol, double* rtol)
{
    switch (type) {
        case ACL_FLOAT:
            *atol = 1e-5;
            *rtol = 1e-4;
            break;
        case ACL_FLOAT16:
            *atol = 1e-3;
            *rtol = 1e-3;
            break;
        default:
            *atol = 5e-3;
            *rtol = 5e-3;
            break;
    }
}

const char* TypeName(aclDataType type)
{
    switch (type) {
        case ACL_FLOAT:
            return "fp32";
        case ACL_FLOAT16:
            return "fp16";
        default:
            return "bf16";
    }
}

// ---------------------------------------------------------------------------
// Device buffers + descriptors with RAII, so CHECK_* style early exits still
// release everything.
// ---------------------------------------------------------------------------

struct Resources {
    void *dIdx = nullptr;
    void *dVal = nullptr;
    void *dY = nullptr;
    aclsparseSpVecDescr_t spVec = nullptr;
    aclsparseDnVecDescr_t dnVec = nullptr;

    ~Resources()
    {
        if (spVec != nullptr) {
            aclsparseDestroySpVec(spVec);
        }
        if (dnVec != nullptr) {
            aclsparseDestroyDnVec(dnVec);
        }
        if (dIdx != nullptr) {
            aclrtFree(dIdx);
        }
        if (dVal != nullptr) {
            aclrtFree(dVal);
        }
        if (dY != nullptr) {
            aclrtFree(dY);
        }
    }
};

#define CHECK_ACL_CALL(expr, msg)                                                      \
    do {                                                                               \
        aclError _ret = (expr);                                                        \
        if (_ret != ACL_SUCCESS) {                                                      \
            fprintf(stderr, "  [FAIL] %s: ACL error %d at %s:%d\n", (msg),             \
                static_cast<int>(_ret), __FILE__, __LINE__);                           \
            return false;                                                              \
        }                                                                              \
    } while (0)

// ---------------------------------------------------------------------------
// Host data preparation and device upload helpers.
// ---------------------------------------------------------------------------

struct HostCase {
    std::vector<int64_t> hostIdx;
    std::vector<uint8_t> hostIdxBytes;
    std::vector<uint8_t> hostVal;
    std::vector<uint8_t> hostY;
    std::vector<double> ref;
};

void FillRandomBytes(std::vector<uint8_t>& dst, aclDataType valueType, int64_t count,
    uint32_t elemBytes, std::mt19937& rng, std::uniform_real_distribution<float>& dist)
{
    dst.resize(static_cast<size_t>(count) * elemBytes);
    for (int64_t i = 0; i < count; ++i) {
        StoreElem(valueType, dist(rng), dst.data() + static_cast<size_t>(i) * elemBytes);
    }
}

void PackIndices(HostCase& c, int64_t nnz, aclsparseIndexType_t idxType,
    aclsparseIndexBase_t idxBase)
{
    const size_t idxBytes = static_cast<size_t>(nnz) * (idxType == ACL_SPARSE_INDEX_64I ? 8u : 4u);
    c.hostIdxBytes.assign(idxBytes == 0 ? 8u : idxBytes, 0);
    for (int64_t i = 0; i < nnz; ++i) {
        const int64_t value = c.hostIdx[static_cast<size_t>(i)] +
            (idxBase == ACL_SPARSE_INDEX_BASE_ONE ? 1 : 0);
        if (idxType == ACL_SPARSE_INDEX_64I) {
            reinterpret_cast<int64_t*>(c.hostIdxBytes.data())[i] = value;
        } else {
            reinterpret_cast<int32_t*>(c.hostIdxBytes.data())[i] = static_cast<int32_t>(value);
        }
    }
}

bool BuildCase(HostCase& c, const char* name, int64_t n, int64_t nnz, aclDataType valueType,
    aclsparseIndexType_t idxType, aclsparseIndexBase_t idxBase, float alpha, uint32_t seed)
{
    const uint32_t elemBytes = ElemBytes(valueType);
    if (elemBytes == 0) {
        fprintf(stderr, "  [FAIL] %s: unsupported value type\n", name);
        return false;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Distinct, deliberately unsorted indices in [base, base + n).
    c.hostIdx.resize(static_cast<size_t>(n > 0 ? n : 1));
    std::iota(c.hostIdx.begin(), c.hostIdx.end(), static_cast<int64_t>(0));
    std::shuffle(c.hostIdx.begin(), c.hostIdx.end(), rng);
    c.hostIdx.resize(static_cast<size_t>(nnz));

    FillRandomBytes(c.hostVal, valueType, nnz, elemBytes, rng, dist);
    FillRandomBytes(c.hostY, valueType, n, elemBytes, rng, dist);

    // FP64 reference: y[idx[i]] += alpha * x[i], rounded once to the value type.
    c.ref.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        c.ref[static_cast<size_t>(i)] = static_cast<double>(
            LoadElem(valueType, c.hostY.data() + static_cast<size_t>(i) * elemBytes));
    }
    for (int64_t i = 0; i < nnz; ++i) {
        const double x = static_cast<double>(
            LoadElem(valueType, c.hostVal.data() + static_cast<size_t>(i) * elemBytes));
        c.ref[static_cast<size_t>(c.hostIdx[static_cast<size_t>(i)])] += static_cast<double>(alpha) * x;
    }
    PackIndices(c, nnz, idxType, idxBase);
    return true;
}

bool BuildMixedCase(HostCase& c, const char* name, int64_t n, int64_t nnz, aclDataType valueType,
    aclsparseIndexType_t idxType, float alpha, uint32_t seed)
{
    const uint32_t valBytes = ElemBytes(valueType);
    if (valBytes != 2) {
        fprintf(stderr, "  [FAIL] %s: mixed case expects a 2-byte x_val\n", name);
        return false;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    c.hostIdx.resize(static_cast<size_t>(n));
    std::iota(c.hostIdx.begin(), c.hostIdx.end(), static_cast<int64_t>(0));
    std::shuffle(c.hostIdx.begin(), c.hostIdx.end(), rng);
    c.hostIdx.resize(static_cast<size_t>(nnz));

    FillRandomBytes(c.hostVal, valueType, nnz, valBytes, rng, dist);
    FillRandomBytes(c.hostY, ACL_FLOAT, n, sizeof(float), rng, dist);
    c.ref.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        c.ref[static_cast<size_t>(i)] = static_cast<double>(
            LoadElem(ACL_FLOAT, c.hostY.data() + static_cast<size_t>(i) * sizeof(float)));
    }
    for (int64_t i = 0; i < nnz; ++i) {
        const double x = static_cast<double>(
            LoadElem(valueType, c.hostVal.data() + static_cast<size_t>(i) * valBytes));
        c.ref[static_cast<size_t>(c.hostIdx[static_cast<size_t>(i)])] += static_cast<double>(alpha) * x;
    }
    PackIndices(c, nnz, idxType, ACL_SPARSE_INDEX_BASE_ZERO);
    return true;
}

bool PrepareDevice(Resources& res, const HostCase& c, const char* name, int64_t n, int64_t nnz,
    uint32_t valElemBytes, uint32_t yElemBytes)
{
    const size_t idxBytes = c.hostIdxBytes.size();
    const size_t valBytes = static_cast<size_t>(nnz) * valElemBytes;
    const size_t yBytes = static_cast<size_t>(n) * yElemBytes;
    CHECK_ACL_CALL(aclrtMalloc(&res.dIdx, idxBytes == 0 ? 8u : idxBytes, ACL_MEM_MALLOC_HUGE_FIRST), name);
    CHECK_ACL_CALL(aclrtMalloc(&res.dVal, valBytes == 0 ? valElemBytes : valBytes,
        ACL_MEM_MALLOC_HUGE_FIRST), name);
    CHECK_ACL_CALL(aclrtMalloc(&res.dY, yBytes, ACL_MEM_MALLOC_HUGE_FIRST), name);
    if (nnz > 0) {
        CHECK_ACL_CALL(aclrtMemcpy(res.dIdx, idxBytes, c.hostIdxBytes.data(), idxBytes,
            ACL_MEMCPY_HOST_TO_DEVICE), name);
        CHECK_ACL_CALL(aclrtMemcpy(res.dVal, valBytes, c.hostVal.data(), valBytes,
            ACL_MEMCPY_HOST_TO_DEVICE), name);
    }
    CHECK_ACL_CALL(aclrtMemcpy(res.dY, yBytes, c.hostY.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE), name);
    return true;
}

bool CreateDescriptors(Resources& res, const char* name, int64_t n, int64_t nnz,
    aclDataType xType, aclDataType yType, aclsparseIndexType_t idxType, aclsparseIndexBase_t idxBase)
{
    aclsparseStatus_t st = aclsparseCreateSpVec(&res.spVec, n, nnz, res.dIdx, res.dVal, idxType,
        idxBase, xType);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: aclsparseCreateSpVec -> %d\n", name, static_cast<int>(st));
        return false;
    }
    st = aclsparseCreateDnVec(&res.dnVec, n, res.dY, yType);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: aclsparseCreateDnVec -> %d\n", name, static_cast<int>(st));
        return false;
    }
    return true;
}

bool VerifyOutput(const char* name, int64_t n, int64_t nnz, const HostCase& c, const Resources& res,
    aclDataType outType, double atol, double rtol, const std::string& tag)
{
    const uint32_t outBytes = ElemBytes(outType);
    std::vector<uint8_t> actual(static_cast<size_t>(n) * outBytes);
    CHECK_ACL_CALL(aclrtSynchronizeStream(g_stream), name);
    CHECK_ACL_CALL(aclrtMemcpy(actual.data(), actual.size(), res.dY, actual.size(),
        ACL_MEMCPY_DEVICE_TO_HOST), name);

    int64_t mismatches = 0;
    double worst = 0.0;
    int64_t worstIdx = -1;
    for (int64_t i = 0; i < n; ++i) {
        const double got = static_cast<double>(
            LoadElem(outType, actual.data() + static_cast<size_t>(i) * outBytes));
        const double want = c.ref[static_cast<size_t>(i)];
        const bool bad = std::isnan(want) ? !std::isnan(got) : (got != got ||
            std::fabs(got - want) > atol + rtol * std::fabs(want));
        if (bad) {
            ++mismatches;
            const double diff = std::fabs(got - want);
            if (diff > worst || std::isnan(diff)) {
                worst = diff;
                worstIdx = i;
            }
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "  [FAIL] %s: %lld/%lld elements out of tolerance, worst %.6g at %lld\n",
            name, static_cast<long long>(mismatches), static_cast<long long>(n), worst,
            static_cast<long long>(worstIdx));
        return false;
    }
    printf("  [ OK ] %-52s n=%-8lld nnz=%-7lld %s\n", name, static_cast<long long>(n),
        static_cast<long long>(nnz), tag.c_str());
    return true;
}

// ---------------------------------------------------------------------------
// One functional case.
// ---------------------------------------------------------------------------

bool RunCase(aclsparseHandle_t handle, const char* name, int64_t n, int64_t nnz,
    aclDataType valueType, aclsparseIndexType_t idxType, aclsparseIndexBase_t idxBase,
    float alpha, uint32_t seed)
{
    HostCase c;
    if (!BuildCase(c, name, n, nnz, valueType, idxType, idxBase, alpha, seed)) {
        return false;
    }
    const uint32_t elemBytes = ElemBytes(valueType);
    Resources res;
    if (!PrepareDevice(res, c, name, n, nnz, elemBytes, elemBytes)) {
        return false;
    }
    if (!CreateDescriptors(res, name, n, nnz, valueType, valueType, idxType, idxBase)) {
        return false;
    }
    float hostAlpha = alpha;
    StoreElem(valueType, alpha, &hostAlpha);  // alpha is passed in the value type
    aclsparseStatus_t st = aclsparseAxpyi(handle, &hostAlpha, res.spVec, res.dnVec, idxBase);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: aclsparseAxpyi -> %d\n", name, static_cast<int>(st));
        return false;
    }
    double atol = 0.0;
    double rtol = 0.0;
    Tolerance(valueType, &atol, &rtol);
    const std::string tag = std::string(TypeName(valueType)) +
        (idxType == ACL_SPARSE_INDEX_64I ? "/i64" : "/i32");
    return VerifyOutput(name, n, nnz, c, res, valueType, atol, rtol, tag);
}

// Mixed accumulation path: 2-byte x_val promotes to FP32 in the kernel and
// accumulates into an FP32 dense vector with a host FP32 alpha.
bool RunMixedFp32Case(aclsparseHandle_t handle, const char* name, int64_t n, int64_t nnz,
    aclDataType valueType, aclsparseIndexType_t idxType, float alpha, uint32_t seed)
{
    HostCase c;
    if (!BuildMixedCase(c, name, n, nnz, valueType, idxType, alpha, seed)) {
        return false;
    }
    const uint32_t valBytes = ElemBytes(valueType);
    Resources res;
    if (!PrepareDevice(res, c, name, n, nnz, valBytes, sizeof(float))) {
        return false;
    }
    if (!CreateDescriptors(res, name, n, nnz, valueType, ACL_FLOAT, idxType,
        ACL_SPARSE_INDEX_BASE_ZERO)) {
        return false;
    }
    float hostAlpha = alpha;
    aclsparseStatus_t st = aclsparseAxpyi(handle, &hostAlpha, res.spVec, res.dnVec,
        ACL_SPARSE_INDEX_BASE_ZERO);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: aclsparseAxpyi -> %d\n", name, static_cast<int>(st));
        return false;
    }
    const std::string tag = std::string(TypeName(valueType)) + "->fp32/" +
        (idxType == ACL_SPARSE_INDEX_64I ? "i64" : "i32");
    return VerifyOutput(name, n, nnz, c, res, ACL_FLOAT, 1e-5, 1e-4, tag);
}

// ---------------------------------------------------------------------------
// Error contract: every call must be rejected with the documented status.
// ---------------------------------------------------------------------------

bool ExpectStatus(const char* name, aclsparseStatus_t got, aclsparseStatus_t want)
{
    if (got != want) {
        fprintf(stderr, "  [FAIL] %s: status %d, expected %d\n", name, static_cast<int>(got),
            static_cast<int>(want));
        return false;
    }
    printf("  [ OK ] %-52s rejected (%d)\n", name, static_cast<int>(got));
    return true;
}

int g_passed = 0;
int g_failed = 0;

void Run(bool ok)
{
    if (ok) {
        ++g_passed;
    } else {
        ++g_failed;
    }
}

void CheckErrorCase(const char* name, aclsparseHandle_t handle, const void* alpha,
    aclsparseConstSpVecDescr_t x, aclsparseDnVecDescr_t y, aclsparseIndexBase_t idxBase,
    aclsparseStatus_t want)
{
    Run(ExpectStatus(name, aclsparseAxpyi(handle, alpha, x, y, idxBase), want));
}

// ---------------------------------------------------------------------------
// Test groups.
// ---------------------------------------------------------------------------

bool InitRuntime(aclrtStream& stream, aclsparseHandle_t& handle)
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        fprintf(stderr, "aclInit failed\n");
        return false;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        fprintf(stderr, "aclrtSetDevice failed\n");
        aclFinalize();
        return false;
    }
    // The operator is asynchronous: it needs a stream bound to the handle.
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        fprintf(stderr, "aclrtCreateStream failed\n");
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }
    g_stream = stream;
    if (aclsparseCreate(&handle) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "aclsparseCreate failed\n");
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }
    if (aclsparseSetStream(handle, stream) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "aclsparseSetStream failed\n");
        aclsparseDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }
    return true;
}

void Teardown(aclrtStream stream, aclsparseHandle_t handle)
{
    aclsparseDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}

void RunDtypeCoverage(aclsparseHandle_t handle)
{
    const aclDataType valueTypes[] = {ACL_FLOAT, ACL_FLOAT16, ACL_BF16};
    const aclsparseIndexType_t idxTypes[] = {ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_64I};
    for (aclDataType vt : valueTypes) {
        for (aclsparseIndexType_t it : idxTypes) {
            const std::string name = std::string("coverage/") + TypeName(vt) +
                (it == ACL_SPARSE_INDEX_64I ? "/i64" : "/i32");
            Run(RunCase(handle, name.c_str(), 100000, 1000, vt, it,
                ACL_SPARSE_INDEX_BASE_ZERO, 1.5f, 11u));
        }
    }
}

void RunShapeCoverage(aclsparseHandle_t handle, bool full)
{
    struct Shape {
        int64_t n;
        int64_t nnz;
    };
    const Shape shapes[] = {
        {1, 1}, {7, 3}, {9, 9}, {1000, 999}, {4097, 4097}, {65537, 3333},
        {1000000, 100000}, {250000, 250000},
    };
    for (const Shape& shape : shapes) {
        if (!full && shape.n > 65537) {
            continue;
        }
        const std::string name = "shape/" + std::to_string(shape.n) + "_" +
            std::to_string(shape.nnz);
        Run(RunCase(handle, name.c_str(), shape.n, shape.nnz, ACL_FLOAT, ACL_SPARSE_INDEX_32I,
            ACL_SPARSE_INDEX_BASE_ZERO, -2.5f, 23u));
    }
}

void RunIndexBaseCases(aclsparseHandle_t handle)
{
    Run(RunCase(handle, "idxbase/one_fp32_i32", 50000, 5000, ACL_FLOAT, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ONE, 0.75f, 31u));
    Run(RunCase(handle, "idxbase/one_fp16_i64", 50000, 5000, ACL_FLOAT16, ACL_SPARSE_INDEX_64I,
        ACL_SPARSE_INDEX_BASE_ONE, 0.75f, 37u));
}

void RunMixedCases(aclsparseHandle_t handle)
{
    Run(RunMixedFp32Case(handle, "mixed/fp16_fp32_i32", 100000, 1000, ACL_FLOAT16,
        ACL_SPARSE_INDEX_32I, 1.5f, 61u));
    Run(RunMixedFp32Case(handle, "mixed/bf16_fp32_i64", 65537, 3333, ACL_BF16,
        ACL_SPARSE_INDEX_64I, -0.75f, 67u));
    // Tile counts 1, 7 and 9: the last Brcb group is partial, so the padded
    // tail of Cast/Muls must be covered.
    Run(RunMixedFp32Case(handle, "mixed/fp16_fp32_tail1", 64, 1, ACL_FLOAT16,
        ACL_SPARSE_INDEX_32I, 1.25f, 71u));
    Run(RunMixedFp32Case(handle, "mixed/fp16_fp32_tail7", 64, 7, ACL_FLOAT16,
        ACL_SPARSE_INDEX_32I, -1.5f, 73u));
    Run(RunMixedFp32Case(handle, "mixed/bf16_fp32_tail9", 64, 9, ACL_BF16,
        ACL_SPARSE_INDEX_32I, 0.5f, 79u));
}

void BuildAlphaZeroNonfiniteCase(HostCase& c, int64_t n, int64_t nnz)
{
    const uint32_t specialBits[8] = {
        0x7FC00000u, 0x7F800000u, 0xFF800000u, 0xFFC00000u,
        0x7FFFFFFFu, 0xFF800001u, 0x7F800001u, 0x00000000u,
    };
    const uint32_t yBits[8] = {
        0x80000000u, 0x3F800000u, 0xBF800000u, 0x00000000u,
        0x7FC00001u, 0x7F800000u, 0x00000001u, 0xFF7FFFFFu,
    };
    c.hostIdx = {0, 3, 7, 15, 16, 31, 47, 63};
    c.hostIdx.resize(static_cast<size_t>(nnz));
    c.hostVal.resize(static_cast<size_t>(nnz) * sizeof(float));
    c.hostY.resize(static_cast<size_t>(n) * sizeof(float));
    for (int64_t i = 0; i < nnz; ++i) {
        reinterpret_cast<uint32_t*>(c.hostVal.data())[i] = specialBits[i];
    }
    for (int64_t i = 0; i < n; ++i) {
        reinterpret_cast<uint32_t*>(c.hostY.data())[i] =
            i < 8 ? yBits[i] : static_cast<uint32_t>(0x3F000000u + i);
    }
    PackIndices(c, nnz, ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO);
}

// Task contract: alpha = 0 must return Y bit-exact, even when X.values holds
// NaN/Inf. Documented deviation from strict IEEE y + 0 * x (no NaN propagation).
bool RunAlphaZeroNonfiniteCase(aclsparseHandle_t handle)
{
    const char* name = "degenerate/alpha_zero_nonfinite";
    const int64_t n = 64;
    const int64_t nnz = 8;
    HostCase c;
    BuildAlphaZeroNonfiniteCase(c, n, nnz);
    Resources res;
    if (!PrepareDevice(res, c, name, n, nnz, sizeof(float), sizeof(float))) {
        return false;
    }
    if (!CreateDescriptors(res, name, n, nnz, ACL_FLOAT, ACL_FLOAT, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO)) {
        return false;
    }
    float alpha = 0.0f;
    aclsparseStatus_t st = aclsparseAxpyi(handle, &alpha, res.spVec, res.dnVec,
        ACL_SPARSE_INDEX_BASE_ZERO);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: aclsparseAxpyi -> %d\n", name, static_cast<int>(st));
        return false;
    }
    std::vector<uint8_t> actual(c.hostY.size());
    if (aclrtSynchronizeStream(g_stream) != ACL_SUCCESS ||
        aclrtMemcpy(actual.data(), actual.size(), res.dY, actual.size(),
            ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        fprintf(stderr, "  [FAIL] %s: sync or copy-back failed\n", name);
        return false;
    }
    if (actual != c.hostY) {
        fprintf(stderr, "  [FAIL] %s: Y changed bit-wise for alpha=0 with NaN/Inf x\n", name);
        return false;
    }
    printf("  [ OK ] %-52s alpha=0 keeps Y bit-exact with NaN/Inf x\n", name);
    return true;
}

void RunDegenerateCases(aclsparseHandle_t handle)
{
    Run(RunCase(handle, "degenerate/nnz_zero", 4096, 0, ACL_FLOAT, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, 1.0f, 41u));
    Run(RunCase(handle, "degenerate/alpha_zero", 4096, 512, ACL_FLOAT, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, 0.0f, 43u));
    Run(RunAlphaZeroNonfiniteCase(handle));
    Run(RunCase(handle, "degenerate/single_element", 1, 1, ACL_FLOAT16, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, 3.0f, 47u));
    Run(RunCase(handle, "degenerate/alpha_negative_bf16", 8192, 777, ACL_BF16, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, -1.25f, 53u));
    // NaN alpha must stay NaN through the 2-byte same-dtype path (packing the
    // result must not round a NaN payload into +/-0). Both signs are covered.
    const float posNan = BitsToFloat(0x7FC00000u);
    const float negNan = BitsToFloat(0xFFC00000u);
    Run(RunCase(handle, "degenerate/alpha_nan_pos_bf16", 4096, 512, ACL_BF16,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, posNan, 83u));
    Run(RunCase(handle, "degenerate/alpha_nan_neg_bf16", 4096, 512, ACL_BF16,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, negNan, 89u));
    Run(RunCase(handle, "degenerate/alpha_nan_pos_fp16", 4096, 512, ACL_FLOAT16,
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_BASE_ZERO, posNan, 97u));
}

bool UploadErrorBuffers(Resources& res)
{
    const float hostY[8] = {0.0f};
    const int32_t hostIdx[2] = {0, 3};
    const float hostVal[2] = {1.0f, 2.0f};
    if (aclrtMalloc(&res.dY, sizeof(hostY), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&res.dVal, sizeof(hostVal), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&res.dIdx, sizeof(hostIdx), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: aclrtMalloc failed\n");
        return false;
    }
    if (aclrtMemcpy(res.dY, sizeof(hostY), hostY, sizeof(hostY), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(res.dVal, sizeof(hostVal), hostVal, sizeof(hostVal), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(res.dIdx, sizeof(hostIdx), hostIdx, sizeof(hostIdx), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: aclrtMemcpy failed\n");
        return false;
    }
    return true;
}

bool PrepareErrorBuffers(Resources& res)
{
    if (!UploadErrorBuffers(res)) {
        return false;
    }
    if (aclsparseCreateSpVec(&res.spVec, 8, 2, res.dIdx, res.dVal, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: aclsparseCreateSpVec failed\n");
        return false;
    }
    if (aclsparseCreateDnVec(&res.dnVec, 8, res.dY, ACL_FLOAT) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: aclsparseCreateDnVec failed\n");
        return false;
    }
    return true;
}

struct ErrorFixture {
    float alpha = 1.0f;
    Resources res;
    aclsparseSpVecDescr_t xWide = nullptr;
    aclsparseDnVecDescr_t yHalf = nullptr;

    ~ErrorFixture()
    {
        if (xWide != nullptr) {
            aclsparseDestroySpVec(xWide);
        }
        if (yHalf != nullptr) {
            aclsparseDestroyDnVec(yHalf);
        }
    }
};

bool RunErrorContractGroup(aclsparseHandle_t handle, ErrorFixture& fx)
{
    aclsparseSpVecDescr_t x = fx.res.spVec;
    aclsparseDnVecDescr_t y = fx.res.dnVec;
    CheckErrorCase("error/null_handle", nullptr, &fx.alpha, x, y,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    CheckErrorCase("error/null_alpha", handle, nullptr, x, y,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_INVALID_VALUE);
    CheckErrorCase("error/null_sparse_vector", handle, &fx.alpha, nullptr, y,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_INVALID_VALUE);
    CheckErrorCase("error/wrong_spvec_descr", handle, &fx.alpha,
        reinterpret_cast<aclsparseConstSpVecDescr_t>(y), y,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_INVALID_VALUE);
    CheckErrorCase("error/wrong_dnvec_descr", handle, &fx.alpha, x,
        reinterpret_cast<aclsparseDnVecDescr_t>(x),
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_INVALID_VALUE);
    if (aclsparseCreateDnVec(&fx.yHalf, 8, fx.res.dY, ACL_FLOAT16) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: yHalf descriptor failed\n");
        return false;
    }
    CheckErrorCase("error/dtype_mismatch", handle, &fx.alpha, x, fx.yHalf,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_NOT_SUPPORTED);
    if (aclsparseCreateSpVec(&fx.xWide, 16, 2, fx.res.dIdx, fx.res.dVal, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [FAIL] error/setup: xWide descriptor failed\n");
        return false;
    }
    CheckErrorCase("error/size_exceeds_y", handle, &fx.alpha, fx.xWide, y,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_STATUS_INVALID_VALUE);
    CheckErrorCase("error/idxbase_mismatch", handle, &fx.alpha, x, y,
        ACL_SPARSE_INDEX_BASE_ONE, ACL_SPARSE_STATUS_INVALID_VALUE);
    return true;
}

void RunErrorContract(aclsparseHandle_t handle)
{
    ErrorFixture fx;
    if (!PrepareErrorBuffers(fx.res)) {
        Run(false);
        return;
    }
    if (!RunErrorContractGroup(handle, fx)) {
        Run(false);
    }
}

// ---------------------------------------------------------------------------
// Host-side boundary checks for the 64-bit grid-stride loop. Allocating nnz
// near UINT32_MAX is out of reach on device, so the shared helpers
// (AxpyiThreadStart / AxpyiGridStride) and the loop arithmetic are exercised
// on the host with the same 64-bit start, stride and counter the SIMT kernel
// uses.
// ---------------------------------------------------------------------------

constexpr uint32_t kGridThreads = 256u;

bool CheckGridStride(uint64_t nnz, uint32_t blocks, bool& wideStepSeen)
{
    const uint64_t stride = AxpyiGridStride(blocks, kGridThreads);
    if (stride == 0) {
        return false;
    }
    const uint64_t active = nnz < stride ? nnz : stride;  // threads with start < nnz
    uint64_t entries = 0;
    for (uint64_t t = 0; t < active; ++t) {
        const uint64_t start = AxpyiThreadStart(static_cast<uint32_t>(t / kGridThreads),
            kGridThreads, static_cast<uint32_t>(t % kGridThreads));
        if (start != t || start >= nnz) {
            return false;
        }
        const uint64_t iterations = (nnz - 1 - start) / stride + 1;
        const uint64_t last = start + (iterations - 1) * stride;
        if (last >= nnz || last + stride < nnz) {
            return false;  // coverage or termination broken
        }
        if (last + stride > 0xFFFFFFFFull) {
            wideStepSeen = true;  // a 32-bit counter would wrap on this step
        }
        entries += iterations;
    }
    if (active < stride) {
        const uint64_t idleStart = AxpyiThreadStart(static_cast<uint32_t>(active / kGridThreads),
            kGridThreads, static_cast<uint32_t>(active % kGridThreads));
        if (idleStart < nnz) {
            return false;  // threads past nnz must not iterate at all
        }
    }
    return entries == nnz;
}

// Host-side regression for the PyTorch layer's PackAlpha rounding: BF16/FP16
// ties-to-even, subnormals/saturation to the smallest normal, Inf and NaN.
bool AlphaPackCase(const char* name, double alpha, aclDataType type, uint32_t want)
{
    const uint32_t got = axpyi_alpha::PackAlpha(alpha, type).bits;
    if (got != want) {
        fprintf(stderr, "  [FAIL] %s: alpha pack got 0x%04x, expected 0x%04x\n", name, got, want);
        return false;
    }
    return true;
}

bool AlphaNanCase(const char* name, float alpha, aclDataType type, bool bf16, uint32_t wantSign)
{
    const uint32_t got = axpyi_alpha::PackAlpha(static_cast<double>(alpha), type).bits;
    const uint32_t expMask = bf16 ? 0x7F80u : 0x7C00u;
    const uint32_t manMask = bf16 ? 0x007Fu : 0x03FFu;
    const uint32_t sign = (got >> 15) & 1u;
    if ((got & expMask) != expMask || (got & manMask) == 0u || sign != wantSign) {
        fprintf(stderr, "  [FAIL] %s: NaN alpha packed as 0x%04x\n", name, got);
        return false;
    }
    return true;
}

void RunAlphaPackChecks()
{
    bool ok = true;
    ok = AlphaPackCase("fp32_bits", 1.5, ACL_FLOAT, FloatToBits(1.5f)) && ok;
    ok = AlphaPackCase("bf16_one", 1.0, ACL_BF16, 0x3F80u) && ok;
    ok = AlphaPackCase("bf16_tie_even_down", 1.00390625, ACL_BF16, 0x3F80u) && ok;
    ok = AlphaPackCase("bf16_tie_even_up", 1.01171875, ACL_BF16, 0x3F82u) && ok;
    ok = AlphaPackCase("bf16_inf", BitsToFloat(0x7F800000u), ACL_BF16, 0x7F80u) && ok;
    ok = AlphaPackCase("bf16_ninf", BitsToFloat(0xFF800000u), ACL_BF16, 0xFF80u) && ok;
    ok = AlphaPackCase("fp16_one", 1.0, ACL_FLOAT16, 0x3C00u) && ok;
    ok = AlphaPackCase("fp16_tie_even_down", 1.00048828125, ACL_FLOAT16, 0x3C00u) && ok;
    ok = AlphaPackCase("fp16_tie_even_up", 1.00146484375, ACL_FLOAT16, 0x3C02u) && ok;
    ok = AlphaPackCase("fp16_subnormal_lsb", 5.9604644775390625e-8, ACL_FLOAT16, 0x0001u) && ok;
    ok = AlphaPackCase("fp16_subnormal_tie_zero", 2.9802322387695312e-8, ACL_FLOAT16, 0x0000u) && ok;
    ok = AlphaPackCase("fp16_saturate_to_normal", 1023.5 * 5.9604644775390625e-8,
        ACL_FLOAT16, 0x0400u) && ok;
    ok = AlphaPackCase("fp16_normal_boundary", 1024.0 * 5.9604644775390625e-8,
        ACL_FLOAT16, 0x0400u) && ok;
    ok = AlphaPackCase("fp16_max", 65504.0, ACL_FLOAT16, 0x7BFFu) && ok;
    ok = AlphaPackCase("fp16_overflow_inf", 70000.0, ACL_FLOAT16, 0x7C00u) && ok;
    ok = AlphaPackCase("fp16_neg", -1.5, ACL_FLOAT16, 0xBE00u) && ok;
    ok = AlphaNanCase("bf16_nan_payload_pos", BitsToFloat(0x7FFFFFFFu), ACL_BF16, true, 0u) && ok;
    ok = AlphaNanCase("bf16_nan_payload_neg", BitsToFloat(0xFFFFFFFFu), ACL_BF16, true, 1u) && ok;
    ok = AlphaNanCase("bf16_qnan_pos", BitsToFloat(0x7FC00000u), ACL_BF16, true, 0u) && ok;
    ok = AlphaNanCase("fp16_nan_payload_pos", BitsToFloat(0x7FFFFFFFu), ACL_FLOAT16, false, 0u) && ok;
    ok = AlphaNanCase("fp16_nan_payload_neg", BitsToFloat(0xFFFFFFFFu), ACL_FLOAT16, false, 1u) && ok;
    if (ok) {
        printf("  [ OK ] %-52s BF16/FP16 RNE, subnormals, Inf and +/-NaN\n", "alpha_pack/rounding");
    }
    Run(ok);
}

void RunBoundaryChecks()
{
    const uint64_t cases[] = {1ull, 255ull, 256ull, 257ull, 0xFFFFFFF0ull, 0xFFFFFFFFull};
    const uint32_t blockCounts[] = {1u, 40u, 64u};
    bool allOk = true;
    bool wideStepSeen = false;
    for (uint64_t nnz : cases) {
        for (uint32_t blocks : blockCounts) {
            bool wide = false;
            const bool ok = CheckGridStride(nnz, blocks, wide);
            if (!ok) {
                fprintf(stderr, "  [FAIL] boundary/tiling_64bit: nnz=%llu blocks=%u\n",
                    static_cast<unsigned long long>(nnz), blocks);
                allOk = false;
            }
            wideStepSeen = wideStepSeen || wide;
        }
    }
    if (!wideStepSeen) {
        fprintf(stderr, "  [FAIL] boundary/tiling_64bit: UINT32 wrap boundary not reached\n");
        allOk = false;
    }
    if (allOk) {
        printf("  [ OK ] %-52s nnz<=UINT32_MAX, every entry visited once, loop exit\n",
            "boundary/tiling_64bit");
    }
    Run(allOk);
}

}  // namespace

int main(int argc, char* argv[])
{
    const bool full = SparseTestFullEnabled();
    (void)argc;
    (void)argv;

    printf("aclsparseAxpyi test (arch35)\n");
    aclrtStream stream = nullptr;
    aclsparseHandle_t handle = nullptr;
    if (!InitRuntime(stream, handle)) {
        return 1;
    }

    printf("\n[1] dtype / index type coverage\n");
    RunDtypeCoverage(handle);

    printf("\n[2] shape coverage (multi-core, unaligned tail, small)\n");
    RunShapeCoverage(handle, full);

    printf("\n[3] index base ONE\n");
    RunIndexBaseCases(handle);

    printf("\n[3b] mixed FP32 accumulation path (2-byte x -> FP32 y)\n");
    RunMixedCases(handle);

    printf("\n[4] degenerate inputs\n");
    RunDegenerateCases(handle);

    printf("\n[5] error contract\n");
    RunErrorContract(handle);

    printf("\n[6] host-side checks (grid-stride boundary, alpha packing)\n");
    RunBoundaryChecks();
    RunAlphaPackChecks();

    Teardown(stream, handle);

    printf("\n========================================\n");
    printf("Total: %d passed, %d failed\n", g_passed, g_failed);
    printf("========================================\n");
    return g_failed > 0 ? 1 : 0;
}
