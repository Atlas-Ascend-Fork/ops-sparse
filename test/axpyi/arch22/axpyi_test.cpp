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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <chrono>
#include <algorithm>
#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include "../../frame/presmoke.h"

#define CHECK_ACL(x)                                                              \
    do {                                                                          \
        aclError _r = (x);                                                        \
        if (_r != ACL_SUCCESS) {                                                  \
            fprintf(stderr, "ACL error %d at %s:%d\n", _r, __FILE__, __LINE__);   \
            return false;                                                         \
        }                                                                         \
    } while (0)

// ---------------- dtype 转换（测试侧最小实现，值域内精确） ----------------
// 位级 reinterpret 用 union 双关，替代 memcpy（codecheck 的「不安全函数」与
// G.FUU.21 均禁止 memcpy 一类不安全函数，而这里只是按另一种类型读同一块位模式）。
union Bits32 {
    uint32_t u;
    float f;
};

static uint32_t F32Bits(float f)
{
    Bits32 b;
    b.f = f;
    return b.u;
}

static float BitsToF32(uint32_t u)
{
    Bits32 b;
    b.u = u;
    return b.f;
}

static uint16_t F32ToF16Bits(float f)
{
    const uint32_t x = F32Bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
}

static float F16BitsToF32(uint16_t h)
{
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        x = sign;
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return BitsToF32(x);
}

static uint16_t F32ToBF16Bits(float f)
{
    const uint32_t x = F32Bits(f);
    uint32_t r = x + 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

static float BF16BitsToF32(uint16_t b)
{
    return BitsToF32(static_cast<uint32_t>(b) << 16);
}

static size_t ElemBytes(aclDataType t)
{
    return (t == ACL_FLOAT) ? 4u : 2u;
}

static void PackElems(void *dst, const float *src, int64_t n, aclDataType t)
{
    if (t == ACL_FLOAT) {
        float *p = static_cast<float *>(dst);              // fp32 逐元素拷贝，不使用 memcpy
        for (int64_t i = 0; i < n; ++i) {
            p[i] = src[i];
        }
        return;
    }
    uint16_t *p = static_cast<uint16_t *>(dst);
    for (int64_t i = 0; i < n; ++i) {
        p[i] = (t == ACL_FLOAT16) ? F32ToF16Bits(src[i]) : F32ToBF16Bits(src[i]);
    }
}

static void UnpackElems(const void *src, float *dst, int64_t n, aclDataType t)
{
    if (t == ACL_FLOAT) {
        const float *p = static_cast<const float *>(src);  // fp32 逐元素拷贝，不使用 memcpy
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = p[i];
        }
        return;
    }
    const uint16_t *p = static_cast<const uint16_t *>(src);
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = (t == ACL_FLOAT16) ? F16BitsToF32(p[i]) : BF16BitsToF32(p[i]);
    }
}

static double TolOf(aclDataType t)
{
    if (t == ACL_FLOAT) {
        return 1e-5;
    }
    if (t == ACL_FLOAT16) {
        return 1e-2;
    }
    return 5e-2;
}

// ---------------- 标量 alpha 的位级构造 ----------------
// 接口语义（对标 cuSPARSE）：alpha 的 C 类型与 valueType 一致。为验证 host 侧确实按
// valueType 解码，用例需要自己构造 2 字节的 fp16/bf16 标量，而不能一律传 float。
// 本工程用例的 alpha 均为 0 / 1 / 1.5 / 2 等可精确表示值，RNE 只作为通用正确性保险。
static uint16_t FloatToFp16Bits(float v)
{
    const uint32_t f = F32Bits(v);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t expF = (f >> 23) & 0xFFu;
    uint32_t man = f & 0x7FFFFFu;
    if (expF == 0xFFu) {                                  // Inf / NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (man != 0 ? 0x200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(expF) - 127 + 15;
    if (exp <= 0) {                                       // 下溢：0 或 fp16 次正规
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        man |= 0x800000u;
        const int32_t shift = 14 - exp;
        uint32_t r = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u) != 0u)) {
            ++r;
        }
        return static_cast<uint16_t>(sign | r);
    }
    if (exp >= 0x1F) {                                    // 上溢
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t r = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) {
        ++r;                                              // 进位溢出到指数时位拼接天然正确
    }
    return static_cast<uint16_t>(sign | r);
}

static uint16_t FloatToBf16Bits(float v)                  // RNE，保留高 16 位
{
    const uint32_t f = F32Bits(v);
    const uint32_t rounding = 0x7FFFu + ((f >> 16) & 1u);
    return static_cast<uint16_t>((f + rounding) >> 16);
}

// ---------------- 单用例执行 ----------------
struct AxpyiCase {
    const char *name;
    aclDataType vtype;
    int64_t nnz;
    int64_t yLen;
    aclsparseIndexBase_t base;
    float alpha;
    // 0 = 顺序铺满（超出 yLen 时按取模回绕，会产生重复下标）
    // 1 = 乘性步长置换（下标唯一，但各核 y 跨度重叠，定向触发 D-1）
    int pattern = 0;
};

// 按下标构造模式填充 hX / hI（pattern 0..4）。
// 自 RunCase 抽出：原 RunCase 同时触发「超大函数」（nbnc 116）与「超大圈复杂度」
// （38 > 20）两条规则；模式分支与校验逻辑分居两处后，两函数均在阈值内。
static void BuildIndexAndValues(const AxpyiCase &c, std::vector<float> &hX,
    std::vector<int32_t> &hI)
{
    const int64_t yLen = c.yLen;
    const int64_t nnz = c.nnz;
    const float pool[6] = {0.5f, -1.25f, 2.0f, 0.75f, -3.0f, 1.5f};
    for (int64_t i = 0; i < nnz; ++i) {
        hX[i] = pool[i % 6];
        if (c.pattern == 1) {
            // 乘性步长置换：gcd(997, yLen)=1 时下标唯一，而按 nnz 分核后各核的 y 跨度
            // 均覆盖几乎整个区间、彼此重叠——这是 D-1（跨核整段回写互相覆盖）的
            // 定向触发构造；同时保持索引唯一，结果不依赖任务书未定义的重复下标语义。
            const int64_t yl = (yLen > 0) ? yLen : 1;
            hI[i] = static_cast<int32_t>(c.base) +
                static_cast<int32_t>((static_cast<int64_t>(i) * 997) % yl);
            continue;
        }
        if (c.pattern == 2) {
            // 稠密窗口 + 跨 tile/跨核重复下标：检验整段原子加路径的累加正确性。
            hI[i] = static_cast<int32_t>(c.base) +
                static_cast<int32_t>(i % ((yLen > 0) ? yLen : 1));
            continue;
        }
        if (c.pattern == 3) {
            // 等步长（stride=20）且下标唯一：定向触发跨步多块 DMA 写回路径。
            const int64_t yl = (yLen > 0) ? yLen : 1;
            hI[i] = static_cast<int32_t>(c.base) +
                static_cast<int32_t>((static_cast<int64_t>(i) * 20) % yl);
            continue;
        }
        if (c.pattern == 4) {
            // 跨核 span 重叠 + 核内等步长（stride=2）：偶数下标全部排在数组前半、
            // 奇数下标全部排在后半。按 nnz 位置分核后，前一半的核只拿到偶数下标、
            // 后一半只拿到奇数下标，两组 y 跨度完全重叠；且每核内部是等步长
            // （s=2、tn>=32），会命中「整段扫写」路径 —— 这正是「跨核整段回写
            // 用旧快照覆盖另一核刚累加结果」的定向触发构造（2026-12-08 评审指出）。
            const int64_t half = (nnz > 1) ? (nnz / 2) : 1;
            const int64_t kk = (i < half) ? i : (i - half);
            const int64_t yy = (i < half) ? (2 * kk) : (2 * kk + 1);
            hI[i] = static_cast<int32_t>(c.base) +
                static_cast<int32_t>(yy % ((yLen > 0) ? yLen : 1));
            continue;
        }
        hI[i] = static_cast<int32_t>(i) + static_cast<int32_t>(c.base);   // 均匀铺满
        if (hI[i] - static_cast<int32_t>(c.base) >= static_cast<int32_t>(yLen)) {
            hI[i] = static_cast<int32_t>(c.base) + static_cast<int32_t>(i % (yLen > 0 ? yLen : 1));
        }
    }
}

// 结果校验：alpha==0 走位比对，否则按目标 dtype 归约后逐元素比容差。
// 自 RunCase 抽出（同属「超大函数」/「超大圈复杂度」告警项），判定逻辑逐条保留。
static bool VerifyCase(const AxpyiCase &c, const std::vector<float> &hY,
    const std::vector<float> &hX, const std::vector<int32_t> &hI,
    const std::vector<uint8_t> &hOut, const std::vector<uint8_t> &hY0)
{
    const size_t eb = ElemBytes(c.vtype);
    const int64_t yLen = c.yLen;
    const int64_t nnz = c.nnz;
    if (c.alpha == 0.0f) {
        // alpha == 0：必须与输入逐位一致
        const bool same = (memcmp(hOut.data(), hY0.data(), static_cast<size_t>(yLen) * eb) == 0);
        if (!same) {
            fprintf(stderr, "  [%s] alpha==0 bitwise mismatch\n", c.name);
        }
        return same;
    }
    std::vector<float> expY(hY.begin(), hY.end());
    for (int64_t i = 0; i < nnz; ++i) {
        int64_t t = static_cast<int64_t>(hI[i]) - static_cast<int64_t>(c.base);
        if (t >= 0 && t < yLen) {
            expY[static_cast<size_t>(t)] += c.alpha * hX[i];
        }
    }
    std::vector<float> outF(static_cast<size_t>(yLen));
    UnpackElems(hOut.data(), outF.data(), yLen, c.vtype);
    const double tol = TolOf(c.vtype);
    for (int64_t i = 0; i < yLen; ++i) {
        // 期望值也应按目标 dtype 归约后比较
        std::vector<uint8_t> tmp(8);
        PackElems(tmp.data(), &expY[static_cast<size_t>(i)], 1, c.vtype);
        float expR = 0.0f;
        UnpackElems(tmp.data(), &expR, 1, c.vtype);
        if (std::fabs(static_cast<double>(outF[static_cast<size_t>(i)]) -
                      static_cast<double>(expR)) > tol) {
            fprintf(stderr, "  [%s] idx %lld: got %.8f expect %.8f\n", c.name,
                static_cast<long long>(i), outF[static_cast<size_t>(i)], expR);
            return false;
        }
    }
    return true;
}

// alpha 按 valueType 解释（cuSPARSE 语义）：FP16/BF16 传 2 字节标量，其余传 float。
// 自 RunCase 抽出（同属「超大函数」告警项），三路选指针的逻辑未变。
static const void *MakeAlphaPtr(const AxpyiCase &c, float &alphaF, uint16_t &alpha16)
{
    alphaF = c.alpha;
    alpha16 = 0;
    if (c.vtype == ACL_FLOAT16) {
        alpha16 = FloatToFp16Bits(c.alpha);
        return &alpha16;
    }
    if (c.vtype == ACL_BF16) {
        alpha16 = FloatToBf16Bits(c.alpha);
        return &alpha16;
    }
    return &alphaF;
}

// 调用算子并记录非 SUCCESS 返回码（自 RunCase 抽出，同属「超大函数」告警项）。
static bool LaunchAxpyiCase(aclsparseHandle_t handle, const AxpyiCase &c, int64_t nnz,
    const void *alphaPtr, void *dXv, void *dI, void *dY)
{
    aclsparseStatus_t st = aclsparseAxpyi(handle, nnz, alphaPtr, dXv, dI, dY, c.yLen, c.base, c.vtype);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "  [%s] aclsparseAxpyi returned %d\n", c.name, static_cast<int>(st));
        return false;
    }
    return true;
}

static bool RunCase(aclsparseHandle_t handle, aclrtStream stream, const AxpyiCase &c)
{
    const size_t eb = ElemBytes(c.vtype);
    const int64_t yLen = c.yLen;
    const int64_t nnz = c.nnz;

    // 构造输入：y 用整数与半整数；xVal / xInd 由 BuildIndexAndValues 按 pattern 生成。
    std::vector<float> hY(static_cast<size_t>(yLen));
    for (int64_t i = 0; i < yLen; ++i) {
        hY[i] = static_cast<float>(i % 7) * 0.5f;
    }
    std::vector<float> hX(static_cast<size_t>(nnz == 0 ? 1 : nnz));
    std::vector<int32_t> hI(static_cast<size_t>(nnz == 0 ? 1 : nnz));
    BuildIndexAndValues(c, hX, hI);

    std::vector<uint8_t> hY0(static_cast<size_t>(yLen) * eb + 8);
    std::vector<uint8_t> hXv(static_cast<size_t>(nnz == 0 ? 1 : nnz) * eb + 8);
    PackElems(hY0.data(), hY.data(), yLen, c.vtype);
    PackElems(hXv.data(), hX.data(), (nnz == 0 ? 1 : nnz), c.vtype);

    void *dY = nullptr;
    void *dXv = nullptr;
    void *dI = nullptr;
    CHECK_ACL(aclrtMalloc(&dY, static_cast<size_t>(yLen) * eb + 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dXv, static_cast<size_t>(nnz == 0 ? 1 : nnz) * eb + 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dI, static_cast<size_t>(nnz == 0 ? 1 : nnz) * sizeof(int32_t) + 64,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(dY, static_cast<size_t>(yLen) * eb, hY0.data(), static_cast<size_t>(yLen) * eb,
        ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dXv, static_cast<size_t>(nnz == 0 ? 1 : nnz) * eb, hXv.data(),
        static_cast<size_t>(nnz == 0 ? 1 : nnz) * eb, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dI, static_cast<size_t>(nnz == 0 ? 1 : nnz) * sizeof(int32_t), hI.data(),
        static_cast<size_t>(nnz == 0 ? 1 : nnz) * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));

    // alpha 按 valueType 解释（cuSPARSE 语义）：FP16/BF16 传 2 字节标量。
    float alphaF = c.alpha;
    uint16_t alpha16 = 0;
    const void *alphaPtr = MakeAlphaPtr(c, alphaF, alpha16);
    bool ok = LaunchAxpyiCase(handle, c, nnz, alphaPtr, dXv, dI, dY);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<uint8_t> hOut(static_cast<size_t>(yLen) * eb + 8);
    CHECK_ACL(aclrtMemcpy(hOut.data(), static_cast<size_t>(yLen) * eb, dY, static_cast<size_t>(yLen) * eb,
        ACL_MEMCPY_DEVICE_TO_HOST));

    if (ok) {
        ok = VerifyCase(c, hY, hX, hI, hOut, hY0);
    }

    aclrtFree(dY);
    aclrtFree(dXv);
    aclrtFree(dI);
    return ok;
}

// ---------------- 错误路径 ----------------
static bool CheckErrorPaths(aclsparseHandle_t handle)
{
    bool ok = true;
    float a = 1.0f;
    int32_t dummyIdx = 0;
    float dummyVal = 0.0f;
    float dummyY = 0.0f;

    if (aclsparseAxpyi(nullptr, 1, &a, &dummyVal, &dummyIdx, &dummyY, 1,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR) {
        fprintf(stderr, "  [err] null handle not rejected\n");
        ok = false;
    }
    if (aclsparseAxpyi(handle, -1, &a, &dummyVal, &dummyIdx, &dummyY, 1,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "  [err] negative nnz not rejected\n");
        ok = false;
    }
    if (aclsparseAxpyi(handle, 1, nullptr, &dummyVal, &dummyIdx, &dummyY, 1,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "  [err] null alpha not rejected\n");
        ok = false;
    }
    if (aclsparseAxpyi(handle, 1, &a, &dummyVal, &dummyIdx, &dummyY, 1,
            static_cast<aclsparseIndexBase_t>(7), ACL_FLOAT) != ACL_SPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "  [err] bad idxBase not rejected\n");
        ok = false;
    }
    if (aclsparseAxpyi(handle, 1, &a, &dummyVal, &dummyIdx, &dummyY, 1,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_INT32) != ACL_SPARSE_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "  [err] bad valueType not rejected\n");
        ok = false;
    }
    // bf16 已支持（2026-12-07）：此处**必须删掉**原先的「bf16 应被拒」断言。
    // 原因：本函数的 dummy 指针全部是 host 栈地址，旧断言靠 NOT_SUPPORTED 提前返回
    // 才没有解引用；一旦放行，kernel 会真的向 host 地址写入。bf16 的正确性
    // 由 TC05_bf16_basic 用真实 device 缓冲验证。
    if (aclsparseAxpyi(handle, 1, &a, nullptr, &dummyIdx, &dummyY, 1,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "  [err] null xVal not rejected\n");
        ok = false;
    }
    // yLen == 0 且 nnz > 0：所有下标必然越界，必须由 host 侧拦截（README §3）。
    // 早期版本放行后由 kernel 整 tile 跳过并返回 SUCCESS，属静默丢结果。
    if (aclsparseAxpyi(handle, 1, &a, &dummyVal, &dummyIdx, &dummyY, 0,
            ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT) != ACL_SPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "  [err] yLen==0 && nnz>0 not rejected\n");
        ok = false;
    }
    return ok;
}


// ---------------- 性能基准（--bench 或 -b 触发） ----------------
// 仅作快速自评估：含 host 侧校验与 launch 开销，非 msprof 官方口径。
struct BenchPt {
    int64_t yLen;
    int64_t nnz;
    double budget;
    const char *tag;
};

using BenchBuffer = std::unique_ptr<void, decltype(&aclrtFree)>;

template <typename T>
static bool CopyBenchInput(BenchBuffer &dst, const std::vector<T> &src)
{
    const size_t bytes = src.size() * sizeof(T);
    void *ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    dst.reset(ptr);
    CHECK_ACL(aclrtMemcpy(dst.get(), bytes, src.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return true;
}

// 预热 5 次，分别记录 host 提交耗时和同步后的总耗时。
static bool RunBenchPoint(aclsparseHandle_t handle, aclrtStream stream, const BenchPt &pt)
{
    if (pt.nnz <= 0 || pt.yLen <= 0) {
        fprintf(stderr, "Invalid benchmark dimensions for %s\n", pt.tag);
        return false;
    }
    printf(">> %s BEGIN\n", pt.tag); fflush(stdout);
    std::vector<float> hV(static_cast<size_t>(pt.nnz), 0.5f);
    std::vector<float> hY(static_cast<size_t>(pt.yLen), 1.0f);
    std::vector<int32_t> hI(static_cast<size_t>(pt.nnz));
    int64_t step = pt.yLen / pt.nnz;
    if (step < 1) { step = 1; }
    for (int64_t i = 0; i < pt.nnz; ++i) {
        hI[static_cast<size_t>(i)] = static_cast<int32_t>((i * step) % pt.yLen);
    }
    BenchBuffer dY(nullptr, aclrtFree);
    BenchBuffer dV(nullptr, aclrtFree);
    BenchBuffer dI(nullptr, aclrtFree);
    if (!CopyBenchInput(dY, hY) || !CopyBenchInput(dV, hV) || !CopyBenchInput(dI, hI)) {
        return false;
    }
    const AxpyiCase c{pt.tag, ACL_FLOAT, pt.nnz, pt.yLen, ACL_SPARSE_INDEX_BASE_ZERO, 1.0f};
    auto launch = [&](int count) {
        for (int i = 0; i < count; ++i) {
            if (!LaunchAxpyiCase(handle, c, pt.nnz, &c.alpha, dV.get(), dI.get(), dY.get())) {
                // 等待本轮此前已提交的任务，再释放设备缓冲区。
                CHECK_ACL(aclrtSynchronizeStream(stream));
                return false;
            }
        }
        return true;
    };
    if (!launch(5)) {
        return false;
    }
    printf(">> %s pre-sync\n", pt.tag); fflush(stdout);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    const int iters = (pt.yLen >= 5000000) ? 2 : 5;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!launch(iters)) {
        return false;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    printf(">> %s pre-sync\n", pt.tag); fflush(stdout);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    auto t2 = std::chrono::high_resolution_clock::now();
    double hostUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    double totalUs = std::chrono::duration<double, std::micro>(t2 - t0).count() / iters;
    printf("%-16s host=%8.2f total=%8.2f budget=%6.1f ratio=%6.2fx\n",
        pt.tag, hostUs, totalUs, pt.budget, totalUs / pt.budget);
    return true;
}

static bool RunBench(aclsparseHandle_t handle, aclrtStream stream)
{
    const BenchPt pts[] = {
        {100000,    1000, 23.3, "P1_100K_1K"},
        {100000,   10000, 19.3, "P2_100K_10K"},
        {1000000,  10000, 19.3, "P3_1M_10K"},
        {1000000,  50000, 21.3, "P4_1M_50K"},
        {1000000, 100000, 26.7, "P5_1M_100K"},
        {5000000,  50000, 21.3, "P6_5M_50K"},
        {5000000, 250000, 40.0, "P7_5M_250K"},
        {10000000, 500000, 83.3, "P8_10M_500K"},
    };
    printf("\n%-16s %10s %10s %8s\n", "point", "host", "total", "budget");
    for (const auto &pt : pts) {
        if (!RunBenchPoint(handle, stream, pt)) {
            fprintf(stderr, "Benchmark failed at %s\n", pt.tag);
            return false;
        }
    }
    return true;
}

static void DestroyRuntime(aclrtStream stream, aclsparseHandle_t handle, int devId)
{
    aclsparseDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();
}

// 初始化 ACL 运行时：设置设备、创建流与稀疏句柄。
static bool InitRuntime(aclrtStream *stream, aclsparseHandle_t *handle, int &devId)
{
    aclError ar = aclInit(nullptr);
    if (ar != ACL_SUCCESS) {
        fprintf(stderr, "aclInit failed: %d\n", ar);
        return false;
    }
    devId = -1;
    for (int d = 0; d < 16; ++d) {
        if (aclrtSetDevice(d) == ACL_SUCCESS) {
            devId = d;
            fprintf(stdout, "[dev] using device id=%d\n", d);
            break;
        }
    }
    if (devId < 0) {
        fprintf(stderr, "aclrtSetDevice failed\n");
        aclFinalize();
        return false;
    }
    if (aclrtCreateStream(stream) != ACL_SUCCESS) {
        fprintf(stderr, "aclrtCreateStream failed\n");
        aclrtResetDevice(devId);
        aclFinalize();
        return false;
    }
    if (aclsparseCreate(handle) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "aclsparseCreate failed\n");
        aclrtDestroyStream(*stream);
        aclrtResetDevice(devId);
        aclFinalize();
        return false;
    }
    if (aclsparseSetStream(*handle, *stream) != ACL_SPARSE_STATUS_SUCCESS) {
        fprintf(stderr, "aclsparseSetStream failed\n");
        DestroyRuntime(*stream, *handle, devId);
        return false;
    }
    return true;
}

// 基准开关：命令行 `--bench` 或 `-b`。
// 旧版以环境变量 AXPYI_BENCH 触发，因 getenv 属非重入函数（G.STD.18-CPP）
// 改为参数解析；不读环境变量后，多线程/重入场景下的竞态顾虑一并消除。
static bool WantBench(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            continue;
        }
        if (strcmp(argv[i], "--bench") == 0 || strcmp(argv[i], "-b") == 0) {
            return true;
        }
    }
    return false;
}

int main(int argc, char **argv)
{
    aclrtStream stream = nullptr;
    aclsparseHandle_t handle = nullptr;
    int devId = -1;
    if (!InitRuntime(&stream, &handle, devId)) {
        return 1;
    }

    const AxpyiCase cases[] = {
        {"TC01_fp32_basic",    ACL_FLOAT,   1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 2.0f},
        {"TC02_fp32_base1",    ACL_FLOAT,   1000, 10000, ACL_SPARSE_INDEX_BASE_ONE,  1.0f},
        {"TC03_fp32_alpha0",   ACL_FLOAT,   1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 0.0f},
        {"TC04_fp16_basic",    ACL_FLOAT16, 1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 2.0f},
        // bf16：值集与 y 均取 bf16 可精确表示的数，alpha 也为精确值，
        // 因此结果应无额外舍入误差（TolOf 对 bf16 返回 5e-2 作为保守余量）。
        {"TC05_bf16_basic",    ACL_BF16,    1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 2.0f},
        {"TC06_fp32_nnz0",     ACL_FLOAT,      0, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 2.0f},
        {"TC07_fp32_tail37",   ACL_FLOAT,     37,  1000, ACL_SPARSE_INDEX_BASE_ZERO, 0.5f},
        {"TC08_fp32_yLen1",    ACL_FLOAT,      1,     1, ACL_SPARSE_INDEX_BASE_ZERO, 3.0f},
        // D-1 回归：下标唯一（997 步长置换），但 40 核各自的 y 跨度重叠。
        // 旧版整段回写会把别的核已累加的结果整体覆盖，此例必须失败；
        // 现版逐元素写回后应通过。
        {"TC10_fp32_span_overlap", ACL_FLOAT, 4096, 4096, ACL_SPARSE_INDEX_BASE_ZERO, 1.5f, 1},
        // 满稠密（nnz == yLen，下标唯一）：整段读回＋向量乘加＋整段写回。
        // 原先设计的“重复下标”用例已废：重复下标在任务书中属未定义，
        // 且 SetAtomicAdd 对 DataCopyPad 不生效，不能作为语义承诺。
        {"TC11_fp32_dense_full", ACL_FLOAT, 4096, 4096, ACL_SPARSE_INDEX_BASE_ZERO, 1.0f, 2},
        // 等步长 20、下标唯一：定向触发跨步多块 DMA 写回。
        {"TC12_fp32_stride20", ACL_FLOAT, 8192, 163840, ACL_SPARSE_INDEX_BASE_ZERO, 1.5f, 3},
        // 2026-12-08 评审回归：跨核 span 重叠 + 核内等步长 2。前一半核处理全部偶数
        // 下标、后一半核处理全部奇数下标，两组 y 跨度完全重叠；旧版 SpanSweep
        // 整段回写会用旧快照覆盖另一核的结果，此例必须失败。
        {"TC13_fp32_cross_core_stride2", ACL_FLOAT, 16384, 16384, ACL_SPARSE_INDEX_BASE_ZERO, 1.5f, 4},
        // 2026-12-08 评审回归：alpha 按 valueType 解码。fp16/bf16 传 2 字节标量，
        // 旧版固定按 float 解引用会多读 2 字节（越界）并得到垃圾系数。
        // 1.5f 的 fp16/bf16 编码为 0x3E00，与 float 0x3FC00000 的低 2 字节 0x0000 不同，
        // 若实现仍按 float 读，alpha 会退化为 0（短路），本例必失败。
        {"TC14_fp16_alpha1p5", ACL_FLOAT16, 1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 1.5f},
        {"TC15_bf16_alpha1p5", ACL_BF16,    1000, 10000, ACL_SPARSE_INDEX_BASE_ZERO, 1.5f},
    };

    int pass = 0;
    int total = 0;
    for (const auto &c : cases) {
        ++total;
        bool ok = RunCase(handle, stream, c);
        printf("%s: %s\n", ok ? "PASS" : "FAIL", c.name);
        pass += ok ? 1 : 0;
    }
    ++total;
    bool eok = CheckErrorPaths(handle);
    printf("%s: TC09_error_paths\n", eok ? "PASS" : "FAIL");
    pass += eok ? 1 : 0;

    const bool runBench = WantBench(argc, argv);
    const bool benchOk = !runBench || RunBench(handle, stream);

    DestroyRuntime(stream, handle, devId);

    if (runBench) {
        printf("\n==== axpyi: %d/%d passed, bench: %s ====\n", pass, total, benchOk ? "PASS" : "FAIL");
    } else {
        printf("\n==== axpyi: %d/%d passed ====\n", pass, total);
    }
    return (pass == total && benchOk) ? 0 : 1;
}
