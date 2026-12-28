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
 * \file axpyi_host.cpp
 * \brief aclsparseAxpyi Host 侧实现（arch35）：参数校验 + tiling + kernel launch。
 *
 * 不校验索引值域与唯一性（host 侧无法读 device 内存，与 cuSPARSE 一致）：
 * 调用方须保证 indices[i] - idxBase ∈ [0, vecY.nums) 且两两互异，越界或重复行为未定义。
 */

#include <algorithm>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "aclsparse_descr_internal.h"
#include "aclsparse_host_utils.h"

#include "axpyi.h"
#include "axpyi_tiling_data.h"
#include "axpyi_kernel.h"

static constexpr const char *kTag = "aclsparseAxpyi";

namespace {

// Bit-level uint32 -> float conversion without unsafe libc helpers.
inline float BitsToFloat(uint32_t bits)
{
    return *reinterpret_cast<const float *>(&bits);
}

//! Element size in bytes for the three supported value types (0 = unsupported).
inline uint32_t AxpyiElemBytes(aclDataType type)
{
    switch (type) {
        case ACL_FLOAT:
            return 4;
        case ACL_FLOAT16:
        case ACL_BF16:
            return 2;
        default:
            return 0;
    }
}

//! Convert the host alpha (element type == valueType) to the FP32 kernel scalar.
inline bool ReadAlpha(const void *alpha, aclDataType valueType, float *out)
{
    switch (valueType) {
        case ACL_FLOAT:
            *out = *reinterpret_cast<const float *>(alpha);
            return true;
        case ACL_FLOAT16: {
            const uint16_t bits = *reinterpret_cast<const uint16_t *>(alpha);
            const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
            uint32_t exponent = (static_cast<uint32_t>(bits) & 0x7C00u) >> 10;
            uint32_t mantissa = static_cast<uint32_t>(bits) & 0x03FFu;
            float value = 0.0f;
            if (exponent == 0x1Fu) {
                const uint32_t wide = sign | 0x7F800000u | (mantissa << 13);
                value = BitsToFloat(wide);
            } else if (exponent == 0) {
                // Subnormal half: value = mantissa * 2^-24
                value = static_cast<float>(mantissa) * 5.96046448e-8f;
                if ((bits & 0x8000u) != 0) {
                    value = -value;
                }
            } else {
                const uint32_t wide = sign | ((exponent + 112u) << 23) | (mantissa << 13);
                value = BitsToFloat(wide);
            }
            *out = value;
            return true;
        }
        case ACL_BF16: {
            const uint32_t wide = static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(alpha)) << 16;
            *out = BitsToFloat(wide);
            return true;
        }
        default:
            return false;
    }
}

aclsparseStatus_t ValidateSpVec(const aclsparseSpVecDescr *xInner)
{
    if (xInner == nullptr) {
        OP_LOGE(kTag, "vecX is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (xInner->signature != kSpVecSignature) {
        OP_LOGE(kTag, "vecX has an invalid SpVec descriptor signature");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (AxpyiElemBytes(xInner->valueType) == 0) {
        OP_LOGE(kTag, "unsupported vecX.valueType %d (FP32/FP16/BF16 only)",
            static_cast<int>(xInner->valueType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (xInner->idxType != ACL_SPARSE_INDEX_32I && xInner->idxType != ACL_SPARSE_INDEX_64I) {
        OP_LOGE(kTag, "unsupported vecX.idxType %d (I32/I64 only)",
            static_cast<int>(xInner->idxType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (xInner->idxBase != ACL_SPARSE_INDEX_BASE_ZERO && xInner->idxBase != ACL_SPARSE_INDEX_BASE_ONE) {
        OP_LOGE(kTag, "unsupported vecX.idxBase %d", static_cast<int>(xInner->idxBase));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // The kernel loop itself is 64-bit, but the public contract caps nnz at
    // UINT32_MAX (grid selection and block-count arithmetic are 32-bit).
    if (xInner->nnz > 0xFFFFFFFFull) {
        OP_LOGE(kTag, "vecX.nnz exceeds UINT32_MAX");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (xInner->nnz > xInner->size) {
        OP_LOGE(kTag, "vecX.nnz=%llu exceeds vecX.size=%llu",
            static_cast<unsigned long long>(xInner->nnz),
            static_cast<unsigned long long>(xInner->size));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (xInner->nnz > 0 && (xInner->indices == nullptr || xInner->values == nullptr)) {
        OP_LOGE(kTag, "nonempty vecX requires bound indices and values");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateDnVec(const aclsparseDnVecDescr *yInner, const aclsparseSpVecDescr *xInner,
    aclsparseIndexBase_t idxBase)
{
    if (yInner == nullptr) {
        OP_LOGE(kTag, "vecY is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (yInner->signature != kDnVecSignature) {
        OP_LOGE(kTag, "vecY has an invalid DnVec descriptor signature");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // Same-dtype vectors are the standard Sparse BLAS contract. The mixed path
    // (2-byte vecX with an FP32 vecY) is an optional C API capability: it
    // promotes x_val and accumulates in FP32 inside the same kernel.
    const bool sameType = (yInner->valueType == xInner->valueType);
    const bool mixedFp32Accum = (yInner->valueType == ACL_FLOAT) &&
        (xInner->valueType == ACL_FLOAT16 || xInner->valueType == ACL_BF16);
    if (!sameType && !mixedFp32Accum) {
        OP_LOGE(kTag, "valueType mismatch: vecX=%d, vecY=%d",
            static_cast<int>(xInner->valueType), static_cast<int>(yInner->valueType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (yInner->stride != 1) {
        OP_LOGE(kTag, "unsupported vecY.stride %lld (1 only)",
            static_cast<long long>(yInner->stride));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (xInner->size > yInner->nums) {
        OP_LOGE(kTag, "vecX.size=%llu exceeds vecY.nums=%llu",
            static_cast<unsigned long long>(xInner->size),
            static_cast<unsigned long long>(yInner->nums));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (xInner->nnz > 0 && yInner->values == nullptr) {
        OP_LOGE(kTag, "nonempty vecX requires a bound vecY");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (xInner->idxBase != idxBase) {
        OP_LOGE(kTag, "idxBase argument %d contradicts vecX.idxBase %d",
            static_cast<int>(idxBase), static_cast<int>(xInner->idxBase));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ValidateAxpyiParams(aclsparseConstSpVecDescr_t vecX,
    aclsparseDnVecDescr_t vecY, aclsparseIndexBase_t idxBase)
{
    const aclsparseSpVecDescr *xInner = AxpyiToSpVecInner(vecX);
    aclsparseStatus_t st = ValidateSpVec(xInner);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    return ValidateDnVec(reinterpret_cast<const aclsparseDnVecDescr *>(vecY), xInner, idxBase);
}

inline int32_t ValueTypeCode(aclDataType valueType)
{
    switch (valueType) {
        case ACL_FLOAT:
            return AXPYI_VAL_FP32;
        case ACL_FLOAT16:
            return AXPYI_VAL_FP16;
        default:
            return AXPYI_VAL_BF16;
    }
}

aclsparseStatus_t BuildAxpyiTiling(const aclsparseSpVecDescr *xInner,
    const aclsparseDnVecDescr *yInner, aclsparseIndexBase_t idxBase, float alpha,
    AxpyiTilingData &tiling)
{
    const uint32_t coreNum = GetAivCoreCount();
    if (coreNum == 0) {
        OP_LOGE(kTag, "GetAivCoreCount returned 0");
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }

    const uint32_t nnz = static_cast<uint32_t>(xInner->nnz);
    // One grid-stride SIMT block per 32 entries, capped by the AIV core count:
    // tiny workloads stay on one block, large ones spread over every core.
    uint32_t numBlocks = CeilDiv<uint32_t>(nnz, kAxpyiMinNnzPerCore);
    if (numBlocks > coreNum) {
        numBlocks = coreNum;
    }
    if (numBlocks == 0) {
        numBlocks = 1;
    }

    tiling.nnz = xInner->nnz;
    tiling.yLen = yInner->nums;
    tiling.alpha = alpha;
    tiling.idxBase = (idxBase == ACL_SPARSE_INDEX_BASE_ONE) ? 1 : 0;
    tiling.idxIs64 = (xInner->idxType == ACL_SPARSE_INDEX_64I) ? 1 : 0;
    tiling.xValType = ValueTypeCode(xInner->valueType);
    tiling.yValType = ValueTypeCode(yInner->valueType);
    tiling.numBlocks = numBlocks;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t CheckAxpyiHandleAndMode(aclsparseHandle_t handle, const void *alpha)
{
    if (handle == nullptr) {
        OP_LOGE(kTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (alpha == nullptr) {
        OP_LOGE(kTag, "alpha is nullptr (host pointer mode)");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // alpha is dereferenced on the host; a DEVICE-mode handle passes a device
    // address here, so reject it explicitly instead of reading it as host memory.
    aclsparsePointerMode_t pointerMode = ACL_SPARSE_POINTER_MODE_HOST;
    aclsparseStatus_t modeSt = aclsparseGetPointerMode(handle, &pointerMode);
    if (modeSt != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kTag, "aclsparseGetPointerMode failed, st=%d", static_cast<int>(modeSt));
        return modeSt;
    }
    if (pointerMode != ACL_SPARSE_POINTER_MODE_HOST) {
        OP_LOGE(kTag, "unsupported pointer mode %d (host pointer mode required)",
            static_cast<int>(pointerMode));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ResolveAxpyiAlpha(const void *alpha, const aclsparseSpVecDescr *xInner,
    const aclsparseDnVecDescr *yInner, float &alphaValue)
{
    // Mixed mode (2-byte x_val -> FP32 y) accumulates in FP32, so the host
    // alpha is FP32 there; same-dtype calls follow the Sparse BLAS rule that
    // alpha has the element type of valueType.
    const aclDataType alphaType = (xInner->valueType == yInner->valueType)
        ? xInner->valueType : ACL_FLOAT;
    alphaValue = 0.0f;
    if (!ReadAlpha(alpha, alphaType, &alphaValue)) {
        OP_LOGE(kTag, "failed to read alpha for valueType %d", static_cast<int>(alphaType));
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t LaunchAxpyi(const aclsparseSpVecDescr *xInner, const aclsparseDnVecDescr *yInner,
    aclsparseIndexBase_t idxBase, float alphaValue, aclrtStream stream)
{
    AxpyiTilingData tiling {};
    aclsparseStatus_t st = BuildAxpyiTiling(xInner, yInner, idxBase, alphaValue, tiling);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    OP_LOGI(kTag,
        "launching axpyi SIMT kernel: nnz=%llu, yLen=%llu, numBlocks=%u, threads=%u, idxBase=%d, "
        "xValType=%d, yValType=%d, idxIs64=%d",
        static_cast<unsigned long long>(tiling.nnz), static_cast<unsigned long long>(tiling.yLen),
        tiling.numBlocks, kAxpyiThreadsPerBlock, tiling.idxBase, tiling.xValType,
        tiling.yValType, tiling.idxIs64);

    // clear-then-launch-then-peek：只归因本次下发（见 issue #357 分族约定）。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    axpyi_kernel_do(reinterpret_cast<GM_ADDR>(xInner->values),
        reinterpret_cast<GM_ADDR>(xInner->indices),
        reinterpret_cast<GM_ADDR>(yInner->values),
        tiling, stream);

    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE(kTag, "kernel enqueue failed: %d",
            static_cast<int>(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

}  // namespace

extern "C" aclsparseStatus_t aclsparseAxpyi(aclsparseHandle_t handle, const void *alpha,
    aclsparseConstSpVecDescr_t vecX, aclsparseDnVecDescr_t vecY, aclsparseIndexBase_t idxBase)
{
    aclsparseStatus_t st = CheckAxpyiHandleAndMode(handle, alpha);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }
    st = ValidateAxpyiParams(vecX, vecY, idxBase);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    const aclsparseSpVecDescr *xInner = AxpyiToSpVecInner(vecX);
    const aclsparseDnVecDescr *yInner = reinterpret_cast<const aclsparseDnVecDescr *>(vecY);
    float alphaValue = 0.0f;
    st = ResolveAxpyiAlpha(alpha, xInner, yInner, alphaValue);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        return st;
    }

    // Empty entry set, or a zero scale: the result is vecY unchanged. Skipping the
    // launch keeps alpha = 0 bit-exact (y + 0 * x would flip -0.0 to +0.0).
    if (xInner->nnz == 0 || alphaValue == 0.0f) {
        OP_LOGD(kTag, "nnz=%llu, alpha=%f: nothing to do",
            static_cast<unsigned long long>(xInner->nnz), static_cast<double>(alphaValue));
        return ACL_SPARSE_STATUS_SUCCESS;
    }

    aclrtStream stream = nullptr;
    st = aclsparseGetStream(handle, &stream);
    if (st != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kTag, "aclsparseGetStream failed, st=%d", static_cast<int>(st));
        return st;
    }
    if (stream == nullptr) {
        OP_LOGE(kTag, "stream is nullptr, please call aclsparseSetStream first");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return LaunchAxpyi(xInner, yInner, idxBase, alphaValue, stream);
}
