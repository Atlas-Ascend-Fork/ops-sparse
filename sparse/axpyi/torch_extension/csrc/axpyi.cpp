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
 * \file axpyi.cpp
 * \brief aclsparseAxpyi 的 NPU C++ wrapper：out[x_ind[k]] += alpha * x_val[k]。
 *
 * 适配约束：
 *   - values / out 必须是一维连续稠密张量（DnVec 语义），且 dtype 一致，∈ {fp32, fp16, bf16}；
 *   - indices 为一维连续张量，仅支持 int32 / int64（aclsparse I32 / I64 契约）；
 *   - 三者须位于同一 NPU device；
 *   - 索引值域与唯一性由调用方保证（与 cuSPARSE 一致，host 侧不读 device 内存）；
 *   - 任何不支持组合显式报错，禁止 CPU fallback。
 *
 * 句柄、stream 与设备上下文由公共层 AclSparseContext 管理（按 device + stream 缓存并串行化）。
 */

#include "aclsparse_common.h"
#include "axpyi_alpha.h"

#include <torch/extension.h>

namespace {

using cann_ops_sparse::AclSparseContext;
using cann_ops_sparse::RunAclSparse;
using axpyi_alpha::AlphaStorage;
using axpyi_alpha::PackAlpha;

bool ToAclValueType(at::ScalarType scalarType, aclDataType &out)
{
    switch (scalarType) {
        case at::kFloat:
            out = ACL_FLOAT;
            return true;
        case at::kHalf:
            out = ACL_FLOAT16;
            return true;
        case at::kBFloat16:
            out = ACL_BF16;
            return true;
        default:
            return false;
    }
}

//! Descriptor conversion + aclsparseAxpyi（异步，绑定当前 NPU stream）。
at::Tensor AxpyiViaAclSparse(AclSparseContext &context, double alpha, const at::Tensor &values,
                             const at::Tensor &indices, at::Tensor out, int64_t base)
{
    aclDataType aclType = ACL_FLOAT;
    TORCH_CHECK(ToAclValueType(values.scalar_type(), aclType),
        "aclsparseAxpyi supports float32/float16/bfloat16 values, but got ", values.scalar_type());
    aclDataType aclOutType = ACL_FLOAT;
    TORCH_CHECK(ToAclValueType(out.scalar_type(), aclOutType),
        "aclsparseAxpyi supports float32/float16/bfloat16 out values, but got ", out.scalar_type());
    // Same-dtype is the standard contract (used by the PyTorch wrapper for all
    // dtypes, including 2-byte inputs); the optional mixed mode promotes x_val
    // and accumulates into an FP32 out tensor inside the same kernel.
    const bool mixedFp32 = (values.scalar_type() != at::kFloat) && (out.scalar_type() == at::kFloat);
    TORCH_CHECK(out.scalar_type() == values.scalar_type() || mixedFp32,
        "aclsparseAxpyi requires out.dtype == values.dtype or FP32 out for 2-byte values, got ",
        out.scalar_type(), " and ", values.scalar_type());
    TORCH_CHECK(base == 0 || base == 1, "aclsparseAxpyi base must be 0 or 1, got ", base);

    const int64_t nnz = values.numel();
    const int64_t size = out.numel();
    const aclsparseIndexType_t idxType = (indices.scalar_type() == at::kLong)
                                             ? ACL_SPARSE_INDEX_64I
                                             : ACL_SPARSE_INDEX_32I;
    const aclsparseIndexBase_t idxBase =
        (base == 1) ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO;

    aclsparseConstSpVecDescr_t vecX = nullptr;
    aclsparseDnVecDescr_t vecY = nullptr;
    // 描述符销毁忽略返回码：销毁失败不该掩盖 axpyi 的结果或原始错误。
    auto cleanup = [&]() {
        if (vecX != nullptr) {
            (void)aclsparseDestroySpVec(vecX);
            vecX = nullptr;
        }
        if (vecY != nullptr) {
            (void)aclsparseDestroyDnVec(vecY);
            vecY = nullptr;
        }
    };

    ACLSPARSE_CHECK(aclsparseCreateConstSpVec(&vecX, size, nnz, indices.const_data_ptr(),
        values.const_data_ptr(), idxType, idxBase, aclType));
    aclsparseStatus_t dnRet = aclsparseCreateDnVec(&vecY, size, out.data_ptr(), aclOutType);
    if (dnRet != ACL_SPARSE_STATUS_SUCCESS) {
        cleanup();
        TORCH_CHECK(false, "aclsparseCreateDnVec failed with ACLSparse status ",
            static_cast<int>(dnRet));
    }

    // alpha 为 HOST 指针（aclsparseSetPointerMode 默认 HOST）；同 dtype 时元素
    // 类型与 vecX.valueType 一致，混合模式（2 字节 x → FP32 out）按 FP32 传递。
    const aclDataType alphaType = mixedFp32 ? ACL_FLOAT : aclType;
    AlphaStorage alphaStorage = PackAlpha(alpha, alphaType);
    aclsparseStatus_t ret = aclsparseAxpyi(context.handle(), &alphaStorage, vecX, vecY, idxBase);
    cleanup();
    TORCH_CHECK(ret == ACL_SPARSE_STATUS_SUCCESS,
        "aclsparseAxpyi failed with ACLSparse status ", static_cast<int>(ret));

    // 输入 storage 记录到执行 stream，防止异步 kernel 未完成前被缓存分配器复用。
    context.RecordTensors(values, indices, out);
    return out;
}

}  // namespace

/*!
 * \brief aclsparseAxpyi 的 NPU 入口：out[x_ind[k]] += alpha * x_val[k]（out 由 Python 层预置为 y 的副本）。
 */
at::Tensor AxpyiNpu(double alpha, const at::Tensor &values, const at::Tensor &indices,
                    at::Tensor out, int64_t base)
{
    TORCH_CHECK(values.dim() == 1, "aclsparseAxpyi requires 1-D values, got ", values.dim());
    TORCH_CHECK(indices.dim() == 1, "aclsparseAxpyi requires 1-D indices, got ", indices.dim());
    TORCH_CHECK(out.dim() == 1, "aclsparseAxpyi requires 1-D out, got ", out.dim());
    TORCH_CHECK(values.numel() == indices.numel(),
        "aclsparseAxpyi requires nnz(values) == nnz(indices), got ", values.numel(), " and ",
        indices.numel());
    TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
        "aclsparseAxpyi supports int32/int64 indices, got ", indices.scalar_type());
    TORCH_CHECK(values.is_contiguous() && indices.is_contiguous() && out.is_contiguous(),
        "aclsparseAxpyi requires contiguous values, indices and out");
    TORCH_CHECK(values.device() == indices.device() && values.device() == out.device(),
        "aclsparseAxpyi requires values, indices and out on the same device");
    TORCH_CHECK(out.numel() >= values.numel() || values.numel() == 0,
        "aclsparseAxpyi requires out to be at least as long as the index range");

    return RunAclSparse(out, [&](AclSparseContext &context) {
        return AxpyiViaAclSparse(context, alpha, values, indices, out, base);
    });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("axpyi", &AxpyiNpu);
}
