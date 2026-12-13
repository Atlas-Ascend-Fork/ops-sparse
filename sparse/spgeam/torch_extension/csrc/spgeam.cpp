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

#include "aclsparse_common.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <ATen/SparseCsrTensorUtils.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace {
namespace py = pybind11;
using Addresses = std::array<uintptr_t, 3>;
using Counts = std::array<uint64_t, 3>;
std::array<std::atomic<uint64_t>, 3> g_callCounts{};
constexpr aclsparseOperation_t NON_TRANSPOSE = ACL_SPARSE_OP_NON_TRANSPOSE;
constexpr aclsparseSpGEAMAlg_t DEFAULT_ALGORITHM = ACL_SPARSE_SPGEAM_ALG_DEFAULT;
constexpr size_t WORKSPACE_ALIGNMENT = 128;

void Check(aclsparseStatus_t status, const char *name)
{
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(name) + " failed with ACLSparse status " + std::to_string(status));
    }
}

void *Address(uintptr_t p)
{
    return reinterpret_cast<void *>(p);
}

class ConstSpMatGuard {
public:
    ConstSpMatGuard() = default;
    ~ConstSpMatGuard()
    {
        if (value_ != nullptr) {
            (void)aclsparseDestroySpMat(value_);
        }
    }

    ConstSpMatGuard(const ConstSpMatGuard &) = delete;
    ConstSpMatGuard &operator=(const ConstSpMatGuard &) = delete;

    aclsparseConstSpMatDescr_t *Address() { return &value_; }
    aclsparseConstSpMatDescr_t Get() const { return value_; }

private:
    aclsparseConstSpMatDescr_t value_ = nullptr;
};

class SpMatGuard {
public:
    SpMatGuard() = default;
    ~SpMatGuard()
    {
        if (value_ != nullptr) {
            (void)aclsparseDestroySpMat(value_);
        }
    }

    SpMatGuard(const SpMatGuard &) = delete;
    SpMatGuard &operator=(const SpMatGuard &) = delete;

    aclsparseSpMatDescr_t *Address() { return &value_; }
    aclsparseSpMatDescr_t Get() const { return value_; }

private:
    aclsparseSpMatDescr_t value_ = nullptr;
};

class SpGeamDescrGuard {
public:
    SpGeamDescrGuard()
    {
        ACLSPARSE_CHECK(aclsparseSpGEAM_createDescr(&value_));
    }

    ~SpGeamDescrGuard()
    {
        if (value_ != nullptr) {
            (void)aclsparseSpGEAM_destroyDescr(value_);
        }
    }

    SpGeamDescrGuard(const SpGeamDescrGuard &) = delete;
    SpGeamDescrGuard &operator=(const SpGeamDescrGuard &) = delete;

    aclsparseSpGEAMDescr_t Get() const { return value_; }

private:
    aclsparseSpGEAMDescr_t value_ = nullptr;
};

void CreateConstCsrDescr(ConstSpMatGuard &dst, int64_t rows, int64_t cols, int64_t nnz,
    const at::Tensor &row, const at::Tensor &col, const at::Tensor &val,
    aclsparseIndexType_t indexType, aclDataType valueType)
{
    ACLSPARSE_CHECK(aclsparseCreateConstCsr(dst.Address(), rows, cols, nnz,
        row.const_data_ptr(), col.const_data_ptr(), val.const_data_ptr(),
        indexType, indexType, ACL_SPARSE_INDEX_BASE_ZERO, valueType));
}

// Standalone C-API plan with dedicated handle lifecycle for adapter/contract tests.
class Plan {
public:
    Plan() = default;
    Plan(const Plan &) = delete;
    Plan &operator=(const Plan &) = delete;
    ~Plan() { Close(); }

    size_t Prepare(int device, int64_t rows, int64_t cols, int base, bool index64, bool complex, bool alg1,
        uintptr_t alpha, uintptr_t beta, int64_t nnzA, Addresses a, int64_t nnzB, Addresses b, uintptr_t rowC)
    {
        if (handle_ != nullptr) {
            throw std::logic_error("SpGEAM plan already initialized");
        }
        device_ = device;
        stream_ = c10_npu::getCurrentNPUStream(device_).stream(true);
        Check(aclsparseCreate(&handle_), "aclsparseCreate");
        Check(aclsparseSetStream(handle_, stream_), "aclsparseSetStream");
        index_ = index64 ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I;
        type_ = complex ? ACL_COMPLEX64 : ACL_FLOAT;
        alg_ = alg1 ? ACL_SPARSE_SPGEAM_ALG1 : DEFAULT_ALGORITHM;
        alpha_ = Address(alpha);
        beta_ = Address(beta);
        auto create = [&](aclsparseSpMatDescr_t &dst, int64_t nnz, Addresses ptrs) {
            Check(aclsparseCreateCsr(&dst, rows, cols, nnz, Address(ptrs[0]), Address(ptrs[1]), Address(ptrs[2]),
                index_, index_, static_cast<aclsparseIndexBase_t>(base), type_), "aclsparseCreateCsr");
        };
        create(a_, nnzA, a);
        create(b_, nnzB, b);
        create(c_, 0, {rowC, 0, 0});
        Check(aclsparseSpGEAM_createDescr(&plan_), "aclsparseSpGEAM_createDescr");
        return Query();
    }

    size_t Query()
    {
        if (plan_ == nullptr) {
            throw std::logic_error("SpGEAM plan is closed");
        }
        size_t bytes = 0;
        ++g_callCounts[0];
        Check(aclsparseSpGEAM_bufferSize(handle_, NON_TRANSPOSE, NON_TRANSPOSE, alpha_, a_, beta_, b_, c_, type_, alg_, plan_, &bytes),
              "aclsparseSpGEAM_bufferSize");
        return bytes;
    }

    int64_t Nnz(uintptr_t workspace)
    {
        if (plan_ == nullptr) {
            throw std::logic_error("SpGEAM plan is closed");
        }
        // Submit pending torch_npu work before raw ACL kernels consume its buffers.
        if (c10_npu::getCurrentNPUStream(device_).stream(true) != stream_) {
            throw std::logic_error("SpGEAM current stream differs from preparation stream");
        }
        ++g_callCounts[1];
        Check(aclsparseSpGEAM_nnz(handle_, NON_TRANSPOSE, NON_TRANSPOSE, alpha_, a_, beta_, b_, c_, type_, alg_, plan_, Address(workspace)),
              "aclsparseSpGEAM_nnz");
        int64_t nnz = 0;
        Check(aclsparseSpMatGetSize(c_, nullptr, nullptr, &nnz), "aclsparseSpMatGetSize");
        return nnz;
    }

    void Bind(Addresses output)
    {
        Check(aclsparseCsrSetPointers(c_, Address(output[0]), Address(output[1]), Address(output[2])),
              "aclsparseCsrSetPointers");
    }

    void Compute(uintptr_t workspace)
    {
        if (plan_ == nullptr) {
            throw std::logic_error("SpGEAM plan is closed");
        }
        if (c10_npu::getCurrentNPUStream(device_).stream(true) != stream_) {
            throw std::logic_error("SpGEAM current stream differs from preparation stream");
        }
        ++g_callCounts[2];
        Check(aclsparseSpGEAM(handle_, NON_TRANSPOSE, NON_TRANSPOSE, alpha_, a_, beta_, b_, c_, type_, alg_, plan_, Address(workspace)),
              "aclsparseSpGEAM");
    }

    size_t NativeWorkspace() const
    {
        void *buffer = nullptr;
        size_t bytes = 0;
        Check(aclsparseGetWorkspace(handle_, &buffer, &bytes), "aclsparseGetWorkspace");
        return bytes;
    }

    void Close()
    {
        if (handle_ != nullptr) {
            // Wait for the handle's stream to finish.
            (void)aclsparseDestroy(handle_);
        }
        if (plan_ != nullptr) {
            (void)aclsparseSpGEAM_destroyDescr(plan_);
        }
        for (auto *d : {a_, b_, c_}) {
            if (d != nullptr) {
                (void)aclsparseDestroySpMat(d);
            }
        }
        handle_ = nullptr;
        plan_ = nullptr;
        a_ = nullptr;
        b_ = nullptr;
        c_ = nullptr;
    }

private:
    int device_ = -1;
    aclrtStream stream_ = nullptr;
    aclsparseHandle_t handle_ = nullptr;
    aclsparseSpMatDescr_t a_ = nullptr;
    aclsparseSpMatDescr_t b_ = nullptr;
    aclsparseSpMatDescr_t c_ = nullptr;
    aclsparseSpGEAMDescr_t plan_ = nullptr;
    aclsparseIndexType_t index_ = ACL_SPARSE_INDEX_32I;
    aclDataType type_ = ACL_FLOAT;
    aclsparseSpGEAMAlg_t alg_ = DEFAULT_ALGORITHM;
    const void *alpha_ = nullptr;
    const void *beta_ = nullptr;
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> SpGeamAddCsr(
    int64_t rows, int64_t cols,
    const at::Tensor &rowA, const at::Tensor &colA, const at::Tensor &valA,
    const at::Tensor &rowB, const at::Tensor &colB, const at::Tensor &valB,
    const at::Tensor &alphaHost, const at::Tensor &betaHost)
{
    return cann_ops_sparse::RunAclSparse(valA, [&](cann_ops_sparse::AclSparseContext &context) {
        // Submit pending torch_npu work before raw ACL kernels consume these buffers.
        (void)c10_npu::getCurrentNPUStream(valA.device().index()).stream(true);
        const aclsparseIndexType_t indexType =
            rowA.scalar_type() == at::kLong ? ACL_SPARSE_INDEX_64I : ACL_SPARSE_INDEX_32I;
        const aclDataType valueType =
            valA.scalar_type() == at::kComplexFloat ? ACL_COMPLEX64 : ACL_FLOAT;
        at::Tensor rowC = at::empty_like(rowA);
        context.RecordTensors(rowA, colA, valA, rowB, colB, valB, rowC);
        ConstSpMatGuard matA;
        ConstSpMatGuard matB;
        SpMatGuard matC;
        CreateConstCsrDescr(matA, rows, cols, colA.numel(), rowA, colA, valA, indexType, valueType);
        CreateConstCsrDescr(matB, rows, cols, colB.numel(), rowB, colB, valB, indexType, valueType);
        ACLSPARSE_CHECK(aclsparseCreateCsr(matC.Address(), rows, cols, 0, rowC.mutable_data_ptr(),
            nullptr, nullptr, indexType, indexType, ACL_SPARSE_INDEX_BASE_ZERO, valueType));
        SpGeamDescrGuard descr;
        const aclsparseHandle_t handle = context.handle();
        const void *alphaPtr = alphaHost.const_data_ptr();
        const void *betaPtr = betaHost.const_data_ptr();
        size_t bytes = 0;
        ++g_callCounts[0];
        ACLSPARSE_CHECK(aclsparseSpGEAM_bufferSize(handle, NON_TRANSPOSE, NON_TRANSPOSE, alphaPtr, matA.Get(), betaPtr,
            matB.Get(), matC.Get(), valueType, DEFAULT_ALGORITHM, descr.Get(), &bytes));
        cann_ops_sparse::AclSparseWorkspace workspace(context, valA, bytes + WORKSPACE_ALIGNMENT - 1);
        const uintptr_t rawWs = reinterpret_cast<uintptr_t>(workspace.data());
        void *alignedWs = reinterpret_cast<void *>((rawWs + WORKSPACE_ALIGNMENT - 1) & ~(WORKSPACE_ALIGNMENT - 1));
        ++g_callCounts[1];
        ACLSPARSE_CHECK(aclsparseSpGEAM_nnz(handle, NON_TRANSPOSE, NON_TRANSPOSE, alphaPtr, matA.Get(), betaPtr,
            matB.Get(), matC.Get(), valueType, DEFAULT_ALGORITHM, descr.Get(), alignedWs));
        int64_t nnz = 0;
        ACLSPARSE_CHECK(aclsparseSpMatGetSize(matC.Get(), nullptr, nullptr, &nnz));
        at::Tensor colC = at::empty({nnz}, colA.options());
        at::Tensor valC = at::empty({nnz}, valA.options());
        context.RecordTensors(colC, valC);
        ACLSPARSE_CHECK(aclsparseCsrSetPointers(matC.Get(), rowC.mutable_data_ptr(),
            colC.mutable_data_ptr(), valC.mutable_data_ptr()));
        ++g_callCounts[2];
        ACLSPARSE_CHECK(aclsparseSpGEAM(handle, NON_TRANSPOSE, NON_TRANSPOSE, alphaPtr, matA.Get(), betaPtr,
            matB.Get(), matC.Get(), valueType, DEFAULT_ALGORITHM, descr.Get(), alignedWs));
        return std::make_tuple(std::move(rowC), std::move(colC), std::move(valC));
    });
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    pybind11::class_<Plan>(module, "Plan")
        .def(pybind11::init<>())
        .def("prepare", &Plan::Prepare)
        .def("query", &Plan::Query)
        .def("nnz", &Plan::Nnz)
        .def("bind", &Plan::Bind)
        .def("compute", &Plan::Compute)
        .def("native_workspace", &Plan::NativeWorkspace)
        .def("close", &Plan::Close);
    module.def("spgeam_add", &SpGeamAddCsr, "Compute CSR alpha * A + beta * B via cached ACLSparse handle");
    module.def("release_cached_handles", &cann_ops_sparse::AclSparseHandleCache::Clear);
    module.def("set_output", [](const at::Tensor &out, const at::Tensor &row, const at::Tensor &col,
                                const at::Tensor &values, std::vector<int64_t> shape) {
        at::sparse_csr::get_sparse_csr_impl(out)->set_member_tensors(row, col, values, at::IntArrayRef(shape));
    });
    module.def("call_counts", []() -> Counts { return {g_callCounts[0].load(), g_callCounts[1].load(), g_callCounts[2].load()}; });
}
