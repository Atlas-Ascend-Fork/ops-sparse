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
 * \file scatter_reduce_prod.cpp
 * \brief PyTorch/torch_npu PrivateUse1 & AutogradPrivateUse1 registration and native adapter
 *        for aclSparseScatterReduce_prod (Ascend 950).
 */

#include "aclsparse_common.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/native/Resize.h>
#include <torch/autograd.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

bool ToAclDataType(at::ScalarType st, aclDataType &out)
{
    switch (st) {
        case at::kFloat:
            out = ACL_FLOAT;
            return true;
        case at::kBFloat16:
            out = ACL_BF16;
            return true;
        case at::kHalf:
            out = ACL_FLOAT16;
            return true;
        case at::kDouble:
            out = ACL_DOUBLE;
            return true;
        case at::kByte:
            out = ACL_UINT8;
            return true;
        case at::kChar:
            out = ACL_INT8;
            return true;
        case at::kShort:
            out = ACL_INT16;
            return true;
        case at::kInt:
            out = ACL_INT32;
            return true;
        case at::kLong:
            out = ACL_INT64;
            return true;
        default:
            return false;
    }
}

class AclTensorDescrGuard {
public:
    explicit AclTensorDescrGuard(const at::Tensor &t)
    {
        aclDataType dt = ACL_FLOAT;
        TORCH_CHECK(ToAclDataType(t.scalar_type(), dt),
                    "aclSparseScatterReduce_prod: unsupported dtype ", t.scalar_type());
        TORCH_CHECK(t.is_privateuseone(),
                    "aclSparseScatterReduce_prod: tensor must be on NPU, got ", t.device());
        const int32_t ndim = static_cast<int32_t>(t.dim());
        TORCH_CHECK(ndim >= 0 && ndim <= 8,
                    "aclSparseScatterReduce_prod: ndim must be in [0, 8], got ", ndim);
        const int64_t *shapePtr = (ndim > 0) ? t.sizes().data() : nullptr;
        const int64_t *stridePtr = (ndim > 0) ? t.strides().data() : nullptr;
        void *dataPtr = (t.numel() > 0) ? t.data_ptr() : nullptr;
        size_t available = 0;
        if (t.numel() != 0) {
            const size_t bytes = t.storage().nbytes();
            const auto offset = static_cast<size_t>(t.storage_offset());
            TORCH_CHECK(offset < bytes / t.element_size(), "scatter_reduce(): invalid storage offset");
            available = bytes - offset * t.element_size();
        }
        descr_ = {dataPtr, shapePtr, stridePtr, ndim, dt, static_cast<int32_t>(t.device().index()),
                  available};
    }

    const aclsparseScatterReduceTensor* get() const { return &descr_; }
    const aclsparseScatterReduceTensor* constGet() const { return &descr_; }

private:
    aclsparseScatterReduceTensor descr_{};
};

int64_t ValidateCommonInputs(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    c10::string_view reduce)
{
    TORCH_CHECK(reduce == "sum" || reduce == "prod" || reduce == "mean" ||
                    reduce == "amax" || reduce == "amin",
                "reduce argument must be either sum, prod, mean, amax or amin, got ", reduce);
    TORCH_CHECK(reduce == "prod",
                "aclSparseScatterReduce_prod NPU registration only handles reduce=\"prod\", got \"",
                reduce, "\"");

    TORCH_CHECK(self.is_privateuseone() && index.is_privateuseone() && src.is_privateuseone(),
                "scatter_reduce(): self, index and src must be on NPU");
    TORCH_CHECK(index.device() == self.device() && src.device() == self.device(),
                "scatter_reduce(): Expected all tensors to be on the same device, got ",
                self.device(), ", ", index.device(), ", ", src.device());

    const int64_t effRank = std::max<int64_t>(1, self.dim());
    TORCH_CHECK_INDEX(dim >= -effRank && dim < effRank,
                      "Dimension out of range (expected to be in range of [", -effRank, ", ",
                      effRank - 1, "], but got ", dim, ")");
    const int64_t axis = (self.dim() == 0) ? 0 : (dim < 0 ? dim + self.dim() : dim);

    TORCH_CHECK(index.scalar_type() == at::kLong,
                "scatter_reduce(): Expected dtype int64 for index, got ", index.scalar_type());
    TORCH_CHECK(self.scalar_type() == src.scalar_type(),
                "scatter_reduce(): Expected self.dtype to be equal to src.dtype, got ",
                self.scalar_type(), " and ", src.scalar_type());
    TORCH_CHECK(index.dim() == self.dim() && src.dim() == self.dim(),
                "scatter_reduce(): Index tensor must have the same number of dimensions as self and src tensors");
    TORCH_CHECK(self.layout() == c10::kStrided && index.layout() == c10::kStrided &&
                    src.layout() == c10::kStrided,
                "scatter_reduce(): only strided dense tensors are supported");

    aclDataType dt = ACL_FLOAT;
    TORCH_CHECK(ToAclDataType(self.scalar_type(), dt),
                "scatter_reduce(): unsupported dtype ", self.scalar_type());

    for (int64_t d = 0; d < self.dim(); ++d) {
        TORCH_CHECK(index.size(d) <= src.size(d),
                    "scatter_reduce(): Size does not match at dimension ", d,
                    ": expected index.size <= src.size, got ", index.size(d), " vs ", src.size(d));
        if (d != axis) {
            TORCH_CHECK(index.size(d) <= self.size(d),
                        "scatter_reduce(): Size does not match at dimension ", d,
                        ": expected index.size <= self.size, got ", index.size(d), " vs ", self.size(d));
        }
    }
    return axis;
}

bool IsExactSameView(const at::Tensor &a, const at::Tensor &b)
{
    if (a.numel() == 0 && b.numel() == 0) {
        return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && a.device() == b.device();
    }
    return a.data_ptr() == b.data_ptr() && a.sizes() == b.sizes() && a.strides() == b.strides() &&
           a.scalar_type() == b.scalar_type() && a.device() == b.device();
}

void InvokeForwardProdApi(
    cann_ops_sparse::AclSparseContext &context,
    const at::Tensor &self,
    int64_t dim,
    const AclTensorDescrGuard &selfD,
    const AclTensorDescrGuard &indexD,
    const AclTensorDescrGuard &srcD,
    bool includeSelf,
    const AclTensorDescrGuard &outD,
    bool useDirectSevenArgApi)
{
    size_t wsBytes = 0U;
    ACLSPARSE_CHECK(aclSparseScatterReduce_prod_bufferSize(
        context.handle(), selfD.constGet(), dim, indexD.constGet(), srcD.constGet(),
        includeSelf, outD.constGet(), &wsBytes));
    cann_ops_sparse::AclSparseWorkspace ws(context, self, wsBytes);
    if (!useDirectSevenArgApi) {
        ACLSPARSE_CHECK(aclSparseScatterReduce_prod_withWorkspace(
            context.handle(), selfD.constGet(), dim, indexD.constGet(), srcD.constGet(),
            includeSelf, outD.get(), ws.data(), wsBytes));
        return;
    }
    struct ScopedUserWorkspace {
        aclsparseHandle_t h;
        ScopedUserWorkspace(aclsparseHandle_t handle, void *ptr, size_t bytes) : h(handle)
        {
            ACLSPARSE_CHECK(aclsparseSetWorkspace(h, nullptr, 0U));
            if (bytes > 0U && ptr != nullptr) {
                ACLSPARSE_CHECK(aclsparseSetWorkspace(h, ptr, bytes));
            }
        }
        ~ScopedUserWorkspace() { (void)aclsparseSetWorkspace(h, nullptr, 0U); }
    } wsGuard(context.handle(), ws.data(), wsBytes);
    ACLSPARSE_CHECK(aclSparseScatterReduce_prod(
        context.handle(), selfD.constGet(), dim, indexD.constGet(), srcD.constGet(),
        includeSelf, outD.get()));
}

void RunForwardProdCore(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    bool includeSelf,
    at::Tensor &out,
    bool useDirectSevenArgApi)
{
    TORCH_CHECK(out.is_privateuseone() && out.device() == self.device(),
                "scatter_reduce(): out must be on the same NPU device as self");
    TORCH_CHECK(out.scalar_type() == self.scalar_type(),
                "scatter_reduce(): Expected out.dtype to be equal to self.dtype");
    TORCH_CHECK(out.layout() == c10::kStrided,
                "scatter_reduce(): out must be a strided tensor");
    if (out.sizes() != self.sizes()) {
        at::native::resize_output(out, self.sizes());
    }
    at::assert_no_internal_overlap(out);
    if (!IsExactSameView(out, self)) {
        at::assert_no_overlap(out, self);
    }
    if (index.numel() > 0) {
        at::assert_no_overlap(out, src);
        at::assert_no_overlap(out, index);
    }

    cann_ops_sparse::RunAclSparse(self, [&](cann_ops_sparse::AclSparseContext &context) {
        AclTensorDescrGuard selfD(self);
        AclTensorDescrGuard indexD(index);
        AclTensorDescrGuard srcD(src);
        AclTensorDescrGuard outD(out);
        InvokeForwardProdApi(context, self, dim, selfD, indexD, srcD, includeSelf, outD, useDirectSevenArgApi);
        context.RecordTensors(self, index, src, out);
    });
}

std::pair<at::Tensor, at::Tensor> RunBackwardProdCore(
    const at::Tensor &gradOutput,
    const at::Tensor &selfOrAnchor,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    bool includeSelf,
    bool needGradSelf,
    bool needGradSrc)
{
    at::Tensor gradSelf;
    at::Tensor gradSrc;
    if (!needGradSelf && !needGradSrc) {
        return {gradSelf, gradSrc};
    }

    const at::Tensor &selfRef = includeSelf ? selfOrAnchor : gradOutput;
    if (needGradSelf) {
        gradSelf = at::empty(gradOutput.sizes(), gradOutput.options());
    }
    if (needGradSrc) {
        gradSrc = at::empty(src.sizes(), src.options());
    }

    cann_ops_sparse::RunAclSparse(gradOutput, [&](cann_ops_sparse::AclSparseContext &context) {
        AclTensorDescrGuard goD(gradOutput);
        AclTensorDescrGuard selfD(selfRef);
        AclTensorDescrGuard indexD(index);
        AclTensorDescrGuard srcD(src);
        std::optional<AclTensorDescrGuard> gsD;
        std::optional<AclTensorDescrGuard> gsrcD;
        if (needGradSelf) {
            gsD.emplace(gradSelf);
        }
        if (needGradSrc) {
            gsrcD.emplace(gradSrc);
        }

        size_t wsBytes = 0U;
        ACLSPARSE_CHECK(aclSparseScatterReduce_prod_backward_bufferSize(
            context.handle(), goD.constGet(), selfD.constGet(), dim, indexD.constGet(),
            srcD.constGet(), includeSelf, needGradSelf, needGradSrc, &wsBytes));
        cann_ops_sparse::AclSparseWorkspace ws(context, gradOutput, wsBytes);
        ACLSPARSE_CHECK(aclSparseScatterReduce_prod_backward(
            context.handle(), goD.constGet(), selfD.constGet(), dim, indexD.constGet(),
            srcD.constGet(), includeSelf,
            gsD ? gsD->get() : nullptr,
            gsrcD ? gsrcD->get() : nullptr,
            ws.data(), wsBytes));

        context.RecordTensors(gradOutput, selfRef, index, src, gradSelf, gradSrc);
    });

    return {gradSelf, gradSrc};
}

// ============================================================================
// PrivateUse1 Backend Kernels
// ============================================================================

at::Tensor &ScatterReduceTwoOutPrivateUse1(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    c10::string_view reduce,
    bool include_self,
    at::Tensor &out)
{
    (void)ValidateCommonInputs(self, dim, index, src, reduce);
    RunForwardProdCore(self, dim, index, src, include_self, out, false);
    return out;
}

at::Tensor ScatterReduceTwoPrivateUse1(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    c10::string_view reduce,
    bool include_self)
{
    (void)ValidateCommonInputs(self, dim, index, src, reduce);
    at::Tensor out = at::empty(self.sizes(), self.options());
    RunForwardProdCore(self, dim, index, src, include_self, out, false);
    return out;
}

at::Tensor &ScatterReduceInplaceTwoPrivateUse1(
    at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    c10::string_view reduce,
    bool include_self)
{
    (void)ValidateCommonInputs(self, dim, index, src, reduce);
    RunForwardProdCore(self, dim, index, src, include_self, self, false);
    return self;
}

// ============================================================================
// AutogradPrivateUse1 Kernels (Prefix x Suffix backward, ZERO out/in division)
// ============================================================================

torch::autograd::variable_list RunSavedProdBackward(
    torch::autograd::AutogradContext *ctx,
    const torch::autograd::variable_list &gradOutputs)
{
    const auto saved = ctx->get_saved_variables();
    const int64_t dim = ctx->saved_data["dim"].toInt();
    const bool includeSelf = ctx->saved_data["include_self"].toBool();
    auto [gradSelf, gradSrc] = RunBackwardProdCore(
        gradOutputs[0], saved[0], dim, saved[1], saved[2], includeSelf,
        ctx->needs_input_grad(0), ctx->needs_input_grad(1));
    return {gradSelf, gradSrc, at::Tensor(), at::Tensor(), at::Tensor()};
}

struct ScatterReduceProdFunctionalFn
    : public torch::autograd::Function<ScatterReduceProdFunctionalFn> {
    static at::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        const at::Tensor &self,
        const at::Tensor &src,
        const at::Tensor &index,
        int64_t dim,
        bool includeSelf)
    {
        ctx->saved_data["dim"] = dim;
        ctx->saved_data["include_self"] = includeSelf;
        ctx->save_for_backward({includeSelf ? self : at::Tensor(), index, src});
        at::AutoDispatchBelowADInplaceOrView guard;
        return ScatterReduceTwoPrivateUse1(self, dim, index, src, "prod", includeSelf);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::variable_list gradOutputs)
    {
        return RunSavedProdBackward(ctx, gradOutputs);
    }
};

struct ScatterReduceProdInplaceFn
    : public torch::autograd::Function<ScatterReduceProdInplaceFn> {
    static at::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        at::Tensor self,
        const at::Tensor &src,
        const at::Tensor &index,
        int64_t dim,
        bool includeSelf)
    {
        ctx->saved_data["dim"] = dim;
        ctx->saved_data["include_self"] = includeSelf;
        if (includeSelf) {
            at::Tensor selfCopy;
            {
                at::AutoDispatchBelowADInplaceOrView guard;
                selfCopy = self.clone();
            }
            ctx->save_for_backward({selfCopy, index, src});
        } else {
            ctx->save_for_backward({at::Tensor(), index, src});
        }
        ctx->mark_dirty({self});
        {
            at::AutoDispatchBelowADInplaceOrView guard;
            ScatterReduceInplaceTwoPrivateUse1(self, dim, index, src, "prod", includeSelf);
        }
        return self;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::variable_list gradOutputs)
    {
        return RunSavedProdBackward(ctx, gradOutputs);
    }
};

bool ShouldUseAutogradProd(
    const at::Tensor &self, int64_t dim, const at::Tensor &index,
    const at::Tensor &src, c10::string_view reduce, const char *opName)
{
    (void)ValidateCommonInputs(self, dim, index, src, reduce);
    if (!at::GradMode::is_enabled() || (!self.requires_grad() && !src.requires_grad())) {
        return false;
    }
    TORCH_CHECK(self.is_floating_point(), opName, ": backward only supports floating-point dtypes");
    TORCH_CHECK(src.sizes() == index.sizes(), opName, ": backward requires src.shape == index.shape");
    return true;
}

at::Tensor ScatterReduceTwoAutograd(
    c10::DispatchKeySet ks, const at::Tensor &self, int64_t dim,
    const at::Tensor &index, const at::Tensor &src, c10::string_view reduce, bool include_self)
{
    if (reduce != "prod") {
        static auto op = c10::Dispatcher::singleton()
                             .findSchemaOrThrow("aten::scatter_reduce", "two")
                             .typed<at::Tensor(const at::Tensor &, int64_t, const at::Tensor &,
                                               const at::Tensor &, c10::string_view, bool)>();
        return op.redispatch(ks.remove(c10::DispatchKey::AutogradPrivateUse1).add(c10::DispatchKey::AutogradOther),
                             self, dim, index, src, reduce, include_self);
    }
    if (ShouldUseAutogradProd(self, dim, index, src, reduce, "scatter_reduce()")) {
        return ScatterReduceProdFunctionalFn::apply(self, src, index, dim, include_self);
    }
    at::AutoDispatchBelowADInplaceOrView guard;
    return ScatterReduceTwoPrivateUse1(self, dim, index, src, reduce, include_self);
}

at::Tensor &ScatterReduceInplaceTwoAutograd(
    c10::DispatchKeySet ks, at::Tensor &self, int64_t dim,
    const at::Tensor &index, const at::Tensor &src, c10::string_view reduce, bool include_self)
{
    if (reduce != "prod") {
        static auto op = c10::Dispatcher::singleton()
                             .findSchemaOrThrow("aten::scatter_reduce_", "two")
                             .typed<at::Tensor &(at::Tensor &, int64_t, const at::Tensor &,
                                                 const at::Tensor &, c10::string_view, bool)>();
        return op.redispatch(ks.remove(c10::DispatchKey::AutogradPrivateUse1).add(c10::DispatchKey::AutogradOther),
                             self, dim, index, src, reduce, include_self);
    }
    const bool requiresGrad = ShouldUseAutogradProd(self, dim, index, src, reduce, "scatter_reduce_()");
    if (requiresGrad) {
        // check_inplace needs the operation's grad requirement, including a differentiable src.
        torch::autograd::check_inplace(self, requiresGrad);
        (void)ScatterReduceProdInplaceFn::apply(self, src, index, dim, include_self);
        return self;
    }
    at::AutoDispatchBelowADInplaceOrView guard;
    ScatterReduceInplaceTwoPrivateUse1(self, dim, index, src, reduce, include_self);
    // This path bypasses ADInplaceOrView and has no mark_dirty to update saved tensors.
    torch::autograd::increment_version(self);
    return self;
}

// ============================================================================
// Direct Native C API Entry Points (for DECEMBER_NPU_ADAPTER & testing)
// ============================================================================

at::Tensor NativeScatterReduceProd(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    bool includeSelf,
    c10::optional<at::Tensor> outOpt,
    bool inplace)
{
    (void)ValidateCommonInputs(self, dim, index, src, "prod");
    if (inplace) {
        at::Tensor target = self;
        RunForwardProdCore(self, dim, index, src, includeSelf, target, true);
        return target;
    }
    if (outOpt.has_value()) {
        at::Tensor out = outOpt.value();
        RunForwardProdCore(self, dim, index, src, includeSelf, out, true);
        return out;
    }
    at::Tensor out = at::empty(self.sizes(), self.options());
    RunForwardProdCore(self, dim, index, src, includeSelf, out, true);
    return out;
}

size_t QueryForwardWorkspaceBytes(
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    bool includeSelf,
    const at::Tensor &out)
{
    (void)ValidateCommonInputs(self, dim, index, src, "prod");
    size_t wsBytes = 0U;
    cann_ops_sparse::RunAclSparse(self, [&](cann_ops_sparse::AclSparseContext &context) {
        AclTensorDescrGuard selfD(self);
        AclTensorDescrGuard indexD(index);
        AclTensorDescrGuard srcD(src);
        AclTensorDescrGuard outD(out);
        ACLSPARSE_CHECK(aclSparseScatterReduce_prod_bufferSize(
            context.handle(), selfD.constGet(), dim, indexD.constGet(), srcD.constGet(),
            includeSelf, outD.constGet(), &wsBytes));
    });
    return wsBytes;
}

size_t QueryBackwardWorkspaceBytes(
    const at::Tensor &gradOutput,
    const at::Tensor &self,
    int64_t dim,
    const at::Tensor &index,
    const at::Tensor &src,
    bool includeSelf,
    bool needGradSelf,
    bool needGradSrc)
{
    (void)ValidateCommonInputs(self, dim, index, src, "prod");
    size_t wsBytes = 0U;
    cann_ops_sparse::RunAclSparse(gradOutput, [&](cann_ops_sparse::AclSparseContext &context) {
        AclTensorDescrGuard goD(gradOutput);
        AclTensorDescrGuard selfD(self);
        AclTensorDescrGuard indexD(index);
        AclTensorDescrGuard srcD(src);
        ACLSPARSE_CHECK(aclSparseScatterReduce_prod_backward_bufferSize(
            context.handle(), goD.constGet(), selfD.constGet(), dim, indexD.constGet(),
            srcD.constGet(), includeSelf, needGradSelf, needGradSrc, &wsBytes));
    });
    return wsBytes;
}

void ReleaseCachedHandles()
{
    cann_ops_sparse::AclSparseHandleCache::Clear();
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
{
    m.impl("scatter_reduce.two", &ScatterReduceTwoPrivateUse1);
    m.impl("scatter_reduce.two_out", &ScatterReduceTwoOutPrivateUse1);
    m.impl("scatter_reduce_.two", &ScatterReduceInplaceTwoPrivateUse1);
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m)
{
    m.impl("scatter_reduce.two", &ScatterReduceTwoAutograd);
    m.impl("scatter_reduce_.two", &ScatterReduceInplaceTwoAutograd);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("native_scatter_reduce_prod", &NativeScatterReduceProd,
          "Invoke exported aclSparseScatterReduce_prod directly on NPU");
    m.def("query_forward_workspace_bytes", &QueryForwardWorkspaceBytes,
          "Query forward workspace bytes from aclSparseScatterReduce_prod_bufferSize");
    m.def("query_backward_workspace_bytes", &QueryBackwardWorkspaceBytes,
          "Query backward workspace bytes from aclSparseScatterReduce_prod_backward_bufferSize");
    m.def("release_cached_handles", &ReleaseCachedHandles,
          "Release cached ACLSparse handles before runtime shutdown");
}
