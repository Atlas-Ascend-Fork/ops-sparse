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
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/native/NonEmptyUtils.h>
#include <ATen/native/Resize.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/bit_cast.h>
#include <c10/util/safe_numerics.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#define OPS_SPARSE_TORCH_NPU_BUILD
#include "cann_ops_sparse.h"
#include "aclsparse_handle_internal.h"

namespace {

void CheckStatus(aclsparseStatus_t status, const char* api)
{
    TORCH_CHECK(status == ACL_SPARSE_STATUS_SUCCESS, api, " failed with aclSPARSE status ",
                static_cast<int>(status));
}

aclDataType DeviceDtype(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kFloat: return ACL_FLOAT;
        case at::kHalf: return ACL_FLOAT16;
        case at::kBFloat16: return ACL_BF16;
        case at::kDouble: return ACL_DOUBLE;
        case at::kByte: return ACL_UINT8;
        case at::kChar: return ACL_INT8;
        case at::kShort: return ACL_INT16;
        case at::kInt: return ACL_INT32;
        case at::kLong: return ACL_INT64;
        case at::kBool: return ACL_BOOL;
        case at::kComplexFloat: return ACL_COMPLEX64;
        case at::kComplexDouble: return ACL_COMPLEX128;
        default: TORCH_CHECK(false, "scatter_reduce(): unsupported dtype ", dtype);
    }
}

aclsparseScatterReduceTensor Describe(const at::Tensor& tensor)
{
    const auto byteOffset = static_cast<size_t>(tensor.storage_offset()) * tensor.element_size();
    const auto storageSize = tensor.storage().nbytes();
    TORCH_CHECK(byteOffset <= storageSize, "scatter_reduce(): storage offset exceeds tensor storage");
    // A scalar describes one element to the native kernel and retains its Torch shape.
    static constexpr int64_t scalarExtent = 1;
    const bool scalar = tensor.dim() == 0;
    return {tensor.data_ptr(), scalar ? &scalarExtent : tensor.sizes().data(),
            scalar ? &scalarExtent : tensor.strides().data(), at::native::ensure_nonempty_dim(tensor.dim()),
            DeviceDtype(tensor.scalar_type()), tensor.device().index(), storageSize - byteOffset};
}

bool HasScatterBaseFormat(const at::Tensor& tensor)
{
    const auto format = at_npu::native::custom_ops::get_npu_format(tensor);
    return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NHWC ||
        format == ACL_FORMAT_NCDHW;
}

at::Tensor ScatterFormatCastSource(const at::Tensor& tensor)
{
    TORCH_CHECK(tensor.storage_offset() == 0,
                "scatter_reduce(): private-format slices with a nonzero storage offset are unsupported");
    if (tensor.is_contiguous()) {
        return tensor;
    }
    TORCH_CHECK(tensor.dim() >= 2 &&
                at_npu::native::custom_ops::get_npu_format(tensor) == ACL_FORMAT_FRACTAL_NZ,
                "scatter_reduce(): non-contiguous private formats require a last-two-dimension FRACTAL_NZ transpose");
    // ACLNN can cast the contiguous NZ base. Reapply the view after casting to ND.
    auto base = tensor.transpose(-2, -1);
    TORCH_CHECK(base.is_contiguous(),
                "scatter_reduce(): FRACTAL_NZ transpose does not recover a contiguous tensor");
    return base;
}

at::Tensor ScatterBaseInput(const at::Tensor& tensor)
{
    if (HasScatterBaseFormat(tensor)) {
        return tensor;
    }
    const auto source = ScatterFormatCastSource(tensor);
    auto plain = at_npu::native::custom_ops::npu_format_cast(source, ACL_FORMAT_ND);
    TORCH_CHECK(HasScatterBaseFormat(plain),
                "scatter_reduce(): the input could not be converted to a base format");
    return source.is_same(tensor) ? plain : plain.transpose(-2, -1);
}

at::Tensor ScatterBaseOutput(const at::Tensor& out)
{
    auto result = ScatterBaseInput(out);
    TORCH_CHECK(result.is_same(out) || (out.storage_offset() == 0 && !out.is_neg() && !out.is_conj() &&
                result.storage_offset() == 0 && result.storage().nbytes() == result.nbytes()),
                "scatter_reduce(): a private-format output must cover its base tensor");
    return result;
}

void WriteScatterOutput(at::Tensor& out, const at::Tensor& result)
{
    if (out.is_same(result)) {
        return;
    }
    auto target = ScatterFormatCastSource(out);
    const auto format = at_npu::native::custom_ops::get_npu_format(target);
    const auto source = target.is_same(out) ? result : result.transpose(-2, -1);
    const auto packed = at_npu::native::custom_ops::npu_format_cast(source, format);
    TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(packed) == format &&
                at_npu::native::custom_ops::get_storage_size(packed) ==
                    at_npu::native::custom_ops::get_storage_size(target) &&
                packed.storage_offset() == 0 && packed.storage().nbytes() == target.storage().nbytes() &&
                target.storage().nbytes() / target.element_size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                "scatter_reduce(): incompatible private-format storage for output writeback");
    // A5 copy_ rejects NZ. These tensors now have matching physical layouts.
    at_npu::native::custom_ops::copy_memory_(target, packed, true);
}

void ValidateSparseReduceOutput(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                                const at::Tensor& src, bool mean, at::Tensor& out)
{
    TORCH_CHECK(self.device().is_privateuseone() && index.device() == self.device() &&
                src.device() == self.device() && out.device() == self.device(),
                "scatter_reduce(): all tensors must be on the same NPU device");
    TORCH_CHECK(self.scalar_type() == src.scalar_type() && self.scalar_type() == out.scalar_type(),
                "scatter_reduce(): self.dtype, src.dtype and out.dtype must match");
    TORCH_CHECK(index.numel() == 0 || index.scalar_type() == at::kInt || index.scalar_type() == at::kLong,
                "scatter_reduce(): index dtype must be int32 or int64");
    const auto rank = at::native::ensure_nonempty_dim(self.dim());
    TORCH_CHECK(index.numel() == 0 || (at::native::ensure_nonempty_dim(index.dim()) == rank &&
                                      at::native::ensure_nonempty_dim(src.dim()) == rank),
                "scatter_reduce(): index and src must have the same number of dimensions as self");
    TORCH_CHECK(!mean || index.numel() == 0 || self.scalar_type() != at::kBool,
                "scatter_reduce(): mean is not implemented for Bool");
    if (index.numel() != 0) {
        for (int64_t d = 0; d < rank; ++d) {
            const auto indexSize = at::native::ensure_nonempty_size(index, d);
            TORCH_CHECK(indexSize <= at::native::ensure_nonempty_size(src, d) &&
                            (d == dim || indexSize <= at::native::ensure_nonempty_size(self, d)),
                        "scatter_reduce(): index size exceeds the input extent at dimension ", d);
        }
    }
    at::assert_no_internal_overlap(out);
    at::assert_no_overlap(out, index);
    at::assert_no_overlap(out, src);
    if (!out.is_same(self)) {
        at::assert_no_overlap(out, self);
    }
    at::native::resize_output(out, self.sizes());
}

aclsparseContext MakeScatterContext(aclrtStream stream, bool deterministic, const at::Tensor& workspace = {})
{
    const bool useWorkspace = workspace.defined();
    return {
        .stream = stream,
        .user_workspace = useWorkspace ? workspace.data_ptr() : nullptr,
        .user_workspace_size = useWorkspace ? workspace.nbytes() : 0,
        .use_user_workspace = useWorkspace,
        .scatter_reduce_deterministic = deterministic,
    };
}

void LaunchSparseReduce(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                        const at::Tensor& src, bool mean, bool includeSelf, const at::Tensor& out)
{
    const auto stream = c10_npu::getCurrentNPUStream(self.device().index());
    const auto selfView = Describe(self);
    const auto indexView = Describe(index);
    const auto srcView = Describe(src);
    const auto outView = Describe(out);
    const auto launch = mean ? aclSparseScatterReduce_mean : aclSparseScatterReduce_sum;
    const char* name = mean ? "aclSparseScatterReduce_mean" : "aclSparseScatterReduce_sum";
    const auto aclStream = stream.stream(false);
    const bool deterministic = at::globalContext().deterministicAlgorithms();
    auto queryContext = MakeScatterContext(aclStream, deterministic);
    size_t bytes = 0;
    CheckStatus(aclSparseScatterReduceGetWorkspaceSize(&queryContext, &selfView, dim, &indexView,
                &srcView, includeSelf, mean, &outView, &bytes), "aclSparseScatterReduceGetWorkspaceSize");
    at::Tensor workspace;
    if (bytes != 0) {
        workspace = at::empty({static_cast<int64_t>(bytes)}, self.options().dtype(at::kByte));
    }
    for (const auto* tensor : std::array<const at::Tensor*, 5>{&self, &index, &src, &out, &workspace}) {
        if (tensor->defined() && tensor->numel() != 0) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    auto command = [=, output = out, scratch = std::move(workspace)]() -> int {
        // Keep storage and descriptor metadata alive until task submission.
        auto context = MakeScatterContext(aclStream, deterministic, scratch);
        const auto input = Describe(self);
        const auto indices = Describe(index);
        const auto updates = Describe(src);
        const auto result = Describe(output);
        CheckStatus(launch(&context, &input, dim, &indices, &updates, includeSelf, &result), name);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(name, command);
}

at::Tensor& SparseReduceOut(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                           const at::Tensor& src, bool mean, bool includeSelf, at::Tensor& out)
{
    c10::DeviceGuard deviceGuard(self.device());
    dim = at::maybe_wrap_dim(dim, self.dim());
    ValidateSparseReduceOutput(self, dim, index, src, mean, out);
    if (index.numel() == 0) {
        if (!out.is_same(self)) {
            auto result = ScatterBaseOutput(out);
            result.copy_(ScatterBaseInput(self));
            WriteScatterOutput(out, result);
        }
        return out;
    }
    auto result = ScatterBaseOutput(out);
    const auto indices = ScatterBaseInput(index);
    const auto nativeIndex = indices.scalar_type() == at::kInt ? indices.to(at::kLong) : indices;
    LaunchSparseReduce(ScatterBaseInput(self), dim, nativeIndex, ScatterBaseInput(src),
                       mean, includeSelf, result);
    WriteScatterOutput(out, result);
    return out;
}

using DependencyKernel = aclsparseStatus_t (*)(aclsparseHandle_t, const aclsparseScatterReduceTensor*,
    int64_t, const aclsparseScatterReduceTensor*, const aclsparseScatterReduceTensor*);

void LaunchSparseDependency(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                            const at::Tensor& out, DependencyKernel kernel, const char* name, bool needsMask)
{
    const auto stream = c10_npu::getCurrentNPUStream(self.device().index());
    const auto aclStream = stream.stream(false);
    at::Tensor workspace;
    if (needsMask && self.scalar_type() != at::kFloat) {
        const int64_t bytes = self.numel() * sizeof(uint32_t);
        workspace = at::empty({bytes}, self.options().dtype(at::kByte));
    }
    for (const auto* tensor : std::array<const at::Tensor*, 4>{&self, &index, &out, &workspace}) {
        if (tensor->defined() && tensor->numel() != 0) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    auto command = [=, output = out, scratch = std::move(workspace)]() -> int {
        auto context = MakeScatterContext(aclStream, false, scratch);
        const auto input = Describe(self);
        const auto indices = Describe(index);
        const auto result = Describe(output);
        CheckStatus(kernel(&context, &input, dim, &indices, &result), name);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(name, command);
}

at::Tensor& RunSparseDependency(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                               at::Tensor& out, DependencyKernel kernel, const char* name, bool needsMask)
{
    c10::DeviceGuard deviceGuard(self.device());
    TORCH_CHECK(index.device() == self.device() && out.device() == self.device() &&
                out.scalar_type() == self.scalar_type(), name, ": tensor device or dtype mismatch");
    TORCH_CHECK(index.scalar_type() == at::kLong, name, ": index must have dtype int64");
    const auto expectedSizes = needsMask ? self.sizes() : index.sizes();
    TORCH_CHECK(out.sizes().equals(expectedSizes), name, ": output shape must match ", needsMask ? "self" : "index");
    at::assert_no_internal_overlap(out);
    at::assert_no_overlap(out, index);
    at::assert_no_overlap(out, self);
    dim = at::maybe_wrap_dim(dim, self.dim());
    auto result = ScatterBaseOutput(out);
    LaunchSparseDependency(ScatterBaseInput(self), dim, ScatterBaseInput(index),
                           result, kernel, name, needsMask);
    WriteScatterOutput(out, result);
    return out;
}

at::Tensor& SparseGatherOut(const at::Tensor& self, int64_t dim, const at::Tensor& index, at::Tensor& out)
{
    return RunSparseDependency(self, dim, index, out, aclSparseScatterGather, "aclSparseScatterGather", false);
}

at::Tensor& SparseScatterZeroOut(const at::Tensor& self, int64_t dim, const at::Tensor& index, at::Tensor& out)
{
    return RunSparseDependency(self, dim, index, out, aclSparseScatterZero, "aclSparseScatterZero", true);
}

bool IsFloatMatrix(const at::Tensor& self, const at::Tensor& index)
{
    return self.dim() == 2 && index.dim() == 2 && index.scalar_type() == at::kLong &&
        (self.scalar_type() == at::kFloat || self.scalar_type() == at::kHalf ||
         self.scalar_type() == at::kBFloat16);
}

#ifdef OPS_SPARSE_SCATTER_REDUCE_ATEN_REGISTRATION
bool UseWorkspaceFreeCopy(const at::Tensor& tensor)
{
    if (!tensor.device().is_privateuseone() || tensor.layout() != at::kStrided || tensor.dim() != 2 ||
        tensor.numel() == 0 || tensor.numel() > (1U << 20U) || tensor.is_neg() || tensor.is_conj() ||
        (tensor.scalar_type() != at::kFloat && tensor.scalar_type() != at::kHalf && tensor.scalar_type() != at::kBFloat16)) {
        return false;
    }
    const int64_t columns = tensor.size(1);
    const int64_t columnStride = tensor.stride(1);
    int64_t rowSpan = 0;
    if (columns <= 0 || columnStride <= 0 || c10::mul_overflows(columns, columnStride, &rowSpan) ||
        rowSpan > tensor.stride(0)) {
        return false;
    }
    static const auto getFormat = c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "")
        .typed<int64_t(const at::Tensor&)>();
    return getFormat.call(tensor) == ACL_FORMAT_ND;
}

at::Tensor& WorkspaceFreeCopy(at::Tensor& out, const at::Tensor& input)
{
    c10::DeviceGuard guard(input.device());
    const auto stream = c10_npu::getCurrentNPUStream(input.device().index());
    c10_npu::NPUCachingAllocator::recordStream(input.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(out.storage().data_ptr(), stream);
    const auto aclStream = stream.stream(false);
    auto command = [input, output = out, aclStream]() -> int {
        if (input.is_contiguous() && output.is_contiguous()) {
            const auto bytes = static_cast<size_t>(input.numel()) * input.element_size();
            const auto status = aclrtMemcpyAsync(output.data_ptr(), bytes, input.data_ptr(), bytes,
                                                ACL_MEMCPY_DEVICE_TO_DEVICE, aclStream);
            TORCH_CHECK(status == ACL_SUCCESS, "ScatterReduce device copy failed with ACL status ", status);
            return 0;
        }
        aclsparseContext context;
        context.stream = aclStream;
        const auto self = Describe(input);
        const auto result = Describe(output);
        const int64_t empty[] = {0, 0};
        const aclsparseScatterReduceTensor index{nullptr, empty, empty, 2, ACL_INT64, self.device, 0};
        const aclsparseScatterReduceTensor src{nullptr, empty, empty, 2, self.dtype, self.device, 0};
        CheckStatus(aclSparseScatterReduce_sum(&context, &self, 0, &index, &src, true, &result),
                    "aclSparseScatterReduce empty update");
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclSparseScatterReduce empty update", command);
    return out;
}

std::optional<c10::SafeKernelFunction> originalCopy;
std::optional<c10::SafeKernelFunction> originalClone;

at::Tensor& ScatterCompatibleCopy(c10::DispatchKeySet keys, at::Tensor& self, const at::Tensor& src, bool nonBlocking)
{
    if (self.device() == src.device() && self.scalar_type() == src.scalar_type() && self.sizes().equals(src.sizes()) &&
        UseWorkspaceFreeCopy(self) && UseWorkspaceFreeCopy(src) && !self.is_alias_of(src)) {
        return WorkspaceFreeCopy(self, src);
    }
    c10::Stack stack{self, src, nonBlocking};
    originalCopy->callBoxed(originalCopy->opHandle(), keys, &stack);
    return self;
}

at::Tensor ScatterCompatibleClone(c10::DispatchKeySet keys, const at::Tensor& self,
    std::optional<at::MemoryFormat> memoryFormat)
{
    const auto format = memoryFormat.value_or(at::MemoryFormat::Preserve);
    if ((format == at::MemoryFormat::Preserve || format == at::MemoryFormat::Contiguous) && UseWorkspaceFreeCopy(self)) {
        auto out = format == at::MemoryFormat::Preserve && self.is_non_overlapping_and_dense() ?
            at::empty_strided(self.sizes(), self.strides(), self.options()) : at::empty(self.sizes(), self.options());
        WorkspaceFreeCopy(out, self);
        return out;
    }
    c10::Stack stack{self, memoryFormat.has_value() ? c10::IValue(static_cast<int64_t>(*memoryFormat)) : c10::IValue()};
    originalClone->callBoxed(originalClone->opHandle(), keys, &stack);
    return std::move(stack.back()).toTensor();
}
#endif

std::pair<at::Tensor, at::Tensor> RunSparseBackward(const at::Tensor& grad, const at::Tensor& index,
    int64_t dim, bool mean, bool includeSelf, bool needSelf, bool needSrc)
{
    c10::DeviceGuard guard(grad.device());
    // The device descriptor reads storage directly and cannot carry PyTorch's negative bit.
    const auto gradValues = ScatterBaseInput(grad.resolve_neg());
    const auto indices = ScatterBaseInput(index);
    auto gradSelf = needSelf ? at::empty(grad.sizes(), grad.options()) : at::Tensor();
    auto gradSrc = needSrc ? at::empty(index.sizes(), grad.options()) : at::Tensor();
    const auto stream = c10_npu::getCurrentNPUStream(grad.device().index());
    for (const auto* tensor : std::array<const at::Tensor*, 4>{&gradValues, &indices, &gradSelf, &gradSrc}) {
        if (tensor->defined()) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    const auto aclStream = stream.stream(false);
    auto command = [=]() -> int {
        aclsparseContext context;
        context.stream = aclStream;
        const auto gradView = Describe(gradValues);
        const auto indexView = Describe(indices);
        const auto selfView = gradSelf.defined() ? Describe(gradSelf) : aclsparseScatterReduceTensor{};
        const auto srcView = gradSrc.defined() ? Describe(gradSrc) : aclsparseScatterReduceTensor{};
        CheckStatus(aclSparseScatterReduceBackward(&context, &gradView, dim, &indexView, mean, includeSelf,
            gradSelf.defined() ? &selfView : nullptr, gradSrc.defined() ? &srcView : nullptr),
            "aclSparseScatterReduceBackward");
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclSparseScatterReduceBackward", command);
    return {gradSelf, gradSrc};
}

std::tuple<at::Tensor, at::Tensor> RunDifferentiableBackward(const at::Tensor& grad, const at::Tensor& index,
    int64_t dim, bool mean, bool includeSelf, bool needSelf, bool needSrc)
{
    at::Tensor count;
    if (mean) {
        count = includeSelf ? at::ones_like(grad) : at::zeros_like(grad);
        count = count.scatter_add(dim, index, at::ones_like(index, grad.options()));
        count.masked_fill_(count.eq(0), 1);
    }
    at::Tensor gradSelf;
    if (needSelf) {
        gradSelf = mean ? grad.div(count) : grad;
        if (!includeSelf) {
            gradSelf = gradSelf.scatter(dim, index, 0);
        }
    }
    at::Tensor gradSrc;
    if (needSrc) {
        gradSrc = grad.gather(dim, index);
        if (mean) {
            gradSrc = gradSrc.div(count.gather(dim, index));
        }
    }
    return {gradSelf, gradSrc};
}

class ScatterReduceAutograd : public torch::autograd::Function<ScatterReduceAutograd> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor self, const at::Tensor& index,
        const at::Tensor& src, int64_t dim, bool mean, bool includeSelf, bool inplace)
    {
        ctx->save_for_backward({index, src});
        ctx->saved_data["dim"] = dim;
        ctx->saved_data["mean"] = mean;
        ctx->saved_data["include_self"] = includeSelf;
        at::AutoDispatchBelowADInplaceOrView guard;
        const auto mode = mean ? "mean" : "sum";
        if (inplace) {
            ctx->mark_dirty({self});
            return self.scatter_reduce_(dim, index, src, mode, includeSelf);
        }
        return self.scatter_reduce(dim, index, src, mode, includeSelf);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list gradOutputs)
    {
        const auto saved = ctx->get_saved_variables();
        const auto& index = saved[0];
        const auto& grad = gradOutputs[0];
        const auto dim = ctx->saved_data.at("dim").toInt();
        const bool mean = ctx->saved_data.at("mean").toBool();
        const bool includeSelf = ctx->saved_data.at("include_self").toBool();
        const bool needSelf = ctx->needs_input_grad(0);
        const bool needSrc = ctx->needs_input_grad(2);
        at::Tensor gradSelf;
        at::Tensor gradSrc;
        if (grad.dim() == 0 || index.dim() == 0) {
            // ScatterValue expects ranked tensors on NPU. Restore the original gradient shapes afterward.
            std::tie(gradSelf, gradSrc) = RunDifferentiableBackward(
                grad.reshape({-1}), index.reshape({-1}), dim, mean, includeSelf, needSelf, needSrc);
            if (needSelf) {
                gradSelf = gradSelf.reshape(grad.sizes());
            }
            if (needSrc) {
                gradSrc = gradSrc.reshape(index.sizes());
            }
        } else if (!mean && includeSelf) {
            if (needSelf) {
                gradSelf = grad;
            }
            if (needSrc) {
                if (!at::GradMode::is_enabled() && grad.scalar_type() == at::kFloat && (dim == 0 || dim == -2) &&
                    index.numel() <= (1U << 20U)) {
                    gradSrc = at::empty(index.sizes(), grad.options());
                    SparseGatherOut(grad.resolve_neg(), dim, index, gradSrc);
                } else {
                    gradSrc = grad.gather(dim, index);
                }
            }
        } else if (at::GradMode::is_enabled()) {
            // Keep the first derivative differentiable when create_graph is requested.
            std::tie(gradSelf, gradSrc) = RunDifferentiableBackward(grad, index, dim, mean, includeSelf, needSelf, needSrc);
        } else {
            std::tie(gradSelf, gradSrc) = RunSparseBackward(grad, index, dim, mean, includeSelf, needSelf, needSrc);
        }
        return {gradSelf, {}, gradSrc, {}, {}, {}, {}};
    }
};

bool CanUseScatterBackward(const at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode)
{
    if ((!at::GradMode::is_enabled() || (!self.requires_grad() && !src.requires_grad())) ||
        !(mode == "mean" || mode == "sum") ||
        !index.sizes().equals(src.sizes()) || self._fw_grad(0).defined() || src._fw_grad(0).defined()) {
        return false;
    }
    if (self.dim() <= 1 && index.dim() <= 1 && (self.dim() == 0 || index.dim() == 0)) {
        return dim == 0 || dim == -1;
    }
    if (!IsFloatMatrix(self, index) || index.numel() == 0 || dim < -2 || dim >= 2) {
        return false;
    }
    const auto axis = dim < 0 ? dim + 2 : dim;
    return self.size(axis) <= (axis == 0 ? 512 : 8192) && index.size(axis) <= 8192;
}

at::Tensor CallBaseScatterAutograd(c10::DispatchKeySet keys, const at::Tensor& self, int64_t dim,
    const at::Tensor& index, const at::Tensor& src, std::string_view mode, bool includeSelf, bool inplace)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    // The generated Autograd implementation is shared across devices. Invoke it with
    // the original key set so that its backend redispatch still selects the NPU.
    static const auto functional = dispatcher.findSchemaOrThrow("aten::scatter_reduce", "two")
        .getComputedKernelForDispatchKey(c10::DispatchKey::AutogradCPU);
    static const auto inPlace = dispatcher.findSchemaOrThrow("aten::scatter_reduce_", "two")
        .getComputedKernelForDispatchKey(c10::DispatchKey::AutogradCPU);
    const auto& kernel = inplace ? inPlace : functional;
    c10::Stack stack{self, dim, index, src, std::string(mode), includeSelf};
    kernel.callBoxed(kernel.opHandle(), keys, &stack);
    return std::move(stack.back()).toTensor();
}

std::optional<at::Tensor> SumMeanReduceAutograd(const at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode, bool includeSelf)
{
    if (CanUseScatterBackward(self, dim, index, src, mode)) {
        return ScatterReduceAutograd::apply(self, index, src, dim, mode == "mean", includeSelf, false);
    }
    return std::nullopt;
}

bool SumMeanReduceInplaceAutograd(at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode, bool includeSelf)
{
    if (!CanUseScatterBackward(self, dim, index, src, mode)) {
        return false;
    }
    torch::autograd::check_inplace(self, true);
    ScatterReduceAutograd::apply(self, index, src, dim, mode == "mean", includeSelf, true);
    return true;
}

bool IsAmaxOrAminMode(std::string_view mode)
{
    return mode == "amax" || mode == "amin";
}

bool TryDispatchAmaxAminTwo(const at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode, bool includeSelf, at::Tensor& result)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    const auto op = dispatcher.findSchema({"ops_sparse::scatter_reduce_amax_amin_two", ""});
    if (!op.has_value()) {
        return false;
    }
    c10::Stack stack{self, dim, index, src, std::string(mode), includeSelf};
    dispatcher.callBoxed(*op, &stack);
    result = std::move(stack.back()).toTensor();
    return true;
}

bool TryDispatchAmaxAminInplace(at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode, bool includeSelf)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    const auto op = dispatcher.findSchema({"ops_sparse::scatter_reduce_amax_amin_inplace_two", ""});
    if (!op.has_value()) {
        return false;
    }
    c10::Stack stack{self, dim, index, src, std::string(mode), includeSelf};
    dispatcher.callBoxed(*op, &stack);
    return true;
}

bool TryDispatchAmaxAminOut(const at::Tensor& self, int64_t dim, const at::Tensor& index,
    const at::Tensor& src, std::string_view mode, bool includeSelf, at::Tensor& out)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    const auto op = dispatcher.findSchema({"ops_sparse::scatter_reduce_amax_amin_two_out", ""});
    if (!op.has_value()) {
        return false;
    }
    c10::Stack stack{self, dim, index, src, std::string(mode), includeSelf, out};
    dispatcher.callBoxed(*op, &stack);
    return true;
}

at::Tensor& CallBaseScatterOutAutograd(c10::DispatchKeySet keys, const at::Tensor& self, int64_t dim,
    const at::Tensor& index, const at::Tensor& src, std::string_view mode, bool includeSelf, at::Tensor& out)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    static const auto outKernel = dispatcher.findSchemaOrThrow("aten::scatter_reduce", "two_out")
        .getComputedKernelForDispatchKey(c10::DispatchKey::AutogradCPU);
    c10::Stack stack{self, dim, index, src, std::string(mode), includeSelf, out};
    outKernel.callBoxed(outKernel.opHandle(), keys, &stack);
    return out;
}

at::Tensor TorchReduceAutograd(c10::DispatchKeySet keys, const at::Tensor& self, int64_t dim,
    const at::Tensor& index, const at::Tensor& src, std::string_view mode, bool includeSelf)
{
    if (IsAmaxOrAminMode(mode)) {
        at::Tensor out;
        if (TryDispatchAmaxAminTwo(self, dim, index, src, mode, includeSelf, out)) {
            return out;
        }
    }
    if (auto res = SumMeanReduceAutograd(self, dim, index, src, mode, includeSelf); res.has_value()) {
        return *res;
    }
    return CallBaseScatterAutograd(keys, self, dim, index, src, mode, includeSelf, false);
}

at::Tensor& TorchReduceInplaceAutograd(c10::DispatchKeySet keys, at::Tensor& self, int64_t dim,
    const at::Tensor& index, const at::Tensor& src, std::string_view mode, bool includeSelf)
{
    if (IsAmaxOrAminMode(mode) && TryDispatchAmaxAminInplace(self, dim, index, src, mode, includeSelf)) {
        return self;
    }
    if (!SumMeanReduceInplaceAutograd(self, dim, index, src, mode, includeSelf)) {
        CallBaseScatterAutograd(keys, self, dim, index, src, mode, includeSelf, true);
    }
    return self;
}

at::Tensor& TorchReduceOutAutograd(c10::DispatchKeySet keys, const at::Tensor& self, int64_t dim,
    const at::Tensor& index, const at::Tensor& src, std::string_view mode, bool includeSelf, at::Tensor& out)
{
    if (IsAmaxOrAminMode(mode) && TryDispatchAmaxAminOut(self, dim, index, src, mode, includeSelf, out)) {
        return out;
    }
    return CallBaseScatterOutAutograd(keys, self, dim, index, src, mode, includeSelf, out);
}

bool ScatterReduceRouterInstalledFlag()
{
    return true;
}

#ifdef OPS_SPARSE_SCATTER_REDUCE_ATEN_REGISTRATION
at::Tensor TorchGather(const at::Tensor& self, int64_t dim, const at::Tensor& index, bool sparseGrad)
{
    auto out = at::empty(index.sizes(), self.options());
    const auto size = index.numel();
    const bool matrix = IsFloatMatrix(self, index);
    const bool columns = dim == 0 || dim == -2;
    const bool rows = dim == 1 || dim == -1;
    const bool small = size > 0 && size <= 4096 && (columns || rows);
    const bool packedColumns = columns && size >= (1U << 20U);
    const bool cachedRows = matrix && rows && self.size(1) <= 1024 && size >= 65536;
    if (matrix && size <= UINT32_MAX && (small || packedColumns || cachedRows)) {
        SparseGatherOut(self, dim, index, out);
    } else {
        at::gather_out(out, self, dim, index, sparseGrad);
    }
    return out;
}

at::Tensor TorchScatterValue(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& val)
{
    auto out = at::empty_like(self, self.options(), at::MemoryFormat::Contiguous);
    const bool matrix = IsFloatMatrix(self, index);
    const bool rows = dim == 1 || dim == -1;
    const auto size = index.numel();
    const bool fitsLocalRows = matrix && rows && self.size(1) <= 512 && index.size(1) <= 8192;
    const bool zeroMaskSize = size > 0 && size <= UINT32_MAX &&
        (size <= 65536 || (self.scalar_type() == at::kFloat && (self.numel() >= (1U << 20U) || fitsLocalRows)));
    if (matrix && zeroMaskSize &&
        !val.isComplex() && val.toDouble() == 0.0 && !std::signbit(val.toDouble())) {
        SparseScatterZeroOut(self, dim, index, out);
    } else {
        at::scatter_out(out, self, dim, index, val);
    }
    return out;
}

at::Tensor& TorchMaskedFill(at::Tensor& self, const at::Tensor& mask, const at::Scalar& replacement)
{
    if (self.scalar_type() == at::kDouble) {
        auto bits = self.view(at::kLong);
        const auto valueBits = c10::bit_cast<int64_t>(replacement.toDouble());
        bits.copy_(at::where(mask, at::Scalar(valueBits), bits));
    } else {
        self.copy_(at::where(mask, replacement, self));
    }
    return self;
}

at::Tensor& TorchReduceOut(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                           const at::Tensor& src, std::string_view reduce, bool includeSelf,
                           at::Tensor& out)
{
    if (reduce == "sum" || reduce == "mean") {
        return SparseReduceOut(self, dim, index, src, reduce == "mean", includeSelf, out);
    }
    if (IsAmaxOrAminMode(reduce) && TryDispatchAmaxAminOut(self, dim, index, src, reduce, includeSelf, out)) {
        return out;
    }
    auto cpuOut = at::empty({0}, out.options().device(at::kCPU));
    at::scatter_reduce_out(cpuOut, self.cpu(), dim, index.cpu(), src.cpu(), reduce, includeSelf);
    at::native::resize_output(out, cpuOut.sizes());
    out.copy_(cpuOut);
    return out;
}

at::Tensor TorchReduce(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                       const at::Tensor& src, std::string_view reduce, bool includeSelf)
{
    if (IsAmaxOrAminMode(reduce)) {
        at::Tensor res;
        if (TryDispatchAmaxAminTwo(self, dim, index, src, reduce, includeSelf, res)) {
            return res;
        }
    }
    auto out = at::empty_like(self, self.options(), at::MemoryFormat::Contiguous);
    TorchReduceOut(self, dim, index, src, reduce, includeSelf, out);
    return out;
}

at::Tensor& TorchReduceInplace(at::Tensor& self, int64_t dim, const at::Tensor& index,
                               const at::Tensor& src, std::string_view reduce, bool includeSelf)
{
    if (IsAmaxOrAminMode(reduce) && TryDispatchAmaxAminInplace(self, dim, index, src, reduce, includeSelf)) {
        return self;
    }
    return TorchReduceOut(self, dim, index, src, reduce, includeSelf, self);
}
#endif

}  // namespace

TORCH_LIBRARY_FRAGMENT(ops_sparse, m)
{
    m.def("scatter_reduce_out(Tensor self, int dim, Tensor index, Tensor src, "
          "bool mean, bool include_self, Tensor(a!) out) -> Tensor(a!)");
    m.def("scatter_grad_gather_out(Tensor self, int dim, Tensor index, Tensor(a!) out) -> Tensor(a!)");
    m.def("scatter_grad_zero_out(Tensor self, int dim, Tensor index, Tensor(a!) out) -> Tensor(a!)");
    m.def("scatter_reduce_sum_mean_two(Tensor self, int dim, Tensor index, Tensor src, "
          "str reduce, bool include_self) -> Tensor?");
    m.def("scatter_reduce_sum_mean_inplace_two(Tensor(a!) self, int dim, Tensor index, Tensor src, "
          "str reduce, bool include_self) -> bool");
}

TORCH_LIBRARY_IMPL(ops_sparse, CompositeImplicitAutograd, m)
{
    m.impl("scatter_reduce_sum_mean_two", TORCH_FN(SumMeanReduceAutograd));
    m.impl("scatter_reduce_sum_mean_inplace_two", TORCH_FN(SumMeanReduceInplaceAutograd));
}

TORCH_LIBRARY_IMPL(ops_sparse, PrivateUse1, m)
{
    m.impl("scatter_reduce_out", TORCH_FN(SparseReduceOut));
    m.impl("scatter_grad_gather_out", TORCH_FN(SparseGatherOut));
    m.impl("scatter_grad_zero_out", TORCH_FN(SparseScatterZeroOut));
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m)
{
    auto& dispatcher = c10::Dispatcher::singleton();
    if (!dispatcher.findSchema({"ops_sparse::scatter_reduce_autograd_router_installed", ""}).has_value()) {
        static torch::Library markerDef(torch::Library::FRAGMENT, "ops_sparse", std::nullopt, __FILE__, __LINE__);
        markerDef.def("scatter_reduce_autograd_router_installed() -> bool");
        static torch::Library markerImpl(torch::Library::IMPL, "ops_sparse",
                                         c10::DispatchKey::CompositeImplicitAutograd, __FILE__, __LINE__);
        markerImpl.impl("scatter_reduce_autograd_router_installed", TORCH_FN(ScatterReduceRouterInstalledFlag));
        m.impl("scatter_reduce.two", TORCH_FN(TorchReduceAutograd));
        m.impl("scatter_reduce_.two", TORCH_FN(TorchReduceInplaceAutograd));
        m.impl("scatter_reduce.two_out", TORCH_FN(TorchReduceOutAutograd));
    }
}

#ifdef OPS_SPARSE_SCATTER_REDUCE_ATEN_REGISTRATION
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
{
    // Retain the installed backend for formats, aliases, and transfers handled by torch_npu.
    auto& dispatcher = c10::Dispatcher::singleton();
    originalCopy.emplace(dispatcher.findSchemaOrThrow("aten::copy_", "")
        .getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1));
    originalClone.emplace(dispatcher.findSchemaOrThrow("aten::clone", "")
        .getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1));
    m.impl("copy_", TORCH_FN(ScatterCompatibleCopy));
    m.impl("clone", TORCH_FN(ScatterCompatibleClone));
    m.impl("scatter_reduce.two", TORCH_FN(TorchReduce));
    m.impl("scatter_reduce.two_out", TORCH_FN(TorchReduceOut));
    m.impl("scatter_reduce_.two", TORCH_FN(TorchReduceInplace));
    m.impl("masked_fill_.Scalar", TORCH_FN(TorchMaskedFill));
    m.impl("gather", TORCH_FN(TorchGather));
    m.impl("scatter.value", TORCH_FN(TorchScatterValue));
}
#endif
