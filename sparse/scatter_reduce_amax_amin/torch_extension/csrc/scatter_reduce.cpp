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
 * \file scatter_reduce.cpp
 * \brief ATen scatter_reduce.{two,two_out} / scatter_reduce_.two 及一阶反向的 NPU C++ wrapper。
 */

#include "aclsparse_common.h"

#include <ATen/MemoryOverlap.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/extension.h>

#include "torch_npu/csrc/aten/CustomFunctions.h"

#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

bool MapToAclFloatDtype(at::ScalarType t, aclDataType& out)
{
    switch (t) {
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
        default:
            return false;
    }
}

bool MapToAclValueDtype(at::ScalarType t, aclDataType& out)
{
    if (MapToAclFloatDtype(t, out)) {
        return true;
    }
    switch (t) {
        case at::kChar:
            out = ACL_INT8;
            return true;
        case at::kByte:
            out = ACL_UINT8;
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
        case at::kBool:
            out = ACL_BOOL;
            return true;
        default:
            return false;
    }
}

bool MapToAclIndexDtype(at::ScalarType t, aclDataType& out)
{
    if (t == at::kLong) {
        out = ACL_INT64;
        return true;
    }
    if (t == at::kInt) {
        out = ACL_INT32;
        return true;
    }
    return false;
}

bool HasBaseFormat(const at::Tensor& tensor)
{
    switch (at_npu::native::custom_ops::get_npu_format(tensor)) {
        case ACL_FORMAT_ND:
        case ACL_FORMAT_NCHW:
        case ACL_FORMAT_NHWC:
        case ACL_FORMAT_NCDHW:
            return true;
        default:
            return false;
    }
}

at::Tensor ExtractContiguousPrivateBase(const at::Tensor& tensor, bool& wasTransposed)
{
    wasTransposed = false;
    TORCH_CHECK(tensor.storage_offset() == 0,
                "scatter_reduce_amax_amin: private-format tensor must have zero storage_offset");
    if (tensor.is_contiguous()) {
        return tensor;
    }
    const int64_t fmt = at_npu::native::custom_ops::get_npu_format(tensor);
    TORCH_CHECK(fmt == ACL_FORMAT_FRACTAL_NZ && tensor.dim() >= 2,
                "scatter_reduce_amax_amin: non-contiguous private format only supports transposed FRACTAL_NZ");
    at::Tensor contigBase = tensor.transpose(-2, -1);
    TORCH_CHECK(contigBase.is_contiguous(),
                "scatter_reduce_amax_amin: transposed FRACTAL_NZ tensor must be contiguous");
    wasTransposed = true;
    return contigBase;
}

at::Tensor ToBaseFormatInput(const at::Tensor& tensor)
{
    if (HasBaseFormat(tensor)) {
        return tensor;
    }
    bool transposed = false;
    const at::Tensor contigBase = ExtractContiguousPrivateBase(tensor, transposed);
    at::Tensor ndTensor = at_npu::native::custom_ops::npu_format_cast(contigBase, ACL_FORMAT_ND);
    TORCH_CHECK(HasBaseFormat(ndTensor), "scatter_reduce_amax_amin: failed to convert input to ND format");
    return transposed ? ndTensor.transpose(-2, -1) : ndTensor;
}

at::Tensor PrepareBaseFormatOutput(const at::Tensor& out)
{
    if (HasBaseFormat(out)) {
        return out;
    }
    at::Tensor ndOut = ToBaseFormatInput(out);
    const bool validBaseCover = (out.storage_offset() == 0) && !out.is_neg() && !out.is_conj() &&
                                (ndOut.storage_offset() == 0) && (ndOut.storage().nbytes() == ndOut.nbytes());
    TORCH_CHECK(validBaseCover, "scatter_reduce_amax_amin: private-format output must cover its full storage");
    return ndOut;
}

void WriteBackPrivateFormatOutput(at::Tensor& out, const at::Tensor& result)
{
    if (out.is_same(result)) {
        return;
    }
    bool transposed = false;
    at::Tensor dstBase = ExtractContiguousPrivateBase(out, transposed);
    const int64_t dstFmt = at_npu::native::custom_ops::get_npu_format(dstBase);
    const at::Tensor srcContig = transposed ? result.transpose(-2, -1) : result;
    const at::Tensor repacked = at_npu::native::custom_ops::npu_format_cast(srcContig, dstFmt);
    const size_t itemBytes = static_cast<size_t>(dstBase.element_size());
    const bool compatLayout =
        (itemBytes > 0U) && (at_npu::native::custom_ops::get_npu_format(repacked) == dstFmt) &&
        (at_npu::native::custom_ops::get_storage_size(repacked) ==
         at_npu::native::custom_ops::get_storage_size(dstBase)) &&
        (repacked.storage_offset() == 0) && (repacked.storage().nbytes() == dstBase.storage().nbytes()) &&
        ((dstBase.storage().nbytes() / itemBytes) <= static_cast<size_t>(std::numeric_limits<int>::max()));
    TORCH_CHECK(compatLayout, "scatter_reduce_amax_amin: incompatible private-format storage for writeback");
    at_npu::native::custom_ops::copy_memory_(dstBase, repacked, true);
}

class ScopedConstTensorDescr {
public:
    ScopedConstTensorDescr(const at::Tensor& t, aclDataType dt)
    {
        TORCH_CHECK(HasBaseFormat(t), "scatter_reduce(): tensor descriptor requires a base NPU format");
        const int32_t ndim = static_cast<int32_t>(t.dim());
        const int64_t* shapePtr = (ndim > 0) ? t.sizes().data() : nullptr;
        const int64_t* stridePtr = (ndim > 0) ? t.strides().data() : nullptr;
        const void* dataPtr = (t.numel() > 0) ? t.const_data_ptr() : nullptr;
        ACLSPARSE_CHECK(aclSparseCreateConstTensorDescr(&descr_, ndim, shapePtr, stridePtr, dt, dataPtr, 0,
                                                        static_cast<int32_t>(t.device().index())));
    }
    ScopedConstTensorDescr(int32_t ndim, const int64_t* shapePtr, const int64_t* stridePtr, aclDataType dt,
                           const void* dataPtr, int32_t deviceId)
    {
        ACLSPARSE_CHECK(aclSparseCreateConstTensorDescr(&descr_, ndim, shapePtr, stridePtr, dt, dataPtr, 0, deviceId));
    }
    ~ScopedConstTensorDescr()
    {
        if (descr_ != nullptr) {
            (void)aclSparseDestroyTensorDescr(descr_);
        }
    }
    ScopedConstTensorDescr(const ScopedConstTensorDescr&) = delete;
    ScopedConstTensorDescr& operator=(const ScopedConstTensorDescr&) = delete;
    aclSparseConstTensorDescr_t get() const { return descr_; }

private:
    aclSparseConstTensorDescr_t descr_ = nullptr;
};

class ScopedTensorDescr {
public:
    ScopedTensorDescr(const at::Tensor& t, aclDataType dt)
    {
        TORCH_CHECK(HasBaseFormat(t), "scatter_reduce(): output tensor descriptor requires a base NPU format");
        const int32_t ndim = static_cast<int32_t>(t.dim());
        const int64_t* shapePtr = (ndim > 0) ? t.sizes().data() : nullptr;
        const int64_t* stridePtr = (ndim > 0) ? t.strides().data() : nullptr;
        void* dataPtr = (t.numel() > 0) ? t.data_ptr() : nullptr;
        ACLSPARSE_CHECK(aclSparseCreateTensorDescr(&descr_, ndim, shapePtr, stridePtr, dt, dataPtr, 0,
                                                   static_cast<int32_t>(t.device().index())));
    }
    ~ScopedTensorDescr()
    {
        if (descr_ != nullptr) {
            (void)aclSparseDestroyTensorDescr(descr_);
        }
    }
    ScopedTensorDescr(const ScopedTensorDescr&) = delete;
    ScopedTensorDescr& operator=(const ScopedTensorDescr&) = delete;
    aclSparseTensorDescr_t get() const { return descr_; }

private:
    aclSparseTensorDescr_t descr_ = nullptr;
};

using IndexImplWeakPtr = c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;

class ValidatedIndexBoundsCache {
public:
    bool Matches(const at::Tensor& index, int64_t dimLimit) const
    {
        const c10::TensorImpl* impl = index.unsafeGetTensorImpl();
        const auto& versionCounter = impl->version_counter();
        if (dimLimit_ != dimLimit || !indexImpl_.has_value() || !versionCounter.enabled()) {
            return false;
        }
        const auto cachedImpl = indexImpl_->lock();
        if (!cachedImpl || cachedImpl.get() != impl || version_ != versionCounter.current_version()) {
            return false;
        }
        return storageOffset_ == index.storage_offset() && sizes_ == index.sizes().vec() &&
               strides_ == index.strides().vec();
    }

    void Store(const at::Tensor& index, int64_t dimLimit)
    {
        const c10::TensorImpl* impl = index.unsafeGetTensorImpl();
        const auto& versionCounter = impl->version_counter();
        if (!versionCounter.enabled()) {
            indexImpl_.reset();
            return;
        }
        indexImpl_.emplace(index.getIntrusivePtr());
        version_ = versionCounter.current_version();
        dimLimit_ = dimLimit;
        storageOffset_ = index.storage_offset();
        sizes_ = index.sizes().vec();
        strides_ = index.strides().vec();
    }

private:
    std::optional<IndexImplWeakPtr> indexImpl_;
    uint32_t version_ = 0;
    int64_t dimLimit_ = 0;
    int64_t storageOffset_ = 0;
    std::vector<int64_t> sizes_;
    std::vector<int64_t> strides_;
};

void CheckIndexBounds(const at::Tensor& index, int64_t normDim, int64_t dimLimit)
{
    if (index.numel() == 0) {
        return;
    }
    TORCH_CHECK(dimLimit > 0, "scatter_reduce(): index is out of bounds for dimension ", normDim, " with size 0");
    thread_local ValidatedIndexBoundsCache cache;
    if (cache.Matches(index, dimLimit)) {
        return;
    }
    const at::Tensor idxBase = ToBaseFormatInput(index);
    int64_t minIdx = 0;
    int64_t maxIdx = 0;
    {
        const c10::OptionalDeviceGuard deviceGuard(idxBase.device());
        if (idxBase.numel() == 1) {
            minIdx = idxBase.item<int64_t>();
            maxIdx = minIdx;
        } else {
            minIdx = idxBase.min().item<int64_t>();
            maxIdx = idxBase.max().item<int64_t>();
        }
    }
    if (minIdx < 0 || maxIdx >= dimLimit) {
        const int64_t badIdx = (minIdx < 0) ? minIdx : maxIdx;
        TORCH_CHECK(false, "scatter_reduce(): index ", badIdx, " is out of bounds for dimension ", normDim,
                    " with size ", dimLimit);
    }
    cache.Store(index, dimLimit);
}

void ValidateForwardDtypesAndDevices(const at::Tensor& self, const at::Tensor& index, const at::Tensor& src,
                                     const std::string& reduce, aclDataType& valDt, aclDataType& idxDt)
{
    TORCH_CHECK(reduce == "amax" || reduce == "amin", "scatter_reduce(): reduce must be 'amax' or 'amin', got '",
                reduce, "'");
    TORCH_CHECK(self.is_privateuseone() && index.is_privateuseone() && src.is_privateuseone(),
                "scatter_reduce(): self, index, and src must be NPU tensors");
    const auto dev = self.device();
    TORCH_CHECK(index.device() == dev && src.device() == dev,
                "scatter_reduce(): expected all tensors to be on the same device, got ", dev, ", ", index.device(),
                ", ", src.device());
    TORCH_CHECK(self.layout() == c10::kStrided && index.layout() == c10::kStrided && src.layout() == c10::kStrided,
                "scatter_reduce(): expected strided layout tensors");
    TORCH_CHECK(MapToAclIndexDtype(index.scalar_type(), idxDt),
                "scatter_reduce(): Expected dtype int64 or int32 for index, got ", index.scalar_type());
    TORCH_CHECK(self.scalar_type() == src.scalar_type(),
                "scatter_reduce(): Expected self.dtype to be equal to src.dtype, got ", self.scalar_type(), " vs ",
                src.scalar_type());
    TORCH_CHECK(MapToAclValueDtype(self.scalar_type(), valDt), "scatter_reduce(): unsupported data type ",
                self.scalar_type(), " for reduce='", reduce, "'");
}

int64_t NormalizeDimOrThrow(int64_t ndim, int64_t dim)
{
    if (ndim == 0) {
        TORCH_CHECK_INDEX(dim == 0 || dim == -1, "Dimension out of range (expected to be in range of [-1, 0], but got ",
                          dim, ")");
        return 0;
    }
    TORCH_CHECK_INDEX(dim >= -ndim && dim < ndim, "Dimension out of range (expected to be in range of [", -ndim, ", ",
                      ndim - 1, "], but got ", dim, ")");
    return (dim < 0) ? (dim + ndim) : dim;
}

int64_t EffectiveRank(const at::Tensor& t) { return (t.dim() == 0) ? 1 : t.dim(); }

int64_t EffectiveSize(const at::Tensor& t, int64_t d) { return (t.dim() == 0) ? 1 : t.size(d); }

int64_t ValidateCommonForward(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                              const std::string& reduce, aclDataType& valDt, aclDataType& idxDt)
{
    ValidateForwardDtypesAndDevices(self, index, src, reduce, valDt, idxDt);
    const int64_t ndim = self.dim();
    const int64_t effNdim = EffectiveRank(self);
    TORCH_CHECK(EffectiveRank(index) == effNdim && EffectiveRank(src) == effNdim,
                "scatter_reduce(): index and src must have the same number of dimensions as self tensor "
                "(got self.dim()=",
                ndim, ", index.dim()=", index.dim(), ", src.dim()=", src.dim(), ")");
    TORCH_CHECK(effNdim <= 16, "scatter_reduce(): tensor rank exceeds 16, got ", ndim);

    const int64_t normDim = NormalizeDimOrThrow(ndim, dim);
    for (int64_t d = 0; d < effNdim; ++d) {
        const int64_t idxSz = EffectiveSize(index, d);
        const int64_t srcSz = EffectiveSize(src, d);
        TORCH_CHECK(idxSz <= srcSz, "scatter_reduce(): size of index (", idxSz, ") must be <= size of src (", srcSz,
                    ") at dimension ", d);
        if (d != normDim) {
            const int64_t selfSz = EffectiveSize(self, d);
            TORCH_CHECK(idxSz <= selfSz, "scatter_reduce(): size of index (", idxSz, ") must be <= size of self (",
                        selfSz, ") at dimension ", d);
        }
    }
    const int64_t dimLimit = EffectiveSize(self, normDim);
    CheckIndexBounds(index, normDim, dimLimit);
    return normDim;
}

bool IsExactSameAlias(const at::Tensor& a, const at::Tensor& b)
{
    if (a.numel() == 0 && b.numel() == 0 && a.sizes() == b.sizes()) {
        return true;
    }
    if (a.const_data_ptr() != b.const_data_ptr() || a.sizes() != b.sizes()) {
        return false;
    }
    for (int64_t d = 0; d < a.dim(); ++d) {
        if (a.size(d) > 1 && a.stride(d) != b.stride(d)) {
            return false;
        }
    }
    return true;
}

at::Tensor ExecuteForward(const at::Tensor& self, int64_t normDim, const at::Tensor& index, const at::Tensor& src,
                          const std::string& reduce, bool includeSelf, const at::Tensor& out, aclDataType valDt,
                          aclDataType idxDt)
{
    at::Tensor safeSrc = src;
    at::Tensor safeIndex = index;
    // Protect against output aliasing src or index in inplace mode without cloning disjoint strided storages.
    if (out.numel() > 0 && index.numel() > 0) {
        if (out.storage().is_alias_of(src.storage()) && at::get_overlap_status(out, src) != at::MemOverlapStatus::No) {
            safeSrc = src.clone();
        }
        if (out.storage().is_alias_of(index.storage()) &&
            at::get_overlap_status(out, index) != at::MemOverlapStatus::No) {
            safeIndex = index.clone();
        }
    }

    return cann_ops_sparse::RunAclSparse(self, [&](cann_ops_sparse::AclSparseContext& ctx) {
        ScopedConstTensorDescr selfD(self, valDt);
        ScopedConstTensorDescr idxD(safeIndex, idxDt);
        ScopedConstTensorDescr srcD(safeSrc, valDt);
        ScopedTensorDescr outD(out, valDt);

        if (reduce == "amax") {
            ACLSPARSE_CHECK(aclSparseScatterReduce_amax(ctx.handle(), selfD.get(), normDim, idxD.get(), srcD.get(),
                                                        includeSelf, outD.get()));
        } else {
            ACLSPARSE_CHECK(aclSparseScatterReduce_amin(ctx.handle(), selfD.get(), normDim, idxD.get(), srcD.get(),
                                                        includeSelf, outD.get()));
        }
        ctx.RecordTensors(self, safeIndex, safeSrc, out);
        return out;
    });
}

} // namespace

at::Tensor ScatterReduceTwoNpu(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                               const std::string& reduce, bool includeSelf)
{
    aclDataType valDt = ACL_FLOAT;
    aclDataType idxDt = ACL_INT64;
    const int64_t normDim = ValidateCommonForward(self, dim, index, src, reduce, valDt, idxDt);
    const at::Tensor selfNd = ToBaseFormatInput(self);
    const at::Tensor idxNd = ToBaseFormatInput(index);
    const at::Tensor srcNd = ToBaseFormatInput(src);

    at::Tensor out;
    {
        const c10::OptionalDeviceGuard deviceGuard(selfNd.device());
        out = at::empty(selfNd.sizes(), selfNd.options());
    }
    return ExecuteForward(selfNd, normDim, idxNd, srcNd, reduce, includeSelf, out, valDt, idxDt);
}

void CheckVersionMutable(const at::Tensor& tensor)
{
    TORCH_CHECK(tensor.unsafeGetTensorImpl()->version_counter().enabled() || c10::InferenceMode::is_enabled(),
                "Inplace update to inference tensor outside InferenceMode is not allowed.");
}

at::Tensor ScatterReduceTwoOutNpu(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                                  const std::string& reduce, bool includeSelf, at::Tensor& out)
{
    TORCH_CHECK(!(at::GradMode::is_enabled() && (self.requires_grad() || src.requires_grad() || out.requires_grad())),
                "scatter_reduce(): functions with out=... arguments don't support automatic differentiation");
    aclDataType valDt = ACL_FLOAT;
    aclDataType idxDt = ACL_INT64;
    const int64_t normDim = ValidateCommonForward(self, dim, index, src, reduce, valDt, idxDt);
    TORCH_CHECK(out.is_privateuseone() && out.device() == self.device(),
                "scatter_reduce(): out tensor must be on the same NPU device as self");
    TORCH_CHECK(out.scalar_type() == self.scalar_type(),
                "scatter_reduce(): Expected out.dtype to match self.dtype, got ", out.scalar_type(), " vs ",
                self.scalar_type());
    TORCH_CHECK(out.layout() == c10::kStrided, "scatter_reduce(): out must have strided layout");
    CheckVersionMutable(out);
    const auto& vc = out.unsafeGetTensorImpl()->version_counter();
    const bool trackVer = vc.enabled();
    const uint32_t verBefore = trackVer ? vc.current_version() : 0U;
    if (out.sizes() != self.sizes()) {
        out.resize_(self.sizes());
    }
    at::assert_no_internal_overlap(out);
    if (!IsExactSameAlias(out, self)) {
        at::assert_no_overlap(out, self);
    }
    at::assert_no_overlap(out, src);
    at::assert_no_overlap(out, index);
    at::Tensor outNd = PrepareBaseFormatOutput(out);
    const at::Tensor selfNd = IsExactSameAlias(out, self) ? outNd : ToBaseFormatInput(self);
    const at::Tensor idxNd = ToBaseFormatInput(index);
    const at::Tensor srcNd = ToBaseFormatInput(src);
    ExecuteForward(selfNd, normDim, idxNd, srcNd, reduce, includeSelf, outNd, valDt, idxDt);
    WriteBackPrivateFormatOutput(out, outNd);
    if (trackVer && out.unsafeGetTensorImpl()->version_counter().current_version() == verBefore) {
        out.unsafeGetTensorImpl()->bump_version();
    }
    return out;
}

at::Tensor ScatterReduceInplaceTwoNpu(at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                                      const std::string& reduce, bool includeSelf, bool bumpVersion = true)
{
    aclDataType valDt = ACL_FLOAT;
    aclDataType idxDt = ACL_INT64;
    const int64_t normDim = ValidateCommonForward(self, dim, index, src, reduce, valDt, idxDt);
    at::assert_no_internal_overlap(self);
    if (bumpVersion) {
        CheckVersionMutable(self);
    }
    at::Tensor selfNd = PrepareBaseFormatOutput(self);
    const at::Tensor idxNd = ToBaseFormatInput(index);
    const at::Tensor srcNd = ToBaseFormatInput(src);
    ExecuteForward(selfNd, normDim, idxNd, srcNd, reduce, includeSelf, selfNd, valDt, idxDt);
    WriteBackPrivateFormatOutput(self, selfNd);
    if (bumpVersion) {
        self.unsafeGetTensorImpl()->bump_version();
    }
    return self;
}

void InvokeBackwardOnNpu(cann_ops_sparse::AclSparseContext& ctx, const at::Tensor& gradOutput, const at::Tensor& self,
                         int64_t normDim, const at::Tensor& index, const at::Tensor& src, const at::Tensor& output,
                         const std::string& reduce, bool includeSelf, aclDataType valDt, aclDataType idxDt,
                         const at::Tensor& gradSelf, const at::Tensor& gradSrc)
{
    ScopedConstTensorDescr gOutD(gradOutput, valDt);
    ScopedConstTensorDescr selfD(self, valDt);
    ScopedConstTensorDescr idxD(index, idxDt);
    ScopedConstTensorDescr srcD(src, valDt);
    ScopedConstTensorDescr outD(output, valDt);

    size_t wsSize = 0;
    ACLSPARSE_CHECK(aclSparseScatterReduceBackward_getWorkspaceSize(ctx.handle(), selfD.get(), normDim, idxD.get(),
                                                                    srcD.get(), includeSelf, &wsSize));
    cann_ops_sparse::AclSparseWorkspace ws(ctx, self, wsSize);

    std::unique_ptr<ScopedTensorDescr> gSelfD = gradSelf.defined() ?
                                                    std::make_unique<ScopedTensorDescr>(gradSelf, valDt) :
                                                    nullptr;
    std::unique_ptr<ScopedTensorDescr> gSrcD = gradSrc.defined() ? std::make_unique<ScopedTensorDescr>(gradSrc, valDt) :
                                                                   nullptr;

    auto bwdFn = (reduce == "amax") ? aclSparseScatterReduceBackward_amax : aclSparseScatterReduceBackward_amin;
    ACLSPARSE_CHECK(bwdFn(ctx.handle(), gOutD.get(), selfD.get(), normDim, idxD.get(), srcD.get(), outD.get(),
                          includeSelf, gSelfD ? gSelfD->get() : nullptr, gSrcD ? gSrcD->get() : nullptr, ws.data(),
                          wsSize));
    ctx.RecordTensors(gradOutput, self, index, src, output, gradSelf, gradSrc);
}

int64_t ValidateCommonBackward(const at::Tensor& gradOutput, const at::Tensor& self, int64_t dim,
                               const at::Tensor& index, const at::Tensor& src, const at::Tensor& output,
                               const std::string& reduce, aclDataType& valDt, aclDataType& idxDt)
{
    TORCH_CHECK(reduce == "amax" || reduce == "amin", "scatter_reduce_backward: invalid reduce ", reduce);
    TORCH_CHECK(gradOutput.is_privateuseone() && self.is_privateuseone() && index.is_privateuseone() &&
                    src.is_privateuseone() && output.is_privateuseone(),
                "scatter_reduce_backward: all tensors must be NPU tensors");
    const auto dev = self.device();
    TORCH_CHECK(gradOutput.device() == dev && index.device() == dev && src.device() == dev && output.device() == dev,
                "scatter_reduce_backward: all tensors must be on the same NPU device");
    TORCH_CHECK(gradOutput.layout() == c10::kStrided && self.layout() == c10::kStrided &&
                    index.layout() == c10::kStrided && src.layout() == c10::kStrided &&
                    output.layout() == c10::kStrided,
                "scatter_reduce_backward: expected strided layout tensors");
    TORCH_CHECK(MapToAclFloatDtype(self.scalar_type(), valDt), "scatter_reduce_backward: unsupported float dtype ",
                self.scalar_type());
    TORCH_CHECK(gradOutput.scalar_type() == self.scalar_type() && src.scalar_type() == self.scalar_type() &&
                    output.scalar_type() == self.scalar_type(),
                "scatter_reduce_backward: grad_output, self, src, and output must share the same dtype");
    TORCH_CHECK(MapToAclIndexDtype(index.scalar_type(), idxDt), "scatter_reduce_backward: unsupported index dtype ",
                index.scalar_type());
    const int64_t ndim = self.dim();
    const int64_t effNdim = EffectiveRank(self);
    TORCH_CHECK(effNdim <= 16 && gradOutput.sizes() == self.sizes() && output.sizes() == self.sizes() &&
                    EffectiveRank(index) == effNdim && src.sizes() == index.sizes(),
                "scatter_reduce_backward: mismatched tensor shapes");
    const int64_t normDim = NormalizeDimOrThrow(ndim, dim);
    for (int64_t d = 0; d < effNdim; ++d) {
        if (d != normDim) {
            TORCH_CHECK(EffectiveSize(index, d) <= EffectiveSize(self, d),
                        "scatter_reduce_backward: index size exceeds self at dim ", d);
        }
    }
    const int64_t dimLimit = EffectiveSize(self, normDim);
    CheckIndexBounds(index, normDim, dimLimit);
    return normDim;
}

std::tuple<at::Tensor, at::Tensor> ScatterReduceBackwardNpu(const at::Tensor& gradOutput, const at::Tensor& self,
                                                            int64_t dim, const at::Tensor& index, const at::Tensor& src,
                                                            const at::Tensor& output, const std::string& reduce,
                                                            bool includeSelf, bool needGradSelf, bool needGradSrc)
{
    aclDataType valDt = ACL_FLOAT;
    aclDataType idxDt = ACL_INT64;
    const int64_t normDim = ValidateCommonBackward(gradOutput, self, dim, index, src, output, reduce, valDt, idxDt);
    const at::Tensor gradOutNd = ToBaseFormatInput(gradOutput);
    const at::Tensor selfNd = ToBaseFormatInput(self);
    const at::Tensor idxNd = ToBaseFormatInput(index);
    const at::Tensor srcNd = ToBaseFormatInput(src);
    const at::Tensor outNd = ToBaseFormatInput(output);

    at::Tensor gradSelf;
    at::Tensor gradSrc;
    {
        const c10::OptionalDeviceGuard deviceGuard(selfNd.device());
        if (needGradSelf) {
            gradSelf = at::empty(selfNd.sizes(), selfNd.options());
        }
        if (needGradSrc) {
            gradSrc = at::empty(srcNd.sizes(), srcNd.options());
        }
    }

    if (!needGradSelf && !needGradSrc) {
        return std::make_tuple(gradSelf, gradSrc);
    }

    cann_ops_sparse::RunAclSparse(selfNd, [&](cann_ops_sparse::AclSparseContext& ctx) {
        InvokeBackwardOnNpu(ctx, gradOutNd, selfNd, normDim, idxNd, srcNd, outNd, reduce, includeSelf, valDt, idxDt,
                            gradSelf, gradSrc);
    });

    return std::make_tuple(gradSelf, gradSrc);
}

at::Tensor CloneStridedZeroWorkspaceNpu(const at::Tensor& self)
{
    if (self.numel() == 0) {
        const c10::OptionalDeviceGuard deviceGuard(self.device());
        return at::empty(self.sizes(), self.options());
    }
    if (!HasBaseFormat(self)) {
        return ToBaseFormatInput(self.detach());
    }
    if (self.is_contiguous()) {
        return self.detach().clone();
    }
    aclDataType valDt = ACL_FLOAT;
    if (!MapToAclValueDtype(self.scalar_type(), valDt)) {
        return self.detach().clone();
    }
    at::Tensor out;
    {
        const c10::OptionalDeviceGuard deviceGuard(self.device());
        out = at::empty(self.sizes(), self.options());
    }
    const int32_t ndim = static_cast<int32_t>(self.dim());
    std::vector<int64_t> emptyShape(static_cast<size_t>(ndim), 0);
    std::vector<int64_t> emptyStride(static_cast<size_t>(ndim), 1);
    return cann_ops_sparse::RunAclSparse(self, [&](cann_ops_sparse::AclSparseContext& ctx) {
        const int32_t devId = static_cast<int32_t>(self.device().index());
        ScopedConstTensorDescr selfD(self, valDt);
        ScopedTensorDescr outD(out, valDt);
        ScopedConstTensorDescr emptyIdxD(ndim, emptyShape.data(), emptyStride.data(), ACL_INT64, nullptr, devId);
        ScopedConstTensorDescr emptySrcD(ndim, emptyShape.data(), emptyStride.data(), valDt, nullptr, devId);
        ACLSPARSE_CHECK(aclSparseScatterReduce_amax(ctx.handle(), selfD.get(), 0, emptyIdxD.get(), emptySrcD.get(),
                                                    true, outD.get()));
        ctx.RecordTensors(self, out);
        return out;
    });
}

void CheckInplaceAutogradNpu(const at::Tensor& self) { torch::autograd::check_inplace(self, true); }

void ReleaseCachedHandles() { cann_ops_sparse::AclSparseHandleCache::Clear(); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("scatter_reduce_two", &ScatterReduceTwoNpu);
    m.def("scatter_reduce_two_out", &ScatterReduceTwoOutNpu);
    m.def("scatter_reduce_inplace_two", &ScatterReduceInplaceTwoNpu, py::arg("self"), py::arg("dim"), py::arg("index"),
          py::arg("src"), py::arg("reduce"), py::arg("include_self"), py::arg("bump_version") = true);
    m.def("scatter_reduce_backward", &ScatterReduceBackwardNpu);
    m.def("clone_strided", &CloneStridedZeroWorkspaceNpu);
    m.def("check_inplace_autograd", &CheckInplaceAutogradNpu);
    m.def("release_cached_handles", &ReleaseCachedHandles);
}
