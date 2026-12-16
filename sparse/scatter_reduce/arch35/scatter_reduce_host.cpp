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
#include <algorithm>
#include <limits>

#include "aclsparse_handle_internal.h"
#include "aclsparse_host_utils.h"
#include "scatter_reduce_kernel.h"

namespace {
using Tensor = aclsparseScatterReduceTensor;

bool TensorElements(const Tensor& tensor, uint64_t& count)
{
    if (tensor.rank < 0 || tensor.rank > kScatterReduceRank ||
        (tensor.rank > 0 && (tensor.shape == nullptr || tensor.strides == nullptr))) {
        return false;
    }
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
    count = 1;
    uint64_t maxOffset = 0;
    for (int64_t d = 0; d < tensor.rank; ++d) {
        const int64_t size = tensor.shape[d];
        const int64_t stride = tensor.strides[d];
        if (size < 0 || stride < 0) {
            return false;
        }
        if (size == 0) {
            count = 0;
            continue;
        }
        const auto extent = static_cast<uint64_t>(size);
        if (count > limit / extent ||
            (extent > 1 && static_cast<uint64_t>(stride) > (limit - maxOffset) / (extent - 1))) {
            return false;
        }
        count *= extent;
        maxOffset += static_cast<uint64_t>(stride) * (extent - 1);
    }
    const uint64_t elementBytes = aclDataTypeSize(tensor.dtype);
    return count == 0 || (tensor.data != nullptr && elementBytes > 0 &&
                          maxOffset < tensor.storage_bytes / elementBytes);
}

bool GetType(aclDataType dtype, ScatterReduceType& type)
{
    switch (dtype) {
        case ACL_FLOAT: type = ScatterReduceType::Float32; break;
        case ACL_FLOAT16: type = ScatterReduceType::Float16; break;
        case ACL_BF16: type = ScatterReduceType::BFloat16; break;
        case ACL_DOUBLE: type = ScatterReduceType::Float64; break;
        case ACL_UINT8: type = ScatterReduceType::UInt8; break;
        case ACL_INT8: type = ScatterReduceType::Int8; break;
        case ACL_INT16: type = ScatterReduceType::Int16; break;
        case ACL_INT32: type = ScatterReduceType::Int32; break;
        case ACL_INT64: type = ScatterReduceType::Int64; break;
        case ACL_BOOL: type = ScatterReduceType::Bool; break;
        case ACL_COMPLEX64: type = ScatterReduceType::Complex64; break;
        case ACL_COMPLEX128: type = ScatterReduceType::Complex128; break;
        default: return false;
    }
    return true;
}

bool IsFloatingReductionType(ScatterReduceType type)
{
    return type == ScatterReduceType::Float32 || type == ScatterReduceType::Float16 ||
        type == ScatterReduceType::BFloat16;
}

uint32_t Reciprocal32(uint64_t divisor)
{
    return divisor > 1 && divisor <= UINT32_MAX ? static_cast<uint32_t>((1ULL << 32) / divisor) : 0;
}

bool UseOutputAccumulator(const ScatterReduceTiling& tiling, const Tensor& self, const Tensor& output,
                          bool includeSelf, bool mean, bool deterministic)
{
    if (mean || deterministic || tiling.type != ScatterReduceType::Float32 || tiling.rank != 2 ||
        tiling.indexElements > UINT32_MAX) {
        return false;
    }
    const bool compactColumns = tiling.dim == 0 && tiling.axes[1].indexSize == tiling.axes[1].selfSize &&
        tiling.indexElements >= 32768 && tiling.indexElements <= (1U << 20U);
    return (includeSelf && compactColumns) || (tiling.indexElements >= (1U << 24U) && self.data != output.data);
}

uint32_t ConfigureSplitSum(ScatterReduceTiling& tiling, int32_t device, bool includeSelf, bool mean, bool deterministic)
{
    const auto& rows = tiling.axes[0];
    const auto& columns = tiling.axes[1];
    if (!includeSelf || mean || deterministic || tiling.type != ScatterReduceType::Float32 || tiling.rank != 2 ||
        tiling.dim != 0 || rows.selfSize > 512 || rows.indexSize < 2048 || rows.indexSize > 8192 ||
        columns.indexSize != columns.selfSize || columns.selfSize < kScatterPartialColumns || columns.selfSize > 64 ||
        columns.selfSize % kScatterPartialColumns != 0) {
        return 0;
    }
    const uint64_t tiles = 1 + (columns.selfSize - 1) / kScatterPartialColumns;
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0) {
        return 0;
    }
    const uint32_t partials = static_cast<uint32_t>(std::min<uint64_t>(16, static_cast<uint64_t>(cores) / tiles));
    if (partials < 2) {
        return 0;
    }
    tiling.partials = partials;
    tiling.blocks = static_cast<uint32_t>(partials * tiles);
    return partials;
}

bool ValidateScatterStorage(const Tensor& self, const Tensor& index, const Tensor* src, const Tensor& output,
                            ScatterReduceTiling& tiling, int32_t& device)
{
    uint64_t srcElements = 0;
    uint64_t outElements = 0;
    if (!TensorElements(self, tiling.selfElements) || !TensorElements(index, tiling.indexElements) ||
        (src != nullptr && !TensorElements(*src, srcElements)) || !TensorElements(output, outElements)) {
        return false;
    }
    return aclrtGetDevice(&device) == ACL_SUCCESS && self.device == device && index.device == device &&
        (src == nullptr || (src->device == device && src->dtype == self.dtype)) && output.device == device &&
        output.dtype == self.dtype && output.rank == self.rank;
}

bool DescribeScatterAxis(const Tensor& self, const Tensor& index, const Tensor* src, const Tensor& output,
                         uint32_t d, ScatterReduceTiling& tiling)
{
    const bool hasIndex = tiling.indexElements != 0;
    const int64_t selfSize = self.shape[d];
    const int64_t indexSize = hasIndex ? index.shape[d] : 0;
    if (output.shape[d] != selfSize ||
        (self.data == output.data && selfSize > 1 && output.strides[d] != self.strides[d])) {
        return false;
    }
    if (hasIndex && ((src != nullptr && indexSize > src->shape[d]) ||
        (d != tiling.dim && indexSize > selfSize) ||
        (d == tiling.dim && (selfSize == 0 || indexSize >= std::numeric_limits<uint32_t>::max())))) {
        return false;
    }
    tiling.axes[d] = {static_cast<uint64_t>(selfSize), static_cast<uint64_t>(indexSize),
                      static_cast<uint64_t>(self.strides[d]), static_cast<uint64_t>(output.strides[d]),
                      hasIndex ? static_cast<uint64_t>(index.strides[d]) : 0,
                      hasIndex && src != nullptr ? static_cast<uint64_t>(src->strides[d]) : 0};
    return true;
}

bool DescribeScatterAxes(const Tensor& self, const Tensor& index, const Tensor* src, const Tensor& output,
                         ScatterReduceTiling& tiling)
{
    const bool hasIndex = tiling.indexElements != 0;
    if (hasIndex && (index.dtype != ACL_INT64 || index.rank != self.rank ||
                     (src != nullptr && (src->rank != self.rank || output.data == src->data)) ||
                     output.data == index.data)) {
        return false;
    }
    if (self.rank == 0) {
        tiling.axes[0] = {1, hasIndex ? 1U : 0U, 0, 0, 0, 0};
        return true;
    }
    for (uint32_t d = 0; d < tiling.rank; ++d) {
        if (!DescribeScatterAxis(self, index, src, output, d, tiling)) {
            return false;
        }
    }
    return true;
}

void SetScatterBlockCount(ScatterReduceTiling& tiling, int32_t device, bool localReduction)
{
    const uint64_t work = std::max(tiling.selfElements, tiling.indexElements);
    if (work == 0) {
        return;
    }
    uint64_t blockLimit = GetAivCoreCount();
    uint64_t usefulBlocks = 1 + (work - 1) / kScatterReduceThreads;
    if (blockLimit == 0) {
        int64_t coreCount = 0;
        blockLimit = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &coreCount) == ACL_SUCCESS &&
            coreCount > 0 ? static_cast<uint64_t>(coreCount) : 32;
    }
    if (localReduction) {
        usefulBlocks = tiling.dim == 1 ? tiling.axes[0].selfSize :
            1 + (tiling.axes[1].selfSize - 1) / kScatterColumnTile;
    }
    tiling.blocks = static_cast<uint32_t>(std::min(blockLimit, usefulBlocks));
}

void PlanScatterReduction(aclsparseHandle_t handle, ScatterReduceTiling& tiling, int32_t device,
                          size_t& bytes, bool& localReduction)
{
    constexpr uint64_t bytesPerOutput = sizeof(float) + sizeof(uint32_t);
    const bool allowAtomics = !handle->scatter_reduce_deterministic && IsFloatingReductionType(tiling.type) &&
        tiling.indexElements >= 4096;
    const bool rowLocal = tiling.rank == 2 && tiling.dim == 1 && tiling.axes[0].selfSize >= 8 &&
        tiling.axes[1].selfSize <= kScatterMaxLocalRowWidth && tiling.axes[1].indexSize >= 256;
    const bool columnLocal = tiling.rank == 2 && tiling.dim == 0 && tiling.indexElements <= 65536 &&
        tiling.axes[0].selfSize <= kScatterMaxLocalColumnHeight && tiling.axes[1].selfSize >= 8;
    localReduction = allowAtomics && (rowLocal || columnLocal);
    if (allowAtomics && !localReduction && tiling.axes[tiling.dim].selfSize > 1 &&
        tiling.selfElements <= SIZE_MAX / bytesPerOutput) {
        bytes = static_cast<size_t>(tiling.selfElements * bytesPerOutput);
    }
    SetScatterBlockCount(tiling, device, localReduction);
}

aclsparseStatus_t Prepare(aclsparseHandle_t handle, const Tensor* self, int64_t dim,
                          const Tensor* index, const Tensor* src, const Tensor* output,
                          ScatterReduceTiling& tiling, size_t& bytes, bool& localReduction)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (handle->signature != kAclSparseHandleSignature || handle->stream == nullptr) {
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }
    int32_t device = -1;
    if (self == nullptr || index == nullptr || output == nullptr ||
        !ValidateScatterStorage(*self, *index, src, *output, tiling, device)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!GetType(self->dtype, tiling.type)) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    const int64_t rank = std::max<int64_t>(1, self->rank);
    if (dim < -rank || dim >= rank) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.dim = static_cast<uint32_t>(dim < 0 ? dim + rank : dim);
    if (!DescribeScatterAxes(*self, *index, src, *output, tiling)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (rank == 2) {
        tiling.indexInnerReciprocal = Reciprocal32(tiling.axes[1].indexSize);
        tiling.selfInnerReciprocal = Reciprocal32(tiling.axes[1].selfSize);
    }
    PlanScatterReduction(handle, tiling, device, bytes, localReduction);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t ScatterSubmissionStatus(aclError status)
{
    return status == ACL_SUCCESS ? ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

aclError SubmitDirectSum(const Tensor& self, const Tensor& index, const Tensor& src, const Tensor& output,
                     ScatterReduceTiling& tiling, void* stream)
{
    if (tiling.indexElements <= (1U << 20U)) {
        int64_t cores = 0;
        if (aclrtGetDeviceInfo(self.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0) {
            tiling.blocks = static_cast<uint32_t>(std::min<uint64_t>(cores,
                1 + (tiling.indexElements - 1) / kScatterFastSumThreads));
        }
    }
    return LaunchScatterSumDirect(self.data, index.data, src.data, output.data, tiling, stream);
}

aclsparseStatus_t ScatterReduce(aclsparseHandle_t handle, const Tensor* self, int64_t dim,
                               const Tensor* index, const Tensor* src, bool includeSelf,
                               const Tensor* output, bool mean)
{
    ScatterReduceTiling tiling{};
    size_t bytes = 0;
    bool localReduction = false;
    if (src == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    const auto status = Prepare(handle, self, dim, index, src, output, tiling, bytes, localReduction);
    if (status != ACL_SPARSE_STATUS_SUCCESS || tiling.selfElements == 0) {
        return status;
    }
    if (mean && tiling.indexElements && tiling.type == ScatterReduceType::Bool) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    tiling.includeSelf = includeSelf;
    tiling.mean = mean;
    const auto partials = ConfigureSplitSum(tiling, self->device, includeSelf, mean, handle->scatter_reduce_deterministic);
    if (partials != 0) {
        void* workspace = aclsparseGetEffectiveWorkspace(handle);
        if (workspace == nullptr || aclsparseGetEffectiveWorkspaceSize(handle) < tiling.selfElements * sizeof(float) * partials) {
            return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
        }
        return ScatterSubmissionStatus(LaunchScatterSumPartials(
            self->data, index->data, src->data, output->data, workspace, tiling, handle->stream));
    }
    if (UseOutputAccumulator(tiling, *self, *output, includeSelf, mean, handle->scatter_reduce_deterministic)) {
        return ScatterSubmissionStatus(SubmitDirectSum(*self, *index, *src, *output, tiling, handle->stream));
    }
    if (localReduction) {
        return ScatterSubmissionStatus(LaunchScatterReduceLocal(
            self->data, index->data, src->data, output->data, tiling, handle->stream));
    }
    if (bytes == 0) {
        return ScatterSubmissionStatus(LaunchScatterReduce(
            self->data, index->data, src->data, output->data, tiling, handle->stream));
    }
    void* workspace = aclsparseGetEffectiveWorkspace(handle);
    if (workspace == nullptr || aclsparseGetEffectiveWorkspaceSize(handle) < bytes) {
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }
    if (aclrtMemsetAsync(workspace, bytes, 0, bytes, handle->stream) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ScatterSubmissionStatus(LaunchScatterReduceAtomic(
        self->data, index->data, src->data, output->data, tiling, workspace, handle->stream));
}
}  // namespace

extern "C" aclsparseStatus_t aclSparseScatterReduceSetDeterministic(aclsparseHandle_t handle, bool deterministic)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (handle->signature != kAclSparseHandleSignature) {
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }
    handle->scatter_reduce_deterministic = deterministic;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclSparseScatterReduceGetWorkspaceSize(
    aclsparseHandle_t handle, const Tensor* self, int64_t dim, const Tensor* index, const Tensor* src,
    bool includeSelf, bool mean, const Tensor* output, size_t* workspaceBytes)
{
    if (workspaceBytes == nullptr || src == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    ScatterReduceTiling tiling{};
    size_t bytes = 0;
    bool localReduction = false;
    const auto status = Prepare(handle, self, dim, index, src, output, tiling, bytes, localReduction);
    if (status == ACL_SPARSE_STATUS_SUCCESS) {
        const auto partials = ConfigureSplitSum(tiling, self->device, includeSelf, mean, handle->scatter_reduce_deterministic);
        if (partials != 0) {
            *workspaceBytes = static_cast<size_t>(tiling.selfElements) * sizeof(float) * partials;
        } else {
            *workspaceBytes = UseOutputAccumulator(tiling, *self, *output, includeSelf, mean,
                                                   handle->scatter_reduce_deterministic) ? 0 : bytes;
        }
    }
    return status;
}

extern "C" aclsparseStatus_t aclSparseScatterReduce_sum(
    aclsparseHandle_t handle, const Tensor* self, int64_t dim, const Tensor* index,
    const Tensor* src, bool includeSelf, const Tensor* output)
{
    return ScatterReduce(handle, self, dim, index, src, includeSelf, output, false);
}

extern "C" aclsparseStatus_t aclSparseScatterReduce_mean(
    aclsparseHandle_t handle, const Tensor* self, int64_t dim, const Tensor* index,
    const Tensor* src, bool includeSelf, const Tensor* output)
{
    return ScatterReduce(handle, self, dim, index, src, includeSelf, output, true);
}

extern "C" aclsparseStatus_t aclSparseScatterGather(
    aclsparseHandle_t handle, const Tensor* self, int64_t dim, const Tensor* index, const Tensor* output)
{
    if (output == nullptr || index == nullptr || output->rank != index->rank) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    ScatterReduceTiling tiling{};
    size_t bytes = 0;
    bool localReduction = false;
    const auto status = Prepare(handle, self, dim, index, output, self, tiling, bytes, localReduction);
    if (status != ACL_SPARSE_STATUS_SUCCESS || tiling.indexElements == 0) {
        return status;
    }
    if (!IsFloatingReductionType(tiling.type) || tiling.rank != 2 || tiling.indexElements > UINT32_MAX) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    for (int64_t d = 0; d < index->rank; ++d) {
        if (index->shape[d] != output->shape[d]) {
            return ACL_SPARSE_STATUS_INVALID_VALUE;
        }
    }
    int64_t cores = 0;
    const auto threads = tiling.indexElements <= 4096 ? kScatterReduceThreads : kScatterGatherThreads;
    if (aclrtGetDeviceInfo(self->device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0) {
        tiling.blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, 1 + (tiling.indexElements - 1) /
                                                                threads));
    }
    return ScatterSubmissionStatus(LaunchScatterGather(self->data, index->data, output->data, tiling, handle->stream));
}

extern "C" aclsparseStatus_t aclSparseScatterZero(
    aclsparseHandle_t handle, const Tensor* self, int64_t dim, const Tensor* index, const Tensor* output)
{
    ScatterReduceTiling tiling{};
    size_t bytes = 0;
    bool localReduction = false;
    const auto status = Prepare(handle, self, dim, index, nullptr, output, tiling, bytes, localReduction);
    if (status != ACL_SPARSE_STATUS_SUCCESS || tiling.selfElements == 0) {
        return status;
    }
    if (!IsFloatingReductionType(tiling.type) || tiling.rank != 2 || tiling.indexElements > UINT32_MAX) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (tiling.type == ScatterReduceType::Float32) {
        return ScatterSubmissionStatus(LaunchScatterZero(
            self->data, index->data, output->data, tiling, nullptr, handle->stream));
    }
    if (tiling.selfElements > SIZE_MAX / sizeof(uint32_t)) {
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }
    bytes = tiling.selfElements * sizeof(uint32_t);
    auto* workspace = aclsparseGetEffectiveWorkspace(handle);
    if (workspace == nullptr || aclsparseGetEffectiveWorkspaceSize(handle) < bytes) {
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }
    if (aclrtMemsetAsync(workspace, bytes, 0, bytes, handle->stream) != ACL_SUCCESS) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ScatterSubmissionStatus(LaunchScatterZero(
        self->data, index->data, output->data, tiling, workspace, handle->stream));
}

extern "C" aclsparseStatus_t aclSparseScatterReduceBackward(
    aclsparseHandle_t handle, const Tensor* gradOutput, int64_t dim, const Tensor* index, bool mean,
    bool includeSelf, const Tensor* gradSelf, const Tensor* gradSrc)
{
    if (gradSelf == nullptr && gradSrc == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    ScatterReduceTiling tiling{};
    size_t bytes = 0;
    bool localReduction = false;
    const auto status = Prepare(handle, gradOutput, dim, index, gradSrc, gradSelf == nullptr ? gradOutput : gradSelf,
                                tiling, bytes, localReduction);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    if (!IsFloatingReductionType(tiling.type) || tiling.rank != 2 || tiling.indexElements == 0 ||
        tiling.axes[tiling.dim].selfSize > (tiling.dim == 0 ? 512 : kScatterMaxLocalRowWidth) ||
        tiling.axes[tiling.dim].indexSize > 8192) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
    if (gradSrc != nullptr && (gradSrc->data == gradOutput->data || gradSrc->data == index->data ||
        gradSrc->shape[0] != index->shape[0] || gradSrc->shape[1] != index->shape[1])) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    int64_t cores = 32;
    if (aclrtGetDeviceInfo(gradOutput->device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0) {
        cores = 32;
    }
    const uint64_t groups = tiling.axes[1U - tiling.dim].selfSize;
    tiling.blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, groups));
    tiling.includeSelf = includeSelf;
    tiling.mean = mean;
    return ScatterSubmissionStatus(LaunchScatterReduceBackward(gradOutput->data, index->data,
        gradSelf == nullptr ? nullptr : gradSelf->data, gradSrc == nullptr ? nullptr : gradSrc->data,
        tiling, handle->stream));
}
