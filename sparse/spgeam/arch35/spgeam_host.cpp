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

#include "aclsparse_descr_internal.h"
#include "aclsparse_handle_internal.h"
#include "log/log.h"
#include "securec.h"
#include "spgeam_kernel.h"
#include <algorithm>
#include <cstdint>
#include <new>
#include <string>
#include <tuple>

namespace {
constexpr auto OK = ACL_SPARSE_STATUS_SUCCESS;
constexpr auto Invalid = ACL_SPARSE_STATUS_INVALID_VALUE;
constexpr auto Unsupported = ACL_SPARSE_STATUS_NOT_SUPPORTED;
constexpr auto TooLarge = ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
constexpr uint32_t DESCRIPTOR_SIGNATURE = 0x4745414d;
constexpr uint64_t MAX_GROUPS = 128;
constexpr uint32_t MIN_CONCENTRATED_ROW_NNZ = 16;
constexpr uint64_t CONCENTRATED_SHARE_DENOMINATOR = 4;
constexpr uint64_t MIN_NNZ_FOR_PARALLEL_COMPUTE = 256;
constexpr uint64_t MIN_AVG_NNZ_FOR_WARP = 4;
constexpr uint64_t ROWS_PER_WARP_BLOCK = 4;

struct Pattern {
    aclsparseHandle_t handle;
    aclsparseConstSpMatDescr_t a;
    aclsparseConstSpMatDescr_t b;
    aclsparseConstSpMatDescr_t c;
    uint64_t epoch;
    uint64_t genA;
    uint64_t genB;
    uint64_t rows;
    uint64_t cols;
    uint64_t nnzA;
    uint64_t nnzB;
    int type;
    int index;
    int base;
    int alg;
    bool activeA;
    bool activeB;

    auto members() const
    {
        return std::tie(handle, a, b, c, epoch, genA, genB, rows, cols, nnzA, nnzB,
                        type, index, base, alg, activeA, activeB);
    }
};

enum class Stage { Empty, Queried, Counted };
} // namespace

struct aclsparseSpGEAMDescr {
    uint32_t signature = DESCRIPTOR_SIGNATURE;
    Stage stage = Stage::Empty;
    Pattern pattern{};
    void *rowC = nullptr;
    uint64_t nnz = 0;
    uint32_t longestRow = 0;
    uint32_t compactRows = 0;
    bool regularInputs = false;
};

namespace {
struct Call {
    aclsparseHandle_t handle;
    aclsparseOperation_t opA, opB;
    const void *alpha;
    aclsparseConstSpMatDescr_t a;
    const void *beta;
    aclsparseConstSpMatDescr_t b;
    aclsparseSpMatDescr_t c;
    aclDataType type;
    aclsparseSpGEAMAlg_t alg;
    aclsparseSpGEAMDescr_t state;
};

struct Span {
    const void *ptr;
    size_t bytes;
};

bool IsDevice(const void *ptr)
{
    aclrtPtrAttributes attributes{};
    return aclrtPointerGetAttributes(ptr, &attributes) == ACL_SUCCESS &&
        attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
}

bool CopyScalar(const void *src, bool complex, float &re, float &im)
{
    float pair[2] = {0.0f, 0.0f};
    const size_t scalarSize = complex ? sizeof(pair) : sizeof(float);
    if (memcpy_s(pair, sizeof(pair), src, scalarSize) != EOK) {
        return false;
    }
    re = pair[0];
    im = pair[1];
    return true;
}

bool HasSupportedMatrixLayout(const aclsparseSpMatDescr &mat, const Call &call)
{
    if (mat.format != ACL_SPARSE_FORMAT_CSR || mat.valueType != call.type) {
        return false;
    }
    if (mat.ptrType != call.a->ptrType || mat.IdxType != mat.ptrType) {
        return false;
    }
    return mat.ptrStride == 1 && mat.idxStride == 1 && mat.valueStride == 1 && mat.batchCount == 1;
}

bool ExceedsMatrixLimits(const aclsparseSpMatDescr &mat, const Call &call)
{
    const bool wide = (mat.ptrType == ACL_SPARSE_INDEX_64I);
    const uint64_t limit = wide ? INT64_MAX : INT32_MAX;
    const uint64_t indexBytes = wide ? 8 : 4;
    const uint64_t valueBytes = (call.type == ACL_FLOAT) ? 4 : 8;
    // A zero-based column may take the largest representable signed index.
    return mat.cols > limit + 1 - mat.baseType || mat.nnz > limit - mat.baseType ||
        mat.rows >= SIZE_MAX / indexBytes || mat.nnz > SIZE_MAX / std::max(indexBytes, valueBytes);
}

aclsparseStatus_t Matrix(const aclsparseSpMatDescr &mat, const Call &call, bool input)
{
    if (!HasSupportedMatrixLayout(mat, call)) {
        return Unsupported;
    }
    const bool badDims = (mat.baseType != call.a->baseType || mat.rows != call.a->rows || mat.cols != call.a->cols);
    const bool badDensity = (mat.nnz != 0 && (mat.rows == 0 || mat.cols == 0 || (mat.nnz - 1) / mat.rows >= mat.cols));
    if (badDims || badDensity) {
        return Invalid;
    }
    if (ExceedsMatrixLimits(mat, call)) {
        return TooLarge;
    }
    if (input && (mat.ptrs == nullptr || (mat.nnz != 0 && (mat.idxs == nullptr || mat.values == nullptr)))) {
        return Invalid;
    }
    return OK;
}

bool Overlap(Span a, Span b)
{
    if (a.ptr == nullptr || b.ptr == nullptr || a.bytes == 0 || b.bytes == 0) {
        return false;
    }
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.ptr);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b.ptr);
    return x <= y ? y - x < a.bytes : x - y < b.bytes;
}

bool HasOverlapBefore(const Span *arrays, size_t index)
{
    for (size_t j = 0; j < index; ++j) {
        if (Overlap(arrays[j], arrays[index])) {
            return true;
        }
    }
    return false;
}

bool ValidStorage(const Call &p, void *workspace, size_t bytes, bool compute)
{
    const size_t idxBytes = (p.a->ptrType == ACL_SPARSE_INDEX_32I) ? 4 : 8;
    const size_t valBytes = (p.type == ACL_FLOAT) ? 4 : 8;
    const size_t rowBytes = (p.a->rows + 1) * idxBytes;
    const Span arrays[] = {
        {p.a->ptrs, rowBytes}, {p.a->idxs, p.a->nnz * idxBytes}, {p.a->values, p.a->nnz * valBytes},
        {p.b->ptrs, rowBytes}, {p.b->idxs, p.b->nnz * idxBytes}, {p.b->values, p.b->nnz * valBytes},
        {p.c->ptrs, rowBytes}, {p.c->idxs, compute ? p.c->nnz * idxBytes : 0},
        {p.c->values, compute ? p.c->nnz * valBytes : 0}, {workspace, bytes}
    };
    for (size_t n = 0; n < sizeof(arrays) / sizeof(arrays[0]); ++n) {
        if (arrays[n].bytes != 0 && (arrays[n].ptr == nullptr || !IsDevice(arrays[n].ptr))) {
            return false;
        }
        if (n >= 6 && HasOverlapBefore(arrays, n)) {
            return false;
        }
    }
    return true;
}

aclsparseStatus_t ValidateCallDescriptors(const Call &p)
{
    if (p.handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (p.handle->signature != kAclSparseHandleSignature) {
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }
    if (p.alpha == nullptr || p.beta == nullptr || p.state == nullptr || p.state->signature != DESCRIPTOR_SIGNATURE) {
        return Invalid;
    }
    if (p.a == nullptr || p.b == nullptr || p.c == nullptr || p.c == p.a || p.c == p.b) {
        return Invalid;
    }
    if (p.a->signature != kSpMatSignature || p.b->signature != kSpMatSignature || p.c->signature != kSpMatSignature) {
        return Invalid;
    }
    return OK;
}

aclsparseStatus_t ValidateCallEnumsAndSupport(const Call &p)
{
    if (p.alg != ACL_SPARSE_SPGEAM_ALG_DEFAULT && p.alg != ACL_SPARSE_SPGEAM_ALG1) {
        OP_LOGE_WITH_INVALID_ATTR("aclsparseSpGEAM", "alg", std::to_string(p.alg),
            "ACL_SPARSE_SPGEAM_ALG_DEFAULT or ACL_SPARSE_SPGEAM_ALG1");
        return Invalid;
    }
    if (p.a->baseType != ACL_SPARSE_INDEX_BASE_ZERO && p.a->baseType != ACL_SPARSE_INDEX_BASE_ONE) {
        OP_LOGE_WITH_INVALID_ATTR("aclsparseSpGEAM", "matA.indexBase", std::to_string(p.a->baseType),
            "ACL_SPARSE_INDEX_BASE_ZERO or ACL_SPARSE_INDEX_BASE_ONE");
        return Invalid;
    }
    if (static_cast<unsigned>(p.opA) > ACL_SPARSE_OP_CONJUGATE_TRANSPOSE) {
        OP_LOGE_WITH_INVALID_ATTR("aclsparseSpGEAM", "opA", std::to_string(p.opA),
            "ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_TRANSPOSE or ACL_SPARSE_OP_CONJUGATE_TRANSPOSE");
        return Invalid;
    }
    if (static_cast<unsigned>(p.opB) > ACL_SPARSE_OP_CONJUGATE_TRANSPOSE) {
        OP_LOGE_WITH_INVALID_ATTR("aclsparseSpGEAM", "opB", std::to_string(p.opB),
            "ACL_SPARSE_OP_NON_TRANSPOSE, ACL_SPARSE_OP_TRANSPOSE or ACL_SPARSE_OP_CONJUGATE_TRANSPOSE");
        return Invalid;
    }
    const bool unsupOp = (p.opA != ACL_SPARSE_OP_NON_TRANSPOSE || p.opB != ACL_SPARSE_OP_NON_TRANSPOSE);
    const bool unsupType = (p.type != ACL_FLOAT && p.type != ACL_COMPLEX64) ||
        (p.a->ptrType != ACL_SPARSE_INDEX_32I && p.a->ptrType != ACL_SPARSE_INDEX_64I);
    const bool unsupScalar =
        (p.handle->pointerMode != ACL_SPARSE_POINTER_MODE_HOST || IsDevice(p.alpha) || IsDevice(p.beta));
    if (unsupOp || unsupType || unsupScalar) {
        return Unsupported;
    }
    return OK;
}

aclsparseStatus_t PopulateArgs(const Call &p, SpGeamArgs &args, Pattern &pattern, size_t &bytes)
{
    args.rows = p.a->rows;
    const uint64_t rowsPerGroup = args.rows <= 128 ? 128 : 32;
    const uint64_t groupCount = std::max(uint64_t{1}, (args.rows + rowsPerGroup - 1) / rowsPerGroup);
    args.groups = static_cast<uint32_t>(std::min(MAX_GROUPS, groupCount));
    if (args.rows > SIZE_MAX / sizeof(uint64_t) - args.groups - 1) {
        return TooLarge;
    }
    bytes = (args.rows + args.groups + 1) * sizeof(uint64_t);
    args.rowA = reinterpret_cast<uintptr_t>(p.a->ptrs);
    args.colA = reinterpret_cast<uintptr_t>(p.a->idxs);
    args.valA = reinterpret_cast<uintptr_t>(p.a->values);
    args.rowB = reinterpret_cast<uintptr_t>(p.b->ptrs);
    args.colB = reinterpret_cast<uintptr_t>(p.b->idxs);
    args.valB = reinterpret_cast<uintptr_t>(p.b->values);
    args.rowC = reinterpret_cast<uintptr_t>(p.c->ptrs);
    args.colC = reinterpret_cast<uintptr_t>(p.c->idxs);
    args.valC = reinterpret_cast<uintptr_t>(p.c->values);
    args.base = p.a->baseType;
    args.index64 = (p.a->ptrType == ACL_SPARSE_INDEX_64I);
    args.complex = (p.type == ACL_COMPLEX64);
    if (!CopyScalar(p.alpha, args.complex, args.alphaReal, args.alphaImag) ||
        !CopyScalar(p.beta, args.complex, args.betaReal, args.betaImag)) {
        return ACL_SPARSE_STATUS_INTERNAL_ERROR;
    }
    args.activeA = (args.alphaReal != 0.0f || args.alphaImag != 0.0f);
    args.activeB = (args.betaReal != 0.0f || args.betaImag != 0.0f);
    pattern = {p.handle, p.a, p.b, p.c, p.handle->stream_epoch, p.a->structureGeneration,
               p.b->structureGeneration, p.a->rows, p.a->cols, p.a->nnz, p.b->nnz,
               p.type, p.a->ptrType, args.base, p.alg, args.activeA, args.activeB};
    return OK;
}

aclsparseStatus_t Prepare(const Call &p, SpGeamArgs &args, Pattern &pattern, size_t &bytes)
{
    aclsparseStatus_t status = ValidateCallDescriptors(p);
    if (status != OK) {
        return status;
    }
    status = ValidateCallEnumsAndSupport(p);
    if (status != OK) {
        return status;
    }
    for (auto mat : {p.a, p.b, static_cast<aclsparseConstSpMatDescr_t>(p.c)}) {
        status = Matrix(*mat, p, mat != p.c);
        if (status != OK) {
            return status;
        }
    }
    return PopulateArgs(p, args, pattern, bytes);
}

aclsparseStatus_t Launch(SpGeamPhase phase, const SpGeamArgs &args, aclrtStream stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (!SpGeamLaunch(phase, args, stream)) {
        OP_LOGE_WITHOUT_REPORT("aclsparseSpGEAM", "No kernel was dispatched for internal phase %d.",
            static_cast<int>(phase));
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? OK : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

// Equal block totals allow each device block to write its global prefix in
// the counted pass, including blocks containing empty or unequal-width rows.
// For a partial final block we use the stronger uniform-row certificate.
bool CertifiedOffsets(const SpGeamArgs &args, const uint64_t *records, uint64_t &packed)
{
    const uint32_t firstWidth = static_cast<uint32_t>(records[0] >> 32) & ROW_WIDTH_MASK;
    const uint32_t firstSum = static_cast<uint32_t>(records[0]);
    const uint64_t rowsPerBlock = (args.rows + args.groups - 1) / args.groups;
    uint32_t longest = 0;
    uint32_t flags = 0;
    for (uint32_t group = 0; group < args.groups; ++group) {
        const uint64_t first = group * rowsPerBlock;
        if (first >= args.rows) {
            break;
        }
        const uint64_t count = std::min(rowsPerBlock, args.rows - first);
        const uint32_t info = static_cast<uint32_t>(records[group] >> 32);
        const uint32_t width = info & ROW_WIDTH_MASK;
        const uint32_t sum = static_cast<uint32_t>(records[group]);
        const bool mismatch =
            args.certifyBlockTotals ? (sum != firstSum) : (width != firstWidth || sum != count * width);
        if (mismatch) {
            return false;
        }
        longest = std::max(longest, width);
        flags |= info & ~ROW_WIDTH_MASK;
    }
    packed = (uint64_t(flags | longest) << 32) | records[args.groups];
    return true;
}

bool ValidateRunState(const Call &p, const Pattern &pattern, void *workspace, size_t bytes, bool compute)
{
    if (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 128 != 0) {
        return false;
    }
    if (p.state->stage == Stage::Empty || p.state->pattern.members() != pattern.members()) {
        return false;
    }
    if (compute && (p.state->stage != Stage::Counted || p.c->ptrs != p.state->rowC || p.c->nnz != p.state->nnz)) {
        return false;
    }
    return ValidStorage(p, workspace, bytes, compute);
}

aclsparseStatus_t LaunchComputeGrouped(const Call &p, SpGeamArgs &args, uint32_t longest)
{
    args.uniformWidth = (uint64_t(longest) * args.rows == args.outputSize) ? longest : 0;
    const uint64_t average = args.outputSize / args.rows;
    args.regularInputs = p.state->regularInputs;
    args.laneShift = average <= 4 ? 1 : (average <= 16 ? 3 : 5);
    args.lanesPerRow = 1U << args.laneShift;
    if (p.state->compactRows != 0) {
        args.rows = p.state->compactRows;
        args.widthA = longest - 1;
        args.inputShift = static_cast<uint32_t>(__builtin_ctz(args.widthA));
        args.groups = static_cast<uint32_t>(std::min(MAX_GROUPS, (p.a->nnz + 511) / 512));
        return Launch(SpGeamPhase::COMPUTE_GROUPED, args, p.handle->stream);
    }
    const uint32_t rowsPerBlock = 512 / args.lanesPerRow;
    args.groups = static_cast<uint32_t>(std::min(MAX_GROUPS, (args.rows + rowsPerBlock - 1) / rowsPerBlock));
    return Launch(SpGeamPhase::COMPUTE_GROUPED, args, p.handle->stream);
}

aclsparseStatus_t LaunchCompute(const Call &p, SpGeamArgs &args, bool narrowCount)
{
    const uint32_t longest = p.state->longestRow;
    const bool concentrated = (longest >= MIN_CONCENTRATED_ROW_NNZ &&
        uint64_t(longest) * CONCENTRATED_SHARE_DENOMINATOR >= p.c->nnz);
    if (narrowCount && args.rows != 0 && args.rows <= INT32_MAX &&
        (p.c->nnz >= MIN_NNZ_FOR_PARALLEL_COMPUTE || concentrated)) {
        args.outputSize = static_cast<uint32_t>(p.c->nnz);
        if (longest == 0 || concentrated) {
            args.rowScale = (args.rows << 32) / args.outputSize;
            args.groups = static_cast<uint32_t>(std::min(MAX_GROUPS, (p.c->nnz + 127) / 128));
            return Launch(SpGeamPhase::COMPUTE_FLAT, args, p.handle->stream);
        }
        return LaunchComputeGrouped(p, args, longest);
    }
    if (p.c->nnz != 0 && narrowCount &&
        (p.c->nnz >= MIN_NNZ_FOR_PARALLEL_COMPUTE || p.c->nnz / args.rows >= MIN_AVG_NNZ_FOR_WARP)) {
        args.groups = static_cast<uint32_t>(std::min(MAX_GROUPS,
            (args.rows + ROWS_PER_WARP_BLOCK - 1) / ROWS_PER_WARP_BLOCK));
        return Launch(SpGeamPhase::COMPUTE_WARP, args, p.handle->stream);
    }
    return p.c->nnz != 0 ? Launch(SpGeamPhase::COMPUTE, args, p.handle->stream) : OK;
}

SpGeamPhase SelectCountScanPhase(const SpGeamArgs &args)
{
    const bool equalWidth = (args.widthA == args.widthB);
    const bool checkParity = equalWidth &&
        (args.index64 ? (args.widthA >= 4 && args.widthA <= 8) : (args.widthA >= 16 && args.widthA <= 32));
    SpGeamPhase phase = checkParity ? SpGeamPhase::COUNT_SCAN_SHORT : SpGeamPhase::COUNT_SCAN;
    // These schedules assign several rows per lane. Certify shifted runs
    // before counting their intersection one column at a time.
    const bool shiftedSchedule = (args.rows >= MAX_GROUPS * 32 || (args.groups == 1 && args.rows > 32));
    if (shiftedSchedule && args.index64 && equalWidth && args.widthA > 8 && args.widthA <= 32) {
        phase = SpGeamPhase::COUNT_SCAN_SHIFTED;
    }
    return phase;
}

aclsparseStatus_t RunBoundedNnz(
    const Call &p, const SpGeamArgs &args, void *workspace, uint64_t &nnz, bool &offsetsReady)
{
    aclsparseStatus_t status = Launch(SelectCountScanPhase(args), args, p.handle->stream);
    if (status == OK && args.tryUniformOffsets) {
        uint64_t records[MAX_GROUPS + 1];
        const size_t size = (args.groups + 1) * sizeof(uint64_t);
        auto *blockTotals = static_cast<uint64_t *>(workspace) + args.rows;
        if (aclrtSynchronizeStream(p.handle->stream) != ACL_SUCCESS ||
            aclrtMemcpy(records, sizeof(records), blockTotals, size, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return ACL_SPARSE_STATUS_EXECUTION_FAILED;
        }
        offsetsReady = CertifiedOffsets(args, records, nnz);
    }
    if (status == OK && args.groups > 1 && !offsetsReady) {
        status = Launch(SpGeamPhase::OFFSETS, args, p.handle->stream);
    }
    return status;
}

aclsparseStatus_t RunWideNnz(const Call &p, const SpGeamArgs &args)
{
    for (auto phase : {SpGeamPhase::COUNT, SpGeamPhase::SCAN, SpGeamPhase::OFFSETS}) {
        const aclsparseStatus_t status = Launch(phase, args, p.handle->stream);
        if (status != OK) {
            return status;
        }
    }
    return OK;
}

uint32_t DetectCompactRows(
    const Call &p, const SpGeamArgs &args, bool bounded, uint32_t info, uint32_t longest, uint64_t nnz)
{
    if (!bounded || (info & NOT_SINGLE_SUBSTITUTION) != 0 || !args.activeA || !args.activeB) {
        return 0;
    }
    if (longest < 3 || ((longest - 1) & (longest - 2)) != 0 || p.a->nnz != p.b->nnz || nnz <= p.a->nnz) {
        return 0;
    }
    // Every nonempty row contributes one more union entry than A entries.
    // Equality to the maximum proves that their widths are all identical.
    const uint64_t nonempty = nnz - p.a->nnz;
    if (nonempty * (longest - 1) == p.a->nnz) {
        return static_cast<uint32_t>(nonempty);
    }
    return 0;
}

aclsparseStatus_t PublishNnzResult(const Call &p, const SpGeamArgs &args, bool bounded, uint64_t rawNnz)
{
    const uint32_t info = static_cast<uint32_t>(rawNnz >> 32);
    const bool regularInputs = bounded && ((info & IRREGULAR_INPUT_WIDTHS) == 0);
    const uint32_t longest = bounded ? (info & ROW_WIDTH_MASK) : 0;
    const uint64_t nnz = bounded ? static_cast<uint32_t>(rawNnz) : rawNnz;
    const uint64_t maxIndex = args.index64 ? INT64_MAX : INT32_MAX;
    if (nnz > maxIndex - args.base || nnz > SIZE_MAX / (args.complex || args.index64 ? 8 : 4)) {
        return TooLarge;
    }
    AclsparseMarkSpMatStructureChanged(p.c);
    p.c->nnz = nnz;
    p.state->nnz = nnz;
    p.state->longestRow = longest;
    p.state->compactRows = DetectCompactRows(p, args, bounded, info, longest, nnz);
    p.state->regularInputs = regularInputs;
    p.state->rowC = p.c->ptrs;
    p.state->stage = Stage::Counted;
    return OK;
}

aclsparseStatus_t RunNnz(const Call &p, SpGeamArgs &args, void *workspace, bool narrowCount)
{
    p.state->stage = Stage::Queried;
    // The one-warp scan handles up to 128 rows per block and uses 32-bit
    // shuffle registers. Wider ranges keep the fully 64-bit scan path.
    const bool bounded = args.rows <= MAX_GROUPS * 128 && narrowCount && (p.a->nnz + p.b->nnz <= ROW_WIDTH_MASK);
    args.packedTotals = bounded;
    args.tryUniformOffsets = bounded && args.groups > 1 &&
        (!args.activeA || p.a->nnz % args.rows == 0) && (!args.activeB || p.b->nnz % args.rows == 0);
    const uint64_t chunk = (args.rows + args.groups - 1) / args.groups;
    args.certifyBlockTotals = bounded && args.groups > 1 && args.rows % chunk == 0;
    args.tryUniformOffsets |= args.certifyBlockTotals;
    uint64_t nnz = 0;
    bool offsetsReady = false;
    const aclsparseStatus_t status =
        bounded ? RunBoundedNnz(p, args, workspace, nnz, offsetsReady) : RunWideNnz(p, args);
    if (status != OK) {
        return status;
    }
    auto *result = static_cast<uint64_t *>(workspace) + args.rows + args.groups;
    if (!offsetsReady && (aclrtSynchronizeStream(p.handle->stream) != ACL_SUCCESS ||
        aclrtMemcpy(&nnz, sizeof(nnz), result, sizeof(nnz), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return PublishNnzResult(p, args, bounded, nnz);
}

aclsparseStatus_t Run(const Call &p, void *workspace, bool compute)
{
    SpGeamArgs args{};
    Pattern pattern{};
    size_t bytes = 0;
    const aclsparseStatus_t status = Prepare(p, args, pattern, bytes);
    if (status != OK) {
        return status;
    }
    if (!ValidateRunState(p, pattern, workspace, bytes, compute)) {
        return Invalid;
    }
    args.workspace = reinterpret_cast<uintptr_t>(workspace);
    const bool narrowCount = p.a->nnz <= INT32_MAX - 1 && p.b->nnz <= INT32_MAX - 1 - p.a->nnz;
    if (args.rows != 0 && narrowCount) {
        args.widthA = args.activeA ? static_cast<uint32_t>(p.a->nnz / args.rows) : 0;
        args.widthB = args.activeB ? static_cast<uint32_t>(p.b->nnz / args.rows) : 0;
    }
    return compute ? LaunchCompute(p, args, narrowCount) : RunNnz(p, args, workspace, narrowCount);
}
} // namespace

aclsparseStatus_t aclsparseSpGEAM_createDescr(aclsparseSpGEAMDescr_t *out)
{
    if (out == nullptr) {
        return Invalid;
    }
    *out = new (std::nothrow) aclsparseSpGEAMDescr;
    return *out != nullptr ? OK : ACL_SPARSE_STATUS_ALLOC_FAILED;
}

aclsparseStatus_t aclsparseSpGEAM_destroyDescr(aclsparseSpGEAMDescr_t state)
{
    if (state == nullptr || state->signature != DESCRIPTOR_SIGNATURE) {
        return Invalid;
    }
    state->signature = 0;
    delete state;
    return OK;
}

aclsparseStatus_t aclsparseSpGEAM_bufferSize(aclsparseHandle_t h, aclsparseOperation_t opA, aclsparseOperation_t opB,
    const void *alpha, aclsparseConstSpMatDescr_t a, const void *beta, aclsparseConstSpMatDescr_t b,
    aclsparseSpMatDescr_t c, aclDataType type, aclsparseSpGEAMAlg_t alg, aclsparseSpGEAMDescr_t state, size_t *bytes)
{
    if (h == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (bytes == nullptr || IsDevice(bytes)) {
        return Invalid;
    }
    SpGeamArgs args{};
    Pattern pattern{};
    const aclsparseStatus_t st = Prepare({h, opA, opB, alpha, a, beta, b, c, type, alg, state}, args, pattern, *bytes);
    if (st == OK) {
        state->pattern = pattern;
        state->stage = Stage::Queried;
    }
    return st;
}

aclsparseStatus_t aclsparseSpGEAM_nnz(aclsparseHandle_t h, aclsparseOperation_t opA, aclsparseOperation_t opB,
    const void *alpha, aclsparseConstSpMatDescr_t a, const void *beta, aclsparseConstSpMatDescr_t b,
    aclsparseSpMatDescr_t c, aclDataType type, aclsparseSpGEAMAlg_t alg, aclsparseSpGEAMDescr_t state, void *workspace)
{
    return Run({h, opA, opB, alpha, a, beta, b, c, type, alg, state}, workspace, false);
}

aclsparseStatus_t aclsparseSpGEAM(aclsparseHandle_t h, aclsparseOperation_t opA, aclsparseOperation_t opB,
    const void *alpha, aclsparseConstSpMatDescr_t a, const void *beta, aclsparseConstSpMatDescr_t b,
    aclsparseSpMatDescr_t c, aclDataType type, aclsparseSpGEAMAlg_t alg, aclsparseSpGEAMDescr_t state, void *workspace)
{
    return Run({h, opA, opB, alpha, a, beta, b, c, type, alg, state}, workspace, true);
}
