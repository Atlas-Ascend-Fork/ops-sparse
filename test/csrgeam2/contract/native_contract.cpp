/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host-only failure injection against the production public ABI. No NPU runtime is linked.
#include "aclsparse_handle_internal.h"
#include "csrgeam2_kernel.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "tiling/platform/platform_ascendc.h"

#include <cstring>
#define __simt_callee__
#define __gm__
#include "csrgeam2_validate.h"
#include "ccsrgeam2_two_entry_row.h"
#undef __gm__
#undef __simt_callee__

namespace {
bool failNextAllocation = false;
void *liveAllocation = nullptr;
unsigned allocations = 0, releases = 0;
const void *deviceScalar = nullptr;
unsigned scalarDevice = 0;
std::array<const void *, 16> currentDeviceBuffers{};
const void *reportedHost = nullptr;
const void *reportedAttributeError = nullptr;
bool unavailableCurrentDevice = false;

void Check(bool ok, const char *name)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(1);
    }
}
void Expect(const char *name, aclsparseStatus_t observed, aclsparseStatus_t expected)
{
    std::printf("%s returned=%d expected=%d\n", name, int(observed), int(expected));
    Check(observed == expected, name);
}
} // namespace

extern "C" aclError aclrtMalloc(void **ptr, size_t size, aclrtMemMallocPolicy)
{
    if (failNextAllocation) {
        failNextAllocation = false;
        return ACL_ERROR_BAD_ALLOC;
    }
    Check(!liveAllocation && size == ACLSPARSE_DEFAULT_WORKSPACE_SIZE, "single default allocation");
    *ptr = liveAllocation = std::malloc(size);
    Check(*ptr != nullptr, "host allocation");
    ++allocations;
    std::printf("test_allocator allocate address=%p bytes=%zu\n", *ptr, size);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtFree(void *ptr)
{
    Check(ptr && ptr == liveAllocation, "release original allocation once");
    std::printf("test_allocator release address=%p\n", ptr);
    std::free(ptr);
    liveAllocation = nullptr;
    ++releases;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtPointerGetAttributes(const void *ptr, aclrtPtrAttributes *attrs)
{
    if (ptr == reportedAttributeError) return ACL_ERROR_INVALID_PARAM;
    const bool device = ptr == deviceScalar ||
        std::find(currentDeviceBuffers.begin(), currentDeviceBuffers.end(), ptr) != currentDeviceBuffers.end();
    const bool isDevice = device && ptr != reportedHost;
    attrs->location.type = isDevice ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_UNREGISTERED;
    attrs->location.id = ptr == deviceScalar ? scalarDevice : 0;
    return ACL_SUCCESS;
}
extern "C" aclError aclrtGetDevice(int32_t *device)
{
    if (unavailableCurrentDevice) return ACL_ERROR_INVALID_PARAM;
    *device = 0;
    return ACL_SUCCESS;
}
static aclrtStream observedStream = nullptr;
static int validationLaunches = 0;
static bool expectDeviceValidation = false;
extern "C" aclError aclrtSynchronizeStream(aclrtStream stream)
{
    Check(expectDeviceValidation && stream == observedStream, "validation synchronizes its own stream");
    return ACL_SUCCESS;
}
extern "C" aclError aclrtGetLastError(aclrtLastErrLevel)
{
    Check(expectDeviceValidation, "unexpected kernel launch");
    return ACL_SUCCESS;
}
extern "C" aclError aclrtPeekAtLastError(aclrtLastErrLevel) { return ACL_SUCCESS; }
extern "C" aclError aclrtMemcpy(void *dst, size_t capacity, const void *src, size_t n, aclrtMemcpyKind kind)
{
    Check(expectDeviceValidation && kind == ACL_MEMCPY_DEVICE_TO_HOST && n <= capacity, "validation D2H");
    std::copy_n(static_cast<const uint8_t *>(src), n, static_cast<uint8_t *>(dst));
    return ACL_SUCCESS;
}
extern "C" aclError aclrtMemcpyAsync(void *, size_t, const void *, size_t, aclrtMemcpyKind, aclrtStream)
{
    std::abort();
}
extern "C" aclError aclrtMemsetAsync(void *, size_t, int32_t, size_t, aclrtStream) { std::abort(); }
extern "C" void csrgeam2_validate_kernel_do(GM_ADDR a, GM_ADDR ac, GM_ADDR b, GM_ADDR bc, GM_ADDR c,
    GM_ADDR workspace, const Csrgeam2ValidationTilingData &t, void *stream)
{
    Check(expectDeviceValidation, "validation must follow native pointer checks");
    observedStream = stream;
    ++validationLaunches;
    const int *rowsA = reinterpret_cast<int *>(a), *rowsB = reinterpret_cast<int *>(b);
    const int *rowsC = reinterpret_cast<int *>(c);
    uint32_t *out = reinterpret_cast<uint32_t *>(workspace);
    const uint32_t warps = t.numBlocks * t.warpsPerBlock;
    for (uint32_t warp = 0; warp < warps; ++warp) out[warp] = 0;
    if (rowsC && t.m > 0 && (t.nnzA == 0 || t.nnzB == 0)) {
        const bool useA = t.nnzB == 0;
        const int count = useA ? t.nnzA : t.nnzB;
        const auto *cols = reinterpret_cast<const int32_t *>(useA ? ac : bc);
        const bool wide = count >= int64_t(t.m) * kCsrgeam2SingleWarpEntriesPerRow;
        out[0] = count;
        for (uint32_t warp = 0; warp < warps; ++warp) {
            for (uint32_t lane = 0; lane < kCsrgeam2WarpSize; ++lane) {
                const auto checkLane = wide ? Csrgeam2SingleLaneValid<true> : Csrgeam2SingleLaneValid<false>;
                if (!checkLane(useA ? rowsA : rowsB, useA ? rowsB : rowsA, cols, rowsC, t.m, t.n, count,
                               useA ? t.baseA : t.baseB, useA ? t.baseB : t.baseA, t.baseC, warp, lane, warps))
                    out[warp] = kCsrgeam2InvalidCsr;
            }
        }
        return;
    }
    if (!Csrgeam2ValidEndpoints(rowsA, rowsB, rowsC, t)) out[0] = kCsrgeam2InvalidCsr;
    for (int r = 0; r < t.m; ++r) {
        const uint32_t warp = (static_cast<uint32_t>(r) / kCsrgeam2WarpSize) % warps;
        const uint32_t count = Csrgeam2ValidateRow(rowsA, reinterpret_cast<int *>(ac),
            rowsB, reinterpret_cast<int *>(bc), rowsC, static_cast<uint32_t>(r), t);
        out[warp] = Csrgeam2CheckedCountAdd(out[warp], count, INT32_MAX - t.baseC);
    }
}
extern "C" void csrgeam2_fill_kernel_do(GM_ADDR, const Csrgeam2FillTilingData &, void *) { std::abort(); }
extern "C" void csrgeam2_nnz_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                         const Csrgeam2NnzTilingData &, uint32_t, void *) { std::abort(); }
extern "C" void csrgeam2_prefixsum_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR,
                                             const Csrgeam2PrefixSumTilingData &, void *)
{
    std::abort();
}
static unsigned grantedCores, fusedLaunches, fallbackLaunches;
static uint32_t observedLimit;
extern "C" void ccsrgeam2_write_disjoint_pairs_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    const Ccsrgeam2TilingData &, uint32_t, void *)
{
    Check(false, "unexpected paired numeric launch without proof");
}
static bool requestGeneralCheck;
extern "C" void ccsrgeam2_compute_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &, uint32_t, void *)
{
    Check(platform_ascendc::testVectorCores != 0, "unexpected numeric launch");
    ++fallbackLaunches;
}
extern "C" aclError aclrtGetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, uint32_t *grant)
{
    Check(stream == observedStream && type == ACL_RT_DEV_RES_VECTOR_CORE,
          "query limit for the handle stream");
    *grant = grantedCores;
    return grantedCores ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}
extern "C" bool ccsrgeam2_checked_tiles_kernel_do(GM_ADDR ra, GM_ADDR ca, GM_ADDR, GM_ADDR rb, GM_ADDR cb,
    GM_ADDR, GM_ADDR rc, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check,
    uint32_t blocks, void *stream)
{
    Check(expectDeviceValidation && blocks && blocks <= grantedCores && blocks <= platform_ascendc::testVectorCores,
          "checked batch stays within the stream grant");
    observedStream = stream;
    observedLimit = check.disjointOutputLimit;
    ++fusedLaunches;
    // Model only the native status protocol. The SIMT body is tested independently.
    auto *flags = reinterpret_cast<uint32_t *>(check.workspace);
    std::fill_n(flags, blocks, uint32_t(0));
    if (requestGeneralCheck) {
        flags[blocks - 1] = kCcsrgeam2NeedsGeneralValidation;
        return t.nnzA == int64_t(t.m) * 2;
    }
    auto ints = [](GM_ADDR p) { return reinterpret_cast<int32_t *>(p); };
    Csrgeam2ValidationTilingData v{t.m, check.n, t.nnzA, t.nnzB, t.baseA, t.baseB, t.baseC, 1, blocks, 1, 0};
    flags[0] = !Csrgeam2ValidEndpoints(ints(ra), ints(rb), ints(rc), v) ||
               int64_t(ints(rc)[t.m]) - t.baseC > observedLimit;
    for (uint32_t r = 0; r < uint32_t(t.m); ++r)
        flags[r / t.itemsPerBlock] |= Csrgeam2ValidateRow(ints(ra), ints(ca), ints(rb), ints(cb), ints(rc), r, v)
                                      == kCsrgeam2InvalidCsr;
    return t.nnzA == int64_t(t.m) * 2;
}

static uint32_t stagedLaunches = 0;
extern "C" void ccsrgeam2_checked_staged_overlap_kernel_do(GM_ADDR ra, GM_ADDR ca, GM_ADDR va,
    GM_ADDR rb, GM_ADDR cb, GM_ADDR vb, GM_ADDR rc, GM_ADDR cc, GM_ADDR vc, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    Check(platform_ascendc::testUbBytes >= kCcsrgeam2StageMinUbBytes, "only launch with sufficient physical UB");
    ++stagedLaunches;
    ccsrgeam2_checked_tiles_kernel_do(ra, ca, va, rb, cb, vb, rc, cc, vc, t, check, blocks, stream);
}

extern "C" void ccsrgeam2_checked_staged_general_kernel_do(GM_ADDR ra, GM_ADDR ca, GM_ADDR va,
    GM_ADDR rb, GM_ADDR cb, GM_ADDR vb, GM_ADDR rc, GM_ADDR cc, GM_ADDR vc, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    Check(platform_ascendc::testUbBytes >= kCcsrgeam2GeneralMinUbBytes, "only launch general stage with sufficient UB");
    ccsrgeam2_checked_tiles_kernel_do(ra, ca, va, rb, cb, vb, rc, cc, vc, t, check, blocks, stream);
}

extern "C" void ccsrgeam2_checked_small_kernel_do(GM_ADDR ra, GM_ADDR ca, GM_ADDR va,
    GM_ADDR rb, GM_ADDR cb, GM_ADDR vb, GM_ADDR rc, GM_ADDR cc, GM_ADDR vc, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, void *stream)
{
    Check(platform_ascendc::testUbBytes >= kCcsrgeam2GeneralMinUbBytes, "only launch small stage with sufficient UB");
    ccsrgeam2_checked_tiles_kernel_do(ra, ca, va, rb, cb, vb, rc, cc, vc, t, check, 1, stream);
}

extern "C" void ccsrgeam2_checked_mixed_med_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &, const Ccsrgeam2CheckedTiles &check,
    uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(check.workspace), blocks, uint32_t(1));
}

extern "C" void ccsrgeam2_checked_w8_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &, const Ccsrgeam2CheckedTiles &check,
    uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(check.workspace), blocks, uint32_t(1));
}

extern "C" void ccsrgeam2_check_single_small_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR flags,
    const Ccsrgeam2SingleTilingData &, uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(flags), blocks * 16u, uint32_t(1));
}

extern "C" void ccsrgeam2_check_single_w32_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR flags,
    const Ccsrgeam2SingleTilingData &, uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(flags), blocks * 8u, uint32_t(1));
}

extern "C" void ccsrgeam2_scale_single_w32_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    const Ccsrgeam2SingleTilingData &, uint32_t, void *)
{
    Check(false, "unexpected scale single launch without proof");
}

extern "C" void ccsrgeam2_check_w32_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR flags,
    const Ccsrgeam2TilingData &, const Ccsrgeam2CheckedTiles &, uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(flags), blocks * 16u, uint32_t(0));
}

extern "C" void ccsrgeam2_write_w32_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    const Ccsrgeam2TilingData &, uint32_t, uint32_t, void *)
{
    Check(false, "unexpected w32 write launch without proof");
}

extern "C" void ccsrgeam2_compute_sub8_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &, uint32_t, void *)
{
    Check(false, "unexpected sub8 compute launch without proof");
}

extern "C" void ccsrgeam2_checked_sub8_1b_kernel_do(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR, GM_ADDR, GM_ADDR, const Ccsrgeam2TilingData &, const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *)
{
    std::fill_n(reinterpret_cast<uint32_t *>(check.workspace), blocks * 16u, uint32_t(1));
}

// Compare the exact row planner and its four-coordinate writer with the ordinary
// ordered merge for every pair drawn from a six-column domain and all eight bases.
static void CheckTwoEntryRows()
{
    const float va[]{0.0F, -0.0F, 3.0F, -2.0F}, vb[]{-4.0F, 1.0F, -0.0F, 0.0F};
    const Ccsrgeam2Coefficient alpha{0.5F, -2.0F}, beta{-2.0F, 1.0F};
    for (int mask = 0; mask < 8; ++mask) {
        const int ba = mask & 1, bb = (mask >> 1) & 1, bc = (mask >> 2) & 1;
        int ra[]{ba, ba + 2}, rb[]{bb, bb + 2};
        for (int a0 = 0; a0 < 6; ++a0) for (int a1 = a0 + 1; a1 < 6; ++a1)
        for (int b0 = 0; b0 < 6; ++b0) for (int b1 = b0 + 1; b1 < 6; ++b1) {
            int ca[]{a0 + ba, a1 + ba}, cb[]{b0 + bb, b1 + bb};
            std::array<int, 5> refCols{-1, -1, -1, -1, -1}, gotCols = refCols;
            std::array<float, 10> ref{}, got{};
            Ccsrgeam2MergeRow(0, 2, 0, 2, 0, ca, va, cb, vb, refCols.data(), ref.data(), ba, bb, bc, alpha, beta);
            const int count = int(std::find(refCols.begin(), refCols.end(), -1) - refCols.begin());
            int rc[]{bc, bc + count};
            Ccsrgeam2TwoEntryRow plan{};
            Check(Ccsrgeam2PlanTwoEntryRow(ra, ca, rb, cb, rc, 0, 2, 6, ba, bb, bc, count, plan),
                  "sorted two-entry row bounds, ordered columns and actual output count");
            Ccsrgeam2WriteTwoEntryRow(plan, va, vb, gotCols.data(), got.data(), bc, alpha, beta);
            Check(refCols == gotCols && !std::memcmp(got.data(), ref.data(), sizeof(ref)), "two-entry numeric exact");
            ++rc[1];
            Check(!Ccsrgeam2PlanTwoEntryRow(ra, ca, rb, cb, rc, 0, 2, 6, ba, bb, bc, count+1, plan),
                  "two-entry stale output count");
            --rc[1]; ca[1] = ca[0];
            Check(!Ccsrgeam2PlanTwoEntryRow(ra, ca, rb, cb, rc, 0, 2, 6, ba, bb, bc, count, plan),
                  "two-entry input duplicate");
        }
    }
    int ra[]{1, 4, 5}, rb[]{0, 1, 4}, rc[]{1, 4, 7};
    int ca[]{1, 2, 5, 3}, cb[]{1, 0, 2, 3};
    Ccsrgeam2TwoEntryRow plan{};
    for (unsigned r = 0; r < 2; ++r) {
        Check(Ccsrgeam2PlanTwoEntryRow(ra, ca, rb, cb, rc, r, 4, 8, 1, 0, 1, 6, plan) && plan.a0 < 0,
              "irregular actual row lengths use the verified ordinary merge");
    }
    ra[1] = INT_MIN;
    Check(!Ccsrgeam2PlanTwoEntryRow(ra, ca, rb, cb, rc, 0, 4, 8, 1, 0, 1, 6, plan),
          "irregular out-of-bounds input rejected before column access");
}

struct CheckedTilesFixture {
    static constexpr int kRows = 64;
    aclsparseHandle_t h;
    aclsparseMatDescr_t a;
    aclsparseMatDescr_t b;
    aclsparseMatDescr_t c;
    int width;
    int entries;
    int total;
    std::vector<uint32_t> storage;
    int *ra;
    int *rb;
    int *rc;
    int *ca;
    int *cb;
    aclsparseComplex64 *va;
    aclsparseComplex64 *vb;
    int *workspace;
    aclsparseComplex64 alpha{1, 0};
    aclsparseComplex64 beta{1, 0};

    CheckedTilesFixture(aclsparseHandle_t handle, aclsparseMatDescr_t da, aclsparseMatDescr_t db,
                        aclsparseMatDescr_t dc, int rowWidth)
        : h(handle), a(da), b(db), c(dc), width(rowWidth), entries(kRows * rowWidth),
          total((rowWidth + rowWidth / 2) * kRows), storage(45000),
          ra(Ints(20100)), rb(Ints(20300)), rc(Ints(20500)), ca(Ints(21000)), cb(Ints(24000)),
          va(Values(27000)), vb(Values(33000)), workspace(Ints(40000))
    {
        for (int r = 0; r <= kRows; ++r) {
            ra[r] = rb[r] = r * width;
            rc[r] = r * (width + width / 2);
        }
        for (int i = 0; i < entries; ++i) {
            ca[i] = (i % width) * 2;
            cb[i] = ca[i] + (i % width >= width / 2);
        }
    }

    int *Ints(int offset) { return reinterpret_cast<int32_t *>(storage.data() + offset); }
    aclsparseComplex64 *Values(int offset) { return reinterpret_cast<aclsparseComplex64 *>(storage.data() + offset); }

    aclsparseStatus_t Call(int valueSlot, int columnSlot)
    {
        currentDeviceBuffers = {ra, rb, rc, ca, cb, va, vb, Values(valueSlot), Ints(columnSlot), workspace};
        return aclsparseCcsrgeam2(h, kRows, 64, &alpha, a, entries, va, ra, ca, &beta, b, entries, vb, rb, cb,
                                  c, Values(valueSlot), rc, Ints(columnSlot), workspace);
    }
};

static void CheckCheckedTilesAliasingAndMutation(CheckedTilesFixture &f)
{
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    const unsigned numericAtStart = fallbackLaunches;
    Expect("checked_adjacent_outputs_four_byte_value_subview", f.Call(1, 1 + 2 * f.total), ok);
    Check(observedLimit == static_cast<uint32_t>(f.total), "precise capacity between value and column views");
    Expect("checked_last_value_crosses_column_by_four_bytes", f.Call(1, 2 * f.total), bad);
    Check(observedLimit == static_cast<uint32_t>(f.total - 1), "partial complex element rounds down");
    Expect("checked_adjacent_reversed_outputs", f.Call(1 + f.total, 1), ok);
    Expect("checked_last_column_overlaps_value", f.Call(f.total, 1), bad);
    f.rc[23] += 1;
    Expect("checked_mutated_inner_prefix", f.Call(1, 1 + 2 * f.total), bad);
    f.rc[23] -= 1;
    const int changed = f.width * (CheckedTilesFixture::kRows / 2) + 1;
    f.ca[changed] = f.ca[changed - 1];
    Expect("checked_mutated_column_at_same_address", f.Call(1, 1 + 2 * f.total), bad);
    f.ca[changed] = 2 * (changed % f.width);
    Expect("checked_restored_inputs_same_addresses", f.Call(1, 1 + 2 * f.total), ok);
    Check(fallbackLaunches == numericAtStart + (f.width == 2 ? 3 : 0),
          "only proven two-entry inputs launch the separate numeric kernel");
}

static void CheckCheckedTilesOverlapRetry(CheckedTilesFixture &f)
{
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    const int changed = f.width * (CheckedTilesFixture::kRows / 2) + 1;
    requestGeneralCheck = true;
    const unsigned beforeRetry = fallbackLaunches;
    Expect("overlap_retry_valid_numeric", f.Call(1, 1 + 2 * f.total), ok);
    Expect("overlap_retry_checks_actual_output_alias_limit", f.Call(1, 2 * f.total), bad);
    ++f.rc[CheckedTilesFixture::kRows - 1];
    Expect("overlap_retry_rechecks_late_output_offset", f.Call(1, 1 + 2 * f.total), bad);
    --f.rc[CheckedTilesFixture::kRows - 1];
    f.ca[changed] = f.ca[changed - 1];
    Expect("overlap_retry_rechecks_same_address_duplicate", f.Call(1, 1 + 2 * f.total), bad);
    f.ca[changed] = 2 * (changed % f.width);
    Expect("overlap_retry_same_address_repaired", f.Call(1, 1 + 2 * f.total), ok);
    Check(fallbackLaunches == beforeRetry + 2, "only accepted retries dispatch the ordinary numeric kernel");
    requestGeneralCheck = false;
}

static void CheckCheckedTilesStagedAndGrants(CheckedTilesFixture &f)
{
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    if (f.width == 32) {
        const int aligned = int((32 - (reinterpret_cast<uintptr_t>(f.storage.data()) & 31)) & 31) / 4;
        const auto beforeStage = stagedLaunches;
        platform_ascendc::testUbBytes = kCcsrgeam2StageMinUbBytes - 1;
        Expect("insufficient_UB_uses_existing_checked_path", f.Call(aligned, aligned + 2 * f.total), ok);
        platform_ascendc::testUbBytes = kCcsrgeam2StageMinUbBytes;
        Expect("unaligned_output_uses_existing_checked_path", f.Call(aligned + 1, aligned + 1 + 2 * f.total), ok);
        Check(stagedLaunches == beforeStage, "no speculative DMA under short UB or unaligned output");
        Expect("sufficient_UB_selects_staged_overlap", f.Call(aligned, aligned + 2 * f.total), ok);
        Check(stagedLaunches == beforeStage + 1, "stage only eligible zero-base warp rows");
        platform_ascendc::testUbBytes = 0;
    }
    const unsigned successfulGrants = fusedLaunches, previousFallback = fallbackLaunches;
    grantedCores = 1;
    Expect("checked_insufficient_stream_grant_ordinary_numeric", f.Call(1, 1 + 2 * f.total), ok);
    grantedCores = 0;
    Expect("checked_stream_limit_unavailable_ordinary_numeric", f.Call(1, 1 + 2 * f.total), ok);
    Check(fusedLaunches == successfulGrants && fallbackLaunches == previousFallback + 2,
          "underprovisioned streams avoid barrier");
}

static void CheckedTilesContract(aclsparseHandle_t h, aclsparseMatDescr_t a, aclsparseMatDescr_t b,
                                 aclsparseMatDescr_t c, int width)
{
    const auto previousDeviceBuffers = currentDeviceBuffers;
    CheckedTilesFixture f(h, a, b, c, width);
    platform_ascendc::testVectorCores = 8;
    grantedCores = 8;
    CheckCheckedTilesAliasingAndMutation(f);
    CheckCheckedTilesOverlapRetry(f);
    CheckCheckedTilesStagedAndGrants(f);
    platform_ascendc::testVectorCores = 0;
    currentDeviceBuffers = previousDeviceBuffers;
}

static uint32_t checkedSingleLaunches = 0;
extern "C" void ccsrgeam2_checked_single_kernel_do(GM_ADDR rows, GM_ADDR empty, GM_ADDR cols, GM_ADDR,
    GM_ADDR outRows, GM_ADDR, GM_ADDR, GM_ADDR workspace, const Ccsrgeam2SingleTilingData &t,
    uint32_t blocks, void *stream)
{
    Check(expectDeviceValidation && blocks > 0 && blocks <= grantedCores, "single uses granted vector cores");
    ++checkedSingleLaunches;
    observedStream = stream;
    auto ints = [](GM_ADDR ptr) { return reinterpret_cast<int32_t *>(ptr); };
    auto *flags = reinterpret_cast<uint32_t *>(workspace);
    constexpr uint32_t warps = 256 / kCsrgeam2WarpSize;
    const auto laneValid = t.nnz >= int64_t(t.m) * kCsrgeam2SingleWarpEntriesPerRow ?
                           Csrgeam2SingleLaneValid<true> : Csrgeam2SingleLaneValid<false>;
    for (uint32_t block = 0; block < blocks; ++block) {
        flags[block] = 0;
        for (uint32_t w = 0; w < warps; ++w) {
            for (uint32_t lane = 0; lane < kCsrgeam2WarpSize; ++lane)
                flags[block] |= !laneValid(ints(rows), ints(empty), ints(cols), ints(outRows), t.m, t.n,
                    t.nnz, t.base, t.emptyBase, t.outBase, block * warps + w, lane, blocks * warps);
        }
    }
}

struct ContractEnv {
    aclsparseHandle_t h = nullptr;
    aclsparseMatDescr_t a = nullptr;
    aclsparseMatDescr_t b = nullptr;
    aclsparseMatDescr_t c = nullptr;
    int ra[4]{};
    int rb[4]{};
    int ca[4]{};
    int cb[4]{};
    int rc[4]{};
    int cc[4]{};
    int total = 0;
    int work[4]{};
    aclsparseComplex64 va[4]{};
    aclsparseComplex64 vb[4]{};
    aclsparseComplex64 vc[4]{};
    aclsparseComplex64 alpha{};
    aclsparseComplex64 beta{};
    int m = 2;
    int n = 3;
    int na = 2;
    int nb = 1;

    aclsparseStatus_t Query(aclsparseHandle_t handle, const void *scalar, aclsparseMatDescr_t descr, size_t *out)
    {
        return aclsparseCcsrgeam2_bufferSizeExt(handle, m, n, static_cast<const aclsparseComplex64 *>(scalar),
            descr, na, nullptr, ra, ca, &beta, b, nb, nullptr, rb, cb, c, nullptr, nullptr, nullptr, out);
    }

    aclsparseStatus_t Nnz(int *outRows, int *outCount, void *buf)
    {
        return aclsparseXcsrgeam2Nnz(h, m, n, a, na, ra, ca, b, nb, rb, cb, c, outRows, outCount, buf);
    }

    aclsparseStatus_t Compute(aclsparseComplex64 *outVals, int *outCols, const aclsparseComplex64 *valA, void *buf)
    {
        return aclsparseCcsrgeam2(h, m, n, &alpha, a, na, valA, ra, ca, &beta, b, nb, vb, rb, cb,
                                  c, outVals, rc, outCols, buf);
    }
};

static void CheckHandleAndDimensionErrors(ContractEnv &e)
{
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    size_t bytes = 123;
    Expect("null_handle", e.Query(nullptr, &e.alpha, e.a, &bytes), ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    aclsparseContext wrong{};
    wrong.signature = 0;
    Expect("wrong_handle_signature", e.Query(&wrong, &e.alpha, e.a, &bytes), bad);
    Expect("null_descriptor", e.Query(e.h, &e.alpha, nullptr, &bytes), bad);
    aclsparseSetMatType(e.a, ACL_SPARSE_MATRIX_TYPE_TRIANGULAR);
    Expect("matrix_type", e.Query(e.h, &e.alpha, e.a, &bytes), ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED);
    aclsparseSetMatType(e.a, ACL_SPARSE_MATRIX_TYPE_GENERAL);
    aclsparseSetMatIndexBase(e.a, static_cast<aclsparseIndexBase_t>(8));
    Expect("bad_base", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    aclsparseSetMatIndexBase(e.a, ACL_SPARSE_INDEX_BASE_ZERO);
    Expect("null_alpha", e.Query(e.h, nullptr, e.a, &bytes), bad);
    Expect("null_size_return", e.Query(e.h, &e.alpha, e.a, nullptr), bad);
    e.m = -1;
    Expect("negative_m", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    e.m = 2;
    e.n = -1;
    Expect("negative_n", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    e.n = 3;
    e.na = -1;
    Expect("negative_nnz", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    e.na = 7;
    Expect("nnz_exceeds_matrix_positions", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    e.n = INT_MAX;
    e.na = INT_MAX;
    aclsparseSetMatIndexBase(e.a, ACL_SPARSE_INDEX_BASE_ONE);
    Expect("i32_input_endpoint", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    aclsparseSetMatIndexBase(e.a, ACL_SPARSE_INDEX_BASE_ZERO);
    aclsparseSetMatIndexBase(e.c, ACL_SPARSE_INDEX_BASE_ONE);
    Expect("i32_output_endpoint", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    aclsparseSetMatIndexBase(e.c, ACL_SPARSE_INDEX_BASE_ZERO);
    Expect("overlap_may_fit_i32", e.Query(e.h, &e.alpha, e.a, &bytes), ok);
    e.n = 3;
    e.na = 2;
    float scalar = 1.0F;
    Expect("legacy_float_zero_rows_query", aclsparseScsrgeam2_bufferSizeExt(e.h, 0, 4, &scalar, e.a, 0,
        nullptr, e.ra, e.ca, &scalar, e.b, e.nb, nullptr, e.rb, e.cb, e.c, nullptr, nullptr, nullptr, &bytes), ok);
    Expect("legacy_float_zero_cols_query", aclsparseScsrgeam2_bufferSizeExt(e.h, 4, 0, &scalar, e.a, e.na,
        nullptr, e.ra, e.ca, &scalar, e.b, 0, nullptr, e.rb, e.cb, e.c, nullptr, nullptr, nullptr, &bytes), ok);
}

static void CheckAlignmentAndDevicePointers(ContractEnv &e)
{
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    size_t bytes = 123;
    deviceScalar = &e.alpha;
    Expect("query_host_mode_device_alpha", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    deviceScalar = &e.beta;
    Expect("query_host_mode_device_beta", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    deviceScalar = nullptr;
    Expect("query_host_size_aliases_input", e.Query(e.h, &bytes, e.a, &bytes), bad);
    alignas(size_t) unsigned char misalignedStorage[64]{};
    auto *misaligned = misalignedStorage + 1;
    Expect("struct_misaligned_rowC", e.Nnz(reinterpret_cast<int *>(misaligned), &e.total, e.work), bad);
    Expect("struct_misaligned_workspace", e.Nnz(e.rc, &e.total, misaligned), bad);
    Expect("compute_misaligned_valueA",
           e.Compute(e.vc, e.cc, reinterpret_cast<aclsparseComplex64 *>(misaligned), e.work), bad);
    Expect("compute_misaligned_valueC",
           e.Compute(reinterpret_cast<aclsparseComplex64 *>(misaligned), e.cc, e.va, e.work), bad);
    Expect("compute_misaligned_columnC", e.Compute(e.vc, reinterpret_cast<int *>(misaligned), e.va, e.work), bad);
    Expect("compute_misaligned_workspace", e.Compute(e.vc, e.cc, e.va, misaligned), bad);
    deviceScalar = &bytes;
    Expect("size_return_on_device", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    deviceScalar = nullptr;
    Expect("valid_query_null_C", e.Query(e.h, &e.alpha, e.a, &bytes), ok);
    Check(bytes == 12, "workspace query size");
    reportedHost = e.ra;
    Expect("query_host_array", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    reportedHost = e.rc;
    Expect("nnz_host_rowC", e.Nnz(e.rc, &e.total, e.work), bad);
    reportedHost = nullptr;
    deviceScalar = e.ca;
    scalarDevice = 1;
    Expect("query_foreign_colA", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    Expect("nnz_foreign_colA", e.Nnz(e.rc, &e.total, e.work), bad);
    Expect("compute_foreign_colA", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    deviceScalar = e.work;
    Expect("nnz_foreign_workspace", e.Nnz(e.rc, &e.total, e.work), bad);
    Expect("compute_foreign_workspace", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    deviceScalar = e.vc;
    Expect("compute_foreign_valC", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    deviceScalar = nullptr;
    scalarDevice = 0;
    reportedAttributeError = e.rb;
    Expect("nnz_unclassified_rowB", e.Nnz(e.rc, &e.total, e.work), bad);
    reportedAttributeError = nullptr;
    unavailableCurrentDevice = true;
    Expect("query_no_current_device", e.Query(e.h, &e.alpha, e.a, &bytes), ACL_SPARSE_STATUS_NOT_INITIALIZED);
    unavailableCurrentDevice = false;
}

static void CheckAliasingAndPointerModes(ContractEnv &e)
{
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    size_t bytes = 123;
    Expect("null_structure_output", e.Nnz(nullptr, &e.total, e.work), bad);
    Expect("null_nnz_return", e.Nnz(e.rc, nullptr, e.work), bad);
    Expect("null_workspace", e.Nnz(e.rc, &e.total, nullptr), bad);
    Expect("partial_structure_alias", e.Nnz(e.ra + 1, &e.total, e.work), bad);
    Expect("nnz_workspace_alias", e.Nnz(e.rc, e.work + 1, e.work), bad);
    Expect("null_input_values", e.Compute(e.vc, e.cc, nullptr, e.work), bad);
    Expect("null_output_values", e.Compute(nullptr, e.cc, e.va, e.work), bad);
    Expect("partial_output_value_alias", e.Compute(e.va + 1, e.cc, e.va, e.work), bad);
    Expect("output_column_row_alias", e.Compute(e.vc, e.rc + 1, e.va, e.work), bad);
    Expect("invalid_mode", aclsparseSetPointerMode(e.h, static_cast<aclsparsePointerMode_t>(7)), bad);
    deviceScalar = &e.alpha;
    Expect("host_mode_device_scalar", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    deviceScalar = &e.total;
    Expect("host_mode_device_nnz", e.Nnz(e.rc, &e.total, e.work), bad);
    Expect("device_mode", aclsparseSetPointerMode(e.h, ACL_SPARSE_POINTER_MODE_DEVICE), ok);
    deviceScalar = nullptr;
    Expect("query_device_mode_host_scalar", e.Query(e.h, &e.alpha, e.a, &bytes), bad);
    currentDeviceBuffers[10] = &e.alpha;
    currentDeviceBuffers[11] = &e.beta;
    Expect("query_device_mode_current_device_scalars", e.Query(e.h, &e.alpha, e.a, &bytes), ok);
    currentDeviceBuffers[10] = currentDeviceBuffers[11] = nullptr;
    Expect("device_mode_host_scalar", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    Expect("device_mode_host_nnz", e.Nnz(e.rc, &e.total, e.work), bad);
    deviceScalar = &e.alpha;
    scalarDevice = 1;
    Expect("wrong_scalar_device", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    deviceScalar = &e.total;
    Expect("wrong_nnz_device", e.Nnz(e.rc, &e.total, e.work), bad);
    Expect("return_host_mode", aclsparseSetPointerMode(e.h, ACL_SPARSE_POINTER_MODE_HOST), ok);
    deviceScalar = nullptr;
    scalarDevice = 0;
}

static void CheckRawValidationAndEmptyCases(ContractEnv &e)
{
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    expectDeviceValidation = true;
    e.ra[0] = 0; e.ra[1] = 2; e.ra[2] = 2;
    e.rb[0] = 0; e.rb[1] = 1; e.rb[2] = 1;
    e.ca[0] = 0; e.ca[1] = 0; e.cb[0] = 2;
    e.rc[0] = 0; e.rc[1] = 3; e.rc[2] = 3;
    Expect("raw_reject_duplicate_column", e.Nnz(e.rc, &e.total, e.work), bad);
    e.ca[0] = 1; e.ca[1] = 0;
    Expect("raw_reject_unsorted_column", e.Nnz(e.rc, &e.total, e.work), bad);
    e.ca[1] = 3;
    Expect("raw_reject_column_out_of_range", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    e.ca[0] = 0; e.ca[1] = 1; e.ra[1] = INT32_MIN;
    Expect("raw_reject_row_lower_before_column_read", e.Nnz(e.rc, &e.total, e.work), bad);
    e.ra[1] = INT32_MAX;
    Expect("raw_reject_row_upper_before_column_read", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    e.ra[1] = 2; e.ra[2] = 1;
    Expect("raw_reject_stale_row_tail", e.Nnz(e.rc, &e.total, e.work), bad);
    e.ra[2] = 2; e.rc[1] = 2;
    Expect("raw_reject_wrong_output_union_row", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    Check(validationLaunches == 7, "seven raw structural validation calls");
    CheckTwoEntryRows();
    CheckedTilesContract(e.h, e.a, e.b, e.c, 32);
    CheckedTilesContract(e.h, e.a, e.b, e.c, 2);
}

static void CheckSingleAndBothEmptyCases(ContractEnv &e)
{
    constexpr auto bad = ACL_SPARSE_STATUS_INVALID_VALUE;
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    e.nb = 0;
    e.rb[0] = e.rb[1] = e.rb[2] = 1;
    aclsparseSetMatIndexBase(e.b, ACL_SPARSE_INDEX_BASE_ONE);
    aclsparseSetMatIndexBase(e.c, ACL_SPARSE_INDEX_BASE_ONE);
    e.rc[0] = 1; e.rc[1] = e.rc[2] = 3;
    e.ca[1] = e.ca[0];
    Expect("one_empty_duplicate", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    e.ca[1] = 1; e.rc[1] = 2;
    Expect("one_empty_stale_output", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    e.rc[1] = 3; e.rb[1] = 0;
    Expect("one_empty_bad_empty_input", e.Nnz(e.rc, &e.total, e.work), bad);
    e.rb[1] = 1; e.ra[1] = INT32_MAX;
    Expect("one_empty_bad_offset", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    grantedCores = platform_ascendc::testVectorCores = 1;
    Expect("checked_one_bad_row", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    e.ra[1] = 2;
    Expect("checked_one_valid", e.Compute(e.vc, e.cc, e.va, e.work), ok);
    e.rc[1] = 2;
    Expect("checked_one_same_address_bad_rowC", e.Compute(e.vc, e.cc, e.va, e.work), bad);
    Check(checkedSingleLaunches == 3, "three fused single calls");
    grantedCores = platform_ascendc::testVectorCores = 0;
    e.na = 0;
    e.ra[0] = e.ra[1] = e.ra[2] = 0;
    e.rc[0] = e.rc[1] = e.rc[2] = 1;
    Expect("both_empty_mixed_bases", e.Compute(nullptr, nullptr, nullptr, e.work), ok);
    e.rc[1] = 0;
    Expect("both_empty_stale_output", e.Compute(nullptr, nullptr, nullptr, e.work), bad);
    e.rc[1] = 1; e.rb[2] = 2;
    Expect("both_empty_bad_tail", e.Nnz(e.rc, &e.total, e.work), bad);
    e.rb[2] = 1;
    expectDeviceValidation = false;
}

int main()
{
    constexpr auto ok = ACL_SPARSE_STATUS_SUCCESS;
    ContractEnv e;
    failNextAllocation = true;
    Expect("injected_default_workspace_allocation", aclsparseCreate(&e.h), ACL_SPARSE_STATUS_ALLOC_FAILED);
    Check(!e.h && !liveAllocation && !allocations && !releases, "failed create did not publish ownership");
    Expect("retry_create", aclsparseCreate(&e.h), ok);
    for (auto out : {&e.a, &e.b, &e.c}) Expect("create_descr", aclsparseCreateMatDescr(out), ok);
    currentDeviceBuffers = {e.ra, e.rb, e.ca, e.cb, e.rc, e.cc, e.va, e.vb, e.vc, e.work};
    CheckHandleAndDimensionErrors(e);
    CheckAlignmentAndDevicePointers(e);
    CheckAliasingAndPointerModes(e);
    CheckRawValidationAndEmptyCases(e);
    CheckSingleAndBothEmptyCases(e);
    Expect("sized_workspace", aclsparseSetWorkspace(e.h, e.work, sizeof(e.work)), ok);
    Expect("undersized_workspace_subview", e.Nnz(e.rc, &e.total, e.work + 2), ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES);
    for (auto descr : {e.c, e.b, e.a}) Expect("destroy_descr", aclsparseDestroyMatDescr(descr), ok);
    Expect("destroy_handle", aclsparseDestroy(e.h), ok);
    Check(allocations == 1 && releases == 1 && !liveAllocation, "balanced allocations");
}
