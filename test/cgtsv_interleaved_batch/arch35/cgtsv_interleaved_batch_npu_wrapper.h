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
 * \file cgtsv_interleaved_batch_npu_wrapper.h
 * \brief aclsparseCgtsvInterleavedBatch 的 NPU wrapper（RAII 管理设备内存与每一步的返回码）。
 */

#ifndef TEST_CGTSV_INTERLEAVED_BATCH_NPU_WRAPPER_H_
#define TEST_CGTSV_INTERLEAVED_BATCH_NPU_WRAPPER_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "descriptor_manager.h"
#include "sparse_test.h"
#include "../cgtsv_interleaved_batch_golden.h"

namespace sparse_test {

// Overflow-safe element count of one interleaved array (m * batchCount complex64 values).
inline size_t CgtsvElementCount(int m, int batchCount)
{
    if (m <= 0 || batchCount <= 0) {
        return 0;
    }
    const int64_t total64 = static_cast<int64_t>(m) * static_cast<int64_t>(batchCount);
    if (total64 > static_cast<int64_t>(std::numeric_limits<size_t>::max() / sizeof(C64))) {
        throw std::overflow_error("cgtsv_interleaved_batch: m * batchCount overflows");
    }
    return static_cast<size_t>(total64);
}

struct CgtsvRun {
    std::vector<C64> x;          // solution read back from the in-place RHS buffer
    std::vector<C64> dl;         // coefficients read back after the solve
    std::vector<C64> d;
    std::vector<C64> du;
    size_t workspaceBytes = 0;
    aclsparseStatus_t queryStatus = ACL_SPARSE_STATUS_SUCCESS;
    aclsparseStatus_t solveStatus = ACL_SPARSE_STATUS_SUCCESS;
};

// Workspace query with device pointers (the implementation ignores them; real ones keep the call honest).
inline aclsparseStatus_t CgtsvQueryWorkspace(aclsparseHandle_t handle, int algo, int m, int batchCount,
                                             const void *dl, const void *d, const void *du, const void *x, size_t &bytes)
{
    return aclsparseCgtsvInterleavedBatch_bufferSizeExt(handle, algo, m, static_cast<const C64 *>(dl),
        static_cast<const C64 *>(d), static_cast<const C64 *>(du), static_cast<const C64 *>(x), batchCount, &bytes);
}

// The solve call only: the caller owns the device buffers and the synchronization.
inline aclsparseStatus_t CgtsvSolveRaw(aclsparseHandle_t handle, int algo, int m, void *dl, void *d, void *du, void *x,
                                       int batchCount, void *workspace)
{
    return aclsparseCgtsvInterleavedBatch(handle, algo, m, static_cast<C64 *>(dl), static_cast<C64 *>(d),
        static_cast<C64 *>(du), static_cast<C64 *>(x), batchCount, workspace);
}

// Upload -> query -> alloc -> solve -> sync -> read back. workspaceBytes = 0 queries the size,
// any other value uses exactly that many bytes (to prove the queried size is sufficient).
inline CgtsvRun CgtsvRunOnNpu(aclsparseHandle_t handle, aclrtStream stream, int algo, const CgtsvBatch &data,
                              size_t workspaceBytes = 0)
{
    const size_t total = CgtsvElementCount(data.m, data.batchCount);
    const size_t bytes = total * sizeof(C64);
    DeviceBuffer dDl = DeviceBuffer::copyFrom(data.dl.data(), bytes);
    DeviceBuffer dD = DeviceBuffer::copyFrom(data.d.data(), bytes);
    DeviceBuffer dDu = DeviceBuffer::copyFrom(data.du.data(), bytes);
    DeviceBuffer dX = DeviceBuffer::copyFrom(data.x.data(), bytes);
    CgtsvRun run;
    run.queryStatus = CgtsvQueryWorkspace(handle, algo, data.m, data.batchCount, dDl.get(), dD.get(), dDu.get(), dX.get(),
                                          run.workspaceBytes);
    if (run.queryStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return run;
    }
    if (workspaceBytes != 0) {
        run.workspaceBytes = workspaceBytes;
    }
    DeviceBuffer dWorkspace = DeviceBuffer::alloc(run.workspaceBytes + 128);
    const uintptr_t aligned = (reinterpret_cast<uintptr_t>(dWorkspace.get()) + 127u) & ~static_cast<uintptr_t>(127u);
    run.solveStatus = CgtsvSolveRaw(handle, algo, data.m, dDl.get(), dD.get(), dDu.get(), dX.get(), data.batchCount,
                                    reinterpret_cast<void *>(aligned));
    if (run.solveStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return run;
    }
    const aclError sync = aclrtSynchronizeStream(stream);
    if (sync != ACL_SUCCESS) {
        throw std::runtime_error("aclrtSynchronizeStream failed: " + std::to_string(sync));
    }
    run.x.assign(total, C64{0.0f, 0.0f});
    run.dl.assign(total, C64{0.0f, 0.0f});
    run.d.assign(total, C64{0.0f, 0.0f});
    run.du.assign(total, C64{0.0f, 0.0f});
    dX.copyToHost(run.x.data(), bytes);
    dDl.copyToHost(run.dl.data(), bytes);
    dD.copyToHost(run.d.data(), bytes);
    dDu.copyToHost(run.du.data(), bytes);
    return run;
}

// Interleaved (real, imag) components of the systems [firstBatch, batchCount), the Verifier input format.
inline std::vector<float> CgtsvComponents(const std::vector<C64> &values, int m, int batchCount, int firstBatch)
{
    std::vector<float> out;
    out.reserve(2ULL * static_cast<size_t>(m) * static_cast<size_t>(batchCount - firstBatch));
    for (int b = firstBatch; b < batchCount; ++b) {
        for (int row = 0; row < m; ++row) {
            const C64 &v = values[At(row, b, batchCount)];
            out.push_back(v.real);
            out.push_back(v.imag);
        }
    }
    return out;
}

inline bool CgtsvSameBits(const std::vector<C64> &a, const std::vector<C64> &b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const bool sameReal = a[i].real == b[i].real || (std::isnan(a[i].real) && std::isnan(b[i].real));
        const bool sameImag = a[i].imag == b[i].imag || (std::isnan(a[i].imag) && std::isnan(b[i].imag));
        if (!(sameReal && sameImag)) {
            return false;
        }
    }
    return true;
}

inline bool CgtsvAnyNonFinite(const std::vector<C64> &values)
{
    for (const C64 &v : values) {
        if (!std::isfinite(v.real) || !std::isfinite(v.imag)) {
            return true;
        }
    }
    return false;
}

}  // namespace sparse_test

#endif  // TEST_CGTSV_INTERLEAVED_BATCH_NPU_WRAPPER_H_
