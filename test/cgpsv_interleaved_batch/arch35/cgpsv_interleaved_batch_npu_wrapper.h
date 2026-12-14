/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_CGPSV_INTERLEAVED_BATCH_NPU_WRAPPER_H_
#define TEST_CGPSV_INTERLEAVED_BATCH_NPU_WRAPPER_H_

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "descriptor_manager.h"
#include "sparse_test.h"

#include "../cgpsv_interleaved_batch_golden.h"

namespace sparse_test {

constexpr size_t kCgpsvGuardBytes = 128;
constexpr unsigned char kCgpsvGuardValue = 0xA5;

// Device buffer with guard bytes on both sides; the payload starts 128-byte aligned.
class CgpsvGuardedBuffer {
public:
    CgpsvGuardedBuffer() = default;

    explicit CgpsvGuardedBuffer(size_t bytes, size_t guardBytes = kCgpsvGuardBytes)
        : backing_(DeviceBuffer::alloc(bytes + 2 * guardBytes)), bytes_(bytes), guardBytes_(guardBytes)
    {
        std::vector<unsigned char> initial(backing_.size(), kCgpsvGuardValue);
        CopyDeviceFromHost(backing_.raw(), initial.data(), initial.size());
    }

    void* data() const { return static_cast<unsigned char*>(backing_.raw()) + guardBytes_; }
    size_t size() const { return bytes_; }

    void Upload(const std::vector<Complex64>& values)
    {
        if (values.size() * sizeof(Complex64) != bytes_) {
            throw std::invalid_argument("buffer upload size");
        }
        if (bytes_ != 0) {
            CopyDeviceFromHost(data(), values.data(), bytes_);
        }
    }

    std::vector<Complex64> Download() const
    {
        std::vector<Complex64> values(bytes_ / sizeof(Complex64));
        if (bytes_ != 0) {
            CopyHostFromDevice(values.data(), data(), bytes_);
        }
        return values;
    }

    bool GuardsIntact() const
    {
        std::vector<unsigned char> before(guardBytes_), after(guardBytes_);
        CopyHostFromDevice(before.data(), backing_.raw(), guardBytes_);
        CopyHostFromDevice(after.data(), static_cast<unsigned char*>(data()) + bytes_, guardBytes_);
        const auto isGuard = [](unsigned char v) { return v == kCgpsvGuardValue; };
        return std::all_of(before.begin(), before.end(), isGuard) && std::all_of(after.begin(), after.end(), isGuard);
    }

private:
    static void CopyDeviceFromHost(void* dst, const void* src, size_t bytes)
    {
        Check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    static void CopyHostFromDevice(void* dst, const void* src, size_t bytes)
    {
        Check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    }

    static void Check(aclError status)
    {
        if (status != ACL_SUCCESS) {
            throw std::runtime_error("ACL buffer copy failed: " + std::to_string(status));
        }
    }

    DeviceBuffer backing_;
    size_t bytes_ = 0;
    size_t guardBytes_ = kCgpsvGuardBytes;
};

// One complex64 pentadiagonal batch on the device. The five coefficient arrays
// and the RHS live in guarded buffers; the solution is read back from the RHS buffer.
class CgpsvDeviceCase {
public:
    CgpsvDeviceCase(aclsparseHandle_t handle, aclrtStream stream, const PentadiagMatrixC& a,
                    const std::vector<Complex64>& rhs)
        : handle_(handle), stream_(stream), matrix_(a), rhs_(rhs),
          ds_(Bytes(a.ds)), dl_(Bytes(a.dl)), d_(Bytes(a.d)), du_(Bytes(a.du)), dw_(Bytes(a.dw)), x_(Bytes(rhs))
    {
        ds_.Upload(a.ds);
        dl_.Upload(a.dl);
        d_.Upload(a.d);
        du_.Upload(a.du);
        dw_.Upload(a.dw);
        x_.Upload(rhs);
    }

    aclsparseStatus_t Query(int algo = 0)
    {
        return aclsparseCgpsvInterleavedBatch_bufferSizeExt(
            handle_, algo, matrix_.m,
            static_cast<const aclsparseComplex64*>(ds_.data()), static_cast<const aclsparseComplex64*>(dl_.data()),
            static_cast<const aclsparseComplex64*>(d_.data()), static_cast<const aclsparseComplex64*>(du_.data()),
            static_cast<const aclsparseComplex64*>(dw_.data()), static_cast<const aclsparseComplex64*>(x_.data()),
            matrix_.batchCount, &workspaceBytes);
    }

    // The allocated bytes are filled with quiet NaNs: a band position that the kernel reads
    // without having written it turns into NaN in the solution instead of passing unnoticed.
    void AllocWorkspace(size_t bytes, size_t guardBytes = kCgpsvGuardBytes)
    {
        workspace_ = CgpsvGuardedBuffer(bytes, guardBytes);
        if (bytes == 0) { return; }
        std::vector<unsigned char> pattern(bytes, 0xFF);
        for (size_t i = 3; i < pattern.size(); i += 4) { pattern[i] = 0x7F; }
        const aclError status = aclrtMemcpy(workspace_.data(), bytes, pattern.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (status != ACL_SUCCESS) {
            throw std::runtime_error("workspace fill failed: " + std::to_string(status));
        }
    }

    aclsparseStatus_t Solve(int algo = 0)
    {
        return Solve(algo, workspaceBytes != 0 ? workspace_.data() : nullptr);
    }

    aclsparseStatus_t Solve(int algo, void* pBuffer)
    {
        xDeviceAddress_ = x_.data();
        return aclsparseCgpsvInterleavedBatch(
            handle_, algo, matrix_.m,
            static_cast<aclsparseComplex64*>(ds_.data()), static_cast<aclsparseComplex64*>(dl_.data()),
            static_cast<aclsparseComplex64*>(d_.data()), static_cast<aclsparseComplex64*>(du_.data()),
            static_cast<aclsparseComplex64*>(dw_.data()), static_cast<aclsparseComplex64*>(x_.data()),
            matrix_.batchCount, pBuffer);
    }

    aclError Sync() { return aclrtSynchronizeStream(stream_); }
    void ResetRhs() { x_.Upload(rhs_); }
    std::vector<Complex64> Solution() const { return x_.Download(); }
    const void* xDeviceAddress() const { return xDeviceAddress_; }
    void* workspaceData() const { return workspace_.data(); }
    size_t workspaceBytes = 0;

    bool CoefficientsUnchanged() const
    {
        return SameBytes(ds_.Download(), matrix_.ds) && SameBytes(dl_.Download(), matrix_.dl) &&
               SameBytes(d_.Download(), matrix_.d) && SameBytes(du_.Download(), matrix_.du) &&
               SameBytes(dw_.Download(), matrix_.dw);
    }

    bool GuardsIntact() const
    {
        const bool inputsIntact = ds_.GuardsIntact() && dl_.GuardsIntact() && d_.GuardsIntact() &&
                                  du_.GuardsIntact() && dw_.GuardsIntact() && x_.GuardsIntact();
        return workspaceBytes != 0 ? inputsIntact && workspace_.GuardsIntact() : inputsIntact;
    }

private:
    static size_t Bytes(const std::vector<Complex64>& values)
    {
        return values.size() * sizeof(Complex64);
    }

    static bool SameBytes(const std::vector<Complex64>& actual, const std::vector<Complex64>& expected)
    {
        return actual.size() == expected.size() &&
               std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(Complex64)) == 0;
    }

    aclsparseHandle_t handle_ = nullptr;
    aclrtStream stream_ = nullptr;
    const PentadiagMatrixC& matrix_;
    const std::vector<Complex64>& rhs_;
    CgpsvGuardedBuffer ds_, dl_, d_, du_, dw_, x_;
    CgpsvGuardedBuffer workspace_;
    const void* xDeviceAddress_ = nullptr;
};

struct CgpsvRun {
    aclsparseStatus_t status = ACL_SPARSE_STATUS_SUCCESS;
    aclError syncStatus = ACL_SUCCESS;
    size_t workspaceBytes = 0;
    const void* xDeviceAddress = nullptr;
    std::vector<Complex64> x;
    bool coefficientsUnchanged = false;
    bool guardsIntact = false;
};

// Upload -> workspace query -> solve -> stream sync -> read back from the RHS buffer.
inline CgpsvRun RunCgpsvInterleavedBatch(aclsparseHandle_t handle, aclrtStream stream, int algo,
                                         const PentadiagMatrixC& a, const std::vector<Complex64>& rhs)
{
    CgpsvDeviceCase device(handle, stream, a, rhs);
    CgpsvRun run;
    run.status = device.Query(algo);
    if (run.status != ACL_SPARSE_STATUS_SUCCESS) { return run; }
    run.workspaceBytes = device.workspaceBytes;
    device.AllocWorkspace(run.workspaceBytes);
    run.status = device.Solve(algo);
    if (run.status != ACL_SPARSE_STATUS_SUCCESS) { return run; }
    run.syncStatus = device.Sync();
    run.xDeviceAddress = device.xDeviceAddress();
    run.x = device.Solution();
    run.coefficientsUnchanged = device.CoefficientsUnchanged();
    run.guardsIntact = device.GuardsIntact();
    return run;
}

}  // namespace sparse_test

#endif
