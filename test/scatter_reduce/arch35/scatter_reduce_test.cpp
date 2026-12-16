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
#include <acl/acl.h>
#include <dlfcn.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cann_ops_sparse.h"

namespace {
thread_local unsigned failOnPeek = 0;
thread_local unsigned observedPeeks = 0;

template <class Status> void Check(Status status, const char* call)
{
    if (static_cast<int>(status) != 0) {
        throw std::runtime_error(std::string(call) + " failed: " + std::to_string(status));
    }
}
#define SCATTER_TEST_CHECK(call) Check((call), #call)

struct DeviceSession {
    aclsparseHandle_t handle = nullptr;
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSelected = false;

    void Initialize()
    {
        SCATTER_TEST_CHECK(aclInit(nullptr));
        initialized = true;
        SCATTER_TEST_CHECK(aclrtSetDevice(0));
        deviceSelected = true;
        SCATTER_TEST_CHECK(aclrtCreateStream(&stream));
        SCATTER_TEST_CHECK(aclsparseCreate(&handle));
        SCATTER_TEST_CHECK(aclsparseSetStream(handle, stream));
    }

    ~DeviceSession()
    {
        if (handle != nullptr) {
            (void)aclsparseDestroy(handle);
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
        if (deviceSelected) {
            (void)aclrtResetDevice(0);
        }
        if (initialized) {
            (void)aclFinalize();
        }
    }
};

struct DeviceFree {
    void operator()(void* ptr) const
    {
        (void)aclrtFree(ptr);
    }
};

template <class T> class DeviceVector {
public:
    DeviceVector(const std::vector<T>& values, aclDataType dtype)
        : size_(static_cast<int64_t>(values.size())), dtype_(dtype)
    {
        void* ptr = nullptr;
        SCATTER_TEST_CHECK(aclrtMalloc(&ptr, Bytes(), ACL_MEM_MALLOC_NORMAL_ONLY));
        data_.reset(ptr);
        SCATTER_TEST_CHECK(aclrtMemcpy(ptr, Bytes(), values.data(), Bytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    }

    aclsparseScatterReduceTensor Describe() const
    {
        return {data_.get(), &size_, &stride_, 1, dtype_, 0, Bytes()};
    }

    std::vector<T> Read() const
    {
        std::vector<T> output(static_cast<size_t>(size_));
        SCATTER_TEST_CHECK(aclrtMemcpy(output.data(), Bytes(), data_.get(), Bytes(), ACL_MEMCPY_DEVICE_TO_HOST));
        return output;
    }

private:
    size_t Bytes() const
    {
        return static_cast<size_t>(size_) * sizeof(T);
    }

    const int64_t size_;
    const int64_t stride_ = 1;
    const aclDataType dtype_;
    std::unique_ptr<void, DeviceFree> data_;
};

template <class T>
void CheckIntegerMean(const DeviceSession& session, aclDataType dtype, const std::vector<T>& values, T expected,
                      bool includeSelf = false)
{
    DeviceVector<T> self({T{1}}, dtype);
    DeviceVector<int64_t> index(std::vector<int64_t>(values.size(), 0), ACL_INT64);
    DeviceVector<T> src(values, dtype);
    DeviceVector<T> output({T{0}}, dtype);
    const auto inputView = self.Describe();
    const auto indexView = index.Describe();
    const auto srcView = src.Describe();
    const auto outputView = output.Describe();
    SCATTER_TEST_CHECK(aclSparseScatterReduce_mean(
        session.handle, &inputView, 0, &indexView, &srcView, includeSelf, &outputView));
    SCATTER_TEST_CHECK(aclrtSynchronizeStream(session.stream));
    const auto actual = output.Read().front();
    if (actual != expected) {
        throw std::runtime_error("integer mean expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

void CheckIntegerBoundaries(const DeviceSession& session)
{
    std::vector<uint8_t> bytes(256, 0);
    bytes[0] = 1;
    CheckIntegerMean<uint8_t>(session, ACL_UINT8, bytes, 1);
    bytes.pop_back();
    CheckIntegerMean<uint8_t>(session, ACL_UINT8, bytes, 2, true);
    std::vector<int8_t> signedBytes(128, 0);
    signedBytes[0] = 1;
    CheckIntegerMean<int8_t>(session, ACL_INT8, signedBytes, -1);
    CheckIntegerMean<int32_t>(session, ACL_INT32, {2000000000, 2000000000}, -147483648);
    std::cout << "integer mean matches PyTorch overflow and floor-division semantics\n";
}

void CheckAtomicLaunchFailure(const DeviceSession& session)
{
    constexpr int64_t outputs = 128;
    constexpr int64_t updates = 4096;
    const std::vector<float> initial(outputs, -99.0F);
    std::vector<int64_t> indices(updates);
    for (int64_t i = 0; i < updates; ++i) {
        indices[i] = i % outputs;
    }
    DeviceVector<float> self(initial, ACL_FLOAT);
    DeviceVector<int64_t> index(indices, ACL_INT64);
    DeviceVector<float> src(std::vector<float>(updates, 2.0F), ACL_FLOAT);
    DeviceVector<float> output(initial, ACL_FLOAT);
    const auto inputView = self.Describe();
    const auto indexView = index.Describe();
    const auto srcView = src.Describe();
    const auto outputView = output.Describe();
    size_t workspaceBytes = 0;
    SCATTER_TEST_CHECK(aclSparseScatterReduceGetWorkspaceSize(
        session.handle, &inputView, 0, &indexView, &srcView, false, true, &outputView, &workspaceBytes));
    if (workspaceBytes == 0) {
        throw std::runtime_error("expected two-stage atomic mean");
    }

    // The first stage is submitted successfully, but the runtime's status is
    // forced to fail. The output stage must not be submitted afterward.
    failOnPeek = 1;
    observedPeeks = 0;
    const auto status = aclSparseScatterReduce_mean(
        session.handle, &inputView, 0, &indexView, &srcView, false, &outputView);
    failOnPeek = 0;
    SCATTER_TEST_CHECK(aclrtSynchronizeStream(session.stream));
    if (status != ACL_SPARSE_STATUS_EXECUTION_FAILED || observedPeeks != 1 || output.Read() != initial) {
        throw std::runtime_error("atomic mean did not stop on a first-stage launch error");
    }

    SCATTER_TEST_CHECK(aclSparseScatterReduce_mean(
        session.handle, &inputView, 0, &indexView, &srcView, false, &outputView));
    SCATTER_TEST_CHECK(aclrtSynchronizeStream(session.stream));
    if (output.Read() != std::vector<float>(outputs, 2.0F)) {
        throw std::runtime_error("atomic mean retry returned incorrect output");
    }
    std::cout << "atomic launch error propagated, second stage skipped, and retry passed\n";
}
}  // namespace

extern "C" aclError aclrtPeekAtLastError(aclrtLastErrLevel level)
{
    if (failOnPeek != 0 && ++observedPeeks == failOnPeek) {
        return ACL_ERROR_INVALID_PARAM;
    }
    using Peek = aclError (*)(aclrtLastErrLevel);
    static const auto realPeek = reinterpret_cast<Peek>(dlsym(RTLD_NEXT, "aclrtPeekAtLastError"));
    return realPeek == nullptr ? ACL_ERROR_INVALID_PARAM : realPeek(level);
}

int main()
{
    try {
        DeviceSession session;
        session.Initialize();
        CheckIntegerBoundaries(session);
        CheckAtomicLaunchFailure(session);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ScatterReduce native regression failed: " << error.what() << '\n';
        return 1;
    }
}
