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
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "test_common.h"

#include "../../scatter_reduce/scatter_reduce_test_view.h"

namespace {
using scatter_reduce_test::TestTensorView;
using scatter_reduce_test::MAX_TENSOR_RANK;
using scatter_reduce_test::InitTensorView;

class ScatterReduceArch35Test : public ::testing::Test {
protected:
    static void SetUpTestSuite() { env_ = new sparse_test::AclEnvScope(0); }

    static void TearDownTestSuite()
    {
        delete env_;
        env_ = nullptr;
    }

    static aclrtStream Stream() { return env_->stream(); }

    static sparse_test::AclEnvScope* env_;
};

sparse_test::AclEnvScope* ScatterReduceArch35Test::env_ = nullptr;

template <typename T>
void* UploadVec(const std::vector<T>& host)
{
    void* ptr = nullptr;
    size_t bytes = host.empty() ? 4U : host.size() * sizeof(T);
    EXPECT_EQ(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    if (!host.empty()) {
        EXPECT_EQ(aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    }
    return ptr;
}

template <typename T>
std::vector<T> DownloadVec(void* dev, size_t n)
{
    std::vector<T> out(n);
    if (n > 0) {
        EXPECT_EQ(aclrtMemcpy(out.data(), n * sizeof(T), dev, n * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    }
    return out;
}

struct DevMemGuard {
    void* ptr = nullptr;
    template <typename T>
    explicit DevMemGuard(const std::vector<T>& host) : ptr(UploadVec(host))
    {}
    ~DevMemGuard()
    {
        if (ptr != nullptr) {
            (void)aclrtFree(ptr);
        }
    }
    DevMemGuard(const DevMemGuard&) = delete;
    DevMemGuard& operator=(const DevMemGuard&) = delete;
};

struct HandleGuard {
    aclsparseHandle_t h = nullptr;
    explicit HandleGuard(aclrtStream s)
    {
        EXPECT_EQ(aclsparseCreate(&h), ACL_SPARSE_STATUS_SUCCESS);
        EXPECT_EQ(aclsparseSetStream(h, s), ACL_SPARSE_STATUS_SUCCESS);
    }
    ~HandleGuard()
    {
        if (h != nullptr) {
            (void)aclsparseDestroy(h);
        }
    }
    HandleGuard(const HandleGuard&) = delete;
    HandleGuard& operator=(const HandleGuard&) = delete;
};

struct Tensor1D {
    TestTensorView d;
    Tensor1D(int64_t len, int64_t stride, aclDataType dt, void* ptr)
    {
        int64_t sh[1] = {len};
        int64_t st[1] = {stride};
        EXPECT_EQ(InitTensorView(&d, 1, sh, st, dt, 0, ptr), ACL_SPARSE_STATUS_SUCCESS);
    }
};

template <typename T, typename IdxT>
void RunTiedBackwardAnchor(aclrtStream stream, aclDataType valDt, aclDataType idxDt, bool isMax, double tol)
{
    HandleGuard hg(stream);
    DevMemGuard dSelf(std::vector<T>{static_cast<T>(2.0)});
    DevMemGuard dSrc(std::vector<T>{static_cast<T>(2.0), static_cast<T>(2.0)});
    DevMemGuard dIdx(std::vector<IdxT>{0, 0});
    DevMemGuard dOut(std::vector<T>{static_cast<T>(0.0)});
    DevMemGuard dGOut(std::vector<T>{static_cast<T>(1.0)});
    DevMemGuard dGSelf(std::vector<T>{static_cast<T>(-1.0)});
    DevMemGuard dGSrc(std::vector<T>{static_cast<T>(0.0), static_cast<T>(0.0)});

    Tensor1D selfD(1, 1, valDt, dSelf.ptr);
    Tensor1D srcD(2, 1, valDt, dSrc.ptr);
    Tensor1D idxD(2, 1, idxDt, dIdx.ptr);
    Tensor1D outD(1, 1, valDt, dOut.ptr);
    Tensor1D gOutD(1, 1, valDt, dGOut.ptr);
    Tensor1D gSelfD(1, 1, valDt, dGSelf.ptr);
    Tensor1D gSrcD(2, 1, valDt, dGSrc.ptr);

    size_t fwdWs = 123U;
    ASSERT_EQ(aclSparseScatterReduce_getWorkspaceSize(hg.h, selfD.d, 0, idxD.d, srcD.d, false, outD.d, &fwdWs),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(fwdWs, 0U);
    auto fwdFn = isMax ? aclSparseScatterReduce_amax : aclSparseScatterReduce_amin;
    auto bwdFn = isMax ? aclSparseScatterReduceBackward_amax : aclSparseScatterReduceBackward_amin;
    ASSERT_EQ(fwdFn(hg.h, selfD.d, 0, idxD.d, srcD.d, false, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(bwdFn(hg.h, gOutD.d, selfD.d, 0, idxD.d, srcD.d, outD.d, false, gSelfD.d, gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    auto outV = DownloadVec<T>(dOut.ptr, 1);
    auto gsV = DownloadVec<T>(dGSelf.ptr, 1);
    auto gxV = DownloadVec<T>(dGSrc.ptr, 2);
    EXPECT_NEAR(static_cast<double>(outV[0]), 2.0, tol);
    EXPECT_NEAR(static_cast<double>(gsV[0]), 0.0, tol);
    EXPECT_NEAR(static_cast<double>(gxV[0]), 1.0 / 3.0, tol);
    EXPECT_NEAR(static_cast<double>(gxV[1]), 1.0 / 3.0, tol);
}

TEST_F(ScatterReduceArch35Test, LightweightViewRanksAndStorageBounds)
{
    HandleGuard handle(Stream());
    float value = 1.0f;
    int64_t index = 0;
    for (int rank : {0, 8, 9, 16}) {
        int64_t shape[MAX_TENSOR_RANK];
        int64_t strides[MAX_TENSOR_RANK];
        std::fill_n(shape, MAX_TENSOR_RANK, 1);
        std::fill_n(strides, MAX_TENSOR_RANK, 2);
        TestTensorView data;
        TestTensorView indices;
        ASSERT_EQ(InitTensorView(&data, rank, shape, strides, ACL_FLOAT, 0, &value),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(InitTensorView(&indices, rank, shape, strides, ACL_INT64, 0, &index),
                  ACL_SPARSE_STATUS_SUCCESS);
        size_t workspace = 0;
        EXPECT_EQ(aclSparseScatterReduce_getWorkspaceSize(handle.h, data, 0, indices, data, true, data, &workspace),
                  ACL_SPARSE_STATUS_SUCCESS);
        data.view.storage_bytes = sizeof(value) - 1;
        EXPECT_EQ(aclSparseScatterReduce_getWorkspaceSize(handle.h, data, 0, indices, data, true, data, &workspace),
                  ACL_SPARSE_STATUS_INVALID_VALUE);
    }
    constexpr int32_t invalidRank = MAX_TENSOR_RANK + 1;
    int64_t invalidShape[invalidRank];
    int64_t invalidStrides[invalidRank];
    std::fill_n(invalidShape, invalidRank, 1);
    std::fill_n(invalidStrides, invalidRank, 1);
    aclsparseScatterReduceTensor invalidData{
        &value, invalidShape, invalidStrides, invalidRank, ACL_FLOAT, 0, sizeof(value)};
    aclsparseScatterReduceTensor invalidIndices{
        &index, invalidShape, invalidStrides, invalidRank, ACL_INT64, 0, sizeof(index)};
    size_t workspace = 0;
    EXPECT_EQ(aclSparseScatterReduce_getWorkspaceSize(
                  handle.h, &invalidData, 0, &invalidIndices, &invalidData, true, &invalidData, &workspace),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(ScatterReduceArch35Test, EmptyViewDoesNotRequireStorage)
{
    HandleGuard handle(Stream());
    int64_t shape[] = {0, 3};
    int64_t strides[] = {1, INT64_MAX};
    aclsparseScatterReduceTensor data{nullptr, shape, strides, 2, ACL_FLOAT, 0, 0};
    auto indices = data;
    indices.dtype = ACL_INT64;
    size_t workspace = 1;
    EXPECT_EQ(aclSparseScatterReduce_getWorkspaceSize(handle.h, &data, 0, &indices, &data, true, &data, &workspace),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(workspace, 0U);
}

TEST_F(ScatterReduceArch35Test, TiedBackwardAnchorFp32)
{
    RunTiedBackwardAnchor<float, int64_t>(Stream(), ACL_FLOAT, ACL_INT64, true, 1e-6);
}

TEST_F(ScatterReduceArch35Test, TiedBackwardAnchorFp64)
{
    RunTiedBackwardAnchor<double, int32_t>(Stream(), ACL_DOUBLE, ACL_INT32, false, 1e-14);
}

TEST_F(ScatterReduceArch35Test, SpecialValuesAndStridedSentinelProtection)
{
    HandleGuard hg(Stream());
    // Strided view: logical shape [4], stride [2], odd slots carry sentinel 19.0f
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    DevMemGuard dSelf(std::vector<float>{-0.0f, 19.0f, 5.0f, 19.0f, 1.0f, 19.0f, 7.0f, 19.0f});
    DevMemGuard dOut(std::vector<float>(8, 19.0f));
    DevMemGuard dSrc(std::vector<float>{+0.0f, qnan, pinf, ninf});
    DevMemGuard dIdx(std::vector<int64_t>{0, 1, 2, 2});

    Tensor1D selfD(4, 2, ACL_FLOAT, dSelf.ptr);
    Tensor1D srcD(4, 1, ACL_FLOAT, dSrc.ptr);
    Tensor1D idxD(4, 1, ACL_INT64, dIdx.ptr);
    Tensor1D outD(4, 2, ACL_FLOAT, dOut.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD.d, 0, idxD.d, srcD.d, true, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(Stream()), ACL_SUCCESS);

    auto outV = DownloadVec<float>(dOut.ptr, 8);
    // Slot 0: amax(-0.0, +0.0) == +0.0 (positive sign bit)
    EXPECT_EQ(outV[0], 0.0f);
    EXPECT_FALSE(std::signbit(outV[0]));
    EXPECT_TRUE(std::isnan(outV[2]));
    EXPECT_TRUE(std::isinf(outV[4]) && outV[4] > 0.0f);
    EXPECT_FLOAT_EQ(outV[6], 7.0f);
    for (size_t i = 1; i < 8; i += 2) {
        EXPECT_FLOAT_EQ(outV[i], 19.0f);
    }
}

TEST_F(ScatterReduceArch35Test, EmptyIndexStridedSentinel)
{
    HandleGuard hg(Stream());
    // Empty index with strided self/out (tests CopyND ubMeta path)
    DevMemGuard dSelf(std::vector<float>{1.0f, 19.0f, 2.0f, 19.0f, 3.0f, 19.0f});
    DevMemGuard dOut(std::vector<float>(6, 19.0f));

    Tensor1D selfD(3, 2, ACL_FLOAT, dSelf.ptr);
    Tensor1D idxD(0, 1, ACL_INT64, nullptr);
    Tensor1D srcD(0, 1, ACL_FLOAT, nullptr);
    Tensor1D outD(3, 2, ACL_FLOAT, dOut.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD.d, 0, idxD.d, srcD.d, false, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(Stream()), ACL_SUCCESS);
    auto outEmpty = DownloadVec<float>(dOut.ptr, 6);
    EXPECT_FLOAT_EQ(outEmpty[0], 1.0f);
    EXPECT_FLOAT_EQ(outEmpty[2], 2.0f);
    EXPECT_FLOAT_EQ(outEmpty[4], 3.0f);
    for (size_t i = 1; i < 6; i += 2) {
        EXPECT_FLOAT_EQ(outEmpty[i], 19.0f);
    }
}

TEST_F(ScatterReduceArch35Test, LargeGmAtomicPath)
{
    HandleGuard hg(Stream());
    // Large selfDim > 8192 (exercises zero-workspace GM atomic path)
    constexpr int64_t kLargeN = 10000;
    DevMemGuard dBigSelf(std::vector<int32_t>(kLargeN, 5));
    DevMemGuard dBigSrc(std::vector<int32_t>{10, -3, 42, 7});
    DevMemGuard dBigIdx(std::vector<int64_t>{0, 9999, 0, 5000});
    DevMemGuard dBigOut(std::vector<int32_t>(kLargeN, 0));

    Tensor1D selfD(kLargeN, 1, ACL_INT32, dBigSelf.ptr);
    Tensor1D idxD(4, 1, ACL_INT64, dBigIdx.ptr);
    Tensor1D srcD(4, 1, ACL_INT32, dBigSrc.ptr);
    Tensor1D outD(kLargeN, 1, ACL_INT32, dBigOut.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amin(hg.h, selfD.d, 0, idxD.d, srcD.d, false, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(Stream()), ACL_SUCCESS);
    auto outBig = DownloadVec<int32_t>(dBigOut.ptr, kLargeN);
    EXPECT_EQ(outBig[0], 10);
    EXPECT_EQ(outBig[5000], 7);
    EXPECT_EQ(outBig[9999], -3);
    EXPECT_EQ(outBig[1], 5);
}

TEST_F(ScatterReduceArch35Test, BackwardWorkspaceNullOutputReportsParameter)
{
    HandleGuard handle(Stream());
    DevMemGuard values(std::vector<float>{1.0f});
    DevMemGuard indices(std::vector<int64_t>{0});
    Tensor1D valueView(1, 1, ACL_FLOAT, values.ptr);
    Tensor1D indexView(1, 1, ACL_INT64, indices.ptr);
    (void)aclGetRecentErrMsg();
    EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(handle.h, valueView.d, 0, indexView.d,
                                                             valueView.d, true, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    const char* message = aclGetRecentErrMsg();
    ASSERT_NE(message, nullptr);
    EXPECT_NE(std::string(message).find("aclSparseScatterReduceBackward_getWorkspaceSize"), std::string::npos);
    EXPECT_NE(std::string(message).find("workspaceSize"), std::string::npos);
    EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(nullptr, valueView.d, 0, indexView.d,
                                                             valueView.d, true, nullptr),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(ScatterReduceArch35Test, MultiStreamAndInvalidArgs)
{
    EXPECT_EQ(aclSparseScatterReduce_amax(nullptr, nullptr, 0, nullptr, nullptr, true, nullptr),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(aclSparseScatterReduce_amin(nullptr, nullptr, 0, nullptr, nullptr, false, nullptr),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);

    int64_t l2Bytes = 0;
    ASSERT_EQ(aclrtGetDeviceInfo(0, ACL_DEV_ATTR_L2_CACHE_SIZE, &l2Bytes), ACL_SUCCESS);
    EXPECT_GT(l2Bytes, 0);

    aclrtStream s1 = nullptr;
    aclrtStream s2 = nullptr;
    ASSERT_EQ(aclrtCreateStream(&s1), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateStream(&s2), ACL_SUCCESS);
    {
        HandleGuard h1(s1);
        HandleGuard h2(s2);
        DevMemGuard dS1(std::vector<float>{1.0f, 2.0f});
        DevMemGuard dX1(std::vector<float>{5.0f, 3.0f, 9.0f});
        DevMemGuard dI1(std::vector<int64_t>{0, 1, 0});
        DevMemGuard dO1(std::vector<float>{0.0f, 0.0f});
        DevMemGuard dO2(std::vector<float>{0.0f, 0.0f});

        Tensor1D sd(2, 1, ACL_FLOAT, dS1.ptr);
        Tensor1D xd(3, 1, ACL_FLOAT, dX1.ptr);
        Tensor1D id(3, 1, ACL_INT64, dI1.ptr);
        Tensor1D od1(2, 1, ACL_FLOAT, dO1.ptr);
        Tensor1D od2(2, 1, ACL_FLOAT, dO2.ptr);

        EXPECT_EQ(aclSparseScatterReduce_amax(h1.h, sd.d, 3, id.d, xd.d, true, od1.d), ACL_SPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(aclSparseScatterReduce_amax(h1.h, sd.d, 0, id.d, xd.d, true, od1.d), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclSparseScatterReduce_amin(h2.h, sd.d, 0, id.d, xd.d, true, od2.d), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(s1), ACL_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(s2), ACL_SUCCESS);

        auto r1 = DownloadVec<float>(dO1.ptr, 2);
        auto r2 = DownloadVec<float>(dO2.ptr, 2);
        EXPECT_FLOAT_EQ(r1[0], 9.0f);
        EXPECT_FLOAT_EQ(r1[1], 3.0f);
        EXPECT_FLOAT_EQ(r2[0], 1.0f);
        EXPECT_FLOAT_EQ(r2[1], 2.0f);
    }
    aclrtDestroyStream(s1);
    aclrtDestroyStream(s2);
}

struct BwdNegFixture {
    DevMemGuard dSelf;
    DevMemGuard dSrc;
    DevMemGuard dIdx;
    DevMemGuard dOut;
    DevMemGuard dGOut;
    DevMemGuard dGSelf;
    DevMemGuard dGSrc;
    Tensor1D selfD;
    Tensor1D srcD;
    Tensor1D idxD;
    Tensor1D outD;
    Tensor1D gOutD;
    Tensor1D gSelfD;
    Tensor1D gSrcD;

    BwdNegFixture()
        : dSelf(std::vector<float>{2.0f}),
          dSrc(std::vector<float>{3.0f}),
          dIdx(std::vector<int64_t>{0}),
          dOut(std::vector<float>{3.0f}),
          dGOut(std::vector<float>{1.0f}),
          dGSelf(std::vector<float>{0.0f}),
          dGSrc(std::vector<float>{0.0f}),
          selfD(1, 1, ACL_FLOAT, dSelf.ptr),
          srcD(1, 1, ACL_FLOAT, dSrc.ptr),
          idxD(1, 1, ACL_INT64, dIdx.ptr),
          outD(1, 1, ACL_FLOAT, dOut.ptr),
          gOutD(1, 1, ACL_FLOAT, dGOut.ptr),
          gSelfD(1, 1, ACL_FLOAT, dGSelf.ptr),
          gSrcD(1, 1, ACL_FLOAT, dGSrc.ptr)
    {}
};

void CheckBwdDtypeNegatives(aclsparseHandle_t h, const BwdNegFixture& f)
{
    Tensor1D gOutI32(1, 1, ACL_INT32, f.dGOut.ptr);
    Tensor1D srcI32(1, 1, ACL_INT32, f.dSrc.ptr);
    Tensor1D outF16(1, 1, ACL_FLOAT16, f.dOut.ptr);
    Tensor1D selfI32(1, 1, ACL_INT32, f.dSelf.ptr);
    Tensor1D idxF32(1, 1, ACL_FLOAT, f.dIdx.ptr);
    Tensor1D gSelfF16(1, 1, ACL_FLOAT16, f.dGSelf.ptr);
    Tensor1D gSrcF16(1, 1, ACL_FLOAT16, f.dGSrc.ptr);

    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, gOutI32.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amin(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, srcI32.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, outF16.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  gSelfF16.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, gSrcF16.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, selfI32.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, idxF32.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

void CheckBwdShapeAndDeviceNegatives(aclsparseHandle_t h, const BwdNegFixture& f)
{
    DevMemGuard dTwo(std::vector<float>{1.0f, 2.0f});
    Tensor1D len2Const(2, 1, ACL_FLOAT, dTwo.ptr);
    Tensor1D len2Mut(2, 1, ACL_FLOAT, dTwo.ptr);
    int64_t s1 = 1;
    int64_t st1 = 1;
    TestTensorView dev1GOut;
    ASSERT_EQ(InitTensorView(&dev1GOut, 1, &s1, &st1, ACL_FLOAT, 1, f.dGOut.ptr),
              ACL_SPARSE_STATUS_SUCCESS);

    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, len2Const.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, len2Const.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, len2Const.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  len2Mut.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, len2Mut.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, dev1GOut, f.selfD.d, 0, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, f.gOutD.d, f.selfD.d, 2, f.idxD.d, f.srcD.d, f.outD.d, true,
                                                  f.gSelfD.d, f.gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);

    size_t ws = 0U;
    EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(h, f.selfD.d, 0, f.idxD.d, len2Const.d, true, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(h, dev1GOut, 0, f.idxD.d, f.srcD.d, true, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(ScatterReduceArch35Test, BackwardInvalidArgs)
{
    HandleGuard hg(Stream());
    BwdNegFixture f;
    CheckBwdDtypeNegatives(hg.h, f);
    CheckBwdShapeAndDeviceNegatives(hg.h, f);
}

template <typename T>
void RunUnalignedSubWordGmCase(aclrtStream stream, aclDataType valDt, T sentinel, T initVal, T candHigh, T candLow)
{
    HandleGuard hg(stream);
    // selfDim=10001 > 8192 forces GM atomic path; storageOffset=1 makes outPtr unaligned (mod 4 == 2 or 1).
    constexpr int64_t kN = 10001;
    std::vector<T> hostBuf(static_cast<size_t>(kN + 4), initVal);
    hostBuf[0] = sentinel;
    hostBuf[static_cast<size_t>(kN + 1)] = sentinel;
    hostBuf[static_cast<size_t>(kN + 2)] = sentinel;
    hostBuf[static_cast<size_t>(kN + 3)] = sentinel;
    DevMemGuard dSelf(hostBuf);
    DevMemGuard dOut(hostBuf);
    DevMemGuard dSrc(std::vector<T>{candHigh, candLow, candHigh});
    DevMemGuard dIdx(std::vector<int64_t>{0, kN - 1, 0});

    int64_t sOut = kN;
    int64_t stOne = 1;
    int64_t sSrc = 3;
    TestTensorView selfD;
    TestTensorView outD;
    TestTensorView srcD;
    TestTensorView idxD;
    ASSERT_EQ(InitTensorView(&selfD, 1, &sOut, &stOne, valDt, 0, static_cast<T*>(dSelf.ptr) + 1),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&outD, 1, &sOut, &stOne, valDt, 0, static_cast<T*>(dOut.ptr) + 1), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&srcD, 1, &sSrc, &stOne, valDt, 0, dSrc.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&idxD, 1, &sSrc, &stOne, ACL_INT64, 0, dIdx.ptr),
              ACL_SPARSE_STATUS_SUCCESS);

    size_t ws = 0U;
    ASSERT_EQ(aclSparseScatterReduce_getWorkspaceSize(hg.h, selfD, 0, idxD, srcD, true, outD, &ws),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_GT(ws, 0U);
    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD, 0, idxD, srcD, true, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclSparseScatterReduce_amin(hg.h, outD, 0, idxD, srcD, false, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    auto res = DownloadVec<T>(dOut.ptr, static_cast<size_t>(kN + 4));
    EXPECT_EQ(res[0], sentinel);
    EXPECT_EQ(res[1], candHigh);
    EXPECT_EQ(res[static_cast<size_t>(kN)], candLow);
    EXPECT_EQ(res[static_cast<size_t>(kN + 1)], sentinel);
    EXPECT_EQ(res[static_cast<size_t>(kN + 2)], sentinel);
    EXPECT_EQ(res[static_cast<size_t>(kN + 3)], sentinel);
}

TEST_F(ScatterReduceArch35Test, SubWordUnalignedOffsetGmPath)
{
    RunUnalignedSubWordGmCase<int16_t>(Stream(), ACL_INT16, static_cast<int16_t>(1234), static_cast<int16_t>(5),
                                       static_cast<int16_t>(99), static_cast<int16_t>(-7));
    RunUnalignedSubWordGmCase<int8_t>(Stream(), ACL_INT8, static_cast<int8_t>(77), static_cast<int8_t>(5),
                                      static_cast<int8_t>(99), static_cast<int8_t>(-7));
    // BF16 bit patterns: sentinel=0x4198 (19.0), init=0x40A0 (5.0), high=0x42C6 (99.0), low=0xC0E0 (-7.0)
    RunUnalignedSubWordGmCase<uint16_t>(Stream(), ACL_BF16, static_cast<uint16_t>(0x4198U),
                                        static_cast<uint16_t>(0x40A0U), static_cast<uint16_t>(0x42C6U),
                                        static_cast<uint16_t>(0xC0E0U));
}

void CheckFwdOverflowShape(aclsparseHandle_t h, int64_t hugeNumel, int64_t storageOffset, void* dummyPtr,
                           const aclsparseScatterReduceTensor* idxD, const aclsparseScatterReduceTensor* srcD)
{
    int64_t stOne = 1;
    TestTensorView selfD;
    TestTensorView outD;
    ASSERT_EQ(InitTensorView(&selfD, 1, &hugeNumel, &stOne, ACL_FLOAT16, 0, static_cast<uint16_t*>(dummyPtr) + storageOffset),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&outD, 1, &hugeNumel, &stOne, ACL_FLOAT16, 0, static_cast<uint16_t*>(dummyPtr) + storageOffset),
              ACL_SPARSE_STATUS_SUCCESS);

    size_t ws = 999U;
    EXPECT_EQ(aclSparseScatterReduce_getWorkspaceSize(h, selfD, 0, idxD, srcD, true, outD, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(ws, 0U);
    EXPECT_EQ(aclSparseScatterReduce_amax(h, selfD, 0, idxD, srcD, true, outD), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduce_amin(h, selfD, 0, idxD, srcD, false, outD), ACL_SPARSE_STATUS_INVALID_VALUE);
}

void CheckBwdOverflowShape(aclsparseHandle_t h, int64_t hugeNumel, bool includeSelf, void* dummyPtr,
                           const aclsparseScatterReduceTensor* idxD, const aclsparseScatterReduceTensor* srcD,
                           const aclsparseScatterReduceTensor* gSrcD)
{
    int64_t stOne = 1;
    TestTensorView hugeConstD;
    TestTensorView hugeMutD;
    ASSERT_EQ(InitTensorView(&hugeConstD, 1, &hugeNumel, &stOne, ACL_FLOAT16, 0, dummyPtr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&hugeMutD, 1, &hugeNumel, &stOne, ACL_FLOAT16, 0, dummyPtr),
              ACL_SPARSE_STATUS_SUCCESS);

    size_t ws = 999U;
    EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(h, hugeConstD, 0, idxD, srcD, includeSelf, &ws),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(ws, 0U);
    EXPECT_EQ(aclSparseScatterReduceBackward_amax(h, hugeConstD, hugeConstD, 0, idxD, srcD, hugeConstD, includeSelf,
                                                  hugeMutD, gSrcD, nullptr, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST_F(ScatterReduceArch35Test, StagedWorkspaceOverflowRejected)
{
    HandleGuard hg(Stream());
    DevMemGuard dDummy(std::vector<uint16_t>{0U, 0U});
    DevMemGuard dIdx(std::vector<int64_t>{0});
    Tensor1D idxD(1, 1, ACL_INT64, dIdx.ptr);
    Tensor1D srcD(1, 1, ACL_FLOAT16, dDummy.ptr);
    Tensor1D gSrcD(1, 1, ACL_FLOAT16, dDummy.ptr);

    const int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    // FP16 raw = SIZE_MAX - 1 wraps on 128 B alignment; kMaxI64 - 64 wraps on +128 B tail padding.
    CheckFwdOverflowShape(hg.h, kMaxI64, 0, dDummy.ptr, idxD.d, srcD.d);
    CheckFwdOverflowShape(hg.h, kMaxI64 - 64, 1, dDummy.ptr, idxD.d, srcD.d);

    // Backward count multiplication, 128 B alignment, and count + hit addition overflows.
    CheckBwdOverflowShape(hg.h, kMaxI64, true, dDummy.ptr, idxD.d, srcD.d, gSrcD.d);
    CheckBwdOverflowShape(hg.h, kMaxI64 / 2, true, dDummy.ptr, idxD.d, srcD.d, gSrcD.d);
    CheckBwdOverflowShape(hg.h, (kMaxI64 / 2) - 32, false, dDummy.ptr, idxD.d, srcD.d, gSrcD.d);
}

template <typename T>
void RunScalarMultiSrcForward(aclrtStream stream, aclDataType valDt)
{
    HandleGuard hg(stream);
    DevMemGuard dSelf(std::vector<T>{static_cast<T>(1)});
    DevMemGuard dOut(std::vector<T>{static_cast<T>(0)});
    DevMemGuard dSrc(std::vector<T>{static_cast<T>(3), static_cast<T>(9), static_cast<T>(2)});
    DevMemGuard dIdx(std::vector<int64_t>{0, 0, 0});

    TestTensorView selfD;
    TestTensorView outD;
    ASSERT_EQ(InitTensorView(&selfD, 0, nullptr, nullptr, valDt, 0, dSelf.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&outD, 0, nullptr, nullptr, valDt, 0, dOut.ptr), ACL_SPARSE_STATUS_SUCCESS);
    Tensor1D srcD(3, 1, valDt, dSrc.ptr);
    Tensor1D idxD(3, 1, ACL_INT64, dIdx.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD, 0, idxD.d, srcD.d, true, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_DOUBLE_EQ(static_cast<double>(DownloadVec<T>(dOut.ptr, 1)[0]), 9.0);

    ASSERT_EQ(aclSparseScatterReduce_amin(hg.h, selfD, 0, idxD.d, srcD.d, true, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_DOUBLE_EQ(static_cast<double>(DownloadVec<T>(dOut.ptr, 1)[0]), 1.0);

    ASSERT_EQ(aclSparseScatterReduce_amin(hg.h, selfD, 0, idxD.d, srcD.d, false, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_DOUBLE_EQ(static_cast<double>(DownloadVec<T>(dOut.ptr, 1)[0]), 2.0);
}

void RunScalarOobForward(aclrtStream stream)
{
    HandleGuard hg(stream);
    DevMemGuard dSelf(std::vector<float>{1.0f});
    DevMemGuard dOut(std::vector<float>{0.0f});
    DevMemGuard dSrc(std::vector<float>{3.0f, 9.0f, 20.0f});
    DevMemGuard dIdxMixed(std::vector<int64_t>{0, 1, -1});
    DevMemGuard dIdxAllOob(std::vector<int64_t>{1, -1});
    TestTensorView selfD;
    TestTensorView outD;
    ASSERT_EQ(InitTensorView(&selfD, 0, nullptr, nullptr, ACL_FLOAT, 0, dSelf.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&outD, 0, nullptr, nullptr, ACL_FLOAT, 0, dOut.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    Tensor1D src3D(3, 1, ACL_FLOAT, dSrc.ptr);
    Tensor1D idxMixD(3, 1, ACL_INT64, dIdxMixed.ptr);
    Tensor1D idxOobD(2, 1, ACL_INT64, dIdxAllOob.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD, 0, idxMixD.d, src3D.d, true, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_FLOAT_EQ(DownloadVec<float>(dOut.ptr, 1)[0], 3.0f);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, selfD, 0, idxOobD.d, src3D.d, false, outD), ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_FLOAT_EQ(DownloadVec<float>(dOut.ptr, 1)[0], 1.0f);
}

void RunScalarTieBackward(aclrtStream stream)
{
    HandleGuard hg(stream);
    DevMemGuard dTieSelf(std::vector<float>{9.0f});
    DevMemGuard dOut(std::vector<float>{0.0f});
    DevMemGuard dTieSrc(std::vector<float>{9.0f, 9.0f, 2.0f});
    DevMemGuard dTieIdx(std::vector<int64_t>{0, 0, 0});
    DevMemGuard dGOut(std::vector<float>{1.0f});
    DevMemGuard dGSelf(std::vector<float>{-1.0f});
    DevMemGuard dGSrc(std::vector<float>{-1.0f, -1.0f, -1.0f});
    TestTensorView tieSelfD;
    TestTensorView outD;
    TestTensorView gOutD;
    TestTensorView gSelfD;
    ASSERT_EQ(InitTensorView(&tieSelfD, 0, nullptr, nullptr, ACL_FLOAT, 0, dTieSelf.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&outD, 0, nullptr, nullptr, ACL_FLOAT, 0, dOut.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&gOutD, 0, nullptr, nullptr, ACL_FLOAT, 0, dGOut.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(InitTensorView(&gSelfD, 0, nullptr, nullptr, ACL_FLOAT, 0, dGSelf.ptr),
              ACL_SPARSE_STATUS_SUCCESS);
    Tensor1D tieSrcD(3, 1, ACL_FLOAT, dTieSrc.ptr);
    Tensor1D tieIdxD(3, 1, ACL_INT64, dTieIdx.ptr);
    Tensor1D gSrcD(3, 1, ACL_FLOAT, dGSrc.ptr);

    ASSERT_EQ(aclSparseScatterReduce_amax(hg.h, tieSelfD, 0, tieIdxD.d, tieSrcD.d, true, outD),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclSparseScatterReduceBackward_amax(hg.h, gOutD, tieSelfD, 0, tieIdxD.d, tieSrcD.d, outD, true, gSelfD,
                                                  gSrcD.d, nullptr, 0),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EXPECT_NEAR(DownloadVec<float>(dGSelf.ptr, 1)[0], 1.0f / 3.0f, 1e-6f);
    auto gSrcV = DownloadVec<float>(dGSrc.ptr, 3);
    EXPECT_NEAR(gSrcV[0], 1.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(gSrcV[1], 1.0f / 3.0f, 1e-6f);
    EXPECT_FLOAT_EQ(gSrcV[2], 0.0f);
}

TEST_F(ScatterReduceArch35Test, ScalarSelfMultiSrcAndOobIndex)
{
    RunScalarMultiSrcForward<float>(Stream(), ACL_FLOAT);
    RunScalarMultiSrcForward<double>(Stream(), ACL_DOUBLE);
    RunScalarOobForward(Stream());
    RunScalarTieBackward(Stream());
}

void RunBwdWithWorkspace(aclsparseHandle_t h, const aclsparseScatterReduceTensor* gOutD, const aclsparseScatterReduceTensor* selfD,
                         const aclsparseScatterReduceTensor* idxD, const aclsparseScatterReduceTensor* srcD,
                         const aclsparseScatterReduceTensor* outD, bool isMax, bool includeSelf, const aclsparseScatterReduceTensor* gSelfD,
                         const aclsparseScatterReduceTensor* gSrcD, bool expectWorkspace)
{
    size_t wsBytes = 0U;
    ASSERT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(h, selfD, 0, idxD, srcD, includeSelf, &wsBytes),
              ACL_SPARSE_STATUS_SUCCESS);
    if (expectWorkspace) {
        EXPECT_GT(wsBytes, 0U);
    } else {
        EXPECT_EQ(wsBytes, 0U);
    }
    std::vector<uint8_t> wsHost(wsBytes, 0U);
    DevMemGuard dWs(wsHost);
    void* wsPtr = (wsBytes > 0U) ? dWs.ptr : nullptr;
    auto bwdFn = isMax ? aclSparseScatterReduceBackward_amax : aclSparseScatterReduceBackward_amin;
    ASSERT_EQ(bwdFn(h, gOutD, selfD, 0, idxD, srcD, outD, includeSelf, gSelfD, gSrcD, wsPtr, wsBytes),
              ACL_SPARSE_STATUS_SUCCESS);
}

template <typename T>
void RunNanBackwardCase(aclrtStream stream, aclDataType valDt, int64_t selfDim, bool isMax, bool includeSelf)
{
    HandleGuard hg(stream);
    const T qnan = std::numeric_limits<T>::quiet_NaN();
    std::vector<T> hSelf(static_cast<size_t>(selfDim), static_cast<T>(1.0));
    if (selfDim > 1) {
        hSelf[1] = qnan;
    }
    std::vector<T> hGOut(static_cast<size_t>(selfDim), static_cast<T>(1.0));
    if (selfDim > 2) {
        hGOut[2] = static_cast<T>(5.0);
    }
    DevMemGuard dSelf(hSelf);
    DevMemGuard dOut(std::vector<T>(static_cast<size_t>(selfDim), static_cast<T>(0.0)));
    DevMemGuard dGOut(hGOut);
    DevMemGuard dGSelf(std::vector<T>(static_cast<size_t>(selfDim), static_cast<T>(7.0)));
    DevMemGuard dSrc(std::vector<T>{qnan, static_cast<T>(2.0)});
    DevMemGuard dGSrc(std::vector<T>{static_cast<T>(7.0), static_cast<T>(7.0)});
    DevMemGuard dIdx(std::vector<int64_t>{0, 0});

    Tensor1D selfD(selfDim, 1, valDt, dSelf.ptr);
    Tensor1D outD(selfDim, 1, valDt, dOut.ptr);
    Tensor1D gOutD(selfDim, 1, valDt, dGOut.ptr);
    Tensor1D gSelfD(selfDim, 1, valDt, dGSelf.ptr);
    Tensor1D srcD(2, 1, valDt, dSrc.ptr);
    Tensor1D gSrcD(2, 1, valDt, dGSrc.ptr);
    Tensor1D idxD(2, 1, ACL_INT64, dIdx.ptr);

    auto fwdFn = isMax ? aclSparseScatterReduce_amax : aclSparseScatterReduce_amin;
    ASSERT_EQ(fwdFn(hg.h, selfD.d, 0, idxD.d, srcD.d, includeSelf, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    RunBwdWithWorkspace(hg.h, gOutD.d, selfD.d, idxD.d, srcD.d, outD.d, isMax, includeSelf, gSelfD.d, gSrcD.d,
                        selfDim > 2048);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    auto gsV = DownloadVec<T>(dGSelf.ptr, static_cast<size_t>(std::min<int64_t>(selfDim, 3)));
    auto gxV = DownloadVec<T>(dGSrc.ptr, 2);
    EXPECT_TRUE(includeSelf ? std::isnan(gsV[0]) : (gsV[0] == static_cast<T>(0.0)));
    EXPECT_TRUE(std::isnan(gxV[0]) && std::isnan(gxV[1]));
    if (selfDim > 2) {
        EXPECT_TRUE(std::isnan(gsV[1]));
        EXPECT_DOUBLE_EQ(static_cast<double>(gsV[2]), 5.0);
    }
}

void RunEmptyIdxNanBackward(aclrtStream stream)
{
    HandleGuard hg(stream);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    DevMemGuard dSelf(std::vector<float>{qnan, 1.0f});
    DevMemGuard dOut(std::vector<float>{qnan, 1.0f});
    DevMemGuard dGOut(std::vector<float>{3.0f, 5.0f});
    DevMemGuard dGSelf(std::vector<float>{0.0f, 0.0f});
    Tensor1D selfD(2, 1, ACL_FLOAT, dSelf.ptr);
    Tensor1D outD(2, 1, ACL_FLOAT, dOut.ptr);
    Tensor1D gOutD(2, 1, ACL_FLOAT, dGOut.ptr);
    Tensor1D gSelfD(2, 1, ACL_FLOAT, dGSelf.ptr);
    Tensor1D emptyIdxD(0, 1, ACL_INT64, nullptr);
    Tensor1D emptySrcD(0, 1, ACL_FLOAT, nullptr);
    ASSERT_EQ(aclSparseScatterReduceBackward_amax(hg.h, gOutD.d, selfD.d, 0, emptyIdxD.d, emptySrcD.d, outD.d, false,
                                                  gSelfD.d, nullptr, nullptr, 0),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    auto gs = DownloadVec<float>(dGSelf.ptr, 2);
    EXPECT_TRUE(std::isnan(gs[0]));
    EXPECT_FLOAT_EQ(gs[1], 5.0f);
}

TEST_F(ScatterReduceArch35Test, NanBackwardUbAndGmPaths)
{
    for (int64_t selfDim : std::initializer_list<int64_t>{1, 10000}) {
        for (bool isMax : std::initializer_list<bool>{true, false}) {
            for (bool inc : std::initializer_list<bool>{true, false}) {
                RunNanBackwardCase<float>(Stream(), ACL_FLOAT, selfDim, isMax, inc);
            }
        }
    }
    RunNanBackwardCase<double>(Stream(), ACL_DOUBLE, 1, true, true);
    RunNanBackwardCase<double>(Stream(), ACL_DOUBLE, 10000, false, false);
    RunEmptyIdxNanBackward(Stream());
}

void RunLowPrecisionTieCase(aclrtStream stream, aclDataType dt, int64_t numTies, bool isMax, uint16_t selfMaxBits,
                            uint16_t selfMinBits, uint16_t oneBits, uint16_t gOutBits, uint16_t expectedGradSrcBits)
{
    HandleGuard hg(stream);
    const uint16_t selfBits = isMax ? selfMaxBits : selfMinBits;
    DevMemGuard dSelf(std::vector<uint16_t>{selfBits});
    DevMemGuard dOut(std::vector<uint16_t>{0U});
    DevMemGuard dGOut(std::vector<uint16_t>{gOutBits});
    DevMemGuard dGSelf(std::vector<uint16_t>{oneBits});
    DevMemGuard dSrc(std::vector<uint16_t>(static_cast<size_t>(numTies), oneBits));
    DevMemGuard dGSrc(std::vector<uint16_t>(static_cast<size_t>(numTies), 0U));
    DevMemGuard dIdx(std::vector<int64_t>(static_cast<size_t>(numTies), 0LL));

    Tensor1D selfD(1, 1, dt, dSelf.ptr);
    Tensor1D outD(1, 1, dt, dOut.ptr);
    Tensor1D gOutD(1, 1, dt, dGOut.ptr);
    Tensor1D gSelfD(1, 1, dt, dGSelf.ptr);
    Tensor1D srcD(numTies, 1, dt, dSrc.ptr);
    Tensor1D gSrcD(numTies, 1, dt, dGSrc.ptr);
    Tensor1D idxD(numTies, 1, ACL_INT64, dIdx.ptr);

    auto fwdFn = isMax ? aclSparseScatterReduce_amax : aclSparseScatterReduce_amin;
    ASSERT_EQ(fwdFn(hg.h, selfD.d, 0, idxD.d, srcD.d, true, outD.d), ACL_SPARSE_STATUS_SUCCESS);
    RunBwdWithWorkspace(hg.h, gOutD.d, selfD.d, idxD.d, srcD.d, outD.d, isMax, true, gSelfD.d, gSrcD.d, numTies > 4096);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    EXPECT_EQ(DownloadVec<uint16_t>(dOut.ptr, 1)[0], oneBits);
    EXPECT_EQ(DownloadVec<uint16_t>(dGSelf.ptr, 1)[0], static_cast<uint16_t>(0x0000U));
    auto gxV = DownloadVec<uint16_t>(dGSrc.ptr, static_cast<size_t>(numTies));
    EXPECT_EQ(gxV[0], expectedGradSrcBits);
    EXPECT_EQ(gxV[static_cast<size_t>(numTies - 1)], expectedGradSrcBits);
}

TEST_F(ScatterReduceArch35Test, Fp16Bf16TiePrecisionBoundaries)
{
    // FP16: 0.0=0x0000, 1.0=0x3C00, 2.0=0x4000, 32768.0=0x7800; BF16: 0.0=0x0000, 1.0=0x3F80, 2.0=0x4000.
    for (bool isMax : std::initializer_list<bool>{true, false}) {
        // FP16 2049 ties (1 / 2049 -> 0x0FFF) and BF16 257 ties (1 / 257 -> 0x3B7F) retain FP32 division accuracy.
        RunLowPrecisionTieCase(Stream(), ACL_FLOAT16, 2049, isMax, 0x0000U, 0x4000U, 0x3C00U, 0x3C00U, 0x0FFFU);
        RunLowPrecisionTieCase(Stream(), ACL_BF16, 257, isMax, 0x0000U, 0x4000U, 0x3F80U, 0x3F80U, 0x3B7FU);
        // FP16 65504 (0x3801), 65520 (0x3800), and 65536 (0x3800) avoid FP16 count overflow to Inf/zero.
        RunLowPrecisionTieCase(Stream(), ACL_FLOAT16, 65504, isMax, 0x0000U, 0x4000U, 0x3C00U, 0x7800U, 0x3801U);
        RunLowPrecisionTieCase(Stream(), ACL_FLOAT16, 65520, isMax, 0x0000U, 0x4000U, 0x3C00U, 0x7800U, 0x3800U);
        RunLowPrecisionTieCase(Stream(), ACL_FLOAT16, 65536, isMax, 0x0000U, 0x4000U, 0x3C00U, 0x7800U, 0x3800U);
    }
}

TEST_F(ScatterReduceArch35Test, BackwardUint32CountOverflowRejectedConsistently)
{
    HandleGuard hg(Stream());
    constexpr int64_t kU32Max = 4294967295LL;
    DevMemGuard dOneF(std::vector<float>{1.0f});
    DevMemGuard dZeroIdx(std::vector<int64_t>{0LL});
    DevMemGuard dGSelf(std::vector<float>{0.0f});
    Tensor1D selfD(1, 1, ACL_FLOAT, dOneF.ptr);
    Tensor1D outD(1, 1, ACL_FLOAT, dOneF.ptr);
    Tensor1D gOutD(1, 1, ACL_FLOAT, dOneF.ptr);
    Tensor1D gSelfD(1, 1, ACL_FLOAT, dGSelf.ptr);

    // Zero-stride descriptors construct logical lengths around uint32_t max without huge device allocation.
    // Both include_self=true and include_self=false initialize count to 1 when self == output, so 2^32-1 overflows.
    Tensor1D idxU32Max(kU32Max, 0, ACL_INT64, dZeroIdx.ptr);
    Tensor1D srcU32Max(kU32Max, 0, ACL_FLOAT, dOneF.ptr);
    Tensor1D idxU32Safe(kU32Max - 1LL, 0, ACL_INT64, dZeroIdx.ptr);
    Tensor1D srcU32Safe(kU32Max - 1LL, 0, ACL_FLOAT, dOneF.ptr);

    for (bool inc : std::initializer_list<bool>{true, false}) {
        size_t ws = 99U;
        EXPECT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(hg.h, selfD.d, 0, idxU32Max.d, srcU32Max.d, inc, &ws),
                  ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclSparseScatterReduceBackward_amax(hg.h, gOutD.d, selfD.d, 0, idxU32Max.d, srcU32Max.d, outD.d, inc,
                                                      gSelfD.d, nullptr, nullptr, 0),
                  ACL_SPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(aclSparseScatterReduceBackward_amin(hg.h, gOutD.d, selfD.d, 0, idxU32Max.d, srcU32Max.d, outD.d, inc,
                                                      gSelfD.d, nullptr, nullptr, 0),
                  ACL_SPARSE_STATUS_NOT_SUPPORTED);

        ws = 0U;
        EXPECT_EQ(
            aclSparseScatterReduceBackward_getWorkspaceSize(hg.h, selfD.d, 0, idxU32Safe.d, srcU32Safe.d, inc, &ws),
            ACL_SPARSE_STATUS_SUCCESS);
        EXPECT_GT(ws, 0U);
    }
}

// Independent deterministic regressions, separate from external acceptance suites.
class ScatterReduceGeneratedTest : public ScatterReduceArch35Test, public ::testing::WithParamInterface<int> {};

template <typename T, typename I>
struct GeneratedCase {
    static constexpr size_t GUARD_ELEMENTS = 1;
    static constexpr size_t LOGICAL_OFFSET = GUARD_ELEMENTS;
    int id;
    std::mt19937 rng{0x744808U + static_cast<unsigned>(id)};
    const bool random = id >= 200;
    const bool isMax = (id % 2) == 0;
    const bool includeSelf = ((id / 2) % 2) != 0;
    const int rank = 1 + ((id / 4) % 3);
    const int outer = rank == 1 ? 1 : (random ? 1 + rng() % 5 : 1 + (id / 12) % 4);
    const int width = random ? 1 + rng() % 37 : 1 + (id / 4) % 19;
    const int updates = random ? rng() % 73 : (id / 8) % 29;
    const int step = 1 + ((id / 3) % 2);
    const T sentinel = static_cast<T>(12345);
    const size_t selfCount = static_cast<size_t>(outer * width);
    const size_t srcCount = static_cast<size_t>(outer * updates);
    std::vector<T> self = std::vector<T>(2 * GUARD_ELEMENTS + selfCount * step, sentinel);
    std::vector<T> src = std::vector<T>(2 * GUARD_ELEMENTS + srcCount * step, sentinel);
    std::vector<T> out = std::vector<T>(2 * GUARD_ELEMENTS + selfCount * step, sentinel);
    std::vector<T> gradOutput = std::vector<T>(2 * GUARD_ELEMENTS + selfCount * step, sentinel);
    std::vector<T> gradSelf = std::vector<T>(2 * GUARD_ELEMENTS + selfCount * step, sentinel);
    std::vector<T> gradSrc = std::vector<T>(2 * GUARD_ELEMENTS + srcCount * step, sentinel);
    std::vector<I> indices = std::vector<I>(2 * GUARD_ELEMENTS + srcCount * step, static_cast<I>(-99));
    std::vector<T> expected = std::vector<T>(selfCount);
    std::vector<T> expectedGradSelf = std::vector<T>(selfCount);
    std::vector<T> expectedGradSrc = std::vector<T>(srcCount);
    std::vector<int> hits = std::vector<int>(selfCount, 0);
    std::vector<int> ties = std::vector<int>(selfCount, 0);

    explicit GeneratedCase(int caseId) : id(caseId) {}

    size_t At(size_t logical) const { return LOGICAL_OFFSET + logical * step; }

    void GenerateData()
    {
        for (size_t j = 0; j < selfCount; ++j) {
            self[At(j)] = static_cast<T>(static_cast<int>(rng() % 7) - 3);
            gradOutput[At(j)] = static_cast<T>(1 + rng() % 5);
        }
        for (size_t j = 0; j < srcCount; ++j) {
            indices[At(j)] = static_cast<I>(random ? rng() % width : (j * 3 + id) % width);
            src[At(j)] = static_cast<T>(static_cast<int>(rng() % 7) - 3);
        }
    }

    void ComputeForwardReference()
    {
        for (size_t j = 0; j < selfCount; ++j) { expected[j] = self[At(j)]; }
        for (int row = 0; row < outer; ++row) {
            for (int j = 0; j < updates; ++j) {
                const size_t x = static_cast<size_t>(row * updates + j);
                const size_t y = static_cast<size_t>(row * width + indices[At(x)]);
                const T value = src[At(x)];
                if (!includeSelf && hits[y] == 0) { expected[y] = value; }
                else { expected[y] = isMax ? std::max(expected[y], value) : std::min(expected[y], value); }
                ++hits[y];
            }
        }
    }

    void ComputeBackwardReference()
    {
        for (size_t j = 0; j < selfCount; ++j) { ties[j] = self[At(j)] == expected[j] ? 1 : 0; }
        for (int row = 0; row < outer; ++row) {
            for (int j = 0; j < updates; ++j) {
                const size_t x = static_cast<size_t>(row * updates + j);
                const size_t y = static_cast<size_t>(row * width + indices[At(x)]);
                if (src[At(x)] == expected[y]) { ++ties[y]; }
            }
        }
        for (size_t j = 0; j < selfCount; ++j) {
            expectedGradSelf[j] = (hits[j] == 0) ? gradOutput[At(j)] :
                (includeSelf && self[At(j)] == expected[j] ? gradOutput[At(j)] / ties[j] : T{0});
        }
        for (int row = 0; row < outer; ++row) {
            for (int j = 0; j < updates; ++j) {
                const size_t x = static_cast<size_t>(row * updates + j);
                const size_t y = static_cast<size_t>(row * width + indices[At(x)]);
                expectedGradSrc[x] = src[At(x)] == expected[y] ? gradOutput[At(y)] / ties[y] : T{0};
            }
        }
    }

    struct DeviceData {
        DevMemGuard selfBuffer;
        DevMemGuard srcBuffer;
        DevMemGuard indexBuffer;
        DevMemGuard outputBuffer;
        DevMemGuard gradOutputBuffer;
        DevMemGuard gradSelfBuffer;
        DevMemGuard gradSrcBuffer;
        TestTensorView selfView;
        TestTensorView srcView;
        TestTensorView indexView;
        TestTensorView outputView;
        TestTensorView gradOutputView;
        TestTensorView gradSelfView;
        TestTensorView gradSrcView;

        explicit DeviceData(const GeneratedCase& testCase)
            : selfBuffer(testCase.self),
              srcBuffer(testCase.src),
              indexBuffer(testCase.indices),
              outputBuffer(testCase.out),
              gradOutputBuffer(testCase.gradOutput),
              gradSelfBuffer(testCase.gradSelf),
              gradSrcBuffer(testCase.gradSrc)
        {}

        void InitViews(const GeneratedCase& testCase, aclDataType dtype, aclDataType indexType)
        {
            auto init = [&](TestTensorView& tensorView, void* ptr, int columns, aclDataType dt) {
                int64_t shape[] = {1, testCase.outer, columns};
                int64_t strides[] = {testCase.outer * columns * testCase.step, columns * testCase.step, testCase.step};
                const int first = 3 - testCase.rank;
                return InitTensorView(&tensorView, testCase.rank, shape + first, strides + first, dt, 0, ptr);
            };
            ASSERT_EQ(init(selfView, static_cast<T*>(selfBuffer.ptr) + LOGICAL_OFFSET, testCase.width, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(srcView, static_cast<T*>(srcBuffer.ptr) + LOGICAL_OFFSET, testCase.updates, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(indexView, static_cast<I*>(indexBuffer.ptr) + LOGICAL_OFFSET, testCase.updates, indexType),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(outputView, static_cast<T*>(outputBuffer.ptr) + LOGICAL_OFFSET, testCase.width, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(gradOutputView, static_cast<T*>(gradOutputBuffer.ptr) + LOGICAL_OFFSET, testCase.width, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(gradSelfView, static_cast<T*>(gradSelfBuffer.ptr) + LOGICAL_OFFSET, testCase.width, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
            ASSERT_EQ(init(gradSrcView, static_cast<T*>(gradSrcBuffer.ptr) + LOGICAL_OFFSET, testCase.updates, dtype),
                      ACL_SPARSE_STATUS_SUCCESS);
        }
    };

    void CheckResults(const DeviceData& deviceData) const
    {
        const auto actual = DownloadVec<T>(deviceData.outputBuffer.ptr, out.size());
        const auto actualGradSelf = DownloadVec<T>(deviceData.gradSelfBuffer.ptr, gradSelf.size());
        const auto actualGradSrc = DownloadVec<T>(deviceData.gradSrcBuffer.ptr, gradSrc.size());
        for (size_t j = 0; j < selfCount; ++j) {
            EXPECT_EQ(actual[At(j)], expected[j]) << j;
            EXPECT_NEAR(actualGradSelf[At(j)], expectedGradSelf[j], sizeof(T) == 4 ? 1e-6 : 1e-13) << j;
        }
        for (size_t j = 0; j < srcCount; ++j) {
            EXPECT_NEAR(actualGradSrc[At(j)], expectedGradSrc[j], sizeof(T) == 4 ? 1e-6 : 1e-13) << j;
        }
        for (size_t j = 0; j < actual.size(); ++j) {
            if (j < LOGICAL_OFFSET || j > At(selfCount - 1) || (j - LOGICAL_OFFSET) % step != 0) {
                EXPECT_EQ(actual[j], sentinel);
                EXPECT_EQ(actualGradSelf[j], sentinel);
            }
        }
        for (size_t j = 0; j < actualGradSrc.size(); ++j) {
            if (j < LOGICAL_OFFSET || j >= At(srcCount) || (j - LOGICAL_OFFSET) % step != 0) {
                EXPECT_EQ(actualGradSrc[j], sentinel);
            }
        }
    }

    void RunDevice(aclrtStream stream, aclDataType dtype, aclDataType indexType)
    {
        HandleGuard handle(stream);
        DeviceData deviceData(*this);
        ASSERT_NO_FATAL_FAILURE(deviceData.InitViews(*this, dtype, indexType));
        const int dim = rank - 1;
        auto forward = isMax ? aclSparseScatterReduce_amax : aclSparseScatterReduce_amin;
        auto backward = isMax ? aclSparseScatterReduceBackward_amax : aclSparseScatterReduceBackward_amin;
        ASSERT_EQ(forward(handle.h, deviceData.selfView, dim, deviceData.indexView, deviceData.srcView, includeSelf, deviceData.outputView),
                  ACL_SPARSE_STATUS_SUCCESS);
        size_t workspaceBytes = 0;
        ASSERT_EQ(aclSparseScatterReduceBackward_getWorkspaceSize(handle.h, deviceData.selfView, dim, deviceData.indexView, deviceData.srcView,
                                                                 includeSelf, &workspaceBytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        DevMemGuard workspace{std::vector<uint8_t>(workspaceBytes)};
        ASSERT_EQ(backward(handle.h, deviceData.gradOutputView, deviceData.selfView, dim, deviceData.indexView, deviceData.srcView, deviceData.outputView, includeSelf,
                           deviceData.gradSelfView, deviceData.gradSrcView,
                           workspaceBytes == 0 ? nullptr : workspace.ptr, workspaceBytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        CheckResults(deviceData);
    }
};

template <typename T, typename I>
void RunGeneratedCase(aclrtStream stream, int id, aclDataType dtype, aclDataType indexType)
{
    GeneratedCase<T, I> testCase(id);
    testCase.GenerateData();
    testCase.ComputeForwardReference();
    testCase.ComputeBackwardReference();
    testCase.RunDevice(stream, dtype, indexType);
}

TEST_P(ScatterReduceGeneratedTest, NativeForwardAndBackward)
{
    const int id = GetParam();
    if ((id / 7) % 2 == 0) {
        RunGeneratedCase<float, int64_t>(Stream(), id, ACL_FLOAT, ACL_INT64);
    } else {
        RunGeneratedCase<double, int32_t>(Stream(), id, ACL_DOUBLE, ACL_INT32);
    }
}

INSTANTIATE_TEST_SUITE_P(Fixed200, ScatterReduceGeneratedTest, ::testing::Range(0, 200));
INSTANTIATE_TEST_SUITE_P(SeededRandom800, ScatterReduceGeneratedTest, ::testing::Range(200, 1000));
} // namespace
