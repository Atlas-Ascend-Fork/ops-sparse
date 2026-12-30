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

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <acl/acl.h>
#include "cann_ops_sparse.h"

#include "../../scatter_reduce/scatter_reduce_test_view.h"

namespace {
using scatter_reduce_test::TestTensorView;
using scatter_reduce_test::InitTensorView;

class ScopedDevBuf {
public:
    ScopedDevBuf() = default;
    ~ScopedDevBuf() { Reset(); }
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;

    template <typename T>
    void Upload(const std::vector<T> &host)
    {
        Reset();
        bytes_ = host.empty() ? 4U : host.size() * sizeof(T);
        EXPECT_EQ(aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        if (!host.empty()) {
            EXPECT_EQ(aclrtMemcpy(ptr_, bytes_, host.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        }
    }

    void Alloc(size_t bytes)
    {
        Reset();
        if (bytes == 0U) {
            return;
        }
        bytes_ = bytes;
        EXPECT_EQ(aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }

    template <typename T>
    void Download(std::vector<T> &host) const
    {
        const size_t copyBytes = host.size() * sizeof(T);
        EXPECT_EQ(aclrtMemcpy(host.data(), copyBytes, ptr_, copyBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    }

    void *get() const { return ptr_; }

private:
    void Reset()
    {
        if (ptr_ != nullptr) {
            (void)aclrtFree(ptr_);
            ptr_ = nullptr;
            bytes_ = 0U;
        }
    }

    void *ptr_ = nullptr;
    size_t bytes_ = 0U;
};

class ScopedDescr {
public:
    void Init(int32_t ndim, const int64_t* shape, const int64_t* strides, aclDataType dt, void* data)
    {
        ASSERT_EQ(InitTensorView(&descr_, ndim, shape, strides, dt, 0, data), ACL_SPARSE_STATUS_SUCCESS);
    }
    const aclsparseScatterReduceTensor* mut() const { return descr_; }
    const aclsparseScatterReduceTensor* ro() const { return descr_; }
private:
    TestTensorView descr_;
};

void PackLittleEndian(std::vector<uint8_t> &buf, size_t elemIdx, size_t elemSz, uint64_t val)
{
    for (size_t b = 0; b < elemSz; ++b) {
        buf[elemIdx * elemSz + b] = static_cast<uint8_t>((val >> (8U * b)) & 0xFFU);
    }
}

uint64_t UnpackLittleEndian(const std::vector<uint8_t> &buf, size_t elemIdx, size_t elemSz)
{
    uint64_t val = 0ULL;
    for (size_t b = 0; b < elemSz; ++b) {
        val |= static_cast<uint64_t>(buf[elemIdx * elemSz + b]) << (8U * b);
    }
    return val;
}

class ScatterReduceProdTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&stream_), ACL_SUCCESS);
        ASSERT_EQ(aclsparseCreate(&handle_), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclsparseSetStream(handle_, stream_), ACL_SPARSE_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if (handle_ != nullptr) {
            (void)aclsparseDestroy(handle_);
        }
        if (stream_ != nullptr) {
            (void)aclrtDestroyStream(stream_);
        }
    }

    void CheckIntegerDtypeCase(aclDataType dt, size_t elemSz)
    {
        std::vector<int64_t> hIdx{0, 0, 2, 2};
        std::vector<uint8_t> hSelf(4U * elemSz, 0U);
        std::vector<uint8_t> hSrc(4U * elemSz, 0U);
        std::vector<uint8_t> hOut(4U * elemSz, 0U);
        for (size_t i = 0; i < 4U; ++i) {
            PackLittleEndian(hSelf, i, elemSz, static_cast<uint64_t>(i + 2U));
            PackLittleEndian(hSrc, i, elemSz, static_cast<uint64_t>(i + 3U));
        }
        ScopedDevBuf dSelf, dSrc, dIdx, dOut;
        dSelf.Upload(hSelf);
        dSrc.Upload(hSrc);
        dIdx.Upload(hIdx);
        dOut.Upload(hOut);
        int64_t shape[1] = {4};
        int64_t stride[1] = {1};
        ScopedDescr selfD, srcD, idxD, outD;
        selfD.Init(1, shape, stride, dt, dSelf.get());
        srcD.Init(1, shape, stride, dt, dSrc.get());
        idxD.Init(1, shape, stride, ACL_INT64, dIdx.get());
        outD.Init(1, shape, stride, dt, dOut.get());

        ASSERT_EQ(aclSparseScatterReduce_prod(handle_, selfD.ro(), 0, idxD.ro(), srcD.ro(), false, outD.mut()),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        dOut.Download(hOut);
        const uint64_t expect[4] = {12ULL, 3ULL, 30ULL, 5ULL};
        for (size_t i = 0; i < 4U; ++i) {
            EXPECT_EQ(UnpackLittleEndian(hOut, i, elemSz), expect[i])
                << "dtype=" << static_cast<int>(dt) << " bucket=" << i;
        }
    }

    void RunForwardAndBackwardWithWs(
        const ScopedDescr &selfD, const ScopedDescr &srcD, const ScopedDescr &idxD,
        const ScopedDescr &goD, const ScopedDescr &outD, const ScopedDescr &gsD, const ScopedDescr &gsrcD)
    {
        size_t fwdWs = 0U;
        ASSERT_EQ(aclSparseScatterReduce_prod_bufferSize(
                      handle_, selfD.ro(), 0, idxD.ro(), srcD.ro(), true, outD.ro(), &fwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);
        ScopedDevBuf dFwdWs;
        dFwdWs.Alloc(fwdWs);
        ASSERT_EQ(aclSparseScatterReduce_prod_withWorkspace(
                      handle_, selfD.ro(), 0, idxD.ro(), srcD.ro(), true, outD.mut(), dFwdWs.get(), fwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);

        size_t bwdWs = 0U;
        ASSERT_EQ(aclSparseScatterReduce_prod_backward_bufferSize(
                      handle_, goD.ro(), selfD.ro(), 0, idxD.ro(), srcD.ro(), true, true, true, &bwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);
        ScopedDevBuf dBwdWs;
        dBwdWs.Alloc(bwdWs);
        ASSERT_EQ(aclSparseScatterReduce_prod_backward(
                      handle_, goD.ro(), selfD.ro(), 0, idxD.ro(), srcD.ro(), true,
                      gsD.mut(), gsrcD.mut(), dBwdWs.get(), bwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    }

    void CheckFp64SignedZeroForward(const ScopedDescr &selfD, const ScopedDescr &srcD,
                                    const ScopedDescr &idxD, const ScopedDescr &outD,
                                    ScopedDevBuf &dOut, std::vector<double> &hOut, int64_t mLen, int64_t sLen)
    {
        ASSERT_EQ(aclSparseScatterReduce_prod(handle_, selfD.ro(), 0, idxD.ro(), srcD.ro(), true, outD.mut()),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        dOut.Download(hOut);
        EXPECT_EQ(hOut[0], 0.0);
        EXPECT_TRUE(std::signbit(hOut[0]));
        EXPECT_DOUBLE_EQ(hOut[1], 4.5);
        EXPECT_DOUBLE_EQ(hOut[(mLen - 1) * sLen], 1.5);
    }

    void CheckFp64SignedZeroBackward(const ScopedDescr &gradOutD, const ScopedDescr &selfD,
                                     const ScopedDescr &idxD, const ScopedDescr &srcD,
                                     const ScopedDescr &gradSelfD, const ScopedDescr &gradSrcD,
                                     ScopedDevBuf &dGradSelf, ScopedDevBuf &dGradSrc,
                                     std::vector<double> &hGradSelf, std::vector<double> &hGradSrc,
                                     int64_t sLen)
    {
        size_t bwdWs = 0U;
        ASSERT_EQ(aclSparseScatterReduce_prod_backward_bufferSize(
                      handle_, gradOutD.ro(), selfD.ro(), 0, idxD.ro(), srcD.ro(), true, true, true, &bwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);
        ScopedDevBuf dBwdWs;
        dBwdWs.Alloc(bwdWs);
        ASSERT_EQ(aclSparseScatterReduce_prod_backward(
                      handle_, gradOutD.ro(), selfD.ro(), 0, idxD.ro(), srcD.ro(), true,
                      gradSelfD.mut(), gradSrcD.mut(), dBwdWs.get(), bwdWs),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        dGradSelf.Download(hGradSelf);
        dGradSrc.Download(hGradSrc);
        EXPECT_DOUBLE_EQ(hGradSelf[0], 0.0);
        EXPECT_DOUBLE_EQ(hGradSrc[0], 0.0);
        EXPECT_DOUBLE_EQ(hGradSrc[7 * sLen], 0.0);
        // k=1 and k=8 both map to bucket 1, which has no zero factors.
        EXPECT_DOUBLE_EQ(hGradSrc[1 * sLen], 1.5);
        EXPECT_DOUBLE_EQ(hGradSrc[8 * sLen], 1.5);
    }

    aclrtStream stream_ = nullptr;
    aclsparseHandle_t handle_ = nullptr;
};

TEST_F(ScatterReduceProdTest, Fp32ForwardAndZeroFactorBackward)
{
    std::vector<float> hSelf{2.0F, 5.0F, 0.0F, 9.0F};
    std::vector<float> hSrc{3.0F, 4.0F, 0.0F, 7.0F, 2.0F, 3.0F};
    std::vector<int64_t> hIdx{0, 0, 1, 1, 2, 2};
    std::vector<float> hGradOut{10.0F, 11.0F, 13.0F, 17.0F};
    std::vector<float> hOut(4, 0.0F);
    std::vector<float> hGradSelf(4, 0.0F);
    std::vector<float> hGradSrc(6, 0.0F);

    ScopedDevBuf dSelf, dSrc, dIdx, dGo, dOut, dGs, dGsrc;
    dSelf.Upload(hSelf);
    dSrc.Upload(hSrc);
    dIdx.Upload(hIdx);
    dGo.Upload(hGradOut);
    dOut.Upload(hOut);
    dGs.Upload(hGradSelf);
    dGsrc.Upload(hGradSrc);

    int64_t selfShape[1] = {4};
    int64_t srcShape[1] = {6};
    int64_t stride1[1] = {1};
    ScopedDescr selfD, srcD, idxD, goD, outD, gsD, gsrcD;
    selfD.Init(1, selfShape, stride1, ACL_FLOAT, dSelf.get());
    srcD.Init(1, srcShape, stride1, ACL_FLOAT, dSrc.get());
    idxD.Init(1, srcShape, stride1, ACL_INT64, dIdx.get());
    goD.Init(1, selfShape, stride1, ACL_FLOAT, dGo.get());
    outD.Init(1, selfShape, stride1, ACL_FLOAT, dOut.get());
    gsD.Init(1, selfShape, stride1, ACL_FLOAT, dGs.get());
    gsrcD.Init(1, srcShape, stride1, ACL_FLOAT, dGsrc.get());

    RunForwardAndBackwardWithWs(selfD, srcD, idxD, goD, outD, gsD, gsrcD);
    dOut.Download(hOut);
    dGs.Download(hGradSelf);
    dGsrc.Download(hGradSrc);

    const float expOut[4] = {24.0F, 0.0F, 0.0F, 9.0F};
    const float expGs[4] = {120.0F, 0.0F, 78.0F, 17.0F};
    const float expGsrc[6] = {80.0F, 60.0F, 385.0F, 0.0F, 0.0F, 0.0F};
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(hOut[i], expOut[i]);
        EXPECT_FLOAT_EQ(hGradSelf[i], expGs[i]);
    }
    for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(hGradSrc[i], expGsrc[i]);
    }
}

TEST_F(ScatterReduceProdTest, Fp64SignedZeroAndSplitK)
{
    const int64_t kLen = 2048;
    const int64_t mLen = 8;
    const int64_t sLen = 4;
    std::vector<double> hSelf(mLen * sLen, 1.5);
    std::vector<double> hSrc(kLen * sLen, 1.0);
    // Two signed-zero factors share bucket 0. This forces the backward
    // Split-K/SubWarp path to preserve the saturated zero-factor count.
    hSrc[0] = -0.0;
    hSrc[1] = 3.0;
    hSrc[7 * sLen] = 0.0;
    std::vector<int64_t> hIdx(kLen * sLen, 0);
    for (int64_t k = 0; k < kLen; ++k) {
        for (int64_t s = 0; s < sLen; ++s) {
            hIdx[k * sLen + s] = (k % (mLen - 1));
        }
    }
    std::vector<double> hOut(mLen * sLen, 0.0);
    std::vector<double> hGradOut(mLen * sLen, 1.0);
    std::vector<double> hGradSelf(mLen * sLen, 0.0);
    std::vector<double> hGradSrc(kLen * sLen, 0.0);
    ScopedDevBuf dSelf, dSrc, dIdx, dOut, dGradOut, dGradSelf, dGradSrc;
    dSelf.Upload(hSelf);
    dSrc.Upload(hSrc);
    dIdx.Upload(hIdx);
    dOut.Upload(hOut);
    dGradOut.Upload(hGradOut);
    dGradSelf.Upload(hGradSelf);
    dGradSrc.Upload(hGradSrc);

    int64_t selfShape[2] = {mLen, sLen};
    int64_t srcShape[2] = {kLen, sLen};
    int64_t strides[2] = {sLen, 1};
    ScopedDescr selfD, srcD, idxD, outD, gradOutD, gradSelfD, gradSrcD;
    selfD.Init(2, selfShape, strides, ACL_DOUBLE, dSelf.get());
    srcD.Init(2, srcShape, strides, ACL_DOUBLE, dSrc.get());
    idxD.Init(2, srcShape, strides, ACL_INT64, dIdx.get());
    outD.Init(2, selfShape, strides, ACL_DOUBLE, dOut.get());
    gradOutD.Init(2, selfShape, strides, ACL_DOUBLE, dGradOut.get());
    gradSelfD.Init(2, selfShape, strides, ACL_DOUBLE, dGradSelf.get());
    gradSrcD.Init(2, srcShape, strides, ACL_DOUBLE, dGradSrc.get());

    CheckFp64SignedZeroForward(selfD, srcD, idxD, outD, dOut, hOut, mLen, sLen);
    CheckFp64SignedZeroBackward(gradOutD, selfD, idxD, srcD, gradSelfD, gradSrcD,
                                dGradSelf, dGradSrc, hGradSelf, hGradSrc, sLen);
}

TEST_F(ScatterReduceProdTest, AllIntegerDtypesAndIncludeSelfFalse)
{
    CheckIntegerDtypeCase(ACL_UINT8, 1U);
    CheckIntegerDtypeCase(ACL_INT8, 1U);
    CheckIntegerDtypeCase(ACL_INT16, 2U);
    CheckIntegerDtypeCase(ACL_INT32, 4U);
    CheckIntegerDtypeCase(ACL_INT64, 8U);
}

TEST_F(ScatterReduceProdTest, LargeMGmStreamingPathAndExplicitWorkspace)
{
    const int64_t mLen = 80000;
    const int64_t kLen = 160;
    const int64_t sLen = 4;
    std::vector<float> hSelf(mLen * sLen, 2.0F);
    std::vector<float> hSrc(kLen * sLen, 1.5F);
    std::vector<int64_t> hIdx(kLen * sLen, 0);
    for (int64_t k = 0; k < kLen; ++k) {
        for (int64_t s = 0; s < sLen; ++s) {
            hIdx[k * sLen + s] = (k < 4) ? 0 : (k * 400);
        }
    }
    hSrc[1 * sLen] = 0.0F;
    std::vector<float> hGradOut(mLen * sLen, 3.0F);
    std::vector<float> hOut(mLen * sLen, 0.0F);
    std::vector<float> hGradSelf(mLen * sLen, 0.0F);
    std::vector<float> hGradSrc(kLen * sLen, 0.0F);

    ScopedDevBuf dSelf, dSrc, dIdx, dGo, dOut, dGs, dGsrc;
    dSelf.Upload(hSelf);
    dSrc.Upload(hSrc);
    dIdx.Upload(hIdx);
    dGo.Upload(hGradOut);
    dOut.Upload(hOut);
    dGs.Upload(hGradSelf);
    dGsrc.Upload(hGradSrc);

    int64_t selfShape[2] = {mLen, sLen};
    int64_t srcShape[2] = {kLen, sLen};
    int64_t strides[2] = {sLen, 1};
    ScopedDescr selfD, srcD, idxD, goD, outD, gsD, gsrcD;
    selfD.Init(2, selfShape, strides, ACL_FLOAT, dSelf.get());
    srcD.Init(2, srcShape, strides, ACL_FLOAT, dSrc.get());
    idxD.Init(2, srcShape, strides, ACL_INT64, dIdx.get());
    goD.Init(2, selfShape, strides, ACL_FLOAT, dGo.get());
    outD.Init(2, selfShape, strides, ACL_FLOAT, dOut.get());
    gsD.Init(2, selfShape, strides, ACL_FLOAT, dGs.get());
    gsrcD.Init(2, srcShape, strides, ACL_FLOAT, dGsrc.get());

    RunForwardAndBackwardWithWs(selfD, srcD, idxD, goD, outD, gsD, gsrcD);
    dOut.Download(hOut);
    dGs.Download(hGradSelf);
    dGsrc.Download(hGradSrc);

    EXPECT_FLOAT_EQ(hOut[0], 0.0F);
    EXPECT_FLOAT_EQ(hGradSelf[0], 0.0F);
    EXPECT_NEAR(hGradSrc[1 * sLen], 20.25F, 1e-4F);
    EXPECT_NEAR(hOut[1], 10.125F, 1e-4F);
    EXPECT_FLOAT_EQ(hOut[1 * sLen], 2.0F);
    EXPECT_FLOAT_EQ(hGradSelf[1 * sLen], 3.0F);
}

TEST_F(ScatterReduceProdTest, QueryDeviceL2CacheSizeAttribute)
{
    int64_t l2Bytes = 0;
    ASSERT_EQ(aclrtGetDeviceInfo(0U, ACL_DEV_ATTR_L2_CACHE_SIZE, &l2Bytes), ACL_SUCCESS);
    EXPECT_GT(l2Bytes, 0);
}

TEST_F(ScatterReduceProdTest, EmptyViewDoesNotRequireStorage)
{
    int64_t shape[] = {0, 3};
    int64_t strides[] = {1, INT64_MAX};
    aclsparseScatterReduceTensor data{nullptr, shape, strides, 2, ACL_FLOAT, 0, 0};
    auto indices = data;
    indices.dtype = ACL_INT64;
    size_t bytes = 0;
    EXPECT_EQ(aclSparseScatterReduce_prod_bufferSize(handle_, &data, 0, &indices, &data, true, &data, &bytes),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclSparseScatterReduce_prod(handle_, &data, 0, &indices, &data, true, &data),
              ACL_SPARSE_STATUS_SUCCESS);
}

TEST_F(ScatterReduceProdTest, InvalidParamsReturnErrors)
{
    int64_t shape[1] = {4};
    int64_t stride[1] = {1};
    std::vector<float> buf(4, 1.0F);
    std::vector<int64_t> idx(4, 0);
    ScopedDevBuf dBuf, dIdx;
    dBuf.Upload(buf);
    dIdx.Upload(idx);

    ScopedDescr selfD, idxD, badIdxD, intSelfD, outD;
    selfD.Init(1, shape, stride, ACL_FLOAT, dBuf.get());
    idxD.Init(1, shape, stride, ACL_INT64, dIdx.get());
    badIdxD.Init(1, shape, stride, ACL_FLOAT, dBuf.get());
    intSelfD.Init(1, shape, stride, ACL_INT32, dBuf.get());
    outD.Init(1, shape, stride, ACL_FLOAT, dBuf.get());

    EXPECT_EQ(aclSparseScatterReduce_prod(nullptr, selfD.ro(), 0, idxD.ro(), selfD.ro(), true, outD.mut()),
              ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(aclSparseScatterReduce_prod(handle_, selfD.ro(), 3, idxD.ro(), selfD.ro(), true, outD.mut()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduce_prod(handle_, selfD.ro(), 0, badIdxD.ro(), selfD.ro(), true, outD.mut()),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    size_t dummyWs = 0U;
    aclsparseScatterReduceTensor shortStorage = *selfD.ro();
    shortStorage.storage_bytes = sizeof(float) * 4 - 1;
    EXPECT_EQ(aclSparseScatterReduce_prod_bufferSize(handle_, &shortStorage, 0, idxD.ro(), selfD.ro(), true,
                                                     outD.ro(), &dummyWs), ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclSparseScatterReduce_prod_backward_bufferSize(
                  handle_, intSelfD.ro(), intSelfD.ro(), 0, idxD.ro(), intSelfD.ro(), true, true, true, &dummyWs),
              ACL_SPARSE_STATUS_NOT_SUPPORTED);
}

// Repository regression cases, independent of external acceptance corpora.
class ScatterReduceProdGeneratedTest : public ScatterReduceProdTest, public ::testing::WithParamInterface<int> {
protected:
    struct CaseConfig {
        bool fixed;
        int rank;
        int outer;
        int selfWidth;
        int srcWidth;
        int inner;
        int gap;
        int offset;
        bool includeSelf;
        int selfCount;
        int srcCount;
        int Position(int logical) const { return offset + logical * gap; }
        int Capacity(int count) const { return offset + (count == 0 ? 1 : count * gap) + 1; }
    };

    static CaseConfig MakeConfig(int id, std::mt19937 &rng)
    {
        CaseConfig config;
        config.fixed = id < 200;
        config.rank = 1 + id % 3;
        config.outer = config.rank == 3 ? (config.fixed ? 1 + id % 3 : 1 + rng() % 3) : 1;
        config.selfWidth = config.fixed ? 1 + (id / 3) % 7 : 1 + rng() % 9;
        config.srcWidth = config.fixed ? (id / 7) % 17 : rng() % 19;
        config.inner = config.rank > 1 ? (config.fixed ? 1 + (id / 11) % 4 : 1 + rng() % 4) : 1;
        config.gap = 1 + (id / 3) % 2;
        config.offset = id % 3 == 0 ? 1 : 0;
        config.includeSelf = id % 2 == 0;
        config.selfCount = config.outer * config.selfWidth * config.inner;
        config.srcCount = config.outer * config.srcWidth * config.inner;
        return config;
    }

    template <typename T>
    struct CaseData {
        const T sentinel = static_cast<T>(-77);
        std::vector<T> self;
        std::vector<T> src;
        std::vector<T> gradOutput;
        std::vector<T> output;
        std::vector<T> gradSelf;
        std::vector<T> gradSrc;
        std::vector<int64_t> index;
        std::vector<T> expected;
        std::vector<T> expectedGradSelf;
        std::vector<T> expectedGradSrc;
        explicit CaseData(const CaseConfig &config)
            : self(config.Capacity(config.selfCount), sentinel), src(config.Capacity(config.srcCount), sentinel),
              gradOutput(config.Capacity(config.selfCount), sentinel), output(config.Capacity(config.selfCount), sentinel),
              gradSelf(config.Capacity(config.selfCount), sentinel), gradSrc(config.Capacity(config.srcCount), sentinel),
              index(config.Capacity(config.srcCount), -1), expected(config.selfCount), expectedGradSelf(config.selfCount),
              expectedGradSrc(config.srcCount) {}
    };

    template <typename T>
    static void GenerateData(const CaseConfig &config, CaseData<T> &caseData, int id, std::mt19937 &rng)
    {
        const T values[] = {T(-1), T(-0.5), T(0), T(0.5), T(1), T(2)};
        for (int i = 0; i < config.selfCount; ++i) {
            caseData.self[config.Position(i)] = values[config.fixed ? (i + id) % (sizeof(values) / sizeof(values[0])) : rng() % (sizeof(values) / sizeof(values[0]))];
            caseData.gradOutput[config.Position(i)] = static_cast<T>(1 + i % 3);
        }
        for (int i = 0; i < config.srcCount; ++i) {
            caseData.src[config.Position(i)] = values[config.fixed ? (i * 3 + id / 5) % (sizeof(values) / sizeof(values[0])) : rng() % (sizeof(values) / sizeof(values[0]))];
            caseData.index[config.Position(i)] = config.fixed ? (id % 5 == 0 ? 0 : (i / config.inner + id) % config.selfWidth) : rng() % config.selfWidth;
        }
    }

    template <typename T>
    static void ReferenceSourceGradients(const CaseConfig &config, CaseData<T> &caseData,
        const std::vector<int> &hits, int target, T initial)
    {
        for (int hit : hits) {
            T derivative = config.includeSelf ? initial : T(1);
            for (int other : hits) {
                if (other != hit) { derivative *= caseData.src[config.Position(other)]; }
            }
            caseData.expectedGradSrc[hit] = caseData.gradOutput[config.Position(target)] * derivative;
        }
    }

    template <typename T>
    static void ReferenceTarget(const CaseConfig &config, CaseData<T> &caseData, int o, int b, int s)
    {
        const int target = (o * config.selfWidth + b) * config.inner + s;
        std::vector<int> hits;
        for (int j = 0; j < config.srcWidth; ++j) {
            const int source = (o * config.srcWidth + j) * config.inner + s;
            if (caseData.index[config.Position(source)] == b) { hits.push_back(source); }
        }
        const T initial = caseData.self[config.Position(target)];
        T result = config.includeSelf || hits.empty() ? initial : T(1);
        T selfDerivative = T(1);
        for (int hit : hits) {
            result *= caseData.src[config.Position(hit)];
            selfDerivative *= caseData.src[config.Position(hit)];
        }
        caseData.expected[target] = result;
        caseData.expectedGradSelf[target] = caseData.gradOutput[config.Position(target)] * (config.includeSelf ||
            hits.empty() ? selfDerivative : T(0));
        ReferenceSourceGradients(config, caseData, hits, target, initial);
    }

    template <typename T>
    static void ComputeReference(const CaseConfig &config, CaseData<T> &caseData)
    {
        for (int o = 0; o < config.outer; ++o) {
            for (int b = 0; b < config.selfWidth; ++b) {
                for (int s = 0; s < config.inner; ++s) {
                    ReferenceTarget(config, caseData, o, b, s);
                }
            }
        }
    }

    struct DeviceData {
        ScopedDevBuf selfBuffer;
        ScopedDevBuf srcBuffer;
        ScopedDevBuf indexBuffer;
        ScopedDevBuf gradOutputBuffer;
        ScopedDevBuf outputBuffer;
        ScopedDevBuf gradSelfBuffer;
        ScopedDevBuf gradSrcBuffer;
        ScopedDescr selfDescr;
        ScopedDescr srcDescr;
        ScopedDescr indexDescr;
        ScopedDescr gradOutputDescr;
        ScopedDescr outputDescr;
        ScopedDescr gradSelfDescr;
        ScopedDescr gradSrcDescr;
    };

    template <typename T>
    static void InitDevice(const CaseConfig &config, const CaseData<T> &caseData, DeviceData &device, aclDataType dtype)
    {
        device.selfBuffer.Upload(caseData.self);
        device.srcBuffer.Upload(caseData.src);
        device.indexBuffer.Upload(caseData.index);
        device.gradOutputBuffer.Upload(caseData.gradOutput);
        device.outputBuffer.Upload(caseData.output);
        device.gradSelfBuffer.Upload(caseData.gradSelf);
        device.gradSrcBuffer.Upload(caseData.gradSrc);
        int64_t selfShape[] = {config.outer, config.selfWidth, config.inner};
        int64_t srcShape[] = {config.outer, config.srcWidth, config.inner};
        int64_t selfStrides[] = {config.selfWidth * config.inner * config.gap, config.inner * config.gap, config.gap};
        int64_t srcStrides[] = {config.srcWidth * config.inner * config.gap, config.inner * config.gap, config.gap};
        const int begin = config.rank == 3 ? 0 : 1;
        if (config.rank == 1) {
            selfShape[1] = config.selfWidth;
            srcShape[1] = config.srcWidth;
            selfStrides[1] = config.gap;
            srcStrides[1] = config.gap;
        }
        device.selfDescr.Init(config.rank, selfShape + begin, selfStrides + begin, dtype,
            static_cast<T*>(device.selfBuffer.get()) + config.offset);
        device.srcDescr.Init(config.rank, srcShape + begin, srcStrides + begin, dtype,
            static_cast<T*>(device.srcBuffer.get()) + config.offset);
        device.indexDescr.Init(config.rank, srcShape + begin, srcStrides + begin, ACL_INT64,
            static_cast<int64_t*>(device.indexBuffer.get()) + config.offset);
        device.gradOutputDescr.Init(config.rank, selfShape + begin, selfStrides + begin, dtype,
            static_cast<T*>(device.gradOutputBuffer.get()) + config.offset);
        device.outputDescr.Init(config.rank, selfShape + begin, selfStrides + begin, dtype,
            static_cast<T*>(device.outputBuffer.get()) + config.offset);
        device.gradSelfDescr.Init(config.rank, selfShape + begin, selfStrides + begin, dtype,
            static_cast<T*>(device.gradSelfBuffer.get()) + config.offset);
        device.gradSrcDescr.Init(config.rank, srcShape + begin, srcStrides + begin, dtype,
            static_cast<T*>(device.gradSrcBuffer.get()) + config.offset);
    }

    template <typename T>
    void ExecuteDevice(const CaseConfig &config, CaseData<T> &caseData, DeviceData &device)
    {
        const int dim = config.rank == 3 ? 1 : 0;
        size_t forwardBytes = 0;
        size_t backwardBytes = 0;
        ASSERT_EQ(aclSparseScatterReduce_prod_bufferSize(handle_, device.selfDescr.ro(), dim, device.indexDescr.ro(),
            device.srcDescr.ro(), config.includeSelf,
            device.outputDescr.ro(), &forwardBytes), ACL_SPARSE_STATUS_SUCCESS);
        ScopedDevBuf forwardWorkspace;
        ScopedDevBuf backwardWorkspace;
        forwardWorkspace.Alloc(forwardBytes);
        ASSERT_EQ(aclSparseScatterReduce_prod_withWorkspace(handle_, device.selfDescr.ro(), dim, device.indexDescr.ro(),
            device.srcDescr.ro(), config.includeSelf,
            device.outputDescr.mut(), forwardWorkspace.get(),
            forwardBytes), ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclSparseScatterReduce_prod_backward_bufferSize(handle_, device.gradOutputDescr.ro(), device.selfDescr.ro(),
            dim, device.indexDescr.ro(), device.srcDescr.ro(),
            config.includeSelf, true, true, &backwardBytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        backwardWorkspace.Alloc(backwardBytes);
        ASSERT_EQ(aclSparseScatterReduce_prod_backward(handle_, device.gradOutputDescr.ro(), device.selfDescr.ro(), dim,
            device.indexDescr.ro(), device.srcDescr.ro(), config.includeSelf,
            device.gradSelfDescr.mut(), device.gradSrcDescr.mut(),
            backwardWorkspace.get(), backwardBytes),
                  ACL_SPARSE_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        device.outputBuffer.Download(caseData.output);
        device.gradSelfBuffer.Download(caseData.gradSelf);
        device.gradSrcBuffer.Download(caseData.gradSrc);
    }

    template <typename T>
    static void CheckResults(const CaseConfig &config, const CaseData<T> &caseData)
    {
        for (int i = 0; i < config.selfCount; ++i) {
            EXPECT_EQ(caseData.output[config.Position(i)], caseData.expected[i]) << "output " << i;
            EXPECT_EQ(caseData.gradSelf[config.Position(i)], caseData.expectedGradSelf[i]) << "gradSelf " << i;
        }
        for (int i = 0; i < config.srcCount; ++i) { EXPECT_EQ(caseData.gradSrc[config.Position(i)], caseData.expectedGradSrc[i]) << "gradSrc " << i; }
        for (size_t i = 0; i < caseData.output.size(); ++i) {
            if (i < static_cast<size_t>(config.offset) || (i - config.offset) % config.gap != 0 ||
                i >= static_cast<size_t>(config.offset + config.selfCount * config.gap)) {
                EXPECT_EQ(caseData.output[i], caseData.sentinel);
                EXPECT_EQ(caseData.gradSelf[i], caseData.sentinel);
            }
        }
        for (size_t i = 0; i < caseData.gradSrc.size(); ++i) {
            if (i < static_cast<size_t>(config.offset) || (i - config.offset) % config.gap != 0 ||
                i >= static_cast<size_t>(config.offset + config.srcCount * config.gap)) {
                EXPECT_EQ(caseData.gradSrc[i], caseData.sentinel);
            }
        }
    }

    template <typename T>
    void RunCase(aclDataType dtype)
    {
        const int id = GetParam();
        std::mt19937 rng(744000U + static_cast<unsigned>(id));
        const CaseConfig config = MakeConfig(id, rng);
        CaseData<T> data(config);
        GenerateData(config, data, id, rng);
        ComputeReference(config, data);
        DeviceData device;
        ASSERT_NO_FATAL_FAILURE(InitDevice(config, data, device, dtype));
        ASSERT_NO_FATAL_FAILURE(ExecuteDevice(config, data, device));
        CheckResults(config, data);
    }
};

TEST_P(ScatterReduceProdGeneratedTest, ForwardAndBackwardAgainstCpu)
{
    if ((GetParam() / 7) % 4 == 0) {
        RunCase<double>(ACL_DOUBLE);
    } else {
        RunCase<float>(ACL_FLOAT);
    }
}

INSTANTIATE_TEST_SUITE_P(Fixed200, ScatterReduceProdGeneratedTest, ::testing::Range(0, 200));
INSTANTIATE_TEST_SUITE_P(SeededRandom800, ScatterReduceProdGeneratedTest, ::testing::Range(200, 1000));

}  // namespace
