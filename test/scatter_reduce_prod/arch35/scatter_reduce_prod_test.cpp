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
#include <vector>

#include <gtest/gtest.h>
#include <acl/acl.h>
#include "cann_ops_sparse.h"

namespace {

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
    ScopedDescr() = default;
    ~ScopedDescr()
    {
        if (descr_ != nullptr) {
            (void)aclsparseDestroyTensorDescr(descr_);
        }
    }
    ScopedDescr(const ScopedDescr &) = delete;
    ScopedDescr &operator=(const ScopedDescr &) = delete;

    void Init(int32_t ndim, const int64_t *shape, const int64_t *strides, aclDataType dt, void *data)
    {
        EXPECT_EQ(aclsparseCreateTensorDescr(&descr_, ndim, shape, strides, dt, 0, data), ACL_SPARSE_STATUS_SUCCESS);
    }

    aclsparseTensorDescr_t mut() const { return descr_; }
    aclsparseConstTensorDescr_t ro() const { return descr_; }

private:
    aclsparseTensorDescr_t descr_ = nullptr;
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
    hSelf[0] = -0.0;
    std::vector<double> hSrc(kLen * sLen, 1.0);
    hSrc[0] = 2.0;
    hSrc[1] = 3.0;
    std::vector<int64_t> hIdx(kLen * sLen, 0);
    for (int64_t k = 0; k < kLen; ++k) {
        for (int64_t s = 0; s < sLen; ++s) {
            hIdx[k * sLen + s] = (k % (mLen - 1));
        }
    }
    std::vector<double> hOut(mLen * sLen, 0.0);
    ScopedDevBuf dSelf, dSrc, dIdx, dOut;
    dSelf.Upload(hSelf);
    dSrc.Upload(hSrc);
    dIdx.Upload(hIdx);
    dOut.Upload(hOut);

    int64_t selfShape[2] = {mLen, sLen};
    int64_t srcShape[2] = {kLen, sLen};
    int64_t strides[2] = {sLen, 1};
    ScopedDescr selfD, srcD, idxD, outD;
    selfD.Init(2, selfShape, strides, ACL_DOUBLE, dSelf.get());
    srcD.Init(2, srcShape, strides, ACL_DOUBLE, dSrc.get());
    idxD.Init(2, srcShape, strides, ACL_INT64, dIdx.get());
    outD.Init(2, selfShape, strides, ACL_DOUBLE, dOut.get());

    ASSERT_EQ(aclSparseScatterReduce_prod(handle_, selfD.ro(), 0, idxD.ro(), srcD.ro(), true, outD.mut()),
              ACL_SPARSE_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    dOut.Download(hOut);

    EXPECT_EQ(hOut[0], 0.0);
    EXPECT_TRUE(std::signbit(hOut[0]));
    EXPECT_DOUBLE_EQ(hOut[1], 4.5);
    EXPECT_DOUBLE_EQ(hOut[(mLen - 1) * sLen], 1.5);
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
    EXPECT_EQ(aclSparseScatterReduce_prod_backward_bufferSize(
                  handle_, intSelfD.ro(), intSelfD.ro(), 0, idxD.ro(), intSelfD.ro(), true, true, true, &dummyWs),
              ACL_SPARSE_STATUS_NOT_SUPPORTED);
}

}  // namespace
