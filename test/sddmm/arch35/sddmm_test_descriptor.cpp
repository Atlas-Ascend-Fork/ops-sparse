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

#include "sddmm_test_support.h"

#include <limits>

using namespace sparse_test;
using namespace sparse_test::sddmm_extended;

TEST(SddmmDescriptorApiTest, CreateBsrAndConstBsrAcceptSupportedGeometry) {
    const int64_t blockSizes[] = {2, 4, 8, 16, 32, 64, 128};
    const aclsparseIndexBase_t indexBases[] = {
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_SPARSE_INDEX_BASE_ONE};
    const aclsparseOrder_t orders[] = {
        ACL_SPARSE_ORDER_ROW, ACL_SPARSE_ORDER_COL};

    for (const int64_t blockSize : blockSizes) {
        for (const auto indexBase : indexBases) {
            for (const auto order : orders) {
                SCOPED_TRACE(testing::Message()
                             << "blockSize=" << blockSize
                             << ", indexBase=" << indexBase
                             << ", order=" << order);
                const int32_t base =
                    indexBase == ACL_SPARSE_INDEX_BASE_ZERO ? 0 : 1;
                std::vector<int32_t> rowOffsets = {
                    base, base + 2, base + 3};
                std::vector<int32_t> colIndices = {
                    base, base + 1, base + 2};
                std::vector<float> values(
                    static_cast<size_t>(3 * blockSize * blockSize), 1.0f);

                BsrCreateParams p;
                p.rowBlockSize = blockSize;
                p.colBlockSize = blockSize;
                p.rowOffsets = rowOffsets.data();
                p.colIndices = colIndices.data();
                p.values = values.data();
                p.indexBase = indexBase;
                p.order = order;
                ExpectMutableAndConstBsrCreate(
                    p, ACL_SPARSE_STATUS_SUCCESS);
            }
        }
    }

    // Empty BSR matrices still own a row-offset endpoint, while their empty
    // columns and values arrays may be represented by null pointers.
    std::vector<int32_t> emptyRowOffsets = {0, 0, 0};
    BsrCreateParams empty;
    empty.blockNnz = 0;
    empty.rowOffsets = emptyRowOffsets.data();
    ExpectMutableAndConstBsrCreate(empty, ACL_SPARSE_STATUS_SUCCESS);
}

TEST(SddmmDescriptorApiTest, CreateBsrAndConstBsrRejectInvalidBlockGeometry) {
    std::vector<int32_t> rowOffsets = {0, 2, 3};
    std::vector<int32_t> colIndices = {0, 1, 2};
    std::vector<float> values(12, 1.0f);
    BsrCreateParams valid;
    valid.rowOffsets = rowOffsets.data();
    valid.colIndices = colIndices.data();
    valid.values = values.data();

    const auto expectGeometry = [&](int64_t rowBlockSize,
                                    int64_t colBlockSize,
                                    aclsparseStatus_t expected) {
        SCOPED_TRACE(testing::Message()
                     << "rowBlockSize=" << rowBlockSize
                     << ", colBlockSize=" << colBlockSize);
        BsrCreateParams p = valid;
        p.rowBlockSize = rowBlockSize;
        p.colBlockSize = colBlockSize;
        ExpectMutableAndConstBsrCreate(p, expected);
    };

    expectGeometry(0, 2, ACL_SPARSE_STATUS_INVALID_VALUE);
    expectGeometry(2, 0, ACL_SPARSE_STATUS_INVALID_VALUE);
    expectGeometry(-2, 2, ACL_SPARSE_STATUS_INVALID_VALUE);
    expectGeometry(2, -2, ACL_SPARSE_STATUS_INVALID_VALUE);
    expectGeometry(2, 4, ACL_SPARSE_STATUS_INVALID_VALUE);
    expectGeometry(3, 3, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST(SddmmDescriptorApiTest, CreateBsrAndConstBsrRejectInvalidMetadataAndPointers) {
    std::vector<int32_t> rowOffsets = {0, 2, 3};
    std::vector<int32_t> colIndices = {0, 1, 2};
    std::vector<float> values(12, 1.0f);
    BsrCreateParams valid;
    valid.rowOffsets = rowOffsets.data();
    valid.colIndices = colIndices.data();
    valid.values = values.data();

    EXPECT_EQ(CreateMutableBsr(valid, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(CreateConstBsr(valid, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);

    BsrCreateParams p = valid;
    p.rowOffsetsType = ACL_SPARSE_INDEX_64I;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_NOT_SUPPORTED);
    p = valid;
    p.colIndicesType = ACL_SPARSE_INDEX_64I;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_NOT_SUPPORTED);

    p = valid;
    p.indexBase = static_cast<aclsparseIndexBase_t>(-1);
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.order = static_cast<aclsparseOrder_t>(-1);
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);

    p = valid;
    p.rowOffsets = nullptr;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.colIndices = nullptr;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.values = nullptr;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST(SddmmDescriptorApiTest, CreateBsrAndConstBsrRejectNegativeOverflowAndI32Limit) {
    std::vector<int32_t> rowOffsets = {0, 2, 3};
    std::vector<int32_t> colIndices = {0, 1, 2};
    std::vector<float> values(12, 1.0f);
    BsrCreateParams valid;
    valid.rowOffsets = rowOffsets.data();
    valid.colIndices = colIndices.data();
    valid.values = values.data();

    BsrCreateParams p = valid;
    p.blockRows = -1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.blockCols = -1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.blockNnz = -1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);

    // The scalar shape multiplication must be checked before any allocation
    // or pointer arithmetic is attempted.
    p = valid;
    p.blockRows = std::numeric_limits<int64_t>::max();
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.blockCols = std::numeric_limits<int64_t>::max();
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);

    p = valid;
    p.blockRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) /
                  p.rowBlockSize + 1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_SUCCESS);
    p = valid;
    p.blockRows = std::numeric_limits<int32_t>::max();
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.blockCols = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);

    p = valid;
    p.blockNnz = static_cast<int64_t>(
                         std::numeric_limits<int32_t>::max()) +
                     1;
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
    p = valid;
    p.indexBase = ACL_SPARSE_INDEX_BASE_ONE;
    p.blockNnz = std::numeric_limits<int32_t>::max();
    ExpectMutableAndConstBsrCreate(p, ACL_SPARSE_STATUS_INVALID_VALUE);
}

TEST(SddmmDescriptorApiTest, DnMatStridedBatchRoundTripsBoundaryCounts) {
    constexpr int64_t physicalSpan = 8; // ROW: rows * ld = 2 * 4.
    std::vector<float> values(
        static_cast<size_t>(65535 * physicalSpan), 0.0f);
    auto mat = DnMatManager::create(
        2, 3, 4, values.data(), ACL_FLOAT, ACL_SPARSE_ORDER_ROW);

    ExpectDnMatBatchState(mat.cget(), 1, 0);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(mat.get(), 1, 0),
              ACL_SPARSE_STATUS_SUCCESS);
    ExpectDnMatBatchState(mat.cget(), 1, 0);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(mat.get(), 2, physicalSpan),
              ACL_SPARSE_STATUS_SUCCESS);
    ExpectDnMatBatchState(mat.cget(), 2, physicalSpan);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(mat.get(), 65535, physicalSpan),
              ACL_SPARSE_STATUS_SUCCESS);
    ExpectDnMatBatchState(mat.cget(), 65535, physicalSpan);
}

TEST(SddmmDescriptorApiTest, DnMatStridedBatchRejectsInvalidArguments) {
    std::vector<float> rowValues(16, 0.0f);
    auto rowMat = DnMatManager::create(
        2, 3, 4, rowValues.data(), ACL_FLOAT, ACL_SPARSE_ORDER_ROW);
    std::vector<float> colValues(24, 0.0f);
    auto colMat = DnMatManager::create(
        2, 3, 4, colValues.data(), ACL_FLOAT, ACL_SPARSE_ORDER_COL);

    EXPECT_EQ(aclsparseDnMatSetStridedBatch(colMat.get(), 2, 12),
              ACL_SPARSE_STATUS_SUCCESS);
    ExpectDnMatBatchState(colMat.cget(), 2, 12);

    EXPECT_EQ(aclsparseDnMatSetStridedBatch(nullptr, 1, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(rowMat.get(), 0, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(rowMat.get(), 65536, 8),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(rowMat.get(), 2, -1),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(rowMat.get(), 2, 7),
              ACL_SPARSE_STATUS_SUCCESS);
    ExpectDnMatBatchState(rowMat.cget(), 2, 7);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(colMat.get(), 2, 11),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(colMat.get(), 2, 10),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(rowMat.get(), 2, 6),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(colMat.get(), 2, 9),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    ExpectDnMatBatchState(colMat.cget(), 2, 10);
    EXPECT_EQ(aclsparseDnMatSetStridedBatch(
                  rowMat.get(), 65535,
                  std::numeric_limits<int64_t>::max()),
              ACL_SPARSE_STATUS_INVALID_VALUE);

    int batchCount = 0;
    int64_t batchStride = 0;
    EXPECT_EQ(aclsparseDnMatGetStridedBatch(
                  nullptr, &batchCount, &batchStride),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatGetStridedBatch(
                  rowMat.cget(), nullptr, &batchStride),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseDnMatGetStridedBatch(
                  rowMat.cget(), &batchCount, nullptr),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    ExpectDnMatBatchState(rowMat.cget(), 2, 7);
}

TEST(SddmmDescriptorApiTest, BsrStridedBatchAcceptsSharedAndNonSharedPatterns) {
    constexpr int64_t valuesSpan = 12; // 3 blocks * 2 * 2 values.
    std::vector<int32_t> rowOffsets = {0, 2, 3, 0, 2, 3};
    std::vector<int32_t> colIndices = {0, 1, 2, 0, 1, 2};
    std::vector<float> values(
        static_cast<size_t>(65535 * valuesSpan), 0.0f);
    BsrCreateParams p;
    p.rowOffsets = rowOffsets.data();
    p.colIndices = colIndices.data();
    p.values = values.data();
    MutableSpMatGuard descr;
    ASSERT_EQ(CreateMutableBsr(p, descr.put()), ACL_SPARSE_STATUS_SUCCESS);

    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 1, 0, 0, 0),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(
                  descr.get(), 2, 0, 0, valuesSpan),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(
                  descr.get(), 2, 3, 3, valuesSpan),
              ACL_SPARSE_STATUS_SUCCESS);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(
                  descr.get(), 65535, 0, 0, valuesSpan),
              ACL_SPARSE_STATUS_SUCCESS);
}

TEST(SddmmDescriptorApiTest, BsrStridedBatchRejectsOverlapBoundsAndWrongFormat) {
    std::vector<int32_t> rowOffsets = {0, 2, 3};
    std::vector<int32_t> colIndices = {0, 1, 2};
    std::vector<float> values(24, 0.0f);
    BsrCreateParams p;
    p.rowOffsets = rowOffsets.data();
    p.colIndices = colIndices.data();
    p.values = values.data();
    MutableSpMatGuard descr;
    ASSERT_EQ(CreateMutableBsr(p, descr.put()), ACL_SPARSE_STATUS_SUCCESS);

    EXPECT_EQ(aclsparseBsrSetStridedBatch(nullptr, 1, 0, 0, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 0, 0, 0, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 65536, 0, 0, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, -1, 0, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 0, -1, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 0, 0, -1),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 2, 0, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 0, 2, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 0, 0, 0),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(descr.get(), 2, 0, 0, 11),
              ACL_SPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(
                  descr.get(), 65535, 0, 0,
                  std::numeric_limits<int64_t>::max()),
              ACL_SPARSE_STATUS_INVALID_VALUE);

    auto csr = SpMatManager::createCsr(
        2, 3, 3, rowOffsets.data(), colIndices.data(), values.data(),
        ACL_SPARSE_INDEX_32I, ACL_SPARSE_INDEX_32I,
        ACL_SPARSE_INDEX_BASE_ZERO, ACL_FLOAT);
    EXPECT_EQ(aclsparseBsrSetStridedBatch(csr.get(), 2, 0, 0, 12),
              ACL_SPARSE_STATUS_INVALID_VALUE);
}
