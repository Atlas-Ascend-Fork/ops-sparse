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

// Device resources and public-API execution for the shared contract fixtures.
#ifndef TEST_SPMV_OP_CONTRACT_SESSION_H_
#define TEST_SPMV_OP_CONTRACT_SESSION_H_
#include <array>
#include <exception>
#include <memory>
#include "spmv_op_npu_wrapper.h"
#include "event_guard.h"
#include "spmv_op_contract_data.h"
#include "spmv_op_storage.h"
#include "tiling/platform/platform_ascendc.h"
// Only the targeted scheduling check inspects the shared workspace layout.
#include "../../sparse/spmv_op/spmv_op.h"

namespace sparse_test {
struct SpmvContractParam {
    aclDataType type = ACL_FLOAT;
    aclsparseSpMVOpAlg_t alg = ACL_SPARSE_SPMVOP_ALG1;
    aclsparseIndexType_t rowType = ACL_SPARSE_INDEX_32I;
    int base = 0;
    bool device = false, alias = false, nullY = false;
    std::string pattern = "skew";
    std::string name;
};
inline void SpmvCheckAcl(aclError status, const char* what) {
    if (status != ACL_SUCCESS) throw std::runtime_error(std::string(what) + " ACL=" + std::to_string(status));
}
inline void SpmvCheckStatus(aclsparseStatus_t status, const char* what) {
    if (status != ACL_SPARSE_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " status=" + std::to_string(status));
}
struct SpmvPinnedScalars {
    void* ptr = nullptr;
    ~SpmvPinnedScalars() { if (ptr) aclrtFreeHost(ptr); }
};
struct SpmvSyncOnFailure {
    aclrtStream stream;
    int exceptions = std::uncaught_exceptions();
    ~SpmvSyncOnFailure() { if (std::uncaught_exceptions() > exceptions) aclrtSynchronizeStream(stream); }
};
class SpmvContractSession {
public:
    static constexpr size_t kGuard = 32;
    SpmvContractSession(HandleManager& handle, aclrtStream stream, SpmvContractParam p,
                        CsrMatrix csr, float alpha = 0.75f, float beta = -0.5f)
        : handle_(handle), stream_(stream), p_(p), csr_(std::move(csr)), alpha_(alpha), beta_(p.nullY ? 0.0f : beta) {
        SpmvSyncOnFailure failureGuard{stream_};
        InitializeInputs();
        InitializeValueBuffers();
        InitializeIndexBuffers();
        InitializeScalars();
        InitializeDescriptors();
    }
    ~SpmvContractSession() {
        aclrtSynchronizeStream(stream_);
        plan_.reset(); descr_.reset();
    }
    void* YPtr() { return static_cast<uint8_t*>(dY_.get()) + kGuard; }
    void* ZPtr() { return static_cast<uint8_t*>(p_.alias ? dY_.get() : dZ_.get()) + kGuard; }
    const void* AlphaPtr() {
        if (p_.device) return dScalars_.get();
        return &alpha_;
    }
    const void* BetaPtr() {
        if (p_.device) return static_cast<uint8_t*>(dScalars_.get()) + sizeof(float);
        return &beta_;
    }
    void RestoreY() {
        if (p_.alias) SpmvCheckAcl(aclrtMemcpy(dY_.get(), yGuard_.size(), yGuard_.data(), yGuard_.size(), ACL_MEMCPY_HOST_TO_DEVICE), "restore alias Y");
    }
    void Enqueue(bool produceScalars = true) {
        if (p_.device && produceScalars) {
            // Queued producer tests stream dependency: no synchronization or D2H
            // is needed between writing DEVICE scalars and SpMVOp execution.
            SpmvCheckAcl(aclrtMemcpyAsync(dScalars_.get(), sizeof(float) * 2, scalarHost_.ptr, sizeof(float) * 2,
                ACL_MEMCPY_HOST_TO_DEVICE, stream_), "scalar producer");
        }
        SpmvCheckStatus(aclsparseSpMVOp(handle_.get(), plan_->p, AlphaPtr(), BetaPtr(), vecX_.cget(), vecY_.cget(), vecZ_.get()), "execute");
    }
    std::vector<uint8_t> Run() {
        if (!firstRun_) RestoreY();
        firstRun_ = false;
        Enqueue(); SpmvCheckAcl(aclrtSynchronizeStream(stream_), "execute sync");
        std::vector<uint8_t> guarded(zGuard_.size());
        (p_.alias ? dY_ : dZ_).copyToHost(guarded.data(), guarded.size());
        for (size_t i = 0; i < kGuard; ++i) {
            EXPECT_EQ(guarded[i], 0xa5) << "prefix sentinel " << i;
            EXPECT_EQ(guarded[guarded.size() - 1 - i], 0xa5) << "suffix sentinel " << i;
        }
        if (!p_.alias) {
            std::vector<uint8_t> unchanged(yGuard_.size()); dY_.copyToHost(unchanged.data(), unchanged.size());
            EXPECT_EQ(unchanged, yGuard_) << "separate Y input was modified";
        }
        return {guarded.begin() + kGuard, guarded.end() - kGuard};
    }
    void CheckReference(const std::vector<uint8_t>& bytes) {
        const auto actual = SpmvUnpack(bytes, p_.type);
        ASSERT_EQ(actual.size(), static_cast<size_t>(csr_.rows));
        for (int64_t r = 0; r < csr_.rows; ++r) {
            std::vector<long double> terms;
            long double scale = 0.0L;
            for (int32_t j = csr_.rowOffsets[r]; j < csr_.rowOffsets[r + 1]; ++j) {
                const long double product = static_cast<long double>(csr_.values[j]) * x_[csr_.colIndices[j]];
                terms.push_back(product); scale += std::fabs(product);
            }
            const long double precise = SpmvAccurateSum({static_cast<long double>(alpha_) * SpmvAccurateSum(terms),
                static_cast<long double>(beta_) * y_[r]});
            const float expected = SpmvQuantize({static_cast<float>(precise)}, p_.type)[0];
            // Exploratory precision gate: at most one output quantum plus an
            // FP32 epilogue/accumulator allowance scaled by the absolute dot.
            const double quantum = p_.type == ACL_FLOAT ? 0.0 : std::max(p_.type == ACL_FLOAT16 ? std::ldexp(1.0, -24) : std::ldexp(1.0, -133),
                std::ldexp(1.0, std::ilogb(std::max(std::fabs(expected), std::numeric_limits<float>::min())) - (p_.type == ACL_FLOAT16 ? 10 : 7)));
            const double tolerance = quantum + 8.0 * std::numeric_limits<float>::epsilon() *
                (std::fabs(alpha_) * static_cast<double>(scale) + std::fabs(beta_ * y_[r])) + 1e-7;
            if (p_.pattern == "midpoint" || p_.pattern == "long_cancel" || p_.pattern.find("window_cancel") == 0) EXPECT_EQ(SpmvPack({actual[r]}, p_.type), SpmvPack({expected}, p_.type)) << "exact rounding/cancellation row=" << r;
            EXPECT_TRUE(std::isfinite(actual[r]));
            EXPECT_NEAR(actual[r], expected, tolerance) << "row=" << r << " type=" << p_.type;
        }
    }
    void UpdateValues() {
        for (auto& value : csr_.values) value *= -0.5f;
        aBytes_ = SpmvPack(csr_.values, p_.type); csr_.values = SpmvUnpack(aBytes_, p_.type);
        if (!aBytes_.empty()) SpmvCheckAcl(aclrtMemcpy(dA_.get(), aBytes_.size(), aBytes_.data(), aBytes_.size(), ACL_MEMCPY_HOST_TO_DEVICE), "update same values buffer");
    }
    void CheckMulticoreHalfwords() {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        ASSERT_NE(platform, nullptr);
        const uint32_t blocks = std::min(platform->GetCoreNumAiv(),
            (static_cast<uint32_t>(csr_.rows) + 127U) / 128U);
        if (blocks == 0) {
            ADD_FAILURE() << "No AIV cores available for the multicore check";
            return;
        }
        ASSERT_GT(blocks, 1U) << "This case must actually launch multiple cores";
        std::vector<int32_t> owners(static_cast<size_t>(csr_.rows), -1);
        uint32_t nonempty = blocks;
        if (p_.alg == ACL_SPARSE_SPMVOP_ALG2) {
            ASSERT_NO_FATAL_FAILURE(CheckAlg2Ownership(blocks, owners, nonempty));
        } else {
            const uint32_t rowsPerBlock = (static_cast<uint32_t>(csr_.rows) + blocks - 1) / blocks;
            if (rowsPerBlock == 0) {
                ADD_FAILURE() << "Invalid row partition for the multicore check";
                return;
            }
            for (size_t row = 0; row < owners.size(); ++row) owners[row] = row / rowsPerBlock;
        }
        ASSERT_GT(nonempty, 1U);
        size_t sharedHalfwords = 0;
        for (size_t row = 0; row + 1 < owners.size(); row += 2) {
            ASSERT_GE(owners[row], 0); ASSERT_GE(owners[row + 1], 0);
            sharedHalfwords += owners[row] != owners[row + 1];
        }
        EXPECT_GT(sharedHalfwords, 0U) << "No adjacent 16-bit outputs share a word across cores";
        std::cout << "SPMV_OP_MULTICORE," << static_cast<int>(p_.type) << ',' << static_cast<int>(p_.alg) << ','
            << p_.alias << ',' << csr_.rows << ',' << blocks << ',' << nonempty << ',' << sharedHalfwords << '\n';
    }
    float PreprocessMs() { return EventGuard::elapsedMs(preprocessBegin_, preprocessEnd_); }
    aclsparseSpMVOpPlan_t Plan() { return plan_->p; }
    aclsparseSpMatDescr_t Mat() { return mat_.get(); }
    DnVecManager& X() { return vecX_; } DnVecManager& Y() { return vecY_; } DnVecManager& Z() { return vecZ_; }
    const CsrMatrix& Csr() const { return csr_; }
    void* XData() { return dX_.get(); }
private:
    void CheckAlg2Ownership(uint32_t blocks, std::vector<int32_t>& owners, uint32_t& nonempty) {
        const auto* internal = reinterpret_cast<const aclsparseSpMVOpDescr*>(descr_->d);
        ASSERT_EQ(internal->alg2NumBlocks, blocks);
        SpmvOpWorkspaceLayout layout; layout.Compute(static_cast<int32_t>(csr_.rows), blocks);
        std::vector<uint8_t> metadata(workspace_.size());
        workspace_.copyToHost(metadata.data(), metadata.size());
        auto get = [&metadata](size_t offset) {
            int32_t value;
            if (offset > metadata.size() || sizeof(value) > metadata.size() - offset) {
                throw std::out_of_range("SpMVOp workspace metadata offset");
            }
            if (memcpy_s(&value, sizeof(value), metadata.data() + offset, sizeof(value)) != EOK) {
                throw std::runtime_error("SpMVOp workspace metadata copy failed");
            }
            return value;
        };
        ASSERT_EQ(get(layout.binEdgeOffset), 0);
        ASSERT_EQ(get(layout.binEdgeOffset + blocks * sizeof(int32_t)), csr_.rows);
        nonempty = 0;
        for (uint32_t block = 0; block < blocks; ++block) {
            const int32_t first = get(layout.binEdgeOffset + block * sizeof(int32_t));
            const int32_t last = get(layout.binEdgeOffset + (block + 1) * sizeof(int32_t));
            ASSERT_GE(first, 0); ASSERT_LE(first, last); ASSERT_LE(last, csr_.rows);
            nonempty += first < last;
            for (int32_t i = first; i < last; ++i) {
                const int32_t row = get(layout.reorderOffset + i * sizeof(int32_t));
                ASSERT_GE(row, 0); ASSERT_LT(row, csr_.rows);
                ASSERT_EQ(owners[row], -1) << "reorder must be a permutation";
                owners[row] = static_cast<int32_t>(block);
            }
        }
    }
    void InitializeInputs() {
        x_ = makeDenseFloat(csr_.cols, -1.0, 1.0, 731);
        y_ = makeDenseFloat(csr_.rows, -1.0, 1.0, 977);
        if (p_.pattern == "cancel" || p_.pattern == "midpoint" || p_.pattern == "compare_tail") std::fill(x_.begin(), x_.end(), 1.0f);
        if (p_.pattern == "long_cancel" || p_.pattern.find("window_cancel") == 0) {
            SpmvPrepareLongCancellation(csr_, x_, p_.type);
        }
        if (p_.pattern == "window_cancel_split") {
            const int32_t lane = csr_.rowOffsets[1] + 1;
            x_[24576] = x_[csr_.colIndices[lane]];
            csr_.colIndices[lane] = 24576;
        }
    }
    void InitializeValueBuffers() {
        aBytes_ = SpmvPack(csr_.values, p_.type); xBytes_ = SpmvPack(x_, p_.type); yBytes_ = SpmvPack(y_, p_.type);
        csr_.values = SpmvUnpack(aBytes_, p_.type); x_ = SpmvUnpack(xBytes_, p_.type); y_ = SpmvUnpack(yBytes_, p_.type);
        dA_ = DeviceBuffer::copyFrom(aBytes_.data(), aBytes_.size());
        dX_ = DeviceBuffer::copyFrom(xBytes_.data(), xBytes_.size());
        yGuard_.assign(kGuard + yBytes_.size() + kGuard, 0xa5);
        std::copy(yBytes_.begin(), yBytes_.end(), yGuard_.begin() + kGuard);
        dY_ = DeviceBuffer::copyFrom(yGuard_.data(), yGuard_.size());
        zGuard_.assign(kGuard + yBytes_.size() + kGuard, 0xa5);
        dZ_ = DeviceBuffer::copyFrom(zGuard_.data(), zGuard_.size());
    }
    void InitializeIndexBuffers() {
        std::vector<int32_t> col = csr_.colIndices;
        for (auto& index : col) index += p_.base;
        dCol_ = DeviceBuffer::copyFrom(col.data(), col.size() * sizeof(int32_t));
        if (p_.rowType == ACL_SPARSE_INDEX_64I) {
            std::vector<int64_t> row(csr_.rowOffsets.begin(), csr_.rowOffsets.end());
            for (auto& index : row) index += p_.base;
            dRow_ = DeviceBuffer::copyFrom(row.data(), row.size() * sizeof(int64_t));
        } else {
            std::vector<int32_t> row = csr_.rowOffsets;
            for (auto& index : row) index += p_.base;
            dRow_ = DeviceBuffer::copyFrom(row.data(), row.size() * sizeof(int32_t));
        }
    }
    void InitializeScalars() {
        std::array<float, 2> initial{-9.0f, 17.0f};
        dScalars_ = DeviceBuffer::copyFrom(initial.data(), sizeof(initial));
        SpmvCheckAcl(aclrtMallocHost(&scalarHost_.ptr, sizeof(initial)), "MallocHost scalars");
        static_cast<float*>(scalarHost_.ptr)[0] = alpha_;
        static_cast<float*>(scalarHost_.ptr)[1] = beta_;
    }
    void InitializeDescriptors() {
        SpmvCheckStatus(aclsparseSetPointerMode(handle_.get(), p_.device ? ACL_SPARSE_POINTER_MODE_DEVICE : ACL_SPARSE_POINTER_MODE_HOST), "pointer mode");
        mat_ = SpMatManager::createConstCsr(csr_.rows, csr_.cols, csr_.nnz, dRow_.get(), dCol_.get(), dA_.get(),
            p_.rowType, ACL_SPARSE_INDEX_32I, p_.base ? ACL_SPARSE_INDEX_BASE_ONE : ACL_SPARSE_INDEX_BASE_ZERO, p_.type);
        vecX_ = DnVecManager::createConst(csr_.cols, dX_.get(), p_.type);
        vecY_ = DnVecManager::createConst(csr_.rows, p_.nullY ? nullptr : YPtr(), p_.type);
        vecZ_ = DnVecManager::create(csr_.rows, ZPtr(), p_.type);
        size_t workspace = 0;
        // Query's optional vector descriptors must stay optional.
        SpmvCheckStatus(aclsparseSpMVOp_bufferSize(handle_.get(), ACL_SPARSE_OP_NON_TRANSPOSE, mat_.get(),
            nullptr, nullptr, nullptr, ACL_FLOAT, p_.alg, &workspace), "bufferSize optional vectors");
        workspace_ = DeviceBuffer::alloc(workspace ? workspace : 1);
        preprocessBegin_.record(stream_);
        aclsparseSpMVOpDescr_t descr = nullptr;
        SpmvCheckStatus(aclsparseSpMVOp_createDescr(handle_.get(), &descr, ACL_SPARSE_OP_NON_TRANSPOSE, mat_.get(),
            vecX_.cget(), vecY_.cget(), vecZ_.get(), ACL_FLOAT, p_.alg, workspace_.get()), "createDescr");
        descr_.reset(new SpMVOpDescrGuard(descr));
        aclsparseSpMVOpPlan_t plan = nullptr;
        SpmvCheckStatus(aclsparseSpMVOp_createPlan(handle_.get(), descr, &plan, nullptr, 0), "createPlan");
        plan_.reset(new SpMVOpPlanGuard(plan));
        SpmvCheckStatus(aclsparseSpMVOp_setGlobalUserData(handle_.get(), plan, nullptr, nullptr, 0), "setGlobalUserData");
        preprocessEnd_.record(stream_);
    }
    HandleManager& handle_; aclrtStream stream_; SpmvContractParam p_; CsrMatrix csr_; float alpha_, beta_;
    bool firstRun_ = true;
    std::vector<float> x_, y_;
    std::vector<uint8_t> aBytes_, xBytes_, yBytes_, yGuard_, zGuard_;
    DeviceBuffer dA_, dX_, dY_, dZ_, dCol_, dRow_, dScalars_, workspace_;
    SpmvPinnedScalars scalarHost_;
    SpMatManager mat_; DnVecManager vecX_, vecY_, vecZ_;
    EventGuard preprocessBegin_, preprocessEnd_;
    std::unique_ptr<SpMVOpDescrGuard> descr_;
    std::unique_ptr<SpMVOpPlanGuard> plan_;
};
} // namespace sparse_test
#endif
