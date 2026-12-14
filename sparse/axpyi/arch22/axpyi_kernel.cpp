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

#include "kernel_operator.h"
#include "axpyi_tiling_data.h"
#include "axpyi_kernel.h"
#include <acl/acl.h>
#include <cstdio>

using namespace AscendC;

// 下标极值/等步长判定的向量化开关。若 bisheng 不接受
// Cast<float, int32_t>，把此宏置 0 即退回逐元素标量扫描（结果一致）。
#define AXPYI_SCAN_VEC 1

// 跨步多块 DMA 写回开关。同机 A/B 实测（2026-12-07，新节点 2b0506f3b47b，
// 三次重复偏差 0.05%）：v6 3418.7µs / 仅向量扫描 2659.0µs / 本路径 1316.6µs，
// 即跨步写回在向量扫描之上再快 2.0 倍、相对 v6 共快 2.60 倍。
#define AXPYI_STRIDED_WRITE 1

// 整段连续扫写（span sweep）开关。
// 依据 CANN 官方《AscendC 搬运优化》：单次搬运 ≥16KB 才能跑满带宽，
// 而逐元素 4B 描述符实测仅 ~34ns/块（固定开销主导，与字节数无关）。
// 故对等步长 tile 改为：按 16KB 块整段读入 UB → 标量域修改命中位 → 整段写回，
// 用少量大块 DMA 取代 2×tn 条 4B 描述符（代价是搬运字节数放大 s 倍）。
#define AXPYI_SPAN_SWEEP 1
#define AXPYI_SPAN_CHUNK 4096

// 整段回写（SpanSweep 的原始写法）只有在「跨核 span 互不重叠」时才成立；
// 而这只在 xInd 全局非递减时才有保证。分核按 nnz 位置切分，y 上归属由下标值决定，
// 一旦乱序（例如偶数下标归前一半核、奇数归后一半核），两核 span 完全重叠，
// 整段回写会用旧快照覆盖另一核刚累加的结果 —— 静默错值。
// 默认 0：只写回本 tile 命中的位置（正确性优先，代价见自测报告）。
// 置 1：需调用方保证 xInd 非递减；可获得整段回写的全部性能收益。
#ifndef AXPYI_ASSUME_SORTED_IDX
#define AXPYI_ASSUME_SORTED_IDX 0
#endif


// ---------------------------------------------------------------------------
// KernelAxpyi —— 稀疏向量缩放累加到稠密向量：y[xInd[i]] += alpha * xVal[i]
//
// 与 spvv 的关键差别：axpyi 是**原地读改写**，不是归约。因此
//   1. 不需要 AtomicAdd / 跨核归约（各核持有互不重叠的 nnz 区间，下标互不重复
//      由调用方保证）；
//   2. 读侧借用 spvv 的 Gather 快路径，写侧借用 scatter 的 32B 标量槽批量下发。
//
// 两条数据通路：
//   FastPath —— tile 内 (maxIdx-minIdx+1) <= AXPYI_GATHER_SPAN_MAX：
//               整段搬入 UB，Gather 取数，向量乘加。
//   SlowPath —— 下标跨度超过 UB 容量（大 N + 稀疏分布）：
//               逐元素标量读写。正确性优先，性能留待第二轮优化。
//
// 累加精度：fp16/bf16 一律 Cast 到 fp32 计算后再 Cast 回，末端单次舍入，
// 满足任务书「fp32 内部累加」要求；alpha==0 时仍执行 Add(y, 0*val)，
// 需在 host 侧短路以保证与输入逐位一致（见 axpyi_host.cpp 的 alpha==0 分支）。
// ---------------------------------------------------------------------------
// bf16 的类型判别：bisheng 后端不支持 Cast<float, bfloat16_t>（实测报
// "not support bf16 type cast"），需在 kernel 内改走位拼接分支。
template <typename U> struct AxpyiIsBf16 { static constexpr bool value = false; };
template <> struct AxpyiIsBf16<bfloat16_t> { static constexpr bool value = true; };

template <typename T, uint32_t ELEM_BYTES>
class KernelAxpyi {
    static constexpr bool IS_BF16 = AxpyiIsBf16<T>::value;
    static constexpr uint32_t SLOT_ELEMS = AXPYI_SCALAR_SLOT_BYTES / ELEM_BYTES;

public:
    __aicore__ inline KernelAxpyi() {}

    __aicore__ inline void Init(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
        const AxpyiTilingData &tiling, float alpha)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        nnz_ = tiling.nnz;
        yLen_ = tiling.yLen;
        nnzPerCore_ = tiling.nnzPerCore;
        idxBase_ = tiling.idxBase;
        alpha_ = alpha;

        nnzStart_ = static_cast<uint64_t>(blockIdx_) * nnzPerCore_;
        if (nnzStart_ >= nnz_) {
            nnzCount_ = 0;
            return;
        }
        uint64_t remain = nnz_ - nnzStart_;
        nnzCount_ = (nnzPerCore_ < remain) ? nnzPerCore_ : remain;

        valGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xVal), nnz_);
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(xInd), nnz_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y), yLen_);

        pipe_.InitBuffer(qIdx_, 1, AXPYI_TILE_LENGTH * sizeof(int32_t));
        pipe_.InitBuffer(qVal_, 1, AXPYI_TILE_LENGTH * ELEM_BYTES);
        pipe_.InitBuffer(qYIn_, 1, AXPYI_TILE_LENGTH * ELEM_BYTES);
        pipe_.InitBuffer(qYOut_, 1, AXPYI_TILE_LENGTH * ELEM_BYTES);
        // 32B 槽批量写回的源缓冲：AXPYI_SCALAR_BATCH 个槽，每槽独立对齐。
        pipe_.InitBuffer(qSlot_, 1, AXPYI_SCALAR_BATCH * AXPYI_SCALAR_SLOT_BYTES);
        pipe_.InitBuffer(qIdxOff_, 1, AXPYI_TILE_LENGTH * sizeof(int32_t));
        // 下标极值/等步长判定的向量缓冲（与 dtype 无关，所有 dtype 都要分配）。
        pipe_.InitBuffer(qScanA_, 1, AXPYI_TILE_LENGTH * sizeof(float));
        pipe_.InitBuffer(qScanB_, 1, AXPYI_TILE_LENGTH * sizeof(float));
        pipe_.InitBuffer(qScanC_, 1, AXPYI_TILE_LENGTH * sizeof(float));
        pipe_.InitBuffer(qScanW_, 1, AXPYI_TILE_LENGTH * sizeof(float));
        pipe_.InitBuffer(qRed_, 1, AXPYI_SCALAR_SLOT_BYTES);
        // 整段扫写的分块缓冲（16KB 级，目标为官方推荐的 ≥16KB 大块搬运）。
        pipe_.InitBuffer(qChunk_, 1, AXPYI_SPAN_CHUNK * ELEM_BYTES);
        if constexpr (ELEM_BYTES == 2) {
            // fp16/bf16 的 fp32 计算缓冲（val、y 各一份）
            pipe_.InitBuffer(qF32A_, 1, AXPYI_TILE_LENGTH * sizeof(float));
            pipe_.InitBuffer(qF32B_, 1, AXPYI_TILE_LENGTH * sizeof(float));
        }
        // ySpan 是 FastPath 的整段读缓冲，所有 dtype 都必须分配。
        // 曾把此处放在 ELEM_BYTES == 4 分支内，导致 fp16 拿到未初始化的队列，
        // DataCopyPad 写越界 → ACL error 507035（2026-12-03 实测）。
        pipe_.InitBuffer(qYSpan_, 1, AXPYI_GATHER_SPAN_MAX * ELEM_BYTES);
    }

    __aicore__ inline void Process()
    {
        for (uint64_t ts = 0; ts < nnzCount_; ts += AXPYI_TILE_LENGTH) {
            uint32_t tn = static_cast<uint32_t>(
                (ts + AXPYI_TILE_LENGTH > nnzCount_) ? (nnzCount_ - ts) : AXPYI_TILE_LENGTH);
            ProcessTile(ts, tn);
        }
    }

private:
    __aicore__ inline void ProcessTile(uint64_t ts, uint32_t tn)
    {
        LocalTensor<int32_t> idxUb = qIdx_.AllocTensor<int32_t>();
        LocalTensor<T> valUb = qVal_.AllocTensor<T>();

        DataCopyPadParams pad = { false, 0, 0, 0 };
        DataCopyParams dpI = { 1, static_cast<uint16_t>(tn * sizeof(int32_t)), 0, 0 };
        DataCopyPad(idxUb, idxGm_[nnzStart_ + ts], dpI, pad);

        DataCopyParams dpV = { 1, static_cast<uint16_t>(tn * ELEM_BYTES), 0, 0 };
        DataCopyPad(valUb, valGm_[nnzStart_ + ts], dpV, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // 下标极值与等步长判定（向量化，见 ScanIdx）。
        int64_t minIdx = 0;
        int64_t maxIdx = 0;
        int64_t stride = 0;
        bool uniform = false;
        ScanIdx(tn, idxUb, minIdx, maxIdx, stride, uniform);

        if (minIdx < 0 || maxIdx >= static_cast<int64_t>(yLen_)) {
            // 越界下标：按任务书约束属调用方违约。此处静默跳过该 tile 的越界元素
            // 会掩盖错误，故整 tile 不写回，交由 host 侧前置校验拦截。
            qIdx_.FreeTensor(idxUb);
            qVal_.FreeTensor(valUb);
            return;
        }

        // fp32 且 tile 内下标等步长：优先整段连续扫写，其次跨步多块 DMA。
        bool written = false;
        if constexpr (ELEM_BYTES == 4) {
            if (uniform) {
#if AXPYI_SPAN_SWEEP
                written = SpanSweep(tn, minIdx, stride, valUb);
#endif
#if AXPYI_STRIDED_WRITE
                if (!written) {
                    written = StridedWrite(tn, minIdx, stride, valUb);
                }
#endif
            }
        }

        if (!written) {
            // bf16 无向量化 Cast，统一走 SlowPath 标量路径（正确性优先；
            // 基准点均为 fp32，故不影响性能表的口径）。
            if (!IS_BF16 && maxIdx - minIdx + 1 <= AXPYI_GATHER_SPAN_MAX) {
                FastPath(tn, minIdx, maxIdx, idxUb, valUb);
            } else {
                SlowPath(tn, idxUb, valUb);
            }
        }

        qIdx_.FreeTensor(idxUb);
        qVal_.FreeTensor(valUb);
    }

    // 下标极值 + 等步长判定（向量化）。
    // 逐元素标量 GetValue 扫描在 P8 上每核约 1.3 万次，与逐元素 DMA 同属
    // 「单次固定开销」量级；改成 Cast + Reduce 后每 tile 只需常数次向量操作。
    // 精度：仅当 yLen <= 2^24 时 int32 可被 fp32 精确表示，超限退回标量扫描。
    __aicore__ inline void ScanIdx(uint32_t tn, LocalTensor<int32_t> &idxUb,
                                   int64_t &minIdx, int64_t &maxIdx,
                                   int64_t &stride, bool &uniform)
    {
        stride = 0;
        uniform = false;
#if AXPYI_SCAN_VEC
        if (yLen_ != 0 && yLen_ <= (1ULL << 24) && tn >= 2) {
            LocalTensor<float> fRel = qScanA_.AllocTensor<float>();
            LocalTensor<float> fRamp = qScanB_.AllocTensor<float>();
            LocalTensor<float> fDiff = qScanC_.AllocTensor<float>();
            LocalTensor<float> fWork = qScanW_.AllocTensor<float>();
            LocalTensor<float> red = qRed_.AllocTensor<float>();

            Cast<float, int32_t>(fRel, idxUb, RoundMode::CAST_NONE, tn);
            ReduceMax(red, fRel, fWork, tn);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            float maxRaw = red.GetValue(0);
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);
            ReduceMin(red, fRel, fWork, tn);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            float minRaw = red.GetValue(0);
            SetFlag<HardEvent::S_V>(EVENT_ID7);
            WaitFlag<HardEvent::S_V>(EVENT_ID7);

            minIdx = static_cast<int64_t>(minRaw) - idxBase_;
            maxIdx = static_cast<int64_t>(maxRaw) - idxBase_;

            // 等步长：取前两元素之差作候选步长，用常量步长序列回比整个 tile。
            // 逐元素比对是正确性前提——只凭 min/max 跨度无法排除同跨度内的置换。
            float first = fRel.GetValue(0);
            float second = fRel.GetValue(1);
            float s0 = second - first;
            if (s0 >= 1.0f && s0 <= 4096.0f &&
                s0 == static_cast<float>(static_cast<int64_t>(s0))) {
                ArithProgression(fRamp, first, s0, tn);
                Sub(fDiff, fRel, fRamp, tn);
                Abs(fDiff, fDiff, tn);
                ReduceMax(red, fDiff, fWork, tn);
                SetFlag<HardEvent::V_S>(EVENT_ID7);
                WaitFlag<HardEvent::V_S>(EVENT_ID7);
                uniform = (red.GetValue(0) == 0.0f);
                stride = static_cast<int64_t>(s0);
            }

            qScanA_.FreeTensor(fRel);
            qScanB_.FreeTensor(fRamp);
            qScanC_.FreeTensor(fDiff);
            qScanW_.FreeTensor(fWork);
            qRed_.FreeTensor(red);
            return;
        }
#endif
        ScalarScan(tn, idxUb, minIdx, maxIdx, stride, uniform);
    }

    // 标量回退：yLen > 2^24（int32 无法被 fp32 精确表示）或 tn < 2 时使用。
    __aicore__ inline void ScalarScan(uint32_t tn, LocalTensor<int32_t> &idxUb,
                                      int64_t &minIdx, int64_t &maxIdx,
                                      int64_t &stride, bool &uniform)
    {
        int64_t mn = INT64_MAX;
        int64_t mx = INT64_MIN;
        int64_t s0 = 0;
        int64_t prev = 0;
        bool uni = (tn >= 2);
        for (uint32_t i = 0; i < tn; ++i) {
            int64_t v = static_cast<int64_t>(idxUb.GetValue(i)) - idxBase_;
            if (v < mn) { mn = v; }
            if (v > mx) { mx = v; }
            if (i == 0) {
                prev = v;
            } else {
                int64_t d = v - prev;
                if (i == 1) { s0 = d; }
                if (d != s0) { uni = false; }
                prev = v;
            }
        }
        if (tn == 1) {
            mn = mx = static_cast<int64_t>(idxUb.GetValue(0)) - idxBase_;
        }
        minIdx = mn;
        maxIdx = mx;
        stride = s0;
        uniform = uni && s0 > 0 && s0 <= 4096;
    }

    // 整段连续扫写：把「逐元素 4B 块」换成「16KB 连续块」。
    // 代价：搬运字节数放大为 span（= tn*s）而非 tn，但描述符数量从 2*tn 降到 2*ceil(span/chunk)。
    // 实测依据：4B 块 ~34ns/块（固定开销主导）；连续大块可达 GB/s 级，
    // 当 s 在 10–100 量级时前者远贵于后者。

#if AXPYI_ASSUME_SORTED_IDX
    // 有序假设下的整段回写：块内命中位置连续，直接就地改写 chunkUb 后整块写回。
    // 仅在该开关打开时参与编译，默认路径见 SpanFlushSlots。
    __aicore__ inline void SpanFlushDense(int64_t dstBase, int64_t k0, int64_t k1,
                                          int64_t s, int64_t c0,
                                          LocalTensor<T> &chunkUb,
                                          LocalTensor<T> &fVal,
                                          const DataCopyExtParams &dpr)
    {
        for (int64_t k = k0; k < k1; ++k) {
            uint32_t pos = static_cast<uint32_t>(k * s - c0);
            float v = chunkUb.GetValue(pos) + fVal.GetValue(static_cast<uint32_t>(k));
            chunkUb.SetValue(pos, v);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopyPad(yGm_[dstBase], chunkUb, dpr);
        PipeBarrier<PIPE_MTE3>();
    }
#endif

    // 只写回本块命中的位置，按 AXPYI_SCALAR_BATCH 分批，每批经 32B 槽跨步下发。
    // 与调用点同队列、同事件号，同步的发-等配对次序与原内联实现逐行一致。
    __aicore__ inline void SpanFlushSlots(int64_t base, int64_t k0, int64_t hits,
                                          int64_t s, int64_t c0,
                                          LocalTensor<T> &chunkUb,
                                          LocalTensor<T> &fVal,
                                          LocalTensor<T> &slot)
    {
        for (int64_t h = 0; h < hits; h += static_cast<int64_t>(AXPYI_SCALAR_BATCH)) {
            int64_t hn = hits - h;
            if (hn > static_cast<int64_t>(AXPYI_SCALAR_BATCH)) {
                hn = static_cast<int64_t>(AXPYI_SCALAR_BATCH);
            }
            for (int64_t j = 0; j < hn; ++j) {
                int64_t k = k0 + h + j;
                uint32_t pos = static_cast<uint32_t>(k * s - c0);
                float v = chunkUb.GetValue(pos) + fVal.GetValue(static_cast<uint32_t>(k));
                slot.SetValue(static_cast<uint32_t>(j) * SLOT_ELEMS, v);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID6);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID6);
            // 目的侧跨步 (s-1) 个元素；源侧是 32B 槽（硬件按 32B 步进，故 srcStride=0）。
            DataCopyExtParams dpw = { static_cast<uint16_t>(hn),
                static_cast<uint32_t>(ELEM_BYTES), 0,
                static_cast<uint32_t>((s - 1) * ELEM_BYTES), 0 };
            DataCopyPad(yGm_[base + (k0 + h) * s], slot, dpw);
            PipeBarrier<PIPE_MTE3>();
        }
    }

    __aicore__ inline bool SpanSweep(uint32_t tn, int64_t base, int64_t s,
                                     LocalTensor<T> &valUb)
    {
        if (tn < 32 || s < 2) {
            return false;
        }
        int64_t span = (static_cast<int64_t>(tn) - 1) * s + 1;
        // 分块长度取 s 的整数倍，保证每块内命中的 k 区间可整段算出，且边界不跨块。
        int64_t chunk = (AXPYI_SPAN_CHUNK / s) * s;
        if (chunk <= 0) {
            return false;  // s > 4096 时单块即可覆盖，跨步写回更划算
        }
        if (chunk > span) {
            chunk = span;
        }

        LocalTensor<T> fVal = qYOut_.AllocTensor<T>();
        LocalTensor<T> chunkUb = qChunk_.AllocTensor<T>();
        LocalTensor<T> slot = qSlot_.AllocTensor<T>();
        Muls(fVal, valUb, alpha_, tn);
        SetFlag<HardEvent::V_S>(EVENT_ID6);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);

        DataCopyPadExtParams<T> pad = { false, 0, 0, 0 };
        for (int64_t c0 = 0; c0 < span; c0 += chunk) {
            int64_t rest = span - c0;
            uint32_t len = static_cast<uint32_t>(chunk < rest ? chunk : rest);
            int64_t k0 = (c0 + s - 1) / s;
            int64_t k1 = (c0 + len - 1) / s + 1;
            if (k1 > static_cast<int64_t>(tn)) {
                k1 = tn;
            }
            if (k1 <= k0) {
                continue;  // 本块内无命中，整块不搬
            }
            DataCopyExtParams dpr = { 1, len * ELEM_BYTES, 0, 0, 0 };
            DataCopyPad(chunkUb, yGm_[base + c0], dpr, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            // 只写回本 tile 命中的位置，**不整段回写**（2026-12-08 评审修复）。
            // 分核按 nnz 位置切分，而 y 上的归属由下标「值」决定；xInd 未排序时
            // （例如偶数下标归 A 核、奇数下标归 B 核）两核 span 会重叠，
            // 整段回写会把本块起始时读到的旧快照覆盖到另一核刚累加的位置上 ——
            // 静默错值。FastPath 的 D-1 缺陷同因，已于 2026-12-06 改为只写命中位置，
            // 本路径当时漏改。AXPYI_ASSUME_SORTED_IDX=1 时恢复整段回写（需调用方保证有序）。
            int64_t hits = k1 - k0;
#if AXPYI_ASSUME_SORTED_IDX
            (void)hits;
            SpanFlushDense(base + c0, k0, k1, s, c0, chunkUb, fVal, dpr);
#else
            SpanFlushSlots(base, k0, hits, s, c0, chunkUb, fVal, slot);
#endif
        }

        qSlot_.FreeTensor(slot);
        qChunk_.FreeTensor(chunkUb);
        qYOut_.FreeTensor(fVal);
        return true;
    }

    // 等步长写回：y[base + k*s] += alpha * val[k]。
    // 把 tn 次单元素 DMA 压成 1 条跨步描述符 —— 这是写回侧唯一能降低
    // 「per-element 固定开销」的手段（槽数不变，变的只是下发次数）。
    // 正确性前提：① uniform 已由 ScanIdx 逐元素验证，tile 内下标恰为 base + k*s；
    //             ② 任务书要求下标唯一，故每个 y 位置只被命中一次，
    //                逐元素写与跨步整段写等价，无需原子累加。
    // 实测注意：SetAtomicAdd 仅对 DataCopy 生效，对 DataCopyPad 是静默无效的，
    // 而字节粒度跨步只能用 DataCopyPad —— 故本路径不走原子，改为「先读回再累加」。
    // 稠密窗口（s == 1）：整段读回 -> 向量乘加 -> 整段写回，共 2 条描述符。
    __aicore__ inline bool DenseWindowAdd(int64_t base, uint32_t tn,
                                          LocalTensor<T> &valUb)
    {
        if ((base % 8) != 0 || (tn % 8) != 0) {
            return false;
        }
        LocalTensor<T> yIn = qYIn_.AllocTensor<T>();
        LocalTensor<T> out = qYOut_.AllocTensor<T>();
        DataCopyExtParams dpr = { 1, static_cast<uint32_t>(tn * ELEM_BYTES), 0, 0, 0 };
        DataCopyPad(yIn, yGm_[base], dpr, { false, 0, 0, 0 });
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Muls(out, valUb, alpha_, tn);
        Add(out, yIn, out, tn);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        DataCopyPad(yGm_[base], out, dpr);
        PipeBarrier<PIPE_MTE3>();
        qYIn_.FreeTensor(yIn);
        qYOut_.FreeTensor(out);
        return true;
    }

    __aicore__ inline bool StridedWrite(uint32_t tn, int64_t base, int64_t s,
                                        LocalTensor<T> &valUb)
    {
        if (tn == 0 || s <= 0) {
            return false;
        }
        if (s == 1) {
            return DenseWindowAdd(base, tn, valUb);
        }
        // 跨步窗口：UB 侧/目的侧都以 32B 为块，步长不足 8 个元素时块会互相侵占。
        if (s < 8) {
            return false;
        }
        LocalTensor<float> fVal = qScanA_.AllocTensor<float>();
        LocalTensor<T> slot = qSlot_.AllocTensor<T>();
        Muls(fVal, valUb, alpha_, tn);
        SetFlag<HardEvent::V_S>(EVENT_ID6);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        // 一条跨步描述符把 tn 个 y 值读进各自的 32B 槽。
        DataCopyExtParams dpr = { static_cast<uint16_t>(tn),
            static_cast<uint32_t>(ELEM_BYTES),
            static_cast<uint32_t>((s - 1) * ELEM_BYTES), 0, 0 };
        DataCopyPad(slot, yGm_[base], dpr, { false, 0, 0, 0 });
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        for (uint32_t k = 0; k < tn; ++k) {
            float v = slot.GetValue(k * SLOT_ELEMS) + fVal.GetValue(k);
            slot.SetValue(k * SLOT_ELEMS, v);
        }
        qScanA_.FreeTensor(fVal);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopyExtParams dpw = { static_cast<uint16_t>(tn),
            static_cast<uint32_t>(ELEM_BYTES), 0,
            static_cast<uint32_t>((s - 1) * ELEM_BYTES), 0 };
        DataCopyPad(yGm_[base], slot, dpw);
        PipeBarrier<PIPE_MTE3>();
        qSlot_.FreeTensor(slot);
        return true;
    }

    // 下标跨度可容纳于 UB：整段搬 y，Gather 取数，向量乘加，32B 槽批量写回。
    __aicore__ inline void FastPath(uint32_t tn, int64_t minIdx, int64_t maxIdx,
        LocalTensor<int32_t> &idxUb, LocalTensor<T> &valUb)
    {
        LocalTensor<T> ySpan = qYSpan_.AllocTensor<T>();
        LocalTensor<T> yIn = qYIn_.AllocTensor<T>();
        LocalTensor<T> yOut = qYOut_.AllocTensor<T>();

        uint32_t span = static_cast<uint32_t>(maxIdx - minIdx + 1);
        DataCopyPadExtParams<T> padExt = { false, 0, 0, 0 };
        DataCopyExtParams dpY = { 1, span * ELEM_BYTES, 0, 0, 0 };
        DataCopyPad(ySpan, yGm_[minIdx], dpY, padExt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // 偏移：相对 ySpan 起始的字节偏移，与 Gather 的口径保持一致。
        LocalTensor<int32_t> idxOff = qIdxOff_.AllocTensor<int32_t>();
        Adds(idxOff, idxUb, static_cast<int32_t>(-minIdx - idxBase_), tn);
        Muls(idxOff, idxOff, static_cast<int32_t>(ELEM_BYTES), tn);
        LocalTensor<uint32_t> offU32 = idxOff.ReinterpretCast<uint32_t>();

        Gather(yIn, ySpan, offU32, 0, tn);

        ScaleAdd(yOut, yIn, valUb, tn);

        SetFlag<HardEvent::V_S>(EVENT_ID6);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        // D-1 fix: write back only the tn touched elements.
        StoreSlots(tn, idxUb, yOut);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);

        qYSpan_.FreeTensor(ySpan);
        qYIn_.FreeTensor(yIn);
        qYOut_.FreeTensor(yOut);
    }

    // 下标跨度超出 UB：逐元素标量读改写。正确性优先的通路。
    __aicore__ inline void SlowPath(uint32_t tn, LocalTensor<int32_t>& idxUb,
                                    LocalTensor<T>& valUb)
    {
        // A2 无 Scatter（dav_c220 为空桩）：按 32B 槽分批读-改-写。
        // 单元素 DMA 的 UB 侧必须 32B 对齐，故每元素独占一槽；
        // 每 AXPYI_SCALAR_BATCH 个元素只建一次同步链。
        LocalTensor<T> slot = qSlot_.AllocTensor<T>();
        DataCopyExtParams dp1 = { 1, static_cast<uint16_t>(ELEM_BYTES), 0, 0, 0 };
        DataCopyPadExtParams<T> pad1 = { false, 0, 0, 0 };
        for (uint32_t i = 0; i < tn; i += AXPYI_SCALAR_BATCH) {
            uint32_t kEnd = (i + AXPYI_SCALAR_BATCH < tn) ? (i + AXPYI_SCALAR_BATCH) : tn;
            for (uint32_t k = i; k < kEnd; ++k) {
                int64_t idx = static_cast<int64_t>(idxUb.GetValue(k)) - idxBase_;
                DataCopyPad(slot[(k - i) * SLOT_ELEMS], yGm_[idx], dp1, pad1);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            for (uint32_t k = i; k < kEnd; ++k) {
                uint32_t off = (k - i) * SLOT_ELEMS;
                float v = ElemToF32(valUb, k);
                T w = F32ToElem(v * alpha_ + ElemToF32(slot, off));
                slot.SetValue(off, w);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            for (uint32_t k = i; k < kEnd; ++k) {
                int64_t idx = static_cast<int64_t>(idxUb.GetValue(k)) - idxBase_;
                DataCopyPad(yGm_[idx], slot[(k - i) * SLOT_ELEMS], dp1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        qSlot_.FreeTensor(slot);
    }

    // ---- bf16 标量转换 ----
    // bicheng 后端既不支持 Cast<float, bfloat16_t>（报 not support bf16 type cast），
    // 也不支持 Cast<int32_t, int16_t>（报 no matching CastIntrinsicsImpl），
    // 故 bf16 不做向量化转换，统一走 SlowPath 逐元素路径，转换在标量域完成：
    //   bf16 -> f32：取 16 位左移 16 位即为 fp32（bf16 与 fp32 高 16 位同构）；
    //   f32 -> bf16：round-to-nearest-even 后取高 16 位。
    __aicore__ inline float ElemToF32(LocalTensor<T> &t, uint32_t off)
    {
        if constexpr (IS_BF16) {
            union { uint32_t u; float f; } c;
            c.u = static_cast<uint32_t>(t.template ReinterpretCast<uint16_t>().GetValue(off)) << 16;
            return c.f;
        } else {
            return static_cast<float>(t.GetValue(off));
        }
    }

    __aicore__ inline T F32ToElem(float f)
    {
        if constexpr (IS_BF16) {
            union { uint32_t u; float f; } c;
            c.f = f;
            c.u += 0x7FFFu + ((c.u >> 16) & 1u);   // RNE
            union { uint16_t h; T t; } d;
            d.h = static_cast<uint16_t>(c.u >> 16);
            return d.t;
        } else {
            return static_cast<T>(f);
        }
    }

    // yOut = yIn + alpha * val，按 dtype 分派累加精度。
    // FastPath 与 ComputeAndStore 共用本函数（codecheck「重复代码」：原为两处 14 行
    // 完全相同的内联代码）。抽取为纯代码搬移，运算顺序与 Cast 目标 dtype 不变。
    __aicore__ inline void ScaleAdd(LocalTensor<T> &yOut, LocalTensor<T> &yIn,
        LocalTensor<T> &valUb, uint32_t tn)
    {
        if constexpr (ELEM_BYTES == 4) {
            Muls(yOut, valUb, alpha_, tn);
            Add(yOut, yIn, yOut, tn);
        } else {
            LocalTensor<float> f32a = qF32A_.AllocTensor<float>();
            LocalTensor<float> f32b = qF32B_.AllocTensor<float>();
            Cast<float, T>(f32a, valUb, RoundMode::CAST_NONE, tn);
            Muls(f32a, f32a, alpha_, tn);
            Cast<float, T>(f32b, yIn, RoundMode::CAST_NONE, tn);
            Add(f32a, f32b, f32a, tn);
            Cast<T, float>(yOut, f32a, RoundMode::CAST_RINT, tn);
            qF32A_.FreeTensor(f32a);
            qF32B_.FreeTensor(f32b);
        }
    }

    // yOut = yIn + alpha * val，随后按 32B 槽批量写回。
    __aicore__ inline void ComputeAndStore(uint32_t tn, LocalTensor<int32_t> &idxUb,
        LocalTensor<T> &valUb, LocalTensor<T> &yIn, LocalTensor<T> &yOut)
    {
        ScaleAdd(yOut, yIn, valUb, tn);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreSlots(tn, idxUb, yOut);
    }

    // 32B 槽批量写回：每个稀疏元素占一个独立 32B 槽，攒够一批后逐元素 DataCopyPad。
    // 源槽独立对齐是 DataCopyPad 单元素写的硬约束（见 scatter/arch22 同名机制）。
    __aicore__ inline void StoreSlots(uint32_t tn, LocalTensor<int32_t> &idxUb,
        LocalTensor<T> &yOut)
    {
        LocalTensor<T> slot = qSlot_.AllocTensor<T>();
        for (uint32_t i = 0; i < tn; ++i) {
            uint32_t s = i % AXPYI_SCALAR_BATCH;
            int64_t idx = static_cast<int64_t>(idxUb.GetValue(i)) - idxBase_;
            for (uint32_t k = 0; k < SLOT_ELEMS; ++k) {
                slot.SetValue(s * SLOT_ELEMS + k, yOut.GetValue(i));
            }
            if (s + 1 == AXPYI_SCALAR_BATCH || i + 1 == tn) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                uint32_t base = i - s;
                for (uint32_t j = 0; j <= s; ++j) {
                    int64_t tgt = static_cast<int64_t>(idxUb.GetValue(base + j)) - idxBase_;
                    DataCopyParams dp = { 1, static_cast<uint16_t>(ELEM_BYTES), 0, 0 };
                    DataCopyPad(yGm_[tgt], slot[j * SLOT_ELEMS], dp);
                }
            }
        }
        qSlot_.FreeTensor(slot);
    }

private:
    TPipe pipe_;
    uint32_t blockIdx_ = 0;
    uint64_t nnz_ = 0;
    uint64_t yLen_ = 0;
    uint32_t nnzPerCore_ = 0;
    uint64_t nnzStart_ = 0;
    uint64_t nnzCount_ = 0;
    int32_t idxBase_ = 0;
    float alpha_ = 1.0f;

    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<T> valGm_;
    GlobalTensor<T> yGm_;

    TQue<TPosition::VECIN, 1> qIdx_;
    TQue<TPosition::VECIN, 1> qVal_;
    TQue<TPosition::VECIN, 1> qYIn_;
    TQue<TPosition::VECOUT, 1> qYOut_;
    TQue<TPosition::VECOUT, 1> qSlot_;
    TQue<TPosition::VECCALC, 1> qIdxOff_;
    TQue<TPosition::VECCALC, 1> qYSpan_;
    TQue<TPosition::VECCALC, 1> qF32A_;
    TQue<TPosition::VECCALC, 1> qF32B_;
    TQue<TPosition::VECCALC, 1> qScanA_;
    TQue<TPosition::VECCALC, 1> qScanB_;
    TQue<TPosition::VECCALC, 1> qScanC_;
    TQue<TPosition::VECCALC, 1> qScanW_;
    TQue<TPosition::VECCALC, 1> qRed_;
    TQue<TPosition::VECCALC, 1> qChunk_;
};

// ---------------------------------------------------------------------------
// Kernel 入口
// ---------------------------------------------------------------------------

__global__ __aicore__ void axpyi_kernel_fp32(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
    AxpyiTilingData tiling, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAxpyi<float, 4> op;
    op.Init(xVal, xInd, y, tiling, alpha);
    op.Process();
}

__global__ __aicore__ void axpyi_kernel_fp16(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
    AxpyiTilingData tiling, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAxpyi<half, 2> op;
    op.Init(xVal, xInd, y, tiling, alpha);
    op.Process();
}

// bf16：二进制上与 fp32 的高 16 位同构，但 arch22 的 bisheng 不提供
// Cast<float, bfloat16_t>，故转换走 acsparse 侧位拼接实现（见 Bf16ToF32/F32ToBf16）。
__global__ __aicore__ void axpyi_kernel_bf16(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
    AxpyiTilingData tiling, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAxpyi<bfloat16_t, 2> op;
    op.Init(xVal, xInd, y, tiling, alpha);
    op.Process();
}

// ---------------------------------------------------------------------------
// Host 侧启动入口
// ---------------------------------------------------------------------------

void axpyi_kernel_do(GM_ADDR xVal, GM_ADDR xInd, GM_ADDR y,
    const AxpyiTilingData &tiling, float alpha,
    uint32_t blockNum, aclDataType valueType, void *stream)
{
    switch (valueType) {
        case ACL_FLOAT:
            axpyi_kernel_fp32<<<blockNum, nullptr, stream>>>(xVal, xInd, y, tiling, alpha);
            break;
        case ACL_FLOAT16:
            axpyi_kernel_fp16<<<blockNum, nullptr, stream>>>(xVal, xInd, y, tiling, alpha);
            break;
        case ACL_BF16:
            axpyi_kernel_bf16<<<blockNum, nullptr, stream>>>(xVal, xInd, y, tiling, alpha);
            break;
        default:
            // host 校验链已限定三 dtype，default 不达；显式报错而非静默不发射。
            fprintf(stderr, "aclsparseAxpyi: unsupported valueType %d, kernel not launched\n",
                static_cast<int>(valueType));
            break;
    }
}
