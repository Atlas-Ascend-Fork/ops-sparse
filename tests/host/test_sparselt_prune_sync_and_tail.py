# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regression tests for sparseLt arch35 prune_kernel.cpp sync barriers and tail alignment."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRUNE_KERNEL = ROOT / "sparseLt/prune/arch35/prune_kernel.cpp"

STUB_KERNEL_H = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#define __aicore__
#define __global__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(x)
using GM_ADDR = uint8_t*;

struct FakeFp16 {
    float v = 0.0f;
    constexpr FakeFp16() = default;
    constexpr explicit FakeFp16(float x) : v(x) {}
    constexpr explicit FakeFp16(int x) : v(static_cast<float>(x)) {}
    explicit operator float() const { return v; }
};
#define __fp16 FakeFp16
#define __bf16 uint16_t
using bfloat16_t = uint16_t;

static int g_syncErrors = 0;
static int g_alignErrors = 0;
static uint64_t g_opSeq = 0;

struct BufState {
    uint8_t* base = nullptr;
    size_t size = 0;
    bool mte2DirtyV = false;
    bool mte2DirtyS = false;
    bool vDirtyV = false;
    bool vDirtyS = false;
    bool vDirtyMte3 = false;
    bool sDirtyV = false;
    bool sDirtyMte3 = false;
    bool mte3DirtyMte2 = false;
    uint64_t mte2WriteSeq = 0;
    uint64_t vWriteSeq = 0;
    uint64_t sWriteSeq = 0;
    uint64_t mte3ReadSeq = 0;
};

static std::vector<BufState*> g_bufs;

namespace AscendC {
constexpr int PIPE_V = 1;
constexpr int PIPE_MTE2 = 2;
constexpr int PIPE_MTE3 = 3;
constexpr int PIPE_S = 4;

enum class HardEvent {
    MTE2_V = 0,
    MTE2_S = 1,
    V_S = 2,
    S_V = 3,
    V_MTE3 = 4,
    S_MTE3 = 5,
    MTE3_MTE2 = 6,
};
constexpr size_t kNumHardEvents = 7;
constexpr int kMaxEventIds = 8;

struct PendingEventSlot {
    bool armed = false;
    uint64_t snapshotSeq = 0;
    std::vector<BufState*> syncedBufs;
};

static PendingEventSlot g_pendingEvents[kNumHardEvents][kMaxEventIds];

static void ResetTrackers() {
    g_bufs.clear();
    g_syncErrors = 0;
    g_alignErrors = 0;
    g_opSeq = 0;
    for (size_t e = 0; e < kNumHardEvents; ++e) {
        for (int id = 0; id < kMaxEventIds; ++id) {
            g_pendingEvents[e][id] = PendingEventSlot{};
        }
    }
}

static void CheckNoDanglingEvents() {
    for (size_t e = 0; e < kNumHardEvents; ++e) {
        for (int id = 0; id < kMaxEventIds; ++id) {
            if (g_pendingEvents[e][id].armed) {
                std::printf("SYNC_ERR: dangling SetFlag without WaitFlag (ev=%zu, id=%d)\n", e, id);
                g_syncErrors++;
            }
        }
    }
}

enum class TPosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_ROUND };

struct DataCopyExtParams {
    uint32_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad;
    uint8_t leftPadding;
    uint8_t rightPadding;
    T paddingValue;
};

template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    uint64_t len = 0;
    void SetGlobalBuffer(T* p, uint64_t n) { ptr = p; len = n; }
    GlobalTensor<T> operator[](int64_t off) const {
        if (off < 0 || static_cast<uint64_t>(off) > len) {
            std::printf("SYNC_ERR: GlobalTensor slice OOB off=%lld len=%llu\n",
                        static_cast<long long>(off), static_cast<unsigned long long>(len));
            g_syncErrors++;
            return GlobalTensor<T>{ptr, 0};
        }
        return GlobalTensor<T>{ptr + off, len - static_cast<uint64_t>(off)};
    }
};

template <typename T>
struct LocalTensor {
    BufState* state = nullptr;
    size_t byteOffset = 0;

    T* Raw() const { return reinterpret_cast<T*>(state->base + byteOffset); }

    LocalTensor<T> operator[](int64_t idx) const {
        return LocalTensor<T>{state, byteOffset + static_cast<size_t>(idx) * sizeof(T)};
    }

    T GetValue(int64_t idx) const {
        if (byteOffset + (static_cast<size_t>(idx) + 1u) * sizeof(T) > state->size) {
            std::printf("SYNC_ERR: LocalTensor::GetValue OOB idx=%lld\n", static_cast<long long>(idx));
            g_syncErrors++;
        }
        if (state->mte2DirtyS) {
            std::printf("SYNC_ERR: PIPE_S GetValue before MTE2_S sync\n");
            g_syncErrors++;
        }
        if (state->vDirtyS) {
            std::printf("SYNC_ERR: PIPE_S GetValue before V_S sync\n");
            g_syncErrors++;
        }
        return Raw()[idx];
    }

    void SetValue(int64_t idx, T v) {
        if (byteOffset + (static_cast<size_t>(idx) + 1u) * sizeof(T) > state->size) {
            std::printf("SYNC_ERR: LocalTensor::SetValue OOB idx=%lld\n", static_cast<long long>(idx));
            g_syncErrors++;
        }
        if (state->mte2DirtyS) {
            std::printf("SYNC_ERR: PIPE_S SetValue before MTE2_S sync\n");
            g_syncErrors++;
        }
        if (state->vDirtyS) {
            std::printf("SYNC_ERR: PIPE_S SetValue before V_S sync\n");
            g_syncErrors++;
        }
        Raw()[idx] = v;
        state->sDirtyV = true;
        state->sDirtyMte3 = true;
        state->sWriteSeq = ++g_opSeq;
    }
};

template <TPosition P>
struct TBuf {
    std::vector<uint8_t> storage;
    BufState state;
    template <typename T>
    LocalTensor<T> Get() {
        return LocalTensor<T>{&state, 0};
    }
};

struct TPipe {
    template <TPosition P>
    void InitBuffer(TBuf<P>& buf, uint32_t bytes) {
        buf.storage.assign(bytes + 64, 0);
        buf.state = BufState{buf.storage.data(), bytes};
        g_bufs.push_back(&buf.state);
    }
};

template <int Pipe>
inline void PipeBarrier() {
    if constexpr (Pipe == PIPE_V) {
        for (auto* s : g_bufs) {
            s->vDirtyV = false;
        }
    } else if constexpr (Pipe == PIPE_MTE2) {
        // PIPE_MTE2 barrier only orders MTE2->MTE2, NOT MTE2->V or MTE2->S.
    }
}

template <HardEvent E>
inline void SetFlag(int eventId) {
    const size_t evIdx = static_cast<size_t>(E);
    if (evIdx >= kNumHardEvents || eventId < 0 || eventId >= kMaxEventIds) {
        std::printf("SYNC_ERR: SetFlag invalid HardEvent/eventId (%zu, %d)\n", evIdx, eventId);
        g_syncErrors++;
        return;
    }
    PendingEventSlot& slot = g_pendingEvents[evIdx][eventId];
    if (slot.armed) {
        std::printf("SYNC_ERR: duplicate SetFlag without WaitFlag (ev=%zu, id=%d)\n", evIdx, eventId);
        g_syncErrors++;
    }
    slot.armed = true;
    slot.snapshotSeq = g_opSeq;
    slot.syncedBufs.clear();
    // Bind only buffers that have the matching producer-pipe dirty bit set at SetFlag time.
    for (auto* s : g_bufs) {
        bool match = false;
        if constexpr (E == HardEvent::MTE2_V) { match = s->mte2DirtyV; }
        else if constexpr (E == HardEvent::MTE2_S) { match = s->mte2DirtyS; }
        else if constexpr (E == HardEvent::V_S) { match = s->vDirtyS; }
        else if constexpr (E == HardEvent::S_V) { match = s->sDirtyV; }
        else if constexpr (E == HardEvent::V_MTE3) { match = s->vDirtyMte3; }
        else if constexpr (E == HardEvent::S_MTE3) { match = s->sDirtyMte3; }
        else if constexpr (E == HardEvent::MTE3_MTE2) { match = s->mte3DirtyMte2; }
        if (match) {
            slot.syncedBufs.push_back(s);
        }
    }
}

template <HardEvent E>
inline void WaitFlag(int eventId) {
    const size_t evIdx = static_cast<size_t>(E);
    if (evIdx >= kNumHardEvents || eventId < 0 || eventId >= kMaxEventIds) {
        std::printf("SYNC_ERR: WaitFlag invalid HardEvent/eventId (%zu, %d)\n", evIdx, eventId);
        g_syncErrors++;
        return;
    }
    PendingEventSlot& slot = g_pendingEvents[evIdx][eventId];
    if (!slot.armed) {
        std::printf("SYNC_ERR: WaitFlag without matching SetFlag (ev=%zu, id=%d)\n", evIdx, eventId);
        g_syncErrors++;
        return;
    }
    const uint64_t snap = slot.snapshotSeq;
    for (auto* s : slot.syncedBufs) {
        if constexpr (E == HardEvent::MTE2_V) {
            if (s->mte2WriteSeq <= snap) { s->mte2DirtyV = false; }
        } else if constexpr (E == HardEvent::MTE2_S) {
            if (s->mte2WriteSeq <= snap) { s->mte2DirtyS = false; }
        } else if constexpr (E == HardEvent::V_S) {
            if (s->vWriteSeq <= snap) { s->vDirtyS = false; }
        } else if constexpr (E == HardEvent::S_V) {
            if (s->sWriteSeq <= snap) { s->sDirtyV = false; }
        } else if constexpr (E == HardEvent::V_MTE3) {
            if (s->vWriteSeq <= snap) { s->vDirtyMte3 = false; }
        } else if constexpr (E == HardEvent::S_MTE3) {
            if (s->sWriteSeq <= snap) { s->sDirtyMte3 = false; }
        } else if constexpr (E == HardEvent::MTE3_MTE2) {
            if (s->mte3ReadSeq <= snap) { s->mte3DirtyMte2 = false; }
        }
    }
    slot.armed = false;
    slot.syncedBufs.clear();
}

template <typename T>
inline void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src,
                        const DataCopyExtParams& p, const DataCopyPadExtParams<T>&) {
    if (dst.state->mte3DirtyMte2) {
        std::printf("SYNC_ERR: PIPE_MTE2 DataCopyPad overwrote buffer before MTE3_MTE2 sync\n");
        g_syncErrors++;
    }
    const uint32_t natBytes = ((p.blockLen + 31u) / 32u) * 32u;
    const uint32_t ubStrideBytes = natBytes + p.dstStride * 32u;
    const uint32_t gmStrideBytes = p.blockLen + p.srcStride;
    for (uint32_t r = 0; r < p.blockCount; ++r) {
        const size_t ubOff = dst.byteOffset + static_cast<size_t>(r) * ubStrideBytes;
        const size_t gmOff = static_cast<size_t>(r) * gmStrideBytes;
        if (ubOff + p.blockLen > dst.state->size || gmOff + p.blockLen > src.len * sizeof(T)) {
            std::printf("SYNC_ERR: GM->UB DataCopyPad OOB\n");
            g_syncErrors++;
            return;
        }
        std::memcpy(dst.state->base + ubOff,
                    reinterpret_cast<const uint8_t*>(src.ptr) + gmOff,
                    p.blockLen);
    }
    dst.state->mte2DirtyV = true;
    dst.state->mte2DirtyS = true;
    dst.state->mte2WriteSeq = ++g_opSeq;
}

template <typename T>
inline void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyExtParams& p) {
    if (src.state->vDirtyMte3) {
        std::printf("SYNC_ERR: PIPE_MTE3 DataCopyPad before V_MTE3 sync\n");
        g_syncErrors++;
    }
    if (src.state->sDirtyMte3) {
        std::printf("SYNC_ERR: PIPE_MTE3 DataCopyPad before S_MTE3 sync\n");
        g_syncErrors++;
    }
    const uint32_t natBytes = ((p.blockLen + 31u) / 32u) * 32u;
    const uint32_t ubStrideBytes = natBytes + p.srcStride * 32u;
    const uint32_t gmStrideBytes = p.blockLen + p.dstStride;
    for (uint32_t r = 0; r < p.blockCount; ++r) {
        const size_t ubOff = src.byteOffset + static_cast<size_t>(r) * ubStrideBytes;
        const size_t gmOff = static_cast<size_t>(r) * gmStrideBytes;
        if (ubOff + p.blockLen > src.state->size || gmOff + p.blockLen > dst.len * sizeof(T)) {
            std::printf("SYNC_ERR: UB->GM DataCopyPad OOB\n");
            g_syncErrors++;
            return;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst.ptr) + gmOff,
                    src.state->base + ubOff,
                    p.blockLen);
    }
    src.state->mte3DirtyMte2 = true;
    src.state->mte3ReadSeq = ++g_opSeq;
}

template <typename T>
inline void Abs(LocalTensor<T> dst, LocalTensor<T> src, int32_t count) {
    if (src.state->mte2DirtyV) {
        std::printf("SYNC_ERR: PIPE_V Abs before MTE2_V sync\n");
        g_syncErrors++;
    }
    if (src.state->vDirtyV || dst.state->vDirtyV) {
        std::printf("SYNC_ERR: PIPE_V Abs before PipeBarrier<PIPE_V>\n");
        g_syncErrors++;
    }
    for (int32_t i = 0; i < count; ++i) {
        dst.Raw()[i] = std::fabs(src.Raw()[i]);
    }
    dst.state->vDirtyV = true;
    dst.state->vDirtyS = true;
    dst.state->vDirtyMte3 = true;
    dst.state->vWriteSeq = ++g_opSeq;
}

template <typename T>
inline void Duplicate(LocalTensor<T> dst, T val, int32_t count) {
    if (dst.byteOffset % 32u != 0u) {
        std::printf("ALIGN_ERR: Duplicate UB byteOffset=%zu not 32B-aligned\n", dst.byteOffset);
        g_alignErrors++;
    }
    if (dst.state->vDirtyV) {
        std::printf("SYNC_ERR: PIPE_V Duplicate before PipeBarrier<PIPE_V>\n");
        g_syncErrors++;
    }
    for (int32_t i = 0; i < count; ++i) {
        dst.Raw()[i] = val;
    }
    dst.state->vDirtyV = true;
    dst.state->vDirtyS = true;
    dst.state->vDirtyMte3 = true;
    dst.state->vWriteSeq = ++g_opSeq;
}

template <typename T>
inline void Mul(LocalTensor<T> dst, LocalTensor<T> src0, LocalTensor<T> src1, int32_t count) {
    if (src0.state->mte2DirtyV || src1.state->mte2DirtyV) {
        std::printf("SYNC_ERR: PIPE_V Mul before MTE2_V sync\n");
        g_syncErrors++;
    }
    if (src0.state->sDirtyV || src1.state->sDirtyV) {
        std::printf("SYNC_ERR: PIPE_V Mul before S_V sync\n");
        g_syncErrors++;
    }
    if (src0.state->vDirtyV || src1.state->vDirtyV || dst.state->vDirtyV) {
        std::printf("SYNC_ERR: PIPE_V Mul before PipeBarrier<PIPE_V>\n");
        g_syncErrors++;
    }
    for (int32_t i = 0; i < count; ++i) {
        dst.Raw()[i] = src0.Raw()[i] * src1.Raw()[i];
    }
    dst.state->vDirtyV = true;
    dst.state->vDirtyS = true;
    dst.state->vDirtyMte3 = true;
    dst.state->vWriteSeq = ++g_opSeq;
}

template <typename DstT, typename SrcT>
inline void Cast(LocalTensor<DstT> dst, LocalTensor<SrcT> src, RoundMode, int32_t count) {
    if (src.state->mte2DirtyV) {
        std::printf("SYNC_ERR: PIPE_V Cast before MTE2_V sync\n");
        g_syncErrors++;
    }
    if (src.state->vDirtyV || dst.state->vDirtyV) {
        std::printf("SYNC_ERR: PIPE_V Cast before PipeBarrier<PIPE_V>\n");
        g_syncErrors++;
    }
    for (int32_t i = 0; i < count; ++i) {
        dst.Raw()[i] = static_cast<DstT>(src.Raw()[i]);
    }
    dst.state->vDirtyV = true;
    dst.state->vDirtyS = true;
    dst.state->vDirtyMte3 = true;
    dst.state->vWriteSeq = ++g_opSeq;
}

inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetBlockNum() { return 1; }
} // namespace AscendC
"""

STUB_INTERNAL_H = r"""
#pragma once
#include <cstdint>
constexpr int32_t SPLT_UB_ALIGN_BYTES = 32;
constexpr int32_t SPLT_TILE_SIZE_FP32 = 2;
constexpr int32_t SPLT_TILE_SIZE_FP16 = 4;
constexpr int32_t SPLT_TILE_CONFIGS_2X2 = 2;
constexpr int32_t SPLT_TILE_CONFIGS_4X4 = 90;
constexpr int32_t SPLT_PRUNE_ALG_STRIP = 0;
constexpr int32_t SPLT_PRUNE_ALG_TILE = 1;
constexpr int32_t SPLT_DTYPE_FP32 = 0;
constexpr int32_t SPLT_DTYPE_FP16 = 1;
constexpr int32_t SPLT_DTYPE_BF16 = 2;
constexpr int32_t SPLT_DTYPE_INT8 = 3;
struct AclsparseltTilingData {
    int32_t m;
    int32_t k;
    int32_t ld;
    int32_t pruneAlongRow;
    int32_t pruneAlg;
    int32_t chunkM;
};
"""

DRIVER = r"""
#include <cassert>

int main() {
    // 1. RowView STRIP FP32 with odd k=5 (groups*groupSize=4, byteOffset=16 -> unaligned for Duplicate!)
    {
        AscendC::ResetTrackers();
        std::vector<float> in = {1.0f, -5.0f, 3.0f, 2.0f, 9.0f,
                                 -4.0f, 4.0f, 0.5f, -0.5f, 7.0f};
        std::vector<float> out(in.size(), -99.0f);
        AclsparseltTilingData td{2, 5, 5, 1, SPLT_PRUNE_ALG_STRIP, 0};
        SpltPruneImpl<float>(reinterpret_cast<GM_ADDR>(in.data()),
                             reinterpret_cast<GM_ADDR>(out.data()), td);
        AscendC::CheckNoDanglingEvents();
        assert(g_syncErrors == 0);
        assert(g_alignErrors == 0);
        // Row 0: [1,-5] -> [0,-5], [3,2] -> [3,0], tail [9] -> [0]
        assert(out[0] == 0.0f && out[1] == -5.0f && out[2] == 3.0f && out[3] == 0.0f && out[4] == 0.0f);
        // Row 1: [-4,4] tie keeps lower -> [-4,0], [0.5,-0.5] tie keeps lower -> [0.5,0], tail [7] -> [0]
        assert(out[5] == -4.0f && out[6] == 0.0f && out[7] == 0.5f && out[8] == 0.0f && out[9] == 0.0f);
    }

    // 2. RowView STRIP FP16 (2:4 with odd tail k=6 -> exercises Cast/Abs/Mul/Cast V->V PipeBarrier<PIPE_V> chain)
    {
        AscendC::ResetTrackers();
        std::vector<FakeFp16> in = {
            FakeFp16(1.0f), FakeFp16(-6.0f), FakeFp16(4.0f), FakeFp16(-2.0f), FakeFp16(9.0f), FakeFp16(-8.0f),
            FakeFp16(3.0f), FakeFp16(3.0f), FakeFp16(-3.0f), FakeFp16(1.0f), FakeFp16(5.0f), FakeFp16(2.0f),
        };
        std::vector<FakeFp16> out(in.size(), FakeFp16(-99.0f));
        AclsparseltTilingData td{2, 6, 6, 1, SPLT_PRUNE_ALG_STRIP, 0};
        SpltPruneImpl<FakeFp16>(reinterpret_cast<GM_ADDR>(in.data()),
                                reinterpret_cast<GM_ADDR>(out.data()), td);
        AscendC::CheckNoDanglingEvents();
        assert(g_syncErrors == 0);
        assert(g_alignErrors == 0);
        // Row 0: [-6, 4] kept in group 0, tail [9, -8] -> [0, 0]
        assert(out[0].v == 0.0f && out[1].v == -6.0f && out[2].v == 4.0f && out[3].v == 0.0f &&
               out[4].v == 0.0f && out[5].v == 0.0f);
        // Row 1: tie keeps lower indices [0, 1] -> [3, 3, 0, 0], tail -> [0, 0]
        assert(out[6].v == 3.0f && out[7].v == 3.0f && out[8].v == 0.0f && out[9].v == 0.0f &&
               out[10].v == 0.0f && out[11].v == 0.0f);
    }

    // 3. RowView TILE FP32 (tests MTE2_S before SpltPruneTile GetValue)
    {
        AscendC::ResetTrackers();
        std::vector<float> in = {1.0f, 4.0f, 3.0f, 2.0f};
        std::vector<float> out(4, -99.0f);
        AclsparseltTilingData td{2, 2, 2, 1, SPLT_PRUNE_ALG_TILE, 0};
        SpltPruneImpl<float>(reinterpret_cast<GM_ADDR>(in.data()),
                             reinterpret_cast<GM_ADDR>(out.data()), td);
        AscendC::CheckNoDanglingEvents();
        assert(g_syncErrors == 0);
        assert(g_alignErrors == 0);
        // Anti-diagonal (4+3=7) beats main diagonal (1+2=3)
        assert(out[0] == 0.0f && out[1] == 4.0f && out[2] == 3.0f && out[3] == 0.0f);
    }

    // 4. ColView STRIP FP32 (tests SpltPruneLoadRowBlockChunk MTE2_S before scalar GetValue)
    {
        AscendC::ResetTrackers();
        std::vector<float> in = {2.0f, 5.0f, 6.0f, 1.0f};
        std::vector<float> out(4, -99.0f);
        AclsparseltTilingData td{2, 2, 2, 0, SPLT_PRUNE_ALG_STRIP, 16};
        SpltPruneImpl<float>(reinterpret_cast<GM_ADDR>(in.data()),
                             reinterpret_cast<GM_ADDR>(out.data()), td);
        AscendC::CheckNoDanglingEvents();
        assert(g_syncErrors == 0);
        assert(g_alignErrors == 0);
        // Col 0: [2, 6] -> [0, 6]; Col 1: [5, 1] -> [5, 0]
        assert(out[0] == 0.0f && out[1] == 5.0f && out[2] == 6.0f && out[3] == 0.0f);
    }

    std::printf("ALL_PRUNE_SYNC_ALIGN_PASS\n");
    return 0;
}
"""


@pytest.mark.parametrize("opt", ["-O0", "-O2"])
def test_sparselt_prune_cross_pipe_sync_and_tail_alignment(opt, tmp_path):
    """Compile real prune_kernel.cpp helpers and verify MTE2/V/S sync and 32B Duplicate alignment."""
    compiler = shutil.which("g++")
    assert compiler is not None, "g++ is required for sparseLt prune kernel host regression test"
    inc = tmp_path / "inc"
    (inc / "log").mkdir(parents=True)
    (inc / "shared").mkdir(parents=True)
    (inc / "log/log.h").write_text("#pragma once\n#define OP_LOGE(tag, fmt, ...)\n", encoding="utf-8")
    (inc / "kernel_operator.h").write_text(STUB_KERNEL_H, encoding="utf-8")
    (inc / "shared/aclsparselt_internal.h").write_text(STUB_INTERNAL_H, encoding="utf-8")
    (inc / "prune_kernel.h").write_text("#pragma once\n", encoding="utf-8")

    src = PRUNE_KERNEL.read_text(encoding="utf-8")
    cut = src.index("// --- prune ---")
    tu = tmp_path / "test_prune_kernel.cpp"
    tu.write_text(src[:cut] + DRIVER, encoding="utf-8")
    exe = tmp_path / "test_prune_kernel"
    comp = subprocess.run(
        [compiler, "-std=c++17", opt, "-I" + str(inc), str(tu), "-o", str(exe)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stdout + comp.stderr
    res = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "ALL_PRUNE_SYNC_ALIGN_PASS" in res.stdout
