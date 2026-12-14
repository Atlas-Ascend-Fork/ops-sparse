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

#ifndef AXPYI_TILING_DATA_H_
#define AXPYI_TILING_DATA_H_

#include <stdint.h>
#include <unistd.h>

#ifndef __gm__
#define __gm__
#endif

// 单次搬入 UB 的 nnz 元素数。取值使 idx(4B)+val(4B)+yIn(4B)+yOut(4B) 四个 tile 缓冲区
// 合计约 4*1024*4 = 16 KiB，远小于 arch22 单核 UB 容量（192 KiB），留足 DataCopyPad
// 的 32B 对齐余量与其他队列开销。
#define AXPYI_TILE_LENGTH 1024

// 单核最少处理元素数：nnz 很小时减少活跃核数，避免每核固定开销（核启动/事件同步）
// 吃掉全部时间预算。
// 取 16：每核 16 元素已足够摊平启动开销。早期取 512，会让 1K 规模只开到 2 个核，
// 实测 P1（yLen 100K / nnz 1K）因此慢约 30 倍。host 侧必须引用本宏，
// 不得再写裸字面量（2026-12-08 评审指出宏与实现不一致）。
#define AXPYI_MIN_NNZ_PER_CORE 16

// y 随机下标访问走 Gather 快路径的判定阈值：tile 内 (maxIdx-minIdx+1) 不超过该值时，
// 一次性搬入整段 y 再用 Gather 取数；超过则退化为标量读写路径（正确但慢）。
// 32000 * 4B = 128 KiB，仍受 UB 约束。
#define AXPYI_GATHER_SPAN_MAX 8000

// 标量写回时的独立源槽字节数：DataCopyPad 的单元素写要求源地址独立占满一个 32B 槽，
// 批量攒够 AXPYI_SCALAR_BATCH 个槽后一次下发，摊薄事件开销。
#define AXPYI_SCALAR_SLOT_BYTES 32
// 32B 槽的批量深度。取整 tile 长度（1024）：槽缓冲可一次容纳整 tile，
// SlowPath 的 PipeBarrier<PIPE_ALL> 从每 64 元素一次降到每 tile 一次。
#define AXPYI_SCALAR_BATCH 1024

// Tiling 数据按值随 kernel 参数传递，无需 device 侧缓冲区。
struct AxpyiTilingData {
    uint64_t nnz;          // 稀疏非零元个数
    uint64_t yLen;         // 稠密向量长度（越界防护用）
    uint32_t nnzPerCore;   // 每核处理的元素数
    int32_t idxBase;       // 0 或 1
    uint32_t reserved;     // 保持 8 字节对齐，避免不同编译器下的结构体尺寸差异
};

#endif // AXPYI_TILING_DATA_H_
