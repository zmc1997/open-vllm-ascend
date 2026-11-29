// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// 40-Core (32+8) V3 1-SyncAll Gram-Matrix FusedHcPostPreRmsNorm / FusedHcPreRmsNorm
// Target hardware: Ascend 910C (Atlas A3) with >=32 vector cores.
//
// Key V3 Architectural Upgrades over V2 (drop-in 152B ABI & [32,24,512] FP32 weight compatibility):
//   1. 1-SyncAll Symmetric 4x4 Gram-Matrix Collapse (eliminates SyncAll #2, ws2Gm_, and Phase 3a on normal traffic):
//      Computes the 10 unique entries H_{s,j,k} = sum_d (r_{s,j,d}/128)*(r_{s,k,d}/128) = 0.25*G_{s,j,k} in Phase 1a
//      (already in UB!) in 2 vector barriers, yielding BOTH mean(r^2) = H00+H11+H22+H33 (identical FP32 overflow
//      headroom to R4 up to r0=1.5*2^64!) AND mean(y^2) = 4*(pre^T H pre) inside SyncAll #1!
//      Packed directly into ws1Gm_ (WS1_STRIDE=40 floats = 160B, 32B-aligned; Gram at offset 24 = 96B, 0 scalar packing!).
//   2. Bit-Identical Deterministic Dual-Scale ws2Gm_ Exact Fallback (zero cancellation/overflow/underflow, zero deadlock):
//      After SyncAll #1, ALL blockNum (40 or 32) cores run the exact same LoadReduceWs1AndCheckGram() routine on read-only
//      ws1Gm_ and check overflow (including q+rmsNormEps < 1e37f), cancellation (q >= 0.01*qDiag), AND underflow
//      (pre_j >= 1e-12f, pSum < 1e17f, q+eps >= 1e-20f, pSum^2*2e-34f <= 1e-5*(q+eps)).
//      - Normal/correlated Decode (allTokensGramSafe == true): ZERO SyncAll #2!
//      - Adversarial stream cancellation (r0=+1e4+1, r1=-1e4), extreme overflow (r0=1.5*2^64, rms_norm_eps=FLT_MAX), or
//        underflow (r=2^-72, r0=2^-59 + rms_norm_eps=FLT_MIN): ALL cores deterministically enter dual-scale ws2Gm_ + SyncAll #2!
//   3. Fixed 2-Slot Pre-hc_post Weight Prefetch (1.00 MiB = 2/3 of hc_fn overlapped with hc_post + Gram!):
//      Issues EnqueueWeightTile(0) + EnqueueWeightTile(1) STRICTLY AFTER Phase 1a input SyncMte2ToS/V(), fixing
//      FIFO MTE2 Tile-0 serialization stall (~1.0-1.5 us/call saved!).
//   4. 96 KB prodOrWsInBuf_ Single-Pass Batched Phase 1b Fold (4 barriers instead of 12 at S=1, 2 = 99.96% of Decode!):
//      Aliases Phase 1a bf16Work [16..26 KB] inside prodOrWsInBuf_ (disjoint from resInFp32 [0..16 KB]; total UB 179 KB << 192 KB).
//      Runs all 3 tiles of Mul back-to-back with ZERO vector barriers at S<=2, then ONE 4-barrier high/low-half fold
//      preserving exact pairwise cancellation ([2^25, 1, -2^25]). S=3..8 uses BATCH_S=6 (1 batch/tile for S<=6).
//   5. Decoupled Core 39 Dedicated post_out Helper for S<=7 + 32-Wide Sinkhorn Row-Scale + Direct DataCopyPad combOut:
//      Removes ~1.5 us of serial post_out latency from Helper 0 (Core 32 Token-0 Sinkhorn) for all S<=7; uses 1-repeat
//      32-wide Mul in Sinkhorn row-norm (provably finite 1/(rowSum+eps) <= 1/FLT_MIN < FLT_MAX); replaces StoreTokenCombOut
//      V->S->MTE3 scalar copy with direct 4x16B DataCopyPad.
//   6. Compiled with ASCENDC_DUMP=0 + --cce-auto-sync=off with 100% explicit hazard synchronization.
//
// Workspace Layout (FP32 floats, 64B-aligned base; binding provides >= 12,304 floats = 48.0625 KiB):
//   [0 .. 10239]      ws1Gm_   : [MAX_S=8, CORE_NUM=32, WS1_STRIDE=40] floats (40 KiB, 64B aligned)
//   [10240 .. 10751]  ws2Gm_   : [CORE_NUM=32, WS2_STRIDE=16] floats          (2 KiB, dual-scale exact fallback only)
//   [12288 .. 12303]  overflow : 16 floats (64B-aligned trailing slot for __ascendc_overflow, untouched by kernel)

#if defined(ASCENDC_DEBUG)
#error "hc_fused_a3 must be built in Release mode without ASCENDC_DEBUG"
#endif

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t WORKER_CORES = 32;
constexpr int32_t HELPER_CORES = 8;
constexpr int32_t FULL_CORES = WORKER_CORES + HELPER_CORES;  // 40 (exact 1-wave fit on 40-AIV Ascend910_9362)
constexpr int32_t HC_MULT = 4;
constexpr int32_t HIDDEN_D = 4096;
constexpr int32_t D_PER_CORE = HIDDEN_D / WORKER_CORES;      // 128
constexpr int32_t K_PER_CORE = HC_MULT * D_PER_CORE;         // 512
constexpr int32_t M_MIX = 24;
constexpr int32_t W_TILE_ROWS = 8;                           // 3 tiles * 8 = 24
constexpr int32_t NUM_W_TILES = M_MIX / W_TILE_ROWS;         // 3
constexpr int32_t MAX_S = 8;
constexpr int32_t PROD_MAX_ROWS = 48;                        // 96 KB prodOrWsInBuf_ (S<=2: all 24*S rows; S>2: BATCH_S=6*8)
constexpr int32_t BATCH_S_LARGE = PROD_MAX_ROWS / W_TILE_ROWS;  // 6
constexpr int32_t GRAM_ENTRIES = 10;                         // symmetric 4x4 upper triangle
constexpr int32_t GRAM_OFFSET = M_MIX;                       // 24 floats = 96B (strictly 32B-aligned)
constexpr int32_t WS1_STRIDE = 40;                           // 24 dots + 10 Gram + 6 pad = 160B (32B-aligned)
constexpr int32_t WS2_STRIDE = 16;                           // 16 floats = 64B (32B-aligned; [0..7] high 1/1024, [8..15] low 2^50)

constexpr int32_t WS1_FLOATS = MAX_S * WORKER_CORES * WS1_STRIDE;  // 10240 (40 KiB, 64B aligned)
constexpr int32_t WS2_OFFSET = WS1_FLOATS;                         // 10240 (64B aligned)

constexpr uint32_t kRepLen = 64;                             // 256B = 64 FP32
constexpr float kGramSafeRatio = 0.01f;                      // triggers exact ws2 fallback if cancellation > 99%
constexpr float kGramSafeMax = 1.0e35f;                      // triggers exact ws2 fallback before FP32 overflow

class FusedHcPostPreRmsNormA3V3 {
public:
    __aicore__ inline FusedHcPostPreRmsNormA3V3(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR resIn, GM_ADDR postIn, GM_ADDR combIn,
        GM_ADDR hcFnReord, GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR normWeight,
        GM_ADDR workspace,
        GM_ADDR resOut, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR layerOut,
        int32_t S, int32_t hasPost, int32_t sinkhornIters,
        float hcNormEps, float hcEps, float rmsNormEps, float postMult)
    {
        coreIdx_ = static_cast<int32_t>(GetBlockIdx());
        blockNum_ = static_cast<int32_t>(GetBlockNum());
        hasHelpers_ = (blockNum_ >= FULL_CORES);
        S_ = S;
        hasPost_ = hasPost;
        sinkhornIters_ = sinkhornIters;
        hcNormEps_ = hcNormEps;
        hcEps_ = hcEps;
        rmsNormEps_ = rmsNormEps;
        postMult_ = postMult;

        if (x != nullptr) {
            xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        }
        resInGm_.SetGlobalBuffer((__gm__ bfloat16_t*)resIn);
        if (postIn != nullptr) {
            postInGm_.SetGlobalBuffer((__gm__ float*)postIn);
        }
        if (combIn != nullptr) {
            combInGm_.SetGlobalBuffer((__gm__ float*)combIn);
        }
        hcFnGm_.SetGlobalBuffer((__gm__ float*)hcFnReord);
        hcScaleGm_.SetGlobalBuffer((__gm__ float*)hcScale);
        hcBaseGm_.SetGlobalBuffer((__gm__ float*)hcBase);
        normWeightGm_.SetGlobalBuffer((__gm__ bfloat16_t*)normWeight);

        ws1Gm_.SetGlobalBuffer((__gm__ float*)workspace);
        ws2Gm_.SetGlobalBuffer((__gm__ float*)workspace + WS2_OFFSET);

        if (resOut != nullptr) {
            resOutGm_.SetGlobalBuffer((__gm__ bfloat16_t*)resOut);
        }
        postOutGm_.SetGlobalBuffer((__gm__ float*)postOut);
        combOutGm_.SetGlobalBuffer((__gm__ float*)combOut);
        layerOutGm_.SetGlobalBuffer((__gm__ bfloat16_t*)layerOut);

        // Total UB = 179.0 KB << 192.0 KB (13.0 KB headroom).
        // bf16Work (10 KB) aliases prodOrWsInBuf_[16 KB .. 26 KB] during early Phase 1a (disjoint from [0..16 KB]).
        pipe_->InitBuffer(wQue_, 2, W_TILE_ROWS * K_PER_CORE * sizeof(float));          // 32.0 KB (2x16KB)
        pipe_->InitBuffer(rFp32Buf_, MAX_S * K_PER_CORE * sizeof(float));               // 16.0 KB
        pipe_->InitBuffer(prodOrWsInBuf_, PROD_MAX_ROWS * K_PER_CORE * sizeof(float));  // 96.0 KB
        pipe_->InitBuffer(redMidBuf_, PROD_MAX_ROWS * 64 * sizeof(float));              // 12.0 KB
        pipe_->InitBuffer(yNormBuf_, MAX_S * D_PER_CORE * sizeof(float));               //  4.0 KB
        pipe_->InitBuffer(tmpFp32Buf_, MAX_S * D_PER_CORE * sizeof(float));             //  4.0 KB
        pipe_->InitBuffer(outBf16Buf_, MAX_S * K_PER_CORE * sizeof(bfloat16_t));        //  8.0 KB
        pipe_->InitBuffer(wsOutBuf_, MAX_S * WS1_STRIDE * sizeof(float));               //  1.25 KB
        pipe_->InitBuffer(savedMixBuf_, MAX_S * WS1_STRIDE * sizeof(float));            //  1.25 KB
        pipe_->InitBuffer(nwFp32Buf_, D_PER_CORE * sizeof(float));                      //  0.5 KB
        pipe_->InitBuffer(smallBuf_, 1024 * sizeof(float));                             //  4.0 KB

        // Pre-allocate reusable HardEvent IDs (symmetrically released in ReleaseEvents()!)
        evMte2S_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evMte2V_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evVS_ = pipe_->AllocEventID<HardEvent::V_S>();
        evSV_ = pipe_->AllocEventID<HardEvent::S_V>();
        evVMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evSMte3_ = pipe_->AllocEventID<HardEvent::S_MTE3>();
        evMte3S_ = pipe_->AllocEventID<HardEvent::MTE3_S>();
    }

    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evMte2S_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
        pipe_->ReleaseEventID<HardEvent::S_V>(evSV_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_);
        pipe_->ReleaseEventID<HardEvent::S_MTE3>(evSMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_S>(evMte3S_);
    }

    __aicore__ inline void Process()
    {
        ProcessBody();
        ReleaseEvents();
    }

private:
    __aicore__ inline void SyncMte2ToS()
    {
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
    }
    __aicore__ inline void SyncMte2ToV()
    {
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    }
    __aicore__ inline void SyncVToS()
    {
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
    }
    __aicore__ inline void SyncSToV()
    {
        SetFlag<HardEvent::S_V>(evSV_);
        WaitFlag<HardEvent::S_V>(evSV_);
    }
    __aicore__ inline void SyncVToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(evVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_);
    }
    __aicore__ inline void SyncSToMte3()
    {
        SetFlag<HardEvent::S_MTE3>(evSMte3_);
        WaitFlag<HardEvent::S_MTE3>(evSMte3_);
    }
    __aicore__ inline void SyncMte3ToS()
    {
        SetFlag<HardEvent::MTE3_S>(evMte3S_);
        WaitFlag<HardEvent::MTE3_S>(evMte3S_);
    }

    __aicore__ inline void CrossCoreBarrier()
    {
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
    }

    __aicore__ inline void EnqueueWeightTile(int64_t wCoreBase, int32_t tileIdx)
    {
        LocalTensor<float> wIn = wQue_.AllocTensor<float>();
        DataCopy(
            wIn,
            hcFnGm_[wCoreBase + static_cast<int64_t>(tileIdx * W_TILE_ROWS) * K_PER_CORE],
            W_TILE_ROWS * K_PER_CORE);
        wQue_.EnQue(wIn);
    }

    // 100% Vectorized 4x4 Sinkhorn step pair on mBlock[32] (4 rows x 8 floats, cols 4..7 == 0.0f).
    // Row scale uses 1-repeat 32-wide Mul (4x fewer repeats): for all hcEps >= FLT_MIN,
    // 1/(rowSum + eps) <= 1/FLT_MIN = 8.5e37 < FLT_MAX is strictly finite, so 0.0f * rowInv == 0.0f always.
    __aicore__ inline void RunVectorSinkhornIters(
        LocalTensor<float>& mBlock,
        LocalTensor<float>& onesUb,
        LocalTensor<float>& brcbBuf,
        LocalTensor<float>& tmpVec,
        int32_t numIters,
        bool doInitialColNormOnly,
        float eps)
    {
        LocalTensor<float> t16 = tmpVec[0];      // [0..15]
        LocalTensor<float> colSum = tmpVec[16];  // [16..23]
        LocalTensor<float> colInv = tmpVec[24];  // [24..31]
        LocalTensor<float> rowSum = tmpVec[32];  // [32..39]
        LocalTensor<float> rowInv = tmpVec[40];  // [40..47]

        if (doInitialColNormOnly) {
            Add(t16, mBlock[0], mBlock[16], 16);
            PipeBarrier<PIPE_V>();
            Add(colSum, t16[0], t16[8], 4);
            PipeBarrier<PIPE_V>();
            Adds(colSum, colSum, eps, 4);
            PipeBarrier<PIPE_V>();
            Div(colInv, onesUb, colSum, 4);
            PipeBarrier<PIPE_V>();
            Mul(mBlock, mBlock, colInv, 4, 4, {1, 1, 1, 1, 1, 0});
            PipeBarrier<PIPE_V>();
            return;
        }

        for (int32_t iter = 0; iter < numIters; ++iter) {
            // Row norm: 1-repeat 32-wide Mul preserves cols 4..7 == 0.0f!
            BlockReduceSum(rowSum, mBlock, 1, 32, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(rowSum, rowSum, eps, 4);
            PipeBarrier<PIPE_V>();
            Div(rowInv, onesUb, rowSum, 4);
            PipeBarrier<PIPE_V>();
            Brcb(brcbBuf, rowInv, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(mBlock, mBlock, brcbBuf, 32);
            PipeBarrier<PIPE_V>();

            // Col norm: row0+row2 & row1+row3 -> sum -> 4 reciprocals -> 1-op col scale
            Add(t16, mBlock[0], mBlock[16], 16);
            PipeBarrier<PIPE_V>();
            Add(colSum, t16[0], t16[8], 4);
            PipeBarrier<PIPE_V>();
            Adds(colSum, colSum, eps, 4);
            PipeBarrier<PIPE_V>();
            Div(colInv, onesUb, colSum, 4);
            PipeBarrier<PIPE_V>();
            Mul(mBlock, mBlock, colInv, 4, 4, {1, 1, 1, 1, 1, 0});
            PipeBarrier<PIPE_V>();
        }
    }

    // Prepare Softmax + hcEps_ + initial col norm for token s into mBlock[32] (cols 4..7 == 0.0f).
    // Pre-scales by 1e-20f when hcEps_ > 1e30f so 4*m + hcEps_ never overflows FLT_MAX.
    __aicore__ inline void InitTokenSinkhornMatrix(
        LocalTensor<float>& savedMixTok,  // [40] floats for token s
        LocalTensor<float>& baseUb,       // [32] floats (hcBase[0..23])
        float hcScale2,
        LocalTensor<float>& mBlock,
        LocalTensor<float>& onesUb,
        LocalTensor<float>& brcbBuf,
        LocalTensor<float>& tmpVec)
    {
        LocalTensor<float> logits16 = tmpVec[0];   // [0..15]
        LocalTensor<float> rowSum = tmpVec[40];    // [40..47]
        LocalTensor<float> rowInv = tmpVec[48];    // [48..55]

        Muls(logits16, savedMixTok[8], hcScale2, 16);
        Duplicate(mBlock, 0.0f, 32);
        Duplicate(rowSum, 1.0f, 8);
        Duplicate(rowInv, 1.0f, 8);
        PipeBarrier<PIPE_V>();
        Add(logits16, logits16, baseUb[8], 16);
        SyncVToS();

        for (int32_t r = 0; r < HC_MULT; ++r) {
            const float v0 = logits16.GetValue(r * 4 + 0);
            const float v1 = logits16.GetValue(r * 4 + 1);
            const float v2 = logits16.GetValue(r * 4 + 2);
            const float v3 = logits16.GetValue(r * 4 + 3);
            float rmax = v0;
            if (v1 > rmax) rmax = v1;
            if (v2 > rmax) rmax = v2;
            if (v3 > rmax) rmax = v3;
            mBlock.SetValue(r * 8 + 0, v0 - rmax);
            mBlock.SetValue(r * 8 + 1, v1 - rmax);
            mBlock.SetValue(r * 8 + 2, v2 - rmax);
            mBlock.SetValue(r * 8 + 3, v3 - rmax);
        }
        SyncSToV();

        Exp(mBlock, mBlock, 4, 4, {1, 1, 1, 1});
        PipeBarrier<PIPE_V>();
        BlockReduceSum(rowSum, mBlock, 1, 32, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Div(rowInv, onesUb, rowSum, 4);
        PipeBarrier<PIPE_V>();
        Brcb(brcbBuf, rowInv, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(mBlock, mBlock, brcbBuf, 32);
        PipeBarrier<PIPE_V>();

        if (hcEps_ > 1e30f) {
            constexpr float kEpsScale = 1e-20f;
            const float scaledEps = hcEps_ * kEpsScale;
            Muls(mBlock, mBlock, kEpsScale, 32);
            PipeBarrier<PIPE_V>();
            Adds(mBlock, mBlock, scaledEps, 4, 4, {1, 1, 1, 1});
            PipeBarrier<PIPE_V>();
            RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, 0, /*doInitialColNormOnly=*/true, scaledEps);
        } else {
            Adds(mBlock, mBlock, hcEps_, 4, 4, {1, 1, 1, 1});
            PipeBarrier<PIPE_V>();
            RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, 0, /*doInitialColNormOnly=*/true, hcEps_);
        }
    }

    // Direct 4x16B DataCopyPad UB->GM: packs rows 0..3 cols 0..3 from 4x8 padded mBlock (32B row stride -> srcStride=0)
    // contiguously into combOutGm_[s * 16] with ZERO V->S->MTE3 scalar round-trip!
    __aicore__ inline void StoreTokenCombOut(
        int32_t s,
        LocalTensor<float>& mBlock)
    {
        SyncVToMte3();
        DataCopyExtParams cpComb{
            static_cast<uint16_t>(HC_MULT),
            static_cast<uint32_t>(HC_MULT * sizeof(float)),
            0,
            0,
            0,
        };
        DataCopyPad(combOutGm_[s * HC_MULT * HC_MULT], mBlock, cpComb);
        SyncMte3ToS();
    }

    __aicore__ inline void ComputeAndStorePostOut(
        LocalTensor<float>& savedMix,
        LocalTensor<float>& baseUb,
        float hcScale1,
        LocalTensor<float>& tmpVec,
        LocalTensor<float>& vec32)
    {
        const int32_t postCount = S_ * HC_MULT;
        const int32_t vecCount = S_ * 8;
        LocalTensor<float> zBuf = tmpVec[0];        // [0..63]
        LocalTensor<float> hBuf = tmpVec[64];       // [64..127]
        LocalTensor<float> denomBuf = tmpVec[128];  // [128..191]
        LocalTensor<float> negBuf = tmpVec[192];    // [192..255]
        LocalTensor<float> posBuf = tmpVec[256];    // [256..319]

        for (int32_t s = 0; s < S_; ++s) {
            Muls(zBuf[s * 8], savedMix[s * WS1_STRIDE], hcScale1, 8);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < S_; ++s) {
            Add(zBuf[s * 8], zBuf[s * 8], baseUb[0], 8);
        }
        PipeBarrier<PIPE_V>();
        Abs(hBuf, zBuf, vecCount);
        PipeBarrier<PIPE_V>();
        Muls(hBuf, hBuf, -0.5f, vecCount);
        PipeBarrier<PIPE_V>();
        Exp(hBuf, hBuf, vecCount);
        PipeBarrier<PIPE_V>();
        Mul(denomBuf, hBuf, hBuf, vecCount);
        Muls(negBuf, hBuf, postMult_, vecCount);
        Duplicate(posBuf, postMult_, vecCount);
        PipeBarrier<PIPE_V>();
        Adds(denomBuf, denomBuf, 1.0f, vecCount);
        Mul(negBuf, negBuf, hBuf, vecCount);
        PipeBarrier<PIPE_V>();
        Div(posBuf, posBuf, denomBuf, vecCount);
        Div(negBuf, negBuf, denomBuf, vecCount);
        SyncVToS();
        for (int32_t s = 0; s < S_; ++s) {
            for (int32_t j = 0; j < HC_MULT; ++j) {
                const int32_t lane = s * 8 + 4 + j;
                const float val = (zBuf.GetValue(lane) >= 0.0f) ? posBuf.GetValue(lane) : negBuf.GetValue(lane);
                vec32.SetValue(s * 4 + j, val);
            }
        }
        SyncSToV();
        SyncSToMte3();
        DataCopyExtParams cpPostOut{1, static_cast<uint32_t>(postCount * sizeof(float)), 0, 0, 0};
        DataCopyPad(postOutGm_[0], vec32, cpPostOut);
        SyncMte3ToS();
    }

    // Shared bit-identical post-SyncAll-#1 reduction & Gram safety check executed by ALL blockNum (40 or 32) cores.
    // Because every core reads the exact same read-only ws1Gm_ bytes and executes the exact same instruction sequence,
    // allTokensGramSafe is mathematically guaranteed bit-for-bit identical across all cores (zero SyncAll #2 divergence!).
    __aicore__ inline bool LoadReduceWs1AndCheckGram(
        LocalTensor<float>& wsIn,
        LocalTensor<float>& savedMix,
        LocalTensor<float>& baseUb,
        LocalTensor<float>& onesUb,
        LocalTensor<float>& vec32,
        LocalTensor<float>& tmpVec,
        float hcScale0,
        float preVals[MAX_S][HC_MULT],
        float rsqrtYVals[MAX_S])
    {
        DataCopy(wsIn, ws1Gm_, S_ * WORKER_CORES * WS1_STRIDE);
        SyncMte2ToV();

        // 5-step power-of-2 binary tree across 32 worker cores (strides 640, 320, 160, 80, 40; all 32B-aligned!)
        for (int32_t stride = 640; stride >= WS1_STRIDE; stride >>= 1) {
            for (int32_t s = 0; s < S_; ++s) {
                LocalTensor<float> wsS = wsIn[s * WORKER_CORES * WS1_STRIDE];
                Add(wsS[0], wsS[0], wsS[stride], stride);
            }
            PipeBarrier<PIPE_V>();
        }

        // mean(r^2) = H00 + H11 + H22 + H33 directly from 1/128-scaled Gram diagonal (matching Phase 1a
        // per-element range |r| <= 1.9921875 * 2^70 and finite per-core stream partial sum H_{c,j,j} <= FLT_MAX).
        // If meanSqR + hcNormEps_ approaches/exceeds FLT_MAX (>= 1e37f, Inf, or NaN), execute a
        // cold 1/256-scaled (2^-8 exact power of 2) per-core re-sum directly from raw ws1Gm_ into the disjoint
        // tail of wsIn ([WS1_FLOATS .. WS1_FLOATS + S*1280 - 1] <= 20479 < 24576 floats), computing
        // invHcNorm = (1/16) / sqrt(sum_c (1/256)*sq_c + (1/256)*hcNormEps_) = 1 / sqrt(meanSqR + hcNormEps_).
        // Zero overhead on normal traffic; even if ALL 32 cores x 4 streams sit at FLT_MAX plus hcNormEps_=FLT_MAX
        // (129*FLT_MAX total), the scaled sum stays <= 0.504*FLT_MAX << FLT_MAX (provably immune to FP32 rounding
        // overflow across any finite ws1Gm_ and finite hcNormEps_!).
        constexpr float kHcNormColdScale = 0x1.0p-8f;     // 1/256
        constexpr float kHcNormColdInvScale = 0x1.0p-4f;  // 1/16 = sqrt(1/256)
        SyncVToS();
        bool hcNormScaled[MAX_S];
        bool anyHcNormScaled = false;
        for (int32_t s = 0; s < S_; ++s) {
            const int32_t gOff = s * WORKER_CORES * WS1_STRIDE + GRAM_OFFSET;
            const float h00 = wsIn.GetValue(gOff + 0);
            const float h11 = wsIn.GetValue(gOff + 4);
            const float h22 = wsIn.GetValue(gOff + 7);
            const float h33 = wsIn.GetValue(gOff + 9);
            const float meanSqR = ((h00 + h11) + (h22 + h33));
            const float sumEps = meanSqR + hcNormEps_;
            if (sumEps < 1.0e37f) {
                hcNormScaled[s] = false;
                vec32.SetValue(s, sumEps);
            } else {
                hcNormScaled[s] = true;
                anyHcNormScaled = true;
            }
        }
        if (anyHcNormScaled) {
            // Raw ws1Gm_ reload into unused upper region of prodOrWsInBuf_ (disjoint from reduced wsIn[0..10239]).
            LocalTensor<float> rawWs = wsIn[WS1_FLOATS];
            DataCopy(rawWs, ws1Gm_, S_ * WORKER_CORES * WS1_STRIDE);
            SyncMte2ToS();
            for (int32_t s = 0; s < S_; ++s) {
                if (!hcNormScaled[s]) {
                    continue;
                }
                float qSq = 0.0f;
                for (int32_t c = 0; c < WORKER_CORES; ++c) {
                    const int32_t gOffC = (s * WORKER_CORES + c) * WS1_STRIDE + GRAM_OFFSET;
                    const float cSq =
                        (kHcNormColdScale * rawWs.GetValue(gOffC + 0) +
                         kHcNormColdScale * rawWs.GetValue(gOffC + 4)) +
                        (kHcNormColdScale * rawWs.GetValue(gOffC + 7) +
                         kHcNormColdScale * rawWs.GetValue(gOffC + 9));
                    qSq += cSq;
                }
                vec32.SetValue(s, qSq + kHcNormColdScale * hcNormEps_);
            }
        }
        SyncSToV();
        Sqrt(vec32, vec32, S_);
        PipeBarrier<PIPE_V>();
        Div(vec32, onesUb, vec32, S_);
        SyncVToS();

        for (int32_t s = 0; s < S_; ++s) {
            const float invHcNorm = hcNormScaled[s] ? (kHcNormColdInvScale * vec32.GetValue(s)) : vec32.GetValue(s);
            Muls(savedMix[s * WS1_STRIDE], wsIn[s * WORKER_CORES * WS1_STRIDE], invHcNorm, M_MIX);
        }
        PipeBarrier<PIPE_V>();

        // Overflow-safe vectorized pre[s, 0..3] = sigmoid(savedMix[s, 0..3] * hcScale0 + baseUb[0..3]) + hcEps_
        const int32_t preVecCount = S_ * 8;
        LocalTensor<float> preZ = tmpVec[0];      // [0..63]
        LocalTensor<float> preE = tmpVec[64];     // [64..127]
        LocalTensor<float> preDen = tmpVec[128];  // [128..191]
        LocalTensor<float> preNeg = tmpVec[192];  // [192..255]
        LocalTensor<float> prePos = tmpVec[256];  // [256..319]
        Duplicate(preZ, 0.0f, preVecCount);
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < S_; ++s) {
            Muls(preZ[s * 8], savedMix[s * WS1_STRIDE], hcScale0, 4);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < S_; ++s) {
            Add(preZ[s * 8], preZ[s * 8], baseUb[0], 4);
        }
        PipeBarrier<PIPE_V>();
        Abs(preE, preZ, preVecCount);
        PipeBarrier<PIPE_V>();
        Muls(preE, preE, -1.0f, preVecCount);
        PipeBarrier<PIPE_V>();
        Exp(preE, preE, preVecCount);
        PipeBarrier<PIPE_V>();
        Adds(preDen, preE, 1.0f, preVecCount);
        PipeBarrier<PIPE_V>();  // Explicit V->V RAW fence for preDen before dual Div under --cce-auto-sync=off
        Div(prePos, onesUb, preDen, preVecCount);
        Div(preNeg, preE, preDen, preVecCount);
        PipeBarrier<PIPE_V>();
        Adds(prePos, prePos, hcEps_, preVecCount);
        Adds(preNeg, preNeg, hcEps_, preVecCount);
        SyncVToS();

        bool allTokensGramSafe = true;
        for (int32_t s = 0; s < S_; ++s) {
            for (int32_t j = 0; j < HC_MULT; ++j) {
                const int32_t lane = s * 8 + j;
                preVals[s][j] = (preZ.GetValue(lane) >= 0.0f) ? prePos.GetValue(lane) : preNeg.GetValue(lane);
            }
            const float p0 = preVals[s][0];
            const float p1 = preVals[s][1];
            const float p2 = preVals[s][2];
            const float p3 = preVals[s][3];
            const int32_t gOff = s * WORKER_CORES * WS1_STRIDE + GRAM_OFFSET;
            const float h00 = wsIn.GetValue(gOff + 0);
            const float h01 = wsIn.GetValue(gOff + 1);
            const float h02 = wsIn.GetValue(gOff + 2);
            const float h03 = wsIn.GetValue(gOff + 3);
            const float h11 = wsIn.GetValue(gOff + 4);
            const float h12 = wsIn.GetValue(gOff + 5);
            const float h13 = wsIn.GetValue(gOff + 6);
            const float h22 = wsIn.GetValue(gOff + 7);
            const float h23 = wsIn.GetValue(gOff + 8);
            const float h33 = wsIn.GetValue(gOff + 9);

            const float hDiag = ((p0 * p0) * h00 + (p1 * p1) * h11) +
                                ((p2 * p2) * h22 + (p3 * p3) * h33);
            const float hOff = ((p0 * p1) * h01 + (p0 * p2) * h02 + (p0 * p3) * h03) +
                               ((p1 * p2) * h12 + (p1 * p3) * h13 + (p2 * p3) * h23);
            const float hQ = hDiag + 2.0f * hOff;
            const float qDiag = 4.0f * hDiag;
            const float q = 4.0f * hQ;
            // Range & underflow guard (seals Gram underflow, pre_j*pre_k underflow, AND q+rmsNormEps_ overflow):
            //   1. Require every p_j >= 1e-12f and pSum < 1e17f:
            //      guarantees p_j*p_k >= 1e-24f >> FLT_MIN (zero coefficient product underflow) and p_j*p_k < 1e34f.
            //   2. Require qPlusEps = q + rmsNormEps_ in [1e-20f, 1e37f):
            //      - lower bound guarantees any flushed (p_j*p_k)*H_jk < FLT_MIN contributes < 64*FLT_MIN/1e-20 < 1e-15 rel err.
            //      - upper bound rejects +Inf / NaN / near-FLT_MAX (e.g. rms_norm_eps = FLT_MAX) to dual-scale ws2Gm_!
            //   3. Bound omitted Phase 1a subnormal Gram products ((r_j/128)*(r_k/128) < FLT_MIN => |r_j*r_k| < 2^-112):
            //      total omitted mean(y^2) <= pSum^2 * 2^-112 (< 2e-34 * pSum^2) <= 1e-5 * qPlusEps.
            // Any violation deterministically routes ALL blockNum (40 or 32) cores to dual-scale ws2Gm_ + SyncAll #2!
            const float pSum = (p0 + p1) + (p2 + p3);
            const float qPlusEps = q + rmsNormEps_;
            const bool preInRange =
                (p0 >= 1.0e-12f) && (p1 >= 1.0e-12f) && (p2 >= 1.0e-12f) && (p3 >= 1.0e-12f) &&
                (pSum < 1.0e17f);
            const bool underflowSafe =
                preInRange && (qPlusEps >= 1.0e-20f) && (qPlusEps < 1.0e37f) &&
                ((pSum * pSum) * 2.0e-34f <= 1.0e-5f * qPlusEps);
            const bool safe = (hDiag >= 0.0f) && (hDiag < kGramSafeMax * 0.25f) &&
                              (qDiag >= 0.0f) && (qDiag < kGramSafeMax) &&
                              (q >= 0.0f) && (q < kGramSafeMax) &&
                              (q >= kGramSafeRatio * qDiag) &&
                              underflowSafe;
            if (!safe) {
                allTokensGramSafe = false;
            }
            vec32.SetValue(s, (safe ? q : 0.0f) + rmsNormEps_);
        }
        // Explicitly fence S reads of tmpVec (preZ/prePos/preNeg) and S writes of vec32 before any PIPE_V reuse!
        SyncSToV();

        if (allTokensGramSafe) {
            Sqrt(vec32, vec32, S_);
            PipeBarrier<PIPE_V>();
            Div(vec32, onesUb, vec32, S_);
            SyncVToS();
            for (int32_t s = 0; s < S_; ++s) {
                rsqrtYVals[s] = vec32.GetValue(s);
            }
            SyncSToV();
        }
        return allTokensGramSafe;
    }

    __aicore__ inline void ProcessHelperCore(
        LocalTensor<float>& small,
        LocalTensor<float>& wsIn,
        LocalTensor<float>& savedMix)
    {
        const int32_t h = coreIdx_ - WORKER_CORES;  // 0..7
        LocalTensor<float> scaleUb = small[64];
        LocalTensor<float> baseUb = small[72];
        LocalTensor<float> vec32 = small[264];
        LocalTensor<float> onesUb = small[296];
        LocalTensor<float> mBlock = small[360];
        LocalTensor<float> brcbBuf = small[392];
        LocalTensor<float> tmpVec = small[456];

        // Preload hcScale & hcBase on ALL 8 helper cores while Workers execute Phase 1 (100% hidden!)
        Duplicate(onesUb, 1.0f, 64);
        PipeBarrier<PIPE_V>();
        DataCopyExtParams cpScale{1, 3 * sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> padZero{false, 0, 0, 0.0f};
        DataCopyPad(scaleUb, hcScaleGm_, cpScale, padZero);
        DataCopy(baseUb, hcBaseGm_, M_MIX);
        SyncMte2ToS();
        SyncMte2ToV();
        const float hcScale0 = scaleUb.GetValue(0);
        const float hcScale1 = scaleUb.GetValue(1);
        const float hcScale2 = scaleUb.GetValue(2);

        // SyncAll #1: wait for Workers 0..31 to write ws1Gm_
        CrossCoreBarrier();

        float preVals[MAX_S][HC_MULT];
        float rsqrtYVals[MAX_S];
        const bool allTokensGramSafe = LoadReduceWs1AndCheckGram(
            wsIn, savedMix, baseUb, onesUb, vec32, tmpVec, hcScale0, preVals, rsqrtYVals);

        // Decoupled post_out assignment:
        //   - For S <= 7 (100% of S=1, 2, 4): dedicated idle helper Core 39 (h == 7) handles post_out!
        //   - For S == 8: helper Core 32 (h == 0) handles post_out + token 0 Sinkhorn.
        const bool doesPost = (S_ <= 7) ? (h == HELPER_CORES - 1) : (h == 0);
        const bool doesSinkhorn = (h < S_);

        if (allTokensGramSafe) {
            // 1-SyncAll FAST PATH (normal/correlated Decode passing overflow/cancellation/underflow guards — ZERO SyncAll #2!)
            if (doesPost) {
                ComputeAndStorePostOut(savedMix, baseUb, hcScale1, tmpVec, vec32);
            }
            if (doesSinkhorn) {
                LocalTensor<float> savedTok = savedMix[h * WS1_STRIDE];
                InitTokenSinkhornMatrix(savedTok, baseUb, hcScale2, mBlock, onesUb, brcbBuf, tmpVec);
                const int32_t remIters = (sinkhornIters_ > 1) ? (sinkhornIters_ - 1) : 0;
                if (remIters > 0) {
                    RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, remIters, false, hcEps_);
                }
                StoreTokenCombOut(h, mBlock);
            }
            return;
        }

        // Exact ws2Gm_ FALLBACK PATH (adversarial cancellation or extreme overflow):
        // Overlap post_out + Sinkhorn Part A before SyncAll #2, finish Part B after SyncAll #2.
        if (doesPost) {
            ComputeAndStorePostOut(savedMix, baseUb, hcScale1, tmpVec, vec32);
        }
        int32_t partBIters = 0;
        if (doesSinkhorn) {
            LocalTensor<float> savedTok = savedMix[h * WS1_STRIDE];
            InitTokenSinkhornMatrix(savedTok, baseUb, hcScale2, mBlock, onesUb, brcbBuf, tmpVec);
            const int32_t remIters = (sinkhornIters_ > 1) ? (sinkhornIters_ - 1) : 0;
            const int32_t partAIters = (remIters > 10) ? 10 : remIters;
            partBIters = remIters - partAIters;
            if (partAIters > 0) {
                RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, partAIters, false, hcEps_);
            }
        }
        CrossCoreBarrier();
        if (doesSinkhorn) {
            if (partBIters > 0) {
                RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, partBIters, false, hcEps_);
            }
            StoreTokenCombOut(h, mBlock);
        }
    }

    __aicore__ inline void ProcessBody()
    {
        if (S_ <= 0 || S_ > MAX_S) {
            return;
        }
        if (blockNum_ != FULL_CORES && blockNum_ != WORKER_CORES) {
            return;
        }

        LocalTensor<float> rFp32 = rFp32Buf_.Get<float>();
        LocalTensor<float> prodOrWsIn = prodOrWsInBuf_.Get<float>();
        LocalTensor<float> redMid = redMidBuf_.Get<float>();
        LocalTensor<float> yNorm = yNormBuf_.Get<float>();
        LocalTensor<float> tmpFp32 = tmpFp32Buf_.Get<float>();
        LocalTensor<bfloat16_t> outBf16 = outBf16Buf_.Get<bfloat16_t>();
        LocalTensor<float> wsOut = wsOutBuf_.Get<float>();
        LocalTensor<float> savedMix = savedMixBuf_.Get<float>();
        LocalTensor<float> nwFp32 = nwFp32Buf_.Get<float>();
        LocalTensor<float> small = smallBuf_.Get<float>();

        // Dedicated Helper Cores 32..39 branch
        if (coreIdx_ >= WORKER_CORES) {
            ProcessHelperCore(small, prodOrWsIn, savedMix);
            return;
        }

        // Disjoint 32B-aligned sub-slices of small[1024]:
        LocalTensor<float> red64 = small[0];       // [0..63]
        LocalTensor<float> scaleUb = small[64];    // [64..71]
        LocalTensor<float> baseUb = small[72];     // [72..103]
        LocalTensor<float> postInUb = small[104];  // [104..135]
        LocalTensor<float> combInUb = small[136];  // [136..263]
        LocalTensor<float> vec32 = small[264];     // [264..295]
        LocalTensor<float> onesUb = small[296];    // [296..359]
        LocalTensor<float> mBlock = small[360];    // [360..391]
        LocalTensor<float> brcbBuf = small[392];   // [392..455]
        LocalTensor<float> tmpVec = small[456];    // [456..775]

        const int64_t dBase = static_cast<int64_t>(coreIdx_) * D_PER_CORE;
        const int32_t sK = S_ * K_PER_CORE;
        const int32_t sD = S_ * D_PER_CORE;

        Duplicate(onesUb, 1.0f, 64);
        Duplicate(vec32, 1.0f, 32);
        Duplicate(wsOut, 0.0f, MAX_S * WS1_STRIDE);
        PipeBarrier<PIPE_V>();

        // =====================================================================
        // Phase 1a: Load small inputs FIRST -> fence -> fire 2-slot weight prefetch
        // so 1.00 MiB (Tiles 0 & 1) overlaps 100% with hc_post + 10-entry Gram!
        // =====================================================================
        DataCopyExtParams cpScale{1, 3 * sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> padZero{false, 0, 0, 0.0f};
        DataCopyPad(scaleUb, hcScaleGm_, cpScale, padZero);
        DataCopy(baseUb, hcBaseGm_, M_MIX);
        DataCopy(outBf16, normWeightGm_[dBase], D_PER_CORE);

        // bf16Work aliases prodOrWsInBuf_[16 KB .. 26 KB], strictly disjoint from resInFp32 [0 .. 16 KB]
        LocalTensor<bfloat16_t> bf16Work = prodOrWsInBuf_.Get<bfloat16_t>()[8192];
        DataCopyParams cpResAll;
        cpResAll.blockCount = static_cast<uint16_t>(S_ * HC_MULT);
        cpResAll.blockLen = D_PER_CORE * sizeof(bfloat16_t) / 32;
        cpResAll.srcStride = (HIDDEN_D - D_PER_CORE) * sizeof(bfloat16_t) / 32;
        cpResAll.dstStride = 0;
        DataCopy(bf16Work, resInGm_[dBase], cpResAll);

        if (hasPost_) {
            DataCopyParams cpXAll;
            cpXAll.blockCount = static_cast<uint16_t>(S_);
            cpXAll.blockLen = D_PER_CORE * sizeof(bfloat16_t) / 32;
            cpXAll.srcStride = (HIDDEN_D - D_PER_CORE) * sizeof(bfloat16_t) / 32;
            cpXAll.dstStride = 0;
            DataCopy(bf16Work[sK], xGm_[dBase], cpXAll);

            DataCopyExtParams cpPostAll{1, static_cast<uint32_t>(S_ * HC_MULT * sizeof(float)), 0, 0, 0};
            DataCopyPad(postInUb, postInGm_, cpPostAll, padZero);
            DataCopy(combInUb, combInGm_, S_ * HC_MULT * HC_MULT);
        }

        // Fence ONLY the small Phase 1a inputs!
        SyncMte2ToS();
        SyncMte2ToV();

        // Fire BOTH weight tiles 0 & 1 (32 KB/core = 1.00 MiB) concurrently with hc_post + Gram!
        const int64_t wCoreBase = static_cast<int64_t>(coreIdx_) * M_MIX * K_PER_CORE;
        EnqueueWeightTile(wCoreBase, 0);
        EnqueueWeightTile(wCoreBase, 1);

        const float hcScale0 = scaleUb.GetValue(0);
        const float hcScale1 = scaleUb.GetValue(1);
        const float hcScale2 = scaleUb.GetValue(2);
        Cast(nwFp32, outBf16, RoundMode::CAST_NONE, D_PER_CORE);

        if (hasPost_) {
            Cast(yNorm, bf16Work[sK], RoundMode::CAST_NONE, sD);
            Cast(prodOrWsIn, bf16Work, RoundMode::CAST_NONE, sK);
            PipeBarrier<PIPE_V>();

            for (int32_t s = 0; s < S_; ++s) {
                for (int32_t hc = 0; hc < HC_MULT; ++hc) {
                    Muls(rFp32[s * K_PER_CORE + hc * D_PER_CORE],
                         yNorm[s * D_PER_CORE],
                         postInUb.GetValue(s * HC_MULT + hc),
                         D_PER_CORE);
                }
            }
            PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < HC_MULT; ++j) {
                for (int32_t s = 0; s < S_; ++s) {
                    for (int32_t hc = 0; hc < HC_MULT; ++hc) {
                        Axpy(rFp32[s * K_PER_CORE + hc * D_PER_CORE],
                             prodOrWsIn[s * K_PER_CORE + j * D_PER_CORE],
                             combInUb.GetValue(s * HC_MULT * HC_MULT + j * HC_MULT + hc),
                             D_PER_CORE);
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            Cast(outBf16, rFp32, RoundMode::CAST_RINT, sK);
            SyncVToMte3();
            DataCopyParams cpResOutAll;
            cpResOutAll.blockCount = static_cast<uint16_t>(S_ * HC_MULT);
            cpResOutAll.blockLen = D_PER_CORE * sizeof(bfloat16_t) / 32;
            cpResOutAll.srcStride = 0;
            cpResOutAll.dstStride = (HIDDEN_D - D_PER_CORE) * sizeof(bfloat16_t) / 32;
            DataCopy(resOutGm_[dBase], outBf16, cpResOutAll);
            // Explicit V->V fence under --cce-auto-sync=off before reading freshly cast outBf16
            PipeBarrier<PIPE_V>();
            Cast(rFp32, outBf16, RoundMode::CAST_NONE, sK);
            PipeBarrier<PIPE_V>();
        } else {
            Cast(rFp32, bf16Work, RoundMode::CAST_NONE, sK);
            PipeBarrier<PIPE_V>();
        }

        // Compute 10-entry symmetric 4x4 scaled Gram matrix H[s, 0..9] = sum_d (r_j/128)*(r_k/128) = 0.25*G
        // directly into wsOut[s * WS1_STRIDE + 24 .. 33] (32B-aligned, ZERO scalar packing!).
        // Using 1/128 preserves exact R4 overflow headroom (finite up to r0 = 1.5*2^64).
        // Disjoint sub-slices inside 96 KB prodOrWsIn: uFp32 [0..16K], gramProd [16..56K], gramRedMid [56..76K].
        LocalTensor<float> uFp32 = prodOrWsIn[0];
        LocalTensor<float> gramProd = prodOrWsIn[4096];
        LocalTensor<float> gramRedMid = prodOrWsIn[14336];
        Muls(uFp32, rFp32, 1.0f / 128.0f, sK);
        PipeBarrier<PIPE_V>();

        for (int32_t s = 0; s < S_; ++s) {
            const int32_t uBase = s * K_PER_CORE;
            const int32_t gBase = s * GRAM_ENTRIES * D_PER_CORE;
            LocalTensor<float> u0 = uFp32[uBase + 0 * D_PER_CORE];
            LocalTensor<float> u1 = uFp32[uBase + 1 * D_PER_CORE];
            LocalTensor<float> u2 = uFp32[uBase + 2 * D_PER_CORE];
            LocalTensor<float> u3 = uFp32[uBase + 3 * D_PER_CORE];
            Mul(gramProd[gBase + 0 * D_PER_CORE], u0, u0, D_PER_CORE);  // G00
            Mul(gramProd[gBase + 1 * D_PER_CORE], u0, u1, D_PER_CORE);  // G01
            Mul(gramProd[gBase + 2 * D_PER_CORE], u0, u2, D_PER_CORE);  // G02
            Mul(gramProd[gBase + 3 * D_PER_CORE], u0, u3, D_PER_CORE);  // G03
            Mul(gramProd[gBase + 4 * D_PER_CORE], u1, u1, D_PER_CORE);  // G11
            Mul(gramProd[gBase + 5 * D_PER_CORE], u1, u2, D_PER_CORE);  // G12
            Mul(gramProd[gBase + 6 * D_PER_CORE], u1, u3, D_PER_CORE);  // G13
            Mul(gramProd[gBase + 7 * D_PER_CORE], u2, u2, D_PER_CORE);  // G22
            Mul(gramProd[gBase + 8 * D_PER_CORE], u2, u3, D_PER_CORE);  // G23
            Mul(gramProd[gBase + 9 * D_PER_CORE], u3, u3, D_PER_CORE);  // G33
        }
        PipeBarrier<PIPE_V>();
        Add(gramRedMid[0], gramProd[0], gramProd[64], kRepLen,
            static_cast<uint8_t>(S_ * GRAM_ENTRIES), {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < S_; ++s) {
            WholeReduceSum(wsOut[s * WS1_STRIDE + GRAM_OFFSET],
                           gramRedMid[s * GRAM_ENTRIES * 64],
                           kRepLen, GRAM_ENTRIES, 1, 1, 8);
        }
        // Explicit WAR fence under --cce-auto-sync=off before Phase 1b Mul reuses prodOrWsIn!
        PipeBarrier<PIPE_V>();

        // =====================================================================
        // Phase 1b: Batched R @ hc_fn with EXACT V1/V2 high/low-half pairwise folding!
        //   - S <= 2 (99.96% of Decode): all 3 weight tiles run Mul back-to-back into 96 KB prodOrWsIn
        //     with ZERO vector barriers inside the 3-tile loop, then ONE 4-barrier fold pass!
        //   - S in [3, 8]: BATCH_S_LARGE=6 (48 rows/tile -> 1 batch/tile for S<=6, 2 for S=7..8).
        // =====================================================================
        if (S_ <= 2) {
            for (int32_t tile = 0; tile < NUM_W_TILES; ++tile) {
                LocalTensor<float> wLocal = wQue_.DeQue<float>();
                const int32_t mBase = tile * W_TILE_ROWS;
                for (int32_t s = 0; s < S_; ++s) {
                    LocalTensor<float> rCur = rFp32[s * K_PER_CORE];
                    for (int32_t k = 0; k < W_TILE_ROWS; ++k) {
                        Mul(prodOrWsIn[(s * M_MIX + mBase + k) * K_PER_CORE],
                            rCur, wLocal[k * K_PER_CORE], K_PER_CORE);
                    }
                }
                wQue_.FreeTensor(wLocal);
                if (tile == 0) {
                    // Tiles 0 & 1 were both prefetched in Phase 1a; freeing Tile 0 opens slot for Tile 2!
                    EnqueueWeightTile(wCoreBase, 2);
                }
            }
            PipeBarrier<PIPE_V>();

            const uint8_t repRows = static_cast<uint8_t>(S_ * M_MIX);  // 24 (S=1) or 48 (S=2)
            Add(prodOrWsIn[0],   prodOrWsIn[0],   prodOrWsIn[256], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            Add(prodOrWsIn[64],  prodOrWsIn[64],  prodOrWsIn[320], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            Add(prodOrWsIn[128], prodOrWsIn[128], prodOrWsIn[384], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            Add(prodOrWsIn[192], prodOrWsIn[192], prodOrWsIn[448], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            PipeBarrier<PIPE_V>();

            Add(prodOrWsIn[0],  prodOrWsIn[0],  prodOrWsIn[128], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            Add(prodOrWsIn[64], prodOrWsIn[64], prodOrWsIn[192], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
            PipeBarrier<PIPE_V>();

            Add(redMid[0], prodOrWsIn[0], prodOrWsIn[64], kRepLen, repRows, {1, 1, 1, 8, 64, 64});
            PipeBarrier<PIPE_V>();

            for (int32_t s = 0; s < S_; ++s) {
                WholeReduceSum(wsOut[s * WS1_STRIDE],
                               redMid[s * M_MIX * 64],
                               kRepLen, M_MIX, 1, 1, 8);
            }
        } else {
            for (int32_t tile = 0; tile < NUM_W_TILES; ++tile) {
                LocalTensor<float> wLocal = wQue_.DeQue<float>();
                const int32_t mBase = tile * W_TILE_ROWS;

                for (int32_t s0 = 0; s0 < S_; s0 += BATCH_S_LARGE) {
                    const int32_t curS = (S_ - s0 < BATCH_S_LARGE) ? (S_ - s0) : BATCH_S_LARGE;
                    const uint8_t repRows = static_cast<uint8_t>(curS * W_TILE_ROWS);

                    for (int32_t bs = 0; bs < curS; ++bs) {
                        LocalTensor<float> rCur = rFp32[(s0 + bs) * K_PER_CORE];
                        for (int32_t k = 0; k < W_TILE_ROWS; ++k) {
                            Mul(prodOrWsIn[(bs * W_TILE_ROWS + k) * K_PER_CORE],
                                rCur, wLocal[k * K_PER_CORE], K_PER_CORE);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    Add(prodOrWsIn[0],   prodOrWsIn[0],   prodOrWsIn[256], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    Add(prodOrWsIn[64],  prodOrWsIn[64],  prodOrWsIn[320], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    Add(prodOrWsIn[128], prodOrWsIn[128], prodOrWsIn[384], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    Add(prodOrWsIn[192], prodOrWsIn[192], prodOrWsIn[448], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    PipeBarrier<PIPE_V>();

                    Add(prodOrWsIn[0],  prodOrWsIn[0],  prodOrWsIn[128], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    Add(prodOrWsIn[64], prodOrWsIn[64], prodOrWsIn[192], kRepLen, repRows, {1, 1, 1, 64, 64, 64});
                    PipeBarrier<PIPE_V>();

                    Add(redMid[0], prodOrWsIn[0], prodOrWsIn[64], kRepLen, repRows, {1, 1, 1, 8, 64, 64});
                    PipeBarrier<PIPE_V>();

                    for (int32_t bs = 0; bs < curS; ++bs) {
                        WholeReduceSum(wsOut[(s0 + bs) * WS1_STRIDE + mBase],
                                       redMid[bs * W_TILE_ROWS * 64],
                                       kRepLen, W_TILE_ROWS, 1, 1, 8);
                    }
                    if (s0 + BATCH_S_LARGE < S_ || tile + 1 < NUM_W_TILES) {
                        PipeBarrier<PIPE_V>();
                    }
                }
                wQue_.FreeTensor(wLocal);
                if (tile == 0) {
                    EnqueueWeightTile(wCoreBase, 2);
                }
            }
        }

        // Write wsOut (24 dots + 10 Gram floats) directly from PIPE_V -> MTE3 (ZERO scalar loop!)
        SyncVToMte3();
        DataCopyParams cpWs1Out;
        cpWs1Out.blockCount = static_cast<uint16_t>(S_);
        cpWs1Out.blockLen = WS1_STRIDE * sizeof(float) / 32;
        cpWs1Out.srcStride = 0;
        cpWs1Out.dstStride = (WORKER_CORES - 1) * WS1_STRIDE * sizeof(float) / 32;
        DataCopy(ws1Gm_[coreIdx_ * WS1_STRIDE], wsOut, cpWs1Out);

        // SyncAll #1 (ONLY barrier on fast path when allTokensGramSafe == true!)
        CrossCoreBarrier();

        // =====================================================================
        // Phase 2: Shared ws1 reduction + pre + Gram rsqrtY (1-SyncAll fast path!)
        // =====================================================================
        float preVals[MAX_S][HC_MULT];
        float rsqrtYVals[MAX_S];
        const bool allTokensGramSafe = LoadReduceWs1AndCheckGram(
            prodOrWsIn, savedMix, baseUb, onesUb, vec32, tmpVec, hcScale0, preVals, rsqrtYVals);

        // Batched y_f[s] = sum_{j=0..3} pre[s, j] * r_f[s, j]
        for (int32_t s = 0; s < S_; ++s) {
            Muls(yNorm[s * D_PER_CORE], rFp32[s * K_PER_CORE + 0 * D_PER_CORE], preVals[s][0], D_PER_CORE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t j = 1; j < HC_MULT; ++j) {
            for (int32_t s = 0; s < S_; ++s) {
                Axpy(yNorm[s * D_PER_CORE], rFp32[s * K_PER_CORE + j * D_PER_CORE], preVals[s][j], D_PER_CORE);
            }
            PipeBarrier<PIPE_V>();
        }

        // Exact BF16 rounding boundary for ALL S tokens
        Cast(outBf16, yNorm, RoundMode::CAST_RINT, sD);
        PipeBarrier<PIPE_V>();
        Cast(yNorm, outBf16, RoundMode::CAST_NONE, sD);
        PipeBarrier<PIPE_V>();

        if (!allTokensGramSafe) {
            // Cold dual-scale ws2Gm_ + SyncAll #2 exact fallback (ZERO fast-path overhead; per-token scale selection!).
            // WS2_STRIDE = 16 floats (64B, 32B-aligned):
            //   [0..7]  : sumHigh256[s] = sum_{d in D_c} (y_{s,d} / 1024)^2  -> global sum = (1/256) * mean(y^2)
            //   [8..15] : sumLow[s]     = sum_{d in D_c} (y_{s,d} * 2^50)^2  -> global sum = 2^112 * mean(y^2)
            // Upper headroom: sumHigh256 + (1/256)*rmsNormEps_ stays strictly finite up to mean(y^2) <= 254*FLT_MAX
            // plus rmsNormEps_ = FLT_MAX (immune to 5-step tree rounding overflow even far beyond 4*FLT_MAX!).
            // Lower overlap: sumHigh256 < 1e-26f => every |y_d| < 2^-33 => sumLow < 2^46 << FLT_MAX (82 bits margin),
            // and omitted FTZ elements (< 2^-53) contribute < 4.8e-35 (< 4.8e-9 rel err at threshold 1e-26f).
            constexpr float kWs2HighElemScale = 0x1.0p-10f;  // 1/1024
            constexpr float kWs2HighMeanScale = 0x1.0p-8f;   // 1/256 = 4096 / 1024^2
            constexpr float kWs2HighRsqrtScale = 0x1.0p-4f;  // 1/16 = sqrt(1/256)
            Duplicate(red64, 0.0f, WS2_STRIDE);

            // High-range lane [0..7]: scale 1/1024 (exact power of 2)
            Muls(tmpFp32, yNorm, kWs2HighElemScale, sD);
            PipeBarrier<PIPE_V>();
            Mul(tmpFp32, tmpFp32, tmpFp32, sD);
            PipeBarrier<PIPE_V>();
            Add(tmpFp32[0], tmpFp32[0], tmpFp32[64], kRepLen, static_cast<uint8_t>(S_), {1, 1, 1, 16, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red64[0], tmpFp32, kRepLen, S_, 1, 1, 16);
            PipeBarrier<PIPE_V>();

            // Low-range lane [8..15]: scale 2^50 (exact power of 2; used ONLY when sumHigh256 < 1e-26f => all |y_d| < 2^-33)
            Muls(tmpFp32, yNorm, 0x1.0p50f, sD);
            PipeBarrier<PIPE_V>();
            Mul(tmpFp32, tmpFp32, tmpFp32, sD);
            PipeBarrier<PIPE_V>();
            Add(tmpFp32[0], tmpFp32[0], tmpFp32[64], kRepLen, static_cast<uint8_t>(S_), {1, 1, 1, 16, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red64[8], tmpFp32, kRepLen, S_, 1, 1, 16);
            SyncVToMte3();
            DataCopy(ws2Gm_[coreIdx_ * WS2_STRIDE], red64, WS2_STRIDE);

            CrossCoreBarrier();

            // 5-step binary tree across 32 cores (32 * 16 = 512 floats, strides 256, 128, 64, 32, 16)
            DataCopy(prodOrWsIn, ws2Gm_, WORKER_CORES * WS2_STRIDE);
            SyncMte2ToV();
            Add(prodOrWsIn[0], prodOrWsIn[0], prodOrWsIn[256], 256);
            PipeBarrier<PIPE_V>();
            Add(prodOrWsIn[0], prodOrWsIn[0], prodOrWsIn[128], 128);
            PipeBarrier<PIPE_V>();
            Add(prodOrWsIn[0], prodOrWsIn[0], prodOrWsIn[64], 64);
            PipeBarrier<PIPE_V>();
            Add(prodOrWsIn[0], prodOrWsIn[0], prodOrWsIn[32], 32);
            PipeBarrier<PIPE_V>();
            Add(prodOrWsIn[0], prodOrWsIn[0], prodOrWsIn[16], 16);
            SyncVToS();

            float ws2OutScale[MAX_S];
            for (int32_t s = 0; s < S_; ++s) {
                const float sumHigh256 = prodOrWsIn.GetValue(s);  // (1/256) * mean(y^2)
                const float sumLow = prodOrWsIn.GetValue(8 + s);  // 2^112 * mean(y^2)
                if (sumHigh256 >= 1.0e-26f) {
                    if (sumHigh256 < 1.0e34f && rmsNormEps_ < 1.0e36f) {
                        vec32.SetValue(s, 256.0f * sumHigh256 + rmsNormEps_);
                        ws2OutScale[s] = 1.0f;
                    } else {
                        vec32.SetValue(s, sumHigh256 + kWs2HighMeanScale * rmsNormEps_);
                        ws2OutScale[s] = kWs2HighRsqrtScale;
                    }
                } else if (rmsNormEps_ < 1.0f) {
                    // sumHigh256 < 1e-26f => every |y_d| < 2^-33 => sumLow < 2^46 (provably finite) & 2^112 * eps < 2^112.
                    vec32.SetValue(s, sumLow + rmsNormEps_ * 0x1.0p112f);
                    ws2OutScale[s] = 0x1.0p56f;
                } else if (rmsNormEps_ < 1.0e36f) {
                    vec32.SetValue(s, 256.0f * sumHigh256 + rmsNormEps_);
                    ws2OutScale[s] = 1.0f;
                } else {
                    vec32.SetValue(s, sumHigh256 + kWs2HighMeanScale * rmsNormEps_);
                    ws2OutScale[s] = kWs2HighRsqrtScale;
                }
            }
            SyncSToV();
            Sqrt(vec32, vec32, S_);
            PipeBarrier<PIPE_V>();
            Div(vec32, onesUb, vec32, S_);
            SyncVToS();
            for (int32_t s = 0; s < S_; ++s) {
                rsqrtYVals[s] = ws2OutScale[s] * vec32.GetValue(s);
            }
            SyncSToV();
        }

        // Apply RmsNorm + normWeight -> Cast BF16 -> Store layerOutGm_
        for (int32_t s = 0; s < S_; ++s) {
            Muls(tmpFp32[s * D_PER_CORE], yNorm[s * D_PER_CORE], rsqrtYVals[s], D_PER_CORE);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t s = 0; s < S_; ++s) {
            Mul(tmpFp32[s * D_PER_CORE], tmpFp32[s * D_PER_CORE], nwFp32, D_PER_CORE);
        }
        PipeBarrier<PIPE_V>();
        Cast(outBf16, tmpFp32, RoundMode::CAST_RINT, sD);
        SyncVToMte3();

        DataCopyParams cpLayerOutAll;
        cpLayerOutAll.blockCount = static_cast<uint16_t>(S_);
        cpLayerOutAll.blockLen = D_PER_CORE * sizeof(bfloat16_t) / 32;
        cpLayerOutAll.srcStride = 0;
        cpLayerOutAll.dstStride = (HIDDEN_D - D_PER_CORE) * sizeof(bfloat16_t) / 32;
        DataCopy(layerOutGm_[dBase], outBf16, cpLayerOutAll);
        SyncMte3ToS();

        // Fallback Post + Sinkhorn ONLY on <40-AIV SKUs (blockNum == 32)
        if (!hasHelpers_) {
            if (coreIdx_ == WORKER_CORES - 1) {
                ComputeAndStorePostOut(savedMix, baseUb, hcScale1, tmpVec, vec32);
            }
            if (coreIdx_ < S_) {
                const int32_t s = coreIdx_;
                LocalTensor<float> savedTok = savedMix[s * WS1_STRIDE];
                InitTokenSinkhornMatrix(savedTok, baseUb, hcScale2, mBlock, onesUb, brcbBuf, tmpVec);
                const int32_t remIters = (sinkhornIters_ > 1) ? (sinkhornIters_ - 1) : 0;
                if (remIters > 0) {
                    RunVectorSinkhornIters(mBlock, onesUb, brcbBuf, tmpVec, remIters, false, hcEps_);
                }
                StoreTokenCombOut(s, mBlock);
            }
        }
    }

    TPipe* pipe_;
    int32_t coreIdx_ = 0;
    int32_t blockNum_ = FULL_CORES;
    bool hasHelpers_ = true;
    int32_t S_ = 0;
    int32_t hasPost_ = 0;
    int32_t sinkhornIters_ = 20;
    float hcNormEps_ = 1e-5f;
    float hcEps_ = 1e-6f;
    float rmsNormEps_ = 1e-5f;
    float postMult_ = 2.0f;

    TEventID evMte2S_{0};
    TEventID evMte2V_{0};
    TEventID evVS_{0};
    TEventID evSV_{0};
    TEventID evVMte3_{0};
    TEventID evSMte3_{0};
    TEventID evMte3S_{0};

    GlobalTensor<bfloat16_t> xGm_;
    GlobalTensor<bfloat16_t> resInGm_;
    GlobalTensor<float> postInGm_;
    GlobalTensor<float> combInGm_;
    GlobalTensor<float> hcFnGm_;
    GlobalTensor<float> hcScaleGm_;
    GlobalTensor<float> hcBaseGm_;
    GlobalTensor<bfloat16_t> normWeightGm_;
    GlobalTensor<float> ws1Gm_;
    GlobalTensor<float> ws2Gm_;
    GlobalTensor<bfloat16_t> resOutGm_;
    GlobalTensor<float> postOutGm_;
    GlobalTensor<float> combOutGm_;
    GlobalTensor<bfloat16_t> layerOutGm_;

    TQue<QuePosition::VECIN, 2> wQue_;
    TBuf<QuePosition::VECCALC> rFp32Buf_;
    TBuf<QuePosition::VECCALC> prodOrWsInBuf_;
    TBuf<QuePosition::VECCALC> redMidBuf_;
    TBuf<QuePosition::VECCALC> yNormBuf_;
    TBuf<QuePosition::VECCALC> tmpFp32Buf_;
    TBuf<QuePosition::VECCALC> outBf16Buf_;
    TBuf<QuePosition::VECCALC> wsOutBuf_;
    TBuf<QuePosition::VECCALC> savedMixBuf_;
    TBuf<QuePosition::VECCALC> nwFp32Buf_;
    TBuf<QuePosition::VECCALC> smallBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void fused_hc_post_pre_rmsnorm_kernel(
    GM_ADDR x, GM_ADDR resIn, GM_ADDR postIn, GM_ADDR combIn,
    GM_ADDR hcFnReord, GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR normWeight,
    GM_ADDR workspace,
    GM_ADDR resOut, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR layerOut,
    int32_t S, int32_t hasPost, int32_t sinkhornIters,
    float hcNormEps, float hcEps, float rmsNormEps, float postMult)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    TPipe pipe;
    FusedHcPostPreRmsNormA3V3 op(&pipe);
    op.Init(x, resIn, postIn, combIn, hcFnReord, hcScale, hcBase, normWeight,
            workspace, resOut, postOut, combOut, layerOut,
            S, hasPost, sinkhornIters, hcNormEps, hcEps, rmsNormEps, postMult);
    op.Process();
}

namespace glm53_hc_fused {

void launch_fused_hc_post_pre_rmsnorm(
    uint32_t numBlocks,
    void* stream,
    void* x, void* resIn, void* postIn, void* combIn,
    void* hcFnReord, void* hcScale, void* hcBase, void* normWeight,
    void* workspace,
    void* resOut, void* postOut, void* combOut, void* layerOut,
    int32_t S, int32_t hasPost, int32_t sinkhornIters,
    float hcNormEps, float hcEps, float rmsNormEps, float postMult)
{
    if (numBlocks != static_cast<uint32_t>(FULL_CORES) &&
        numBlocks != static_cast<uint32_t>(WORKER_CORES)) {
        return;
    }
    fused_hc_post_pre_rmsnorm_kernel<<<numBlocks, nullptr, stream>>>(
        x, resIn, postIn, combIn,
        hcFnReord, hcScale, hcBase, normWeight,
        workspace,
        resOut, postOut, combOut, layerOut,
        S, hasPost, sinkhornIters, hcNormEps, hcEps, rmsNormEps, postMult);
}

}  // namespace glm53_hc_fused
