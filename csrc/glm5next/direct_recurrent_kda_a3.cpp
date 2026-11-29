// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Pure-AIV V-Striped DirectRecurrentKda for GLM-5.3-Flash Decode (Ascend 910C / Atlas A3).
// Supports runtime local head count 1 <= H <= 64 (covering TP=1/2/4/8/16 and general H),
// K=128, V=128, BF16 Q/K/V/Gate/Beta/Out (including non-32B-aligned packed GM pitches such as
// TP=8 stride=3336 and TP=16 stride=1796), FP32 V-first state [slots, H, 128, 128], and
// arbitrary B / T / state_indices span via dual-mode bounded metadata:
//  - Small-batch bulk path (B <= 32 && idxCount <= 256): bulk metadata load + O(B^2) Bloom-pruned
//    exact cross-request slot-alias check + full (b, h, v_stripe) AIV parallelism.
//  - Large-batch / wide-table streaming path (B > 32 || idxCount > 256): bounded 32-req chunked
//    global validation + (h, v_stripe)-owned sequential batch execution with PipeBarrier<PIPE_ALL>()
//    (100% alias-safe and ACLGraph capture/replay safe, zero extra UB beyond 174 KiB TBuf).

#ifdef ASCENDC_DEBUG
#error "ASCENDC_DEBUG must not be enabled when overflow_status is disabled"
#endif

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr uint32_t kMaxH = 64;
constexpr uint32_t kMaxP = 64;             // round_up(kMaxH, 16)
constexpr uint32_t kK = 128;
constexpr uint32_t kV = 128;
constexpr uint32_t kMaxMtp = 8;
constexpr uint32_t kBulkMaxB = 32;
constexpr uint32_t kBulkMaxMetaIdx = 256;
constexpr uint32_t kStreamChunkB = 32;     // fits cleanly inside cu(544B) & acc(256B)
constexpr uint32_t kSubVMax = 64;          // 64 * 128 * 4B = 32 KiB
constexpr uint32_t kRepLen = 64;           // 256B = 64 FP32
constexpr uint32_t kRowRepStride = 16;     // 128 FP32 / 8 = 16 blocks
constexpr uint32_t kUbAllocBytes = 174U * 1024U;

constexpr uint32_t RoundUp32(uint32_t bytes) {
    return (bytes + 31U) & ~31U;
}

constexpr uint32_t kExpectedUbBytes =
    4U * RoundUp32(kSubVMax * kK * 4U) +       // stateBuf0/1, statePref, tmpUb
    RoundUp32(2U * kMaxMtp * kK * 4U) +        // qkUb
    RoundUp32(kMaxMtp * kK * 4U) +             // gUb
    RoundUp32(kMaxMtp * kK * 4U) +             // kgUb
    RoundUp32(kMaxMtp * kV * 4U) +             // vUb
    4U * RoundUp32(kMaxMtp * kK * 2U) +        // q/k/g/vInBf16
    RoundUp32(kMaxMtp * kMaxP * 2U) +          // betaInBf16
    RoundUp32(kMaxMtp * kMaxP * 4U) +          // betaFp32
    RoundUp32(kMaxH * 4U) +                    // aLogUb
    RoundUp32(kK * 4U) +                       // dtBiasUb
    RoundUp32(kSubVMax * 8U * 4U) +            // redMidUb
    RoundUp32(kSubVMax * 4U) +                 // deltaUb
    RoundUp32(kSubVMax * 8U * 4U) +            // deltaBrcbUb
    RoundUp32(kSubVMax * 4U) +                 // attnFp32Ub
    2U * RoundUp32(kSubVMax * 2U) +            // attnOutBf16_0/1
    RoundUp32(2U * kMaxMtp * 4U) +             // normsUb
    RoundUp32(kMaxMtp * kK * 4U) +             // onesUb
    RoundUp32((kBulkMaxB + 1U) * 8U) +         // cuUb (also >= (kStreamChunkB+1)*8)
    RoundUp32(kBulkMaxMetaIdx * 8U) +          // idxUb (also >= kMaxMtp*8)
    RoundUp32(kBulkMaxB * 8U);                 // accUb (also >= kStreamChunkB*8)

static_assert(kExpectedUbBytes <= kUbAllocBytes, "DirectRecurrentKdaA3 UB layout exceeds 174 KiB TBuf");
static_assert(kStreamChunkB <= kBulkMaxB, "kStreamChunkB must fit inside cu/acc UB regions");

class DirectRecurrentKdaA3 {
public:
    __aicore__ inline static uint32_t AllocOff(uint32_t& off, uint32_t bytes) {
        uint32_t cur = off;
        off += ((bytes + 31U) & ~31U);
        return cur;
    }

    __aicore__ inline void Init(
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR rawGate, GM_ADDR rawBeta,
        GM_ADDR state, GM_ADDR cuSeqlens, GM_ADDR stateIndices, GM_ADDR numAccepted,
        GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR out,
        int64_t H, int64_t B, int64_t T, int64_t outTokens, int64_t stateCapacity,
        int64_t ssmStateStride, int64_t idxCount,
        int64_t qTokStride, int64_t kTokStride, int64_t vTokStride,
        int64_t gTokStride, int64_t betaTokStride,
        int64_t stateStride0, int64_t stateStride1,
        float scale, float lowerBound, int32_t vStripes,
        int32_t hasAccepted, int32_t cuIsI64, int32_t idxIsI64, int32_t accIsI64,
        TPipe* pipe)
    {
        queryGmAddr_ = query;
        keyGmAddr_ = key;
        valueGmAddr_ = value;
        gateGmAddr_ = rawGate;
        betaGmAddr_ = rawBeta;
        stateGmAddr_ = state;
        cuGmAddr_ = cuSeqlens;
        idxGmAddr_ = stateIndices;
        accGmAddr_ = numAccepted;
        aLogGmAddr_ = aLog;
        dtBiasGmAddr_ = dtBias;
        outGmAddr_ = out;

        aLogGm_.SetGlobalBuffer((__gm__ float*)aLog);

        H_ = static_cast<uint32_t>(H);
        betaP_ = (H_ + 15U) & ~15U;
        B_ = static_cast<uint64_t>(B);
        T_ = static_cast<uint64_t>(T);
        outTokens_ = static_cast<uint64_t>(outTokens);
        stateCap_ = static_cast<uint64_t>(stateCapacity);
        ssmStride_ = static_cast<uint64_t>(ssmStateStride);
        idxCount_ = static_cast<uint64_t>(idxCount);
        qTokStride_ = static_cast<uint64_t>(qTokStride);
        kTokStride_ = static_cast<uint64_t>(kTokStride);
        vTokStride_ = static_cast<uint64_t>(vTokStride);
        gTokStride_ = static_cast<uint64_t>(gTokStride);
        betaTokStride_ = static_cast<uint64_t>(betaTokStride);
        stateStride0_ = static_cast<uint64_t>(stateStride0);
        stateStride1_ = static_cast<uint64_t>(stateStride1);
        scale_ = scale;
        lowerBound_ = lowerBound;
        vStripes_ = static_cast<uint32_t>(vStripes);
        hasAccepted_ = (hasAccepted != 0);
        cuIsI64_ = (cuIsI64 != 0);
        idxIsI64_ = (idxIsI64 != 0);
        accIsI64_ = (accIsI64 != 0);
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();

        // Single flat TBuf (<= 174 KiB < 192 KiB UB, verified by static_assert above)
        pipe->InitBuffer(ubBuf_, kUbAllocBytes);
        uint32_t off = 0;
        stateBuf0_     = ubBuf_.GetWithOffset<float>(kSubVMax * kK, AllocOff(off, kSubVMax * kK * 4U));
        stateBuf1_     = ubBuf_.GetWithOffset<float>(kSubVMax * kK, AllocOff(off, kSubVMax * kK * 4U));
        statePref_     = ubBuf_.GetWithOffset<float>(kSubVMax * kK, AllocOff(off, kSubVMax * kK * 4U));
        tmpUb_         = ubBuf_.GetWithOffset<float>(kSubVMax * kK, AllocOff(off, kSubVMax * kK * 4U));
        qkUb_          = ubBuf_.GetWithOffset<float>(2U * kMaxMtp * kK, AllocOff(off, 2U * kMaxMtp * kK * 4U));
        gUb_           = ubBuf_.GetWithOffset<float>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 4U));
        kgUb_          = ubBuf_.GetWithOffset<float>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 4U));
        vUb_           = ubBuf_.GetWithOffset<float>(kMaxMtp * kV, AllocOff(off, kMaxMtp * kV * 4U));
        qInBf16_       = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 2U));
        kInBf16_       = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 2U));
        gInBf16_       = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 2U));
        vInBf16_       = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kV, AllocOff(off, kMaxMtp * kV * 2U));
        betaInBf16_    = ubBuf_.GetWithOffset<bfloat16_t>(kMaxMtp * kMaxP, AllocOff(off, kMaxMtp * kMaxP * 2U));
        betaFp32_      = ubBuf_.GetWithOffset<float>(kMaxMtp * kMaxP, AllocOff(off, kMaxMtp * kMaxP * 4U));
        aLogUb_        = ubBuf_.GetWithOffset<float>(kMaxH, AllocOff(off, kMaxH * 4U));
        dtBiasUb_      = ubBuf_.GetWithOffset<float>(kK, AllocOff(off, kK * 4U));
        redMidUb_      = ubBuf_.GetWithOffset<float>(kSubVMax * 8U, AllocOff(off, kSubVMax * 8U * 4U));
        deltaUb_       = ubBuf_.GetWithOffset<float>(kSubVMax, AllocOff(off, kSubVMax * 4U));
        deltaBrcbUb_   = ubBuf_.GetWithOffset<float>(kSubVMax * 8U, AllocOff(off, kSubVMax * 8U * 4U));
        attnFp32Ub_    = ubBuf_.GetWithOffset<float>(kSubVMax, AllocOff(off, kSubVMax * 4U));
        attnOutBf16_0_ = ubBuf_.GetWithOffset<bfloat16_t>(kSubVMax, AllocOff(off, kSubVMax * 2U));
        attnOutBf16_1_ = ubBuf_.GetWithOffset<bfloat16_t>(kSubVMax, AllocOff(off, kSubVMax * 2U));
        normsUb_       = ubBuf_.GetWithOffset<float>(2U * kMaxMtp, AllocOff(off, 2U * kMaxMtp * 4U));
        onesUb_        = ubBuf_.GetWithOffset<float>(kMaxMtp * kK, AllocOff(off, kMaxMtp * kK * 4U));
        uint32_t cuOff  = AllocOff(off, (kBulkMaxB + 1U) * 8U);
        uint32_t idxOff = AllocOff(off, kBulkMaxMetaIdx * 8U);
        uint32_t accOff = AllocOff(off, kBulkMaxB * 8U);
        cuI32Ub_  = ubBuf_.GetWithOffset<int32_t>(kBulkMaxB + 1U, cuOff);
        cuI64Ub_  = ubBuf_.GetWithOffset<int64_t>(kBulkMaxB + 1U, cuOff);
        idxI32Ub_ = ubBuf_.GetWithOffset<int32_t>(kBulkMaxMetaIdx, idxOff);
        idxI64Ub_ = ubBuf_.GetWithOffset<int64_t>(kBulkMaxMetaIdx, idxOff);
        accI32Ub_ = ubBuf_.GetWithOffset<int32_t>(kBulkMaxB, accOff);
        accI64Ub_ = ubBuf_.GetWithOffset<int64_t>(kBulkMaxB, accOff);

        pipe_        = pipe;
        evMte2V_     = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evMte2V_st_  = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evMte2S_     = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evSMte2_     = pipe_->AllocEventID<HardEvent::S_MTE2>();
        evVMte2_     = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evVS_        = pipe_->AllocEventID<HardEvent::V_S>();
        evVMte3_[0]  = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evVMte3_[1]  = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evMte3V_[0]  = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evMte3V_[1]  = pipe_->AllocEventID<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ReleaseEvents() {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_st_);
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evMte2S_);
        pipe_->ReleaseEventID<HardEvent::S_MTE2>(evSMte2_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evVMte2_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_[0]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_[1]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evMte3V_[0]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evMte3V_[1]);
    }

    __aicore__ inline int64_t GetCu(uint32_t i) const {
        return cuIsI64_ ? cuI64Ub_.GetValue(i) : static_cast<int64_t>(cuI32Ub_.GetValue(i));
    }
    __aicore__ inline int64_t GetIdx(uint32_t i) const {
        return idxIsI64_ ? idxI64Ub_.GetValue(i) : static_cast<int64_t>(idxI32Ub_.GetValue(i));
    }
    __aicore__ inline int64_t GetAcc(uint32_t i) const {
        return accIsI64_ ? accI64Ub_.GetValue(i) : static_cast<int64_t>(accI32Ub_.GetValue(i));
    }

    __aicore__ inline void LoadCuSliceSync(uint64_t startIdx, uint32_t count) {
        SetFlag<HardEvent::S_MTE2>(evSMte2_);
        WaitFlag<HardEvent::S_MTE2>(evSMte2_);
        if (cuIsI64_) {
            GlobalTensor<int64_t> g;
            g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuGmAddr_) + startIdx);
            DataCopyExtParams p{1U, static_cast<uint32_t>(count * 8U), 0U, 0U, 0U};
            DataCopyPadExtParams<int64_t> pad{false, 0U, 0U, 0};
            DataCopyPad(cuI64Ub_, g, p, pad);
        } else {
            GlobalTensor<int32_t> g;
            g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuGmAddr_) + startIdx);
            DataCopyExtParams p{1U, static_cast<uint32_t>(count * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
            DataCopyPad(cuI32Ub_, g, p, pad);
        }
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
    }

    __aicore__ inline void LoadCuAndAccChunkSync(uint64_t startBatch, uint32_t chunkB) {
        SetFlag<HardEvent::S_MTE2>(evSMte2_);
        WaitFlag<HardEvent::S_MTE2>(evSMte2_);
        if (cuIsI64_) {
            GlobalTensor<int64_t> gCu;
            gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuGmAddr_) + startBatch);
            DataCopyExtParams pCu{1U, static_cast<uint32_t>((chunkB + 1U) * 8U), 0U, 0U, 0U};
            DataCopyPadExtParams<int64_t> padI64{false, 0U, 0U, 0};
            DataCopyPad(cuI64Ub_, gCu, pCu, padI64);
        } else {
            GlobalTensor<int32_t> gCu;
            gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuGmAddr_) + startBatch);
            DataCopyExtParams pCu{1U, static_cast<uint32_t>((chunkB + 1U) * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> padI32{false, 0U, 0U, 0};
            DataCopyPad(cuI32Ub_, gCu, pCu, padI32);
        }
        if (hasAccepted_) {
            if (accIsI64_) {
                GlobalTensor<int64_t> gAcc;
                gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(accGmAddr_) + startBatch);
                DataCopyExtParams pAcc{1U, static_cast<uint32_t>(chunkB * 8U), 0U, 0U, 0U};
                DataCopyPadExtParams<int64_t> padI64{false, 0U, 0U, 0};
                DataCopyPad(accI64Ub_, gAcc, pAcc, padI64);
            } else {
                GlobalTensor<int32_t> gAcc;
                gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accGmAddr_) + startBatch);
                DataCopyExtParams pAcc{1U, static_cast<uint32_t>(chunkB * 4U), 0U, 0U, 0U};
                DataCopyPadExtParams<int32_t> padI32{false, 0U, 0U, 0};
                DataCopyPad(accI32Ub_, gAcc, pAcc, padI32);
            }
        }
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
    }

    __aicore__ inline void LoadIdxSliceSync(uint64_t startIdx, uint32_t count) {
        SetFlag<HardEvent::S_MTE2>(evSMte2_);
        WaitFlag<HardEvent::S_MTE2>(evSMte2_);
        if (idxIsI64_) {
            GlobalTensor<int64_t> g;
            g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idxGmAddr_) + startIdx);
            DataCopyExtParams p{1U, static_cast<uint32_t>(count * 8U), 0U, 0U, 0U};
            DataCopyPadExtParams<int64_t> pad{false, 0U, 0U, 0};
            DataCopyPad(idxI64Ub_, g, p, pad);
        } else {
            GlobalTensor<int32_t> g;
            g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idxGmAddr_) + startIdx);
            DataCopyExtParams p{1U, static_cast<uint32_t>(count * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
            DataCopyPad(idxI32Ub_, g, p, pad);
        }
        SetFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
    }

    __aicore__ inline void ReduceSumK128Fast(LocalTensor<float>& dst, LocalTensor<float>& src, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Add(src[kRepLen], src, src[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, kRowRepStride});
        PipeBarrier<PIPE_V>();
        BlockReduceSum(redMidUb_, src[kRepLen], rep, kRepLen, 1, 1, kRowRepStride);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(dst, redMidUb_, static_cast<uint8_t>(rows / 8U), kRepLen, 1, 1, 8);
    }

    __aicore__ inline void ReduceSumK128Small(LocalTensor<float>& dst, LocalTensor<float>& src, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Add(src[kRepLen], src, src[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, kRowRepStride});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, src[kRepLen], kRepLen, rep, 1, 1, kRowRepStride);
    }

    __aicore__ inline void MatVecMulK128(const LocalTensor<float>& mat, const LocalTensor<float>& vec,
                                         LocalTensor<float>& dst, uint32_t rows) {
        const uint8_t rep = static_cast<uint8_t>(rows);
        Mul(dst[0],       mat[0],       vec[0],       kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        Mul(dst[kRepLen], mat[kRepLen], vec[kRepLen], kRepLen, rep, {1, 1, 1, kRowRepStride, kRowRepStride, 0});
    }

    __aicore__ inline void ZeroPaddingRows(uint64_t validTokens) {
        if (outTokens_ <= validTokens) {
            return;
        }
        const uint64_t padRows = outTokens_ - validTokens;
        const uint32_t rowElems = H_ * kV;  // <= 64 * 128 = 8192 BF16 = 16 KiB <= 32 KiB stateBuf0_
        LocalTensor<bfloat16_t> zeroBuf = stateBuf0_.ReinterpretCast<bfloat16_t>();
        Duplicate(zeroBuf, static_cast<bfloat16_t>(0.0f), rowElems);
        SetFlag<HardEvent::V_MTE3>(evVMte3_[0]);
        WaitFlag<HardEvent::V_MTE3>(evVMte3_[0]);
        for (uint64_t r = static_cast<uint64_t>(blockIdx_); r < padRows; r += static_cast<uint64_t>(blockNum_)) {
            uint64_t off = (validTokens + r) * static_cast<uint64_t>(rowElems);
            GlobalTensor<bfloat16_t> gOutRow;
            gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGmAddr_) + off);
            DataCopy(gOutRow, zeroBuf, rowElems);
        }
        SetFlag<HardEvent::MTE3_V>(evMte3V_[0]);
        WaitFlag<HardEvent::MTE3_V>(evMte3V_[0]);
    }

    __aicore__ inline void Process() {
        ProcessBody();
        ReleaseEvents();
    }

    __aicore__ inline void ProcessBody() {
        if (H_ == 0U || H_ > kMaxH || B_ == 0ULL || (vStripes_ != 1U && vStripes_ != 2U && vStripes_ != 4U)) {
            return;
        }

        const uint32_t aLogAligned = (H_ + 7U) & ~7U;
        const uint8_t aLogRightPad = static_cast<uint8_t>(aLogAligned - H_);
        const bool useBulkMeta = (B_ <= static_cast<uint64_t>(kBulkMaxB)) &&
                                 (idxCount_ <= static_cast<uint64_t>(kBulkMaxMetaIdx));

        if (useBulkMeta) {
            ProcessBulkPath(aLogAligned, aLogRightPad);
        } else {
            ProcessStreamingPath(aLogAligned, aLogRightPad);
        }
    }

    __aicore__ inline void ProcessBulkPath(uint32_t aLogAligned, uint8_t aLogRightPad) {
        const uint32_t B32 = static_cast<uint32_t>(B_);
        // 1. Bulk-load ALL metadata + aLog[H] ONCE via MTE2
        {
            const DataCopyPadExtParams<int64_t> noPadI64{false, 0U, 0U, 0};
            const DataCopyPadExtParams<int32_t> noPadI32{false, 0U, 0U, 0};
            uint32_t cuBytes = (B32 + 1U) * (cuIsI64_ ? 8U : 4U);
            DataCopyExtParams pCu{1U, cuBytes, 0U, 0U, 0U};
            if (cuIsI64_) {
                GlobalTensor<int64_t> gCu;
                gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuGmAddr_));
                DataCopyPad(cuI64Ub_, gCu, pCu, noPadI64);
            } else {
                GlobalTensor<int32_t> gCu;
                gCu.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuGmAddr_));
                DataCopyPad(cuI32Ub_, gCu, pCu, noPadI32);
            }
            uint32_t idxBytes = static_cast<uint32_t>(idxCount_) * (idxIsI64_ ? 8U : 4U);
            if (idxBytes > 0U) {
                DataCopyExtParams pIdx{1U, idxBytes, 0U, 0U, 0U};
                if (idxIsI64_) {
                    GlobalTensor<int64_t> gIdx;
                    gIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idxGmAddr_));
                    DataCopyPad(idxI64Ub_, gIdx, pIdx, noPadI64);
                } else {
                    GlobalTensor<int32_t> gIdx;
                    gIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idxGmAddr_));
                    DataCopyPad(idxI32Ub_, gIdx, pIdx, noPadI32);
                }
            }
            if (hasAccepted_) {
                uint32_t accBytes = B32 * (accIsI64_ ? 8U : 4U);
                DataCopyExtParams pAcc{1U, accBytes, 0U, 0U, 0U};
                if (accIsI64_) {
                    GlobalTensor<int64_t> gAcc;
                    gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(accGmAddr_));
                    DataCopyPad(accI64Ub_, gAcc, pAcc, noPadI64);
                } else {
                    GlobalTensor<int32_t> gAcc;
                    gAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accGmAddr_));
                    DataCopyPad(accI32Ub_, gAcc, pAcc, noPadI32);
                }
            }
            DataCopyExtParams aLogP{1U, static_cast<uint32_t>(H_ * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<float> aLogPad{aLogRightPad > 0U, 0U, aLogRightPad, 0.0f};
            DataCopyPad(aLogUb_, aLogGm_, aLogP, aLogPad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
        }

        Duplicate(onesUb_, 1.0f, kMaxMtp * kK);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Exp(aLogUb_, aLogUb_, aLogAligned);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        WaitFlag<HardEvent::V_S>(evVS_);

        // Validate cuSeqlens identically to fla_npu::ValidateCuSeqlens()
        int64_t prev = GetCu(0U);
        bool cuValid = (prev == 0);
        for (uint32_t b = 0U; b < B32 && cuValid; ++b) {
            int64_t nxt = GetCu(b + 1U);
            if (nxt < prev || static_cast<uint64_t>(nxt) > T_) {
                cuValid = false;
                break;
            }
            int64_t len = nxt - prev;
            if (len > static_cast<int64_t>(kMaxMtp) ||
                (ssmStride_ > 0ULL && static_cast<uint64_t>(len) > ssmStride_)) {
                cuValid = false;
                break;
            }
            prev = nxt;
        }
        if (!cuValid) {
            ZeroPaddingRows(0ULL);
            return;
        }

        int64_t batchMin[kBulkMaxB];
        int64_t batchMax[kBulkMaxB];
        uint64_t batchMask[kBulkMaxB];
        uint32_t batchBase[kBulkMaxB];
        uint8_t batchLen[kBulkMaxB];
        uint32_t validBatchLimit = B32;
        for (uint32_t b = 0U; b < B32; ++b) {
            int64_t seq0 = GetCu(b);
            int64_t seq1 = GetCu(b + 1U);
            int64_t seqLen = seq1 - seq0;
            batchLen[b] = 0U;
            batchMask[b] = 0ULL;
            if (seqLen == 0) continue;
            if (hasAccepted_) {
                int64_t acc = GetAcc(b);
                if (acc <= 0 || acc > seqLen) {
                    validBatchLimit = b;
                    break;
                }
            }
            bool ok = true;
            int64_t bMin = 0;
            int64_t bMax = 0;
            uint64_t bMask = 0ULL;
            uint32_t bBase = 0U;
            for (int64_t s = 0; s < seqLen; ++s) {
                uint64_t metaOff = (ssmStride_ == 0ULL)
                    ? static_cast<uint64_t>(seq0 + s)
                    : (static_cast<uint64_t>(b) * ssmStride_ + static_cast<uint64_t>(s));
                if (metaOff >= idxCount_) {
                    ok = false;
                    break;
                }
                if (s == 0) {
                    bBase = static_cast<uint32_t>(metaOff);
                }
                int64_t sl = GetIdx(static_cast<uint32_t>(metaOff));
                if (sl < 0 || static_cast<uint64_t>(sl) >= stateCap_) {
                    ok = false;
                    break;
                }
                if (s == 0) {
                    bMin = sl;
                    bMax = sl;
                } else {
                    if (sl < bMin) bMin = sl;
                    if (sl > bMax) bMax = sl;
                }
                bMask |= (1ULL << (static_cast<uint64_t>(sl) & 63U));
            }
            if (!ok) {
                validBatchLimit = b;
                break;
            }
            batchMin[b] = bMin;
            batchMax[b] = bMax;
            batchMask[b] = bMask;
            batchBase[b] = bBase;
            batchLen[b] = static_cast<uint8_t>(seqLen);
        }

        // Detect cross-request SSM state-slot aliasing; prune disjoint ranges and 64-bit masks first.
        bool hasSlotAlias = false;
        for (uint32_t b1 = 0U; b1 < validBatchLimit && !hasSlotAlias; ++b1) {
            uint8_t l1 = batchLen[b1];
            if (l1 == 0U) continue;
            int64_t min1 = batchMin[b1];
            int64_t max1 = batchMax[b1];
            uint64_t mask1 = batchMask[b1];
            uint32_t base1 = batchBase[b1];
            for (uint32_t b2 = b1 + 1U; b2 < validBatchLimit && !hasSlotAlias; ++b2) {
                uint8_t l2 = batchLen[b2];
                if (l2 == 0U || max1 < batchMin[b2] || batchMax[b2] < min1) continue;
                uint64_t commonMask = mask1 & batchMask[b2];
                if (commonMask == 0ULL) continue;
                uint32_t base2 = batchBase[b2];
                for (uint8_t i1 = 0U; i1 < l1 && !hasSlotAlias; ++i1) {
                    int64_t sl1 = GetIdx(base1 + static_cast<uint32_t>(i1));
                    if (((1ULL << (static_cast<uint64_t>(sl1) & 63U)) & commonMask) == 0ULL) continue;
                    for (uint8_t i2 = 0U; i2 < l2; ++i2) {
                        if (sl1 == GetIdx(base2 + static_cast<uint32_t>(i2))) {
                            hasSlotAlias = true;
                            break;
                        }
                    }
                }
            }
        }

        const uint32_t vPerStripe = kV / vStripes_;
        const uint32_t subTiles = (vPerStripe > kSubVMax) ? 2U : 1U;
        const uint32_t curV = vPerStripe / subTiles;

        if (!hasSlotAlias) {
            const uint64_t hvCount = static_cast<uint64_t>(H_) * static_cast<uint64_t>(vStripes_);
            const uint64_t totalTasks = static_cast<uint64_t>(validBatchLimit) * hvCount;
            for (uint64_t task = static_cast<uint64_t>(blockIdx_); task < totalTasks; task += static_cast<uint64_t>(blockNum_)) {
                uint32_t b = static_cast<uint32_t>(task / hvCount);
                uint32_t rem = static_cast<uint32_t>(task % hvCount);
                uint32_t h = rem / vStripes_;
                uint32_t vs = rem % vStripes_;
                RunOneTaskBulk(b, h, vs, aLogUb_.GetValue(h), vPerStripe, subTiles, curV);
            }
        } else {
            const uint32_t hvTasks = H_ * vStripes_;
            for (uint32_t hv = blockIdx_; hv < hvTasks; hv += blockNum_) {
                uint32_t h = hv / vStripes_;
                uint32_t vs = hv % vStripes_;
                float expAVal = aLogUb_.GetValue(h);
                for (uint32_t b = 0U; b < validBatchLimit; ++b) {
                    RunOneTaskBulk(b, h, vs, expAVal, vPerStripe, subTiles, curV);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        const uint64_t zeroStart = static_cast<uint64_t>(GetCu(validBatchLimit));
        ZeroPaddingRows(zeroStart);
    }

    __aicore__ inline void ProcessStreamingPath(uint32_t aLogAligned, uint8_t aLogRightPad) {
        // 1. Load aLog[H] and initialize onesUb_
        {
            DataCopyExtParams aLogP{1U, static_cast<uint32_t>(H_ * 4U), 0U, 0U, 0U};
            DataCopyPadExtParams<float> aLogPad{aLogRightPad > 0U, 0U, aLogRightPad, 0.0f};
            DataCopyPad(aLogUb_, aLogGm_, aLogP, aLogPad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
        }
        Duplicate(onesUb_, 1.0f, kMaxMtp * kK);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        Exp(aLogUb_, aLogUb_, aLogAligned);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);

        // 2. Global cuSeqlens validation across ALL batches in bounded 32-req chunks
        bool cuValid = true;
        int64_t prev = 0;
        for (uint64_t c0 = 0ULL; c0 < B_ && cuValid; c0 += static_cast<uint64_t>(kStreamChunkB)) {
            uint32_t chunkB = static_cast<uint32_t>(
                ((B_ - c0) > static_cast<uint64_t>(kStreamChunkB)) ? static_cast<uint64_t>(kStreamChunkB) : (B_ - c0));
            LoadCuSliceSync(c0, chunkB + 1U);
            if (c0 == 0ULL) {
                prev = GetCu(0U);
                if (prev != 0) {
                    cuValid = false;
                    break;
                }
            }
            for (uint32_t lb = 0U; lb < chunkB; ++lb) {
                int64_t nxt = GetCu(lb + 1U);
                if (nxt < prev || static_cast<uint64_t>(nxt) > T_) {
                    cuValid = false;
                    break;
                }
                int64_t len = nxt - prev;
                if (len > static_cast<int64_t>(kMaxMtp) ||
                    (ssmStride_ > 0ULL && static_cast<uint64_t>(len) > ssmStride_)) {
                    cuValid = false;
                    break;
                }
                prev = nxt;
            }
        }
        if (!cuValid) {
            ZeroPaddingRows(0ULL);
            return;
        }

        // 3. Global stop-on-first-invalid-batch scan so ALL blocks (incl. blocks with no (h, vs) slice)
        //    agree on exact validBatchLimit and zeroStart BEFORE any state mutation occurs.
        uint64_t validBatchLimit = B_;
        uint64_t zeroStart = static_cast<uint64_t>(prev);
        bool hitInvalid = false;
        for (uint64_t c0 = 0ULL; c0 < B_ && !hitInvalid; c0 += static_cast<uint64_t>(kStreamChunkB)) {
            uint32_t chunkB = static_cast<uint32_t>(
                ((B_ - c0) > static_cast<uint64_t>(kStreamChunkB)) ? static_cast<uint64_t>(kStreamChunkB) : (B_ - c0));
            LoadCuAndAccChunkSync(c0, chunkB);
            for (uint32_t lb = 0U; lb < chunkB; ++lb) {
                int64_t seq0 = GetCu(lb);
                int64_t seq1 = GetCu(lb + 1U);
                int64_t seqLen = seq1 - seq0;
                if (seqLen == 0) continue;
                if (hasAccepted_) {
                    int64_t acc = GetAcc(lb);
                    if (acc <= 0 || acc > seqLen) {
                        validBatchLimit = c0 + static_cast<uint64_t>(lb);
                        zeroStart = static_cast<uint64_t>(seq0);
                        hitInvalid = true;
                        break;
                    }
                }
                uint64_t b = c0 + static_cast<uint64_t>(lb);
                uint64_t metaBase = (ssmStride_ == 0ULL) ? static_cast<uint64_t>(seq0) : (b * ssmStride_);
                if (metaBase > idxCount_ || static_cast<uint64_t>(seqLen) > (idxCount_ - metaBase)) {
                    validBatchLimit = b;
                    zeroStart = static_cast<uint64_t>(seq0);
                    hitInvalid = true;
                    break;
                }
                LoadIdxSliceSync(metaBase, static_cast<uint32_t>(seqLen));
                bool ok = true;
                for (uint32_t s = 0U; s < static_cast<uint32_t>(seqLen); ++s) {
                    int64_t sl = GetIdx(s);
                    if (sl < 0 || static_cast<uint64_t>(sl) >= stateCap_) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    validBatchLimit = b;
                    zeroStart = static_cast<uint64_t>(seq0);
                    hitInvalid = true;
                    break;
                }
            }
        }

        // 4. Execute each (h, vStripe) slice strictly owned by one block across b = 0..validBatchLimit-1
        //    so any cross-request / cross-chunk slot aliases update in exact sequential order.
        const uint32_t vPerStripe = kV / vStripes_;
        const uint32_t subTiles = (vPerStripe > kSubVMax) ? 2U : 1U;
        const uint32_t curV = vPerStripe / subTiles;
        const uint32_t hvTasks = H_ * vStripes_;
        for (uint32_t hv = blockIdx_; hv < hvTasks; hv += blockNum_) {
            uint32_t h = hv / vStripes_;
            uint32_t vs = hv % vStripes_;
            float expAVal = aLogUb_.GetValue(h);
            for (uint64_t c0 = 0ULL; c0 < validBatchLimit; c0 += static_cast<uint64_t>(kStreamChunkB)) {
                uint32_t chunkB = static_cast<uint32_t>(
                    ((validBatchLimit - c0) > static_cast<uint64_t>(kStreamChunkB))
                        ? static_cast<uint64_t>(kStreamChunkB)
                        : (validBatchLimit - c0));
                LoadCuAndAccChunkSync(c0, chunkB);
                for (uint32_t lb = 0U; lb < chunkB; ++lb) {
                    int64_t seq0 = GetCu(lb);
                    int64_t seq1 = GetCu(lb + 1U);
                    uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);
                    if (seqLen == 0U) continue;
                    uint64_t b = c0 + static_cast<uint64_t>(lb);
                    uint64_t metaBase = (ssmStride_ == 0ULL) ? static_cast<uint64_t>(seq0) : (b * ssmStride_);
                    LoadIdxSliceSync(metaBase, seqLen);
                    uint64_t stepSlots[kMaxMtp];
                    for (uint32_t s = 0U; s < seqLen; ++s) {
                        stepSlots[s] = static_cast<uint64_t>(GetIdx(s));
                    }
                    uint64_t initSlot = stepSlots[0];
                    if (hasAccepted_) {
                        initSlot = stepSlots[static_cast<uint32_t>(GetAcc(lb) - 1)];
                    }
                    RunOneTaskCore(
                        static_cast<uint64_t>(seq0), seqLen, h, vs, expAVal,
                        stepSlots, initSlot, vPerStripe, subTiles, curV);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        // 5. Zero trailing invalid-batch + padding rows [zeroStart, outTokens_) across all blocks.
        ZeroPaddingRows(zeroStart);
    }

    __aicore__ inline void RunOneTaskBulk(
        uint32_t b, uint32_t h, uint32_t vs, float expAVal,
        uint32_t vPerStripe, uint32_t subTiles, uint32_t curV)
    {
        int64_t seq0 = GetCu(b);
        int64_t seq1 = GetCu(b + 1U);
        uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);
        if (seqLen == 0U) return;

        uint64_t stepSlots[kMaxMtp];
        for (uint32_t s = 0U; s < seqLen; ++s) {
            uint64_t metaOff = (ssmStride_ == 0ULL)
                ? static_cast<uint64_t>(seq0 + static_cast<int64_t>(s))
                : (static_cast<uint64_t>(b) * ssmStride_ + static_cast<uint64_t>(s));
            stepSlots[s] = static_cast<uint64_t>(GetIdx(static_cast<uint32_t>(metaOff)));
        }
        uint64_t initSlot = stepSlots[0];
        if (hasAccepted_) {
            initSlot = stepSlots[static_cast<uint32_t>(GetAcc(b) - 1)];
        }
        RunOneTaskCore(
            static_cast<uint64_t>(seq0), seqLen, h, vs, expAVal,
            stepSlots, initSlot, vPerStripe, subTiles, curV);
    }

    __aicore__ inline void RunOneTaskCore(
        uint64_t seq0, uint32_t seqLen, uint32_t h, uint32_t vs, float expAVal,
        const uint64_t stepSlots[kMaxMtp], uint64_t initSlot,
        uint32_t vPerStripe, uint32_t subTiles, uint32_t curV)
    {
        const uint32_t vStartBase = vs * vPerStripe;
        const uint8_t betaRightPad = static_cast<uint8_t>(betaP_ - H_);
        const uint32_t betaElems = seqLen * betaP_;

        // MERGED MTE2 BURST: load Q, K, V, Gate, Beta(strided + exact 2*H bytes!), dtBias[h],
        // AND prefetch initial state sub-tile(s) in parallel with Q/K/Gate/Beta math!
        {
            uint64_t qOff = seq0 * qTokStride_ + static_cast<uint64_t>(h) * kK;
            uint64_t kOff = seq0 * kTokStride_ + static_cast<uint64_t>(h) * kK;
            uint64_t vOff = seq0 * vTokStride_ + static_cast<uint64_t>(h) * kV + static_cast<uint64_t>(vStartBase);
            uint64_t gOff = seq0 * gTokStride_ + static_cast<uint64_t>(h) * kK;
            uint64_t bOff = seq0 * betaTokStride_;

            GlobalTensor<bfloat16_t> gQ, gK, gV, gG, gB;
            gQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(queryGmAddr_) + qOff);
            gK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(keyGmAddr_) + kOff);
            gV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(valueGmAddr_) + vOff);
            gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gateGmAddr_) + gOff);
            gB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(betaGmAddr_) + bOff);

            DataCopyExtParams qP{static_cast<uint16_t>(seqLen), kK * 2U,
                                 static_cast<uint32_t>((qTokStride_ - kK) * 2U), 0U, 0U};
            DataCopyExtParams kP{static_cast<uint16_t>(seqLen), kK * 2U,
                                 static_cast<uint32_t>((kTokStride_ - kK) * 2U), 0U, 0U};
            DataCopyExtParams vP{static_cast<uint16_t>(seqLen), vPerStripe * 2U,
                                 static_cast<uint32_t>((vTokStride_ - vPerStripe) * 2U), 0U, 0U};
            DataCopyExtParams gP{static_cast<uint16_t>(seqLen), kK * 2U,
                                 static_cast<uint32_t>((gTokStride_ - kK) * 2U), 0U, 0U};
            DataCopyExtParams bP{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(H_ * 2U),
                                 static_cast<uint32_t>((betaTokStride_ - static_cast<uint64_t>(H_)) * 2U), 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> noPad{false, 0U, 0U, static_cast<bfloat16_t>(0.0f)};
            DataCopyPadExtParams<bfloat16_t> betaPad{betaRightPad > 0U, 0U, betaRightPad, static_cast<bfloat16_t>(0.0f)};

            DataCopyPad(qInBf16_, gQ, qP, noPad);
            DataCopyPad(kInBf16_, gK, kP, noPad);
            DataCopyPad(vInBf16_, gV, vP, noPad);
            DataCopyPad(gInBf16_, gG, gP, noPad);
            DataCopyPad(betaInBf16_, gB, bP, betaPad);

            GlobalTensor<float> gDt;
            gDt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBiasGmAddr_) + static_cast<uint64_t>(h) * kK);
            DataCopyExtParams dtP{1U, kK * 4U, 0U, 0U, 0U};
            DataCopyPadExtParams<float> noPadF{false, 0U, 0U, 0.0f};
            DataCopyPad(dtBiasUb_, gDt, dtP, noPadF);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);

            uint64_t st0GmOff = initSlot * stateStride0_ + static_cast<uint64_t>(h) * stateStride1_ +
                                static_cast<uint64_t>(vStartBase) * kK;
            GlobalTensor<float> gSt0;
            gSt0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateGmAddr_) + st0GmOff);
            DataCopy(stateBuf0_, gSt0, curV * kK);
            if (subTiles == 2U) {
                GlobalTensor<float> gSt1;
                gSt1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateGmAddr_) + st0GmOff + static_cast<uint64_t>(curV) * kK);
                DataCopy(statePref_, gSt1, curV * kK);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V_st_);
        }
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);

        const uint32_t skElems = seqLen * kK;
        Cast(qkUb_[0],       qInBf16_, RoundMode::CAST_NONE, skElems);
        Cast(qkUb_[skElems], kInBf16_, RoundMode::CAST_NONE, skElems);
        Cast(vUb_,           vInBf16_, RoundMode::CAST_NONE, seqLen * vPerStripe);
        Cast(gUb_,           gInBf16_, RoundMode::CAST_NONE, skElems);
        Cast(betaFp32_,      betaInBf16_, RoundMode::CAST_NONE, betaElems);
        PipeBarrier<PIPE_V>();

        // Batched L2Norm(Q, K) + vectorized Sigmoid(beta) + dtBias in ONE pass
        Mul(tmpUb_, qkUb_, qkUb_, 2U * skElems);
        Muls(betaFp32_, betaFp32_, -1.0f, betaElems);
        PipeBarrier<PIPE_V>();
        ReduceSumK128Small(normsUb_, tmpUb_, 2U * seqLen);
        Exp(betaFp32_, betaFp32_, betaElems);
        PipeBarrier<PIPE_V>();
        Sqrt(normsUb_, normsUb_, 2U * seqLen);
        Adds(betaFp32_, betaFp32_, 1.0f, betaElems);
        PipeBarrier<PIPE_V>();
        Div(betaFp32_, onesUb_, betaFp32_, betaElems);
        Add(gUb_[0],       gUb_[0],       dtBiasUb_[0],       kRepLen, static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        Add(gUb_[kRepLen], gUb_[kRepLen], dtBiasUb_[kRepLen], kRepLen, static_cast<uint8_t>(seqLen), {1, 1, 1, kRowRepStride, kRowRepStride, 0});
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);

        // Bounded Safe Gate: exp(lowerBound / (1 + exp(-expA * (g + dtBias))))
        Muls(gUb_, gUb_, expAVal, skElems);
        PipeBarrier<PIPE_V>();
        Muls(tmpUb_, gUb_, -1.0f, skElems);
        PipeBarrier<PIPE_V>();
        Exp(tmpUb_, tmpUb_, skElems);
        PipeBarrier<PIPE_V>();
        Adds(tmpUb_, tmpUb_, 1.0f, skElems);
        PipeBarrier<PIPE_V>();
        Div(gUb_, onesUb_, tmpUb_, skElems);
        PipeBarrier<PIPE_V>();
        Muls(gUb_, gUb_, lowerBound_, skElems);
        PipeBarrier<PIPE_V>();
        Exp(gUb_, gUb_, skElems);

        WaitFlag<HardEvent::V_S>(evVS_);
        float betas[kMaxMtp];
        for (uint32_t s = 0U; s < seqLen; ++s) {
            betas[s] = betaFp32_.GetValue(s * betaP_ + h);
            float nq = normsUb_.GetValue(s);
            float nk = normsUb_.GetValue(seqLen + s);
            Muls(qkUb_[s * kK], qkUb_[s * kK], (nq > 0.0f) ? (scale_ / nq) : scale_, kK);
            if (nk > 0.0f) {
                Muls(qkUb_[skElems + s * kK], qkUb_[skElems + s * kK], 1.0f / nk, kK);
            }
        }
        PipeBarrier<PIPE_V>();
        Mul(kgUb_, qkUb_[skElems], gUb_, skElems);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(evMte2V_st_);

        for (uint32_t st = 0U; st < subTiles; ++st) {
            uint32_t vOff = vStartBase + st * curV;
            bool mte3Busy[2] = {false, false};
            for (uint32_t s = 0U; s < seqLen; ++s) {
                uint32_t dstIdx = (s + 1U) & 1U;
                uint32_t srcIdx = s & 1U;
                LocalTensor<float>& stateSrc = (st == 1U && s == 0U) ? statePref_ : ((srcIdx == 0U) ? stateBuf0_ : stateBuf1_);
                LocalTensor<float>& stateDst = (dstIdx == 0U) ? stateBuf0_ : stateBuf1_;
                LocalTensor<bfloat16_t>& aOutBuf = (dstIdx == 0U) ? attnOutBf16_0_ : attnOutBf16_1_;

                LocalTensor<float> qRow  = qkUb_[s * kK];
                LocalTensor<float> kRow  = qkUb_[skElems + s * kK];
                LocalTensor<float> gRow  = gUb_[s * kK];
                LocalTensor<float> kgRow = kgUb_[s * kK];
                LocalTensor<float> vRow  = vUb_[s * vPerStripe + st * curV];

                if (mte3Busy[dstIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(evMte3V_[dstIdx]);
                    mte3Busy[dstIdx] = false;
                }

                // Dual zero-barrier MatVec: stateDst = stateSrc * gRow; tmpUb_ = stateSrc * kgRow
                MatVecMulK128(stateSrc, gRow, stateDst, curV);
                MatVecMulK128(stateSrc, kgRow, tmpUb_, curV);
                PipeBarrier<PIPE_V>();

                ReduceSumK128Fast(deltaUb_, tmpUb_, curV);
                PipeBarrier<PIPE_V>();

                Sub(deltaUb_, vRow, deltaUb_, curV);
                PipeBarrier<PIPE_V>();
                Muls(deltaUb_, deltaUb_, betas[s], curV);
                PipeBarrier<PIPE_V>();

                Brcb(deltaBrcbUb_, deltaUb_, static_cast<uint8_t>(curV / 8U), {1, 8});
                PipeBarrier<PIPE_V>();
                MulAddDst(stateDst[0],       deltaBrcbUb_, kRow[0],       kRepLen, static_cast<uint8_t>(curV), {1, 0, 1, kRowRepStride, 1, 0});
                MulAddDst(stateDst[kRepLen], deltaBrcbUb_, kRow[kRepLen], kRepLen, static_cast<uint8_t>(curV), {1, 0, 1, kRowRepStride, 1, 0});
                PipeBarrier<PIPE_V>();

                MatVecMulK128(stateDst, qRow, tmpUb_, curV);
                PipeBarrier<PIPE_V>();
                ReduceSumK128Fast(attnFp32Ub_, tmpUb_, curV);
                PipeBarrier<PIPE_V>();
                Cast(aOutBuf, attnFp32Ub_, RoundMode::CAST_RINT, curV);

                SetFlag<HardEvent::V_MTE3>(evVMte3_[dstIdx]);
                WaitFlag<HardEvent::V_MTE3>(evVMte3_[dstIdx]);

                uint64_t outStOff = stepSlots[s] * stateStride0_ + static_cast<uint64_t>(h) * stateStride1_ +
                                    static_cast<uint64_t>(vOff) * kK;
                GlobalTensor<float> gStOut;
                gStOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateGmAddr_) + outStOff);
                DataCopy(gStOut, stateDst, curV * kK);

                uint64_t attnGmOff = ((seq0 + static_cast<uint64_t>(s)) * static_cast<uint64_t>(H_) +
                                      static_cast<uint64_t>(h)) * kV + static_cast<uint64_t>(vOff);
                GlobalTensor<bfloat16_t> gAttnOut;
                gAttnOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGmAddr_) + attnGmOff);
                DataCopy(gAttnOut, aOutBuf, curV);

                SetFlag<HardEvent::MTE3_V>(evMte3V_[dstIdx]);
                mte3Busy[dstIdx] = true;
            }
            for (uint32_t bIdx = 0U; bIdx < 2U; ++bIdx) {
                if (mte3Busy[bIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(evMte3V_[bIdx]);
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(evVMte2_);
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
    }

private:
    GM_ADDR queryGmAddr_;
    GM_ADDR keyGmAddr_;
    GM_ADDR valueGmAddr_;
    GM_ADDR gateGmAddr_;
    GM_ADDR betaGmAddr_;
    GM_ADDR stateGmAddr_;
    GM_ADDR cuGmAddr_;
    GM_ADDR idxGmAddr_;
    GM_ADDR accGmAddr_;
    GM_ADDR aLogGmAddr_;
    GM_ADDR dtBiasGmAddr_;
    GM_ADDR outGmAddr_;
    GlobalTensor<float> aLogGm_;

    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<float> stateBuf0_, stateBuf1_, statePref_, tmpUb_;
    LocalTensor<float> qkUb_, gUb_, kgUb_, vUb_, betaFp32_, aLogUb_, dtBiasUb_;
    LocalTensor<float> redMidUb_, deltaUb_, deltaBrcbUb_, attnFp32Ub_, normsUb_, onesUb_;
    LocalTensor<bfloat16_t> qInBf16_, kInBf16_, gInBf16_, vInBf16_, betaInBf16_, attnOutBf16_0_, attnOutBf16_1_;
    LocalTensor<int32_t> cuI32Ub_, idxI32Ub_, accI32Ub_;
    LocalTensor<int64_t> cuI64Ub_, idxI64Ub_, accI64Ub_;

    TPipe* pipe_;
    TEventID evMte2V_, evMte2V_st_, evMte2S_, evSMte2_, evVMte2_, evVS_, evVMte3_[2], evMte3V_[2];
    uint32_t H_, betaP_, vStripes_, blockIdx_, blockNum_;
    uint64_t B_, T_, outTokens_, stateCap_, ssmStride_, idxCount_;
    uint64_t qTokStride_, kTokStride_, vTokStride_, gTokStride_, betaTokStride_;
    uint64_t stateStride0_, stateStride1_;
    float scale_, lowerBound_;
    bool hasAccepted_, cuIsI64_, idxIsI64_, accIsI64_;
};

}  // namespace

extern "C" __global__ __aicore__ void glm5next_direct_recurrent_kda_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR rawGate, GM_ADDR rawBeta,
    GM_ADDR state, GM_ADDR cuSeqlens, GM_ADDR stateIndices, GM_ADDR numAccepted,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR out,
    int64_t H, int64_t B, int64_t T, int64_t outTokens, int64_t stateCapacity,
    int64_t ssmStateStride, int64_t idxCount,
    int64_t qTokStride, int64_t kTokStride, int64_t vTokStride,
    int64_t gTokStride, int64_t betaTokStride,
    int64_t stateStride0, int64_t stateStride1,
    float scale, float lowerBound, int32_t vStripes,
    int32_t hasAccepted, int32_t cuIsI64, int32_t idxIsI64, int32_t accIsI64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DirectRecurrentKdaA3 op;
    op.Init(query, key, value, rawGate, rawBeta, state, cuSeqlens, stateIndices, numAccepted,
            aLog, dtBias, out, H, B, T, outTokens, stateCapacity, ssmStateStride, idxCount,
            qTokStride, kTokStride, vTokStride, gTokStride, betaTokStride,
            stateStride0, stateStride1, scale, lowerBound, vStripes,
            hasAccepted, cuIsI64, idxIsI64, accIsI64, &pipe);
    op.Process();
}
