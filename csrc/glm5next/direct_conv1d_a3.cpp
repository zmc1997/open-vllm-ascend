// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Pure-AIV DirectCausalConv1dUpdate for GLM-5.3-Flash KDA Decode (arbitrary TP, B, T, MTP<=7).
// Replaces 4 launches per layer (zeros_like + copy_conv_state IN + causal_conv1d_update
// + copy_conv_state OUT) with a single Pure-AIV launch reading strided QKV [rows, dim]
// (including non-32B-aligned packed projections such as TP=8 stride=3336 / TP=16 stride=1796)
// directly and updating paged conv_state [num_slots, stateLen, dim] in-place with 64-bit offsets.
//
// Design:
//   - KERNEL_TYPE_AIV_ONLY (0 AIC, dynamic channel tiling across AIV cores, <=192 BF16/tile)
//   - Zero SyncAll, zero workspace, zero temp global buffers, ~94.7 KiB UB << 192 KiB
//   - Chunked metadata (64-req window) loaded via MTE2 DataCopyPad into UB (8 KB ids window
//     holds bulk int32 ids up to B=2048 or 64-req strided chunks up to idxStride0<=16).
//   - Expected O(B) once-per-AIV reverse last-writer pass using a 4096-entry open-addressed
//     hash table (<=50% load for B<=2048 guarantees termination; probing stays in UB with no
//     repeated GM scans) recorded into a 2048-bit stack bitset for O(1) lookup per req per tile.
//   - Burst-vectorized fast path for 1 <= seqLen <= 8 (MTP<=7; seqLen > 4 requires 2+seqLen <= stateLen):
//       * Loads ONLY the 3 active history rows state[initOff..initOff+2] contiguously ahead of
//         x[0..seqLen-1] into stX[0..2+seqLen].
//       * Immediately emits ONE merged MTE3 writeback of the updated state rows overlapped with
//         ONE merged Cast + 4-tap Conv + SiLU + Cast(outB).
//       * Double-buffered ping-pong across multi-request batches with same-slot hazard guard.
//   - General sliding fallback preserved for seqLen > 8 or short-state seqLen > 4 (2+seqLen > stateLen).

#include "kernel_operator.h"

#if defined(ASCENDC_DEBUG) && !(defined(ASCENDC_DUMP) && ASCENDC_DUMP == 0)
#error "direct_conv1d_a3 requires Release build without ASCENDC_DEBUG WriteBackOverflow (host_stub passes overflow_status=nullptr)"
#endif

using namespace AscendC;

namespace {

constexpr int32_t kMaxC = 192;              // max 192 BF16 channels/tile = 384B (12x32B aligned)
constexpr int32_t kWidth = 4;
constexpr int32_t kHistLen = kWidth - 1;    // 3 active history rows
constexpr int32_t kMaxSpecTokens = 8;       // covers MTP=0..7 (seqLen <= 8, state_len <= 10)
constexpr int32_t kWinRows = kHistLen + kMaxSpecTokens;           // 11 rows: 3 hist + 8 x
constexpr int32_t kFp32Rows = kWidth + kWinRows + 4 * kMaxSpecTokens;  // 4 + 11 + 32 = 47 rows
constexpr int32_t kBf16Rows = kWidth + 2 * kWinRows + 2 * kMaxSpecTokens + 1 + 6;  // 4 + 22 + 16 + 1 + 6 = 49 rows
constexpr int32_t kMaxReqs = 2048;          // last-writer hash-table cap (<=50% load in 4096 slots); larger batches fall back cleanly
constexpr int32_t kSeenTableSize = 4096;    // 2 * kMaxReqs power-of-2 open-addressed hash table (<=50% load)
constexpr uint32_t kSeenTableMask = static_cast<uint32_t>(kSeenTableSize - 1);
constexpr int32_t kWriteBitWords = kMaxReqs / 32;  // 64 uint32_t = 2048 bits (256B stack)
constexpr int32_t kMetaChunk = 64;          // 64-req qsl/acc/ids chunk
constexpr int32_t kQslOff = 0;
constexpr int32_t kAccOff = 544;            // >= 65 * 8 = 520B, 32B-aligned
constexpr int32_t kIdsOff = 1056;           // >= 544 + 64 * 8 = 1056B, 32B-aligned
constexpr int32_t kIdsBulkBytes = 8192;     // 8 KB ids window (bulk int32 up to B=2048 or 64-req stride<=16 chunk)
constexpr int32_t kMetaBufBytes = kIdsOff + kIdsBulkBytes;  // 9248B (32B-aligned)
constexpr int32_t kMaxFastIdsStride = 16;
constexpr int32_t kSeenBufBytes = kSeenTableSize * static_cast<int32_t>(sizeof(int64_t));  // 32,768B
constexpr int32_t kTotalUbBytes =
    kFp32Rows * kMaxC * static_cast<int32_t>(sizeof(float)) +
    kBf16Rows * kMaxC * static_cast<int32_t>(sizeof(bfloat16_t)) +
    kMetaBufBytes + kSeenBufBytes;
static_assert(kTotalUbBytes <= 96 * 1024, "direct_conv1d_a3 UB must stay well below 192 KiB");

struct ReqInfo {
    int64_t qStart;
    int64_t qEnd;
    int64_t seqLen;
    int64_t slot;
    int64_t initOff;
    bool valid;
    bool writeState;
};

__aicore__ inline bool use_fast_conv_path(const ReqInfo& req, int64_t stateLen)
{
    if (!req.valid || req.seqLen <= 0 || req.seqLen > kMaxSpecTokens) {
        return false;
    }
    // For seqLen in 5..8 (MTP 4..7), require 2 + seqLen <= stateLen so short-state inputs
    // (such as seqLen=5 with stateLen=6) preserve stock sliding writeback (last 3 inputs only).
    return (req.seqLen <= 4) || ((2 + req.seqLen) <= stateLen);
}

__aicore__ inline uint32_t hash_slot_key(int64_t slot)
{
    uint64_t x = static_cast<uint64_t>(slot);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<uint32_t>(x) & kSeenTableMask;
}

__aicore__ inline event_t buf_event(int32_t b)
{
    return (b == 0) ? EVENT_ID0 : EVENT_ID1;
}

template <HardEvent event>
__aicore__ inline void sync_event_id(event_t id)
{
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

__aicore__ inline int64_t get_ub_idx(
    const LocalTensor<int32_t>& ub32,
    const LocalTensor<int64_t>& ub64,
    int32_t offset,
    int32_t isI64)
{
    if (isI64 != 0) {
        return ub64.GetValue(offset);
    }
    return static_cast<int64_t>(ub32.GetValue(offset));
}

__aicore__ inline void issue_meta_chunk_load(
    int64_t chunkStart,
    int64_t numReqs,
    int64_t idxStride0,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    bool chunkedIds,
    GM_ADDR qslGm,
    GM_ADDR idxGm,
    GM_ADDR accGm,
    const LocalTensor<uint8_t>& mRaw)
{
    const int64_t chunkReqs = ((numReqs - chunkStart) > kMetaChunk) ? kMetaChunk : (numReqs - chunkStart);
    const uint32_t qslElem = qslIsI64 ? 8u : 4u;
    const uint32_t qslBytes = static_cast<uint32_t>((chunkReqs + 1) * qslElem);
    const DataCopyPadExtParams<uint8_t> padByteZero{false, 0, 0, 0};

    GlobalTensor<uint8_t> gQslBytes;
    gQslBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qslGm) + chunkStart * qslElem);
    DataCopyExtParams cpQsl{1, qslBytes, 0, 0, 0};
    DataCopyPad(mRaw[kQslOff], gQslBytes, cpQsl, padByteZero);
    if (hasAcc != 0) {
        const uint32_t accElem = accIsI64 ? 8u : 4u;
        const uint32_t accBytes = static_cast<uint32_t>(chunkReqs * accElem);
        GlobalTensor<uint8_t> gAccBytes;
        gAccBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(accGm) + chunkStart * accElem);
        DataCopyExtParams cpAcc{1, accBytes, 0, 0, 0};
        DataCopyPad(mRaw[kAccOff], gAccBytes, cpAcc, padByteZero);
    }
    if (chunkedIds) {
        const uint32_t idxElem = idxIsI64 ? 8u : 4u;
        const uint32_t idsBytes = static_cast<uint32_t>(
            ((chunkReqs - 1) * idxStride0 + 1) * static_cast<int64_t>(idxElem));
        GlobalTensor<uint8_t> gIdsBytes;
        gIdsBytes.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(idxGm) + (chunkStart * idxStride0) * static_cast<int64_t>(idxElem));
        DataCopyExtParams cpIds{1, idsBytes, 0, 0, 0};
        DataCopyPad(mRaw[kIdsOff], gIdsBytes, cpIds, padByteZero);
    }
}

__aicore__ inline ReqInfo decode_req(
    int64_t r,
    int64_t rows,
    int64_t stateLen,
    int64_t numReqs,
    int64_t numSlots,
    int64_t idxStride0,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    int32_t mode2d,
    bool bulkIds,
    bool chunkedIds,
    GM_ADDR qslGm,
    GM_ADDR idxGm,
    GM_ADDR accGm,
    int64_t& chunkStart,
    int64_t& chunkEnd,
    const LocalTensor<uint8_t>& mRaw,
    const LocalTensor<int32_t>& qslUb32,
    const LocalTensor<int64_t>& qslUb64,
    const LocalTensor<int32_t>& accUb32,
    const LocalTensor<int64_t>& accUb64,
    const LocalTensor<int32_t>& idsUb32,
    const LocalTensor<int64_t>& idsUb64)
{
    if (r < chunkStart || r >= chunkEnd) {
        chunkStart = (r / kMetaChunk) * kMetaChunk;
        chunkEnd = ((chunkStart + kMetaChunk) < numReqs) ? (chunkStart + kMetaChunk) : numReqs;
        sync_event_id<HardEvent::S_MTE2>(EVENT_ID3);
        issue_meta_chunk_load(
            chunkStart, numReqs, idxStride0, qslIsI64, idxIsI64, accIsI64, hasAcc, chunkedIds,
            qslGm, idxGm, accGm, mRaw);
        sync_event_id<HardEvent::MTE2_S>(EVENT_ID3);
    }

    const int32_t lr = static_cast<int32_t>(r - chunkStart);
    const int64_t rawQ0 = get_ub_idx(qslUb32, qslUb64, lr, qslIsI64);
    const int64_t rawQ1 = get_ub_idx(qslUb32, qslUb64, lr + 1, qslIsI64);

    ReqInfo info{};
    info.slot = -1;
    info.initOff = 0;
    info.valid = false;
    info.writeState = false;
    if (mode2d != 0) {
        // Exact stock 2D single-token decode mode (rows == numReqs, num_accepted_tokens is None):
        // token row r belongs to request r with initOff=0, and stock copy_conv_state marks
        // request r active only when qsl[r + 1] > qsl[r]; inactive requests zero out[r] and
        // leave conv_state untouched.
        info.qStart = r;
        info.qEnd = r + 1;
        info.seqLen = 1;
        if (rawQ1 <= rawQ0) {
            return info;
        }
    } else {
        int64_t qStart = rawQ0;
        int64_t qEnd = rawQ1;
        if (qStart < 0) {
            qStart = 0;
        } else if (qStart > rows) {
            qStart = rows;
        }
        if (qEnd < 0) {
            qEnd = 0;
        } else if (qEnd > rows) {
            qEnd = rows;
        }
        info.qStart = qStart;
        info.qEnd = qEnd;
        info.seqLen = qEnd - qStart;
        if (info.seqLen <= 0) {
            return info;
        }
    }

    int64_t slot = -1;
    if (bulkIds) {
        slot = get_ub_idx(idsUb32, idsUb64, static_cast<int32_t>(r * idxStride0), idxIsI64);
    } else if (chunkedIds) {
        slot = get_ub_idx(idsUb32, idsUb64, static_cast<int32_t>(lr * idxStride0), idxIsI64);
    } else {
        const uint32_t elemBytes = idxIsI64 ? 8u : 4u;
        const DataCopyPadExtParams<uint8_t> padByteZero{false, 0, 0, 0};
        GlobalTensor<uint8_t> gOneId;
        gOneId.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(idxGm) + (r * idxStride0) * elemBytes);
        DataCopyExtParams cpOne{1, elemBytes, 0, 0, 0};
        sync_event_id<HardEvent::S_MTE2>(EVENT_ID3);
        DataCopyPad(mRaw[kIdsOff], gOneId, cpOne, padByteZero);
        sync_event_id<HardEvent::MTE2_S>(EVENT_ID3);
        slot = get_ub_idx(idsUb32, idsUb64, 0, idxIsI64);
    }
    int64_t initOff = 0;
    if (mode2d == 0 && hasAcc != 0) {
        const int64_t acc = get_ub_idx(accUb32, accUb64, lr, accIsI64);
        initOff = (acc > 1) ? (acc - 1) : 0;
        const int64_t maxInitOff = stateLen - kHistLen;
        if (initOff > maxInitOff) {
            initOff = maxInitOff;
        }
    }
    info.slot = slot;
    info.initOff = initOff;
    info.valid = (slot >= 0) && (slot < numSlots);
    info.writeState = info.valid;
    return info;
}

__aicore__ inline ReqInfo decode_req_for_exec(
    int64_t r,
    const uint32_t writeStateBits[kWriteBitWords],
    int64_t rows,
    int64_t stateLen,
    int64_t numReqs,
    int64_t numSlots,
    int64_t idxStride0,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    int32_t mode2d,
    bool bulkIds,
    bool chunkedIds,
    GM_ADDR qslGm,
    GM_ADDR idxGm,
    GM_ADDR accGm,
    int64_t& chunkStart,
    int64_t& chunkEnd,
    const LocalTensor<uint8_t>& mRaw,
    const LocalTensor<int32_t>& qslUb32,
    const LocalTensor<int64_t>& qslUb64,
    const LocalTensor<int32_t>& accUb32,
    const LocalTensor<int64_t>& accUb64,
    const LocalTensor<int32_t>& idsUb32,
    const LocalTensor<int64_t>& idsUb64)
{
    ReqInfo info = decode_req(
        r, rows, stateLen, numReqs, numSlots, idxStride0,
        qslIsI64, idxIsI64, accIsI64, hasAcc, mode2d, bulkIds, chunkedIds,
        qslGm, idxGm, accGm, chunkStart, chunkEnd,
        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
    info.writeState = info.valid && (((writeStateBits[r >> 5] >> static_cast<uint32_t>(r & 31)) & 1u) != 0u);
    return info;
}

__aicore__ inline void copy_rows_from_dim(
    const LocalTensor<bfloat16_t>& dstUb,
    GM_ADDR baseAddr,
    int64_t startElemOff,
    int64_t rowCount,
    int64_t dim,
    int32_t curC,
    uint16_t curBlockLen,
    bool dim2dFits,
    uint16_t dimStrideBlk)
{
    if (dim2dFits) {
        GlobalTensor<bfloat16_t> gSrc;
        gSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baseAddr) + startElemOff);
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(rowCount);
        cp.blockLen = curBlockLen;
        cp.srcStride = dimStrideBlk;
        cp.dstStride = 0;
        DataCopy(dstUb, gSrc, cp);
    } else {
        for (int64_t i = 0; i < rowCount; ++i) {
            GlobalTensor<bfloat16_t> gRow;
            gRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baseAddr) + startElemOff + i * dim);
            DataCopy(dstUb[i * curC], gRow, curC);
        }
    }
}

__aicore__ inline void copy_rows_to_dim(
    GM_ADDR baseAddr,
    int64_t startElemOff,
    const LocalTensor<bfloat16_t>& srcUb,
    int64_t rowCount,
    int64_t dim,
    int32_t curC,
    uint16_t curBlockLen,
    bool dim2dFits,
    uint16_t dimStrideBlk)
{
    if (dim2dFits) {
        GlobalTensor<bfloat16_t> gDst;
        gDst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baseAddr) + startElemOff);
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(rowCount);
        cp.blockLen = curBlockLen;
        cp.srcStride = 0;
        cp.dstStride = dimStrideBlk;
        DataCopy(gDst, srcUb, cp);
    } else {
        for (int64_t i = 0; i < rowCount; ++i) {
            GlobalTensor<bfloat16_t> gRow;
            gRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(baseAddr) + startElemOff + i * dim);
            DataCopy(gRow, srcUb[i * curC], curC);
        }
    }
}

__aicore__ inline void issue_fast_load(
    const LocalTensor<bfloat16_t>& stXBuf,
    GM_ADDR xGm,
    GM_ADDR stateGm,
    int64_t dim,
    int32_t curC,
    uint16_t curBlockLen,
    bool dim2dFits,
    uint16_t dimStrideBlk,
    int64_t stateSlotStride,
    int64_t c0,
    int64_t xRowStride,
    bool x2dFast,
    uint16_t xSrcStrideBlk,
    const ReqInfo& req,
    event_t ev)
{
    // Load ONLY the 3 active history rows state[initOff..initOff+2] into stXBuf[0..2].
    copy_rows_from_dim(
        stXBuf[0],
        stateGm,
        req.slot * stateSlotStride + req.initOff * dim + c0,
        kHistLen,
        dim,
        curC,
        curBlockLen,
        dim2dFits,
        dimStrideBlk);

    // Load seqLen input rows directly behind stXBuf[0..2] -> stXBuf[3..3+seqLen-1].
    // Uses 2D DataCopy when 32B-aligned and stride fits uint16_t blocks; otherwise
    // DataCopyPad handles arbitrary element-aligned GM row strides (e.g. TP=8 3336, TP=16 1796)
    // with zero copy since curC * 2 is always a multiple of 32 bytes.
    GlobalTensor<bfloat16_t> gXStart;
    gXStart.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGm) + req.qStart * xRowStride + c0);
    if (x2dFast) {
        DataCopyParams cpXIn;
        cpXIn.blockCount = static_cast<uint16_t>(req.seqLen);
        cpXIn.blockLen = curBlockLen;
        cpXIn.srcStride = xSrcStrideBlk;
        cpXIn.dstStride = 0;
        DataCopy(stXBuf[kHistLen * curC], gXStart, cpXIn);
    } else {
        const DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, 0};
        DataCopyExtParams cpXPad{
            static_cast<uint16_t>(req.seqLen),
            static_cast<uint32_t>(curC * 2),
            static_cast<uint32_t>((xRowStride - curC) * 2),
            0,
            0};
        DataCopyPad(stXBuf[kHistLen * curC], gXStart, cpXPad, noPad);
    }

    SetFlag<HardEvent::MTE2_MTE3>(ev);
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void ensure_zero_ready(
    const LocalTensor<uint16_t>& zeroU16,
    int32_t curC,
    bool& zeroReadyForMte3)
{
    if (!zeroReadyForMte3) {
        Duplicate(zeroU16, static_cast<uint16_t>(0), curC);
        sync_event_id<HardEvent::V_MTE3>(EVENT_ID2);
        zeroReadyForMte3 = true;
    }
}

__aicore__ inline void wait_st_reusable(
    int32_t b,
    bool stMte3InFlight[2],
    bool stVecInFlight[2])
{
    const event_t ev = buf_event(b);
    if (stMte3InFlight[b]) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        stMte3InFlight[b] = false;
    }
    if (stVecInFlight[b]) {
        WaitFlag<HardEvent::V_MTE2>(ev);
        stVecInFlight[b] = false;
    }
}

__aicore__ inline void wait_out_reusable(
    int32_t b,
    bool outMte3InFlight[2])
{
    if (outMte3InFlight[b]) {
        WaitFlag<HardEvent::MTE3_V>(buf_event(b));
        outMte3InFlight[b] = false;
    }
}

}  // namespace

extern "C" __global__ __aicore__ void glm5next_direct_conv1d_update_kernel(
    GM_ADDR xGm,
    GM_ADDR wGm,
    GM_ADDR stateGm,
    GM_ADDR qslGm,
    GM_ADDR idxGm,
    GM_ADDR accGm,
    GM_ADDR outGm,
    int64_t rows,
    int64_t dim,
    int64_t stateLen,
    int64_t tileC,
    int64_t numReqs,
    int64_t numSlots,
    int64_t xRowStride,
    int64_t stateSlotStride,
    int64_t idxStride0,
    int32_t xAligned32,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    int32_t mode2d)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (rows <= 0 || dim < 16 || (dim % 16) != 0 || stateLen < kHistLen ||
        tileC < 16 || tileC > kMaxC || (tileC % 16) != 0 ||
        numReqs <= 0 || numReqs > kMaxReqs || numSlots <= 0) {
        return;
    }
    if (mode2d != 0 && rows != numReqs) {
        return;
    }
    if (mode2d == 0 && hasAcc == 0) {
        return;
    }

    const int64_t numTiles = (dim + tileC - 1) / tileC;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    if (blockIdx >= numTiles || blockNum <= 0) {
        return;
    }

    TPipe pipe;
    // UB layout (~94.7 KiB total << 192 KiB):
    //   fp32Buf: kFp32Rows (47) * kMaxC * 4B = 36,096 B
    //   bf16Buf: kBf16Rows (49) * kMaxC * 2B = 18,816 B
    //   metaBuf: 9,248 B (64-req qsl/acc chunk + 8 KB ids bulk/chunk window)
    //   seenBuf: 32,768 B (4096-entry int64 open-addressed hash table for expected O(B) last-writer scan)
    TBuf<QuePosition::VECCALC> fp32Buf;
    TBuf<QuePosition::VECCALC> bf16Buf;
    TBuf<QuePosition::VECCALC> metaBuf;
    TBuf<QuePosition::VECCALC> seenBuf;
    pipe.InitBuffer(fp32Buf, kFp32Rows * kMaxC * sizeof(float));
    pipe.InitBuffer(bf16Buf, kBf16Rows * kMaxC * sizeof(bfloat16_t));
    pipe.InitBuffer(metaBuf, kMetaBufBytes);
    pipe.InitBuffer(seenBuf, kSeenBufBytes);

    LocalTensor<float> fPool = fp32Buf.Get<float>();
    LocalTensor<bfloat16_t> bPool = bf16Buf.Get<bfloat16_t>();
    LocalTensor<uint8_t> mRaw = metaBuf.Get<uint8_t>();

    LocalTensor<int32_t> qslUb32 = mRaw[kQslOff].ReinterpretCast<int32_t>();
    LocalTensor<int64_t> qslUb64 = mRaw[kQslOff].ReinterpretCast<int64_t>();
    LocalTensor<int32_t> accUb32 = mRaw[kAccOff].ReinterpretCast<int32_t>();
    LocalTensor<int64_t> accUb64 = mRaw[kAccOff].ReinterpretCast<int64_t>();
    LocalTensor<int32_t> idsUb32 = mRaw[kIdsOff].ReinterpretCast<int32_t>();
    LocalTensor<int64_t> idsUb64 = mRaw[kIdsOff].ReinterpretCast<int64_t>();

    // Phase 0: Preload initial 64-request qsl/acc chunk + bulk (or chunked) ids ONCE.
    // For numReqs <= 64, this stays resident across all requests and all channel tiles.
    const uint32_t idxElemBytes = idxIsI64 ? 8u : 4u;
    const bool bulkIds = (idxStride0 > 0) && (idxStride0 <= kMaxFastIdsStride) &&
                         ((numReqs - 1) <= (kIdsBulkBytes / static_cast<int64_t>(idxElemBytes)) / idxStride0) &&
                         (((numReqs - 1) * idxStride0 + 1) * static_cast<int64_t>(idxElemBytes) <= kIdsBulkBytes);
    const bool chunkedIds = !bulkIds && (idxStride0 > 0) && (idxStride0 <= kMaxFastIdsStride);

    int64_t chunkStart = 0;
    int64_t chunkEnd = (numReqs < kMetaChunk) ? numReqs : kMetaChunk;
    issue_meta_chunk_load(
        0, numReqs, idxStride0, qslIsI64, idxIsI64, accIsI64, hasAcc, chunkedIds, qslGm, idxGm, accGm, mRaw);
    if (bulkIds) {
        const uint32_t idsBytes = static_cast<uint32_t>(
            ((numReqs - 1) * idxStride0 + 1) * static_cast<int64_t>(idxElemBytes));
        const DataCopyPadExtParams<uint8_t> padByteZero{false, 0, 0, 0};
        GlobalTensor<uint8_t> gIdsBytes;
        gIdsBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(idxGm));
        DataCopyExtParams cpIds{1, idsBytes, 0, 0, 0};
        DataCopyPad(mRaw[kIdsOff], gIdsBytes, cpIds, padByteZero);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);

    uint32_t writeStateBits[kWriteBitWords];
    for (int32_t i = 0; i < kWriteBitWords; ++i) {
        writeStateBits[i] = 0u;
    }
    if (numReqs == 1) {
        writeStateBits[0] = 1u;
    } else {
        // Initialize all 4096 int64 hash entries to -1 (0xFFFFFFFFFFFFFFFF) in one PIPE_V op.
        LocalTensor<int32_t> seenI32 = seenBuf.Get<int32_t>();
        Duplicate(seenI32, static_cast<int32_t>(-1), kSeenTableSize * 2);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
    }
    bool initialMetaWaited = false;

    for (int64_t tile = blockIdx; tile < numTiles; tile += blockNum) {
        const int64_t c0 = tile * tileC;
        const int32_t curC = static_cast<int32_t>(((dim - c0) < tileC) ? (dim - c0) : tileC);
        const uint16_t curBlockLen = static_cast<uint16_t>((curC * 2) / 32);
        const int64_t dimGapBlks = ((dim - curC) * 2) / 32;
        const bool dim2dFits = (dimGapBlks <= 65535);
        const uint16_t dimStrideBlk = dim2dFits ? static_cast<uint16_t>(dimGapBlks) : 0;
        const bool x2dFast = (xAligned32 != 0) && (((xRowStride - curC) * 2 / 32) <= 65535);
        const uint16_t xSrcStrideBlk = x2dFast ? static_cast<uint16_t>((xRowStride - curC) * 2 / 32) : 0;

        LocalTensor<float> wf0   = fPool[0 * curC];
        LocalTensor<float> wf1   = fPool[1 * curC];
        LocalTensor<float> wf2   = fPool[2 * curC];
        LocalTensor<float> wf3   = fPool[3 * curC];
        LocalTensor<float> winF  = fPool[kWidth * curC];
        LocalTensor<float> accF  = fPool[(kWidth + kWinRows) * curC];
        LocalTensor<float> tmp1F = fPool[(kWidth + kWinRows + 1 * kMaxSpecTokens) * curC];
        LocalTensor<float> tmp2F = fPool[(kWidth + kWinRows + 2 * kMaxSpecTokens) * curC];
        LocalTensor<float> tmp3F = fPool[(kWidth + kWinRows + 3 * kMaxSpecTokens) * curC];

        LocalTensor<bfloat16_t> wB      = bPool[0 * curC];   // 4 x curC
        LocalTensor<bfloat16_t> stX[2]  = {bPool[kWidth * curC], bPool[(kWidth + kWinRows) * curC]};
        LocalTensor<bfloat16_t> outB[2] = {
            bPool[(kWidth + 2 * kWinRows) * curC],
            bPool[(kWidth + 2 * kWinRows + kMaxSpecTokens) * curC],
        };
        LocalTensor<bfloat16_t> zeroB   = bPool[(kWidth + 2 * kWinRows + 2 * kMaxSpecTokens) * curC];
        LocalTensor<uint16_t>   zeroU16 = zeroB.ReinterpretCast<uint16_t>();
        LocalTensor<bfloat16_t> newStB  = bPool[(kWidth + 2 * kWinRows + 2 * kMaxSpecTokens + 1) * curC];  // 6 x curC

        // Issue 4 tap weights [4, curC] immediately behind metadata.
        copy_rows_from_dim(wB, wGm, c0, kWidth, dim, curC, curBlockLen, dim2dFits, dimStrideBlk);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        if (!initialMetaWaited) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            initialMetaWaited = true;
            if (numReqs > 1) {
                WaitFlag<HardEvent::V_S>(EVENT_ID3);
                LocalTensor<int64_t> seenKeys = seenBuf.Get<int64_t>();
                // Expected O(B) once-per-AIV reverse pass (50% load open-addressed table in UB
                // guarantees termination without GM rescans) marks each slot's last active writer
                // in writeStateBits for O(1) lookup per request across every channel tile (and
                // leaves chunk 0 resident in UB when ending at sr == 0).
                for (int64_t sr = numReqs - 1; sr >= 0; --sr) {
                    const ReqInfo sInfo = decode_req(
                        sr, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
                        hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
                        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
                    if (sInfo.valid) {
                        uint32_t h = hash_slot_key(sInfo.slot);
                        while (true) {
                            const int64_t key = seenKeys.GetValue(static_cast<int32_t>(h));
                            if (key == sInfo.slot) {
                                break;
                            }
                            if (key < 0) {
                                seenKeys.SetValue(static_cast<int32_t>(h), sInfo.slot);
                                writeStateBits[sr >> 5] |= (1u << static_cast<uint32_t>(sr & 31));
                                break;
                            }
                            h = (h + 1u) & kSeenTableMask;
                        }
                    }
                }
            }
        }

        ReqInfo cur = decode_req_for_exec(
            0, writeStateBits, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
            hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
            mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);

        int32_t curBuf = 0;
        bool prefetched = false;
        if (use_fast_conv_path(cur, stateLen)) {
            issue_fast_load(
                stX[0], xGm, stateGm, dim, curC, curBlockLen, dim2dFits, dimStrideBlk,
                stateSlotStride, c0, xRowStride, x2dFast, xSrcStrideBlk, cur, buf_event(0));
            prefetched = true;
        }

        // Cast all 4 weight taps while req 0's state+x MTE2 is in flight.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Cast(fPool[0], wB, RoundMode::CAST_NONE, kWidth * curC);
        PipeBarrier<PIPE_V>();

        bool stMte3InFlight[2] = {false, false};
        bool stVecInFlight[2] = {false, false};
        bool outMte3InFlight[2] = {false, false};
        bool zeroReadyForMte3 = false;

        int64_t nextZeroRow = 0;

        for (int64_t r = 0; r < numReqs; ++r) {
            // Zero any uncovered rows before qStart
            if (cur.qStart > nextZeroRow) {
                ensure_zero_ready(zeroU16, curC, zeroReadyForMte3);
                for (int64_t zr = nextZeroRow; zr < cur.qStart && zr < rows; ++zr) {
                    GlobalTensor<bfloat16_t> gOutRow;
                    gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGm) + zr * dim + c0);
                    DataCopy(gOutRow, zeroB, curC);
                }
                nextZeroRow = cur.qStart;
            }

            if (cur.seqLen <= 0) {
                if (r + 1 < numReqs) {
                    cur = decode_req_for_exec(
                        r + 1, writeStateBits, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
                        hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
                        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
                }
                continue;
            }

            if (!cur.valid) {
                ensure_zero_ready(zeroU16, curC, zeroReadyForMte3);
                for (int64_t tr = cur.qStart; tr < cur.qEnd; ++tr) {
                    GlobalTensor<bfloat16_t> gOutRow;
                    gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGm) + tr * dim + c0);
                    DataCopy(gOutRow, zeroB, curC);
                }
                if (cur.qEnd > nextZeroRow) {
                    nextZeroRow = cur.qEnd;
                }
                if (r + 1 < numReqs) {
                    cur = decode_req_for_exec(
                        r + 1, writeStateBits, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
                        hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
                        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
                }
                continue;
            }

            if (use_fast_conv_path(cur, stateLen)) {
                // =============================================================
                // Fast path (1 <= seqLen <= 8): 100% of Decode MTP<=7 steps
                // =============================================================
                const int32_t b = curBuf;
                const event_t ev = buf_event(b);

                if (!prefetched) {
                    wait_st_reusable(b, stMte3InFlight, stVecInFlight);
                    issue_fast_load(
                        stX[b], xGm, stateGm, dim, curC, curBlockLen, dim2dFits, dimStrideBlk,
                        stateSlotStride, c0, xRowStride, x2dFast, xSrcStrideBlk, cur, ev);
                }
                prefetched = false;

                ReqInfo nxt{};
                bool hasNxt = (r + 1 < numReqs);
                int32_t nextBuf = b;
                if (hasNxt) {
                    nxt = decode_req_for_exec(
                        r + 1, writeStateBits, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
                        hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
                        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
                    if (use_fast_conv_path(nxt, stateLen) && nxt.slot != cur.slot) {
                        nextBuf = b ^ 1;
                        wait_st_reusable(nextBuf, stMte3InFlight, stVecInFlight);
                        issue_fast_load(
                            stX[nextBuf], xGm, stateGm, dim, curC, curBlockLen, dim2dFits, dimStrideBlk,
                            stateSlotStride, c0, xRowStride, x2dFast, xSrcStrideBlk, nxt, buf_event(nextBuf));
                        prefetched = true;
                    }
                }

                // Write back updated conv_state rows in parallel with PIPE_V!
                // Always drain MTE2_MTE3 issued by issue_fast_load; skip MTE3 writeback for non-last
                // active requests sharing a live slot so later requests read original pre-step history.
                WaitFlag<HardEvent::MTE2_MTE3>(ev);
                if (cur.writeState) {
                    const int64_t writeRows = ((2 + cur.seqLen) <= stateLen) ? (2 + cur.seqLen) : stateLen;
                    const int64_t srcStartRow = kHistLen + cur.seqLen - writeRows;
                    copy_rows_to_dim(
                        stateGm,
                        cur.slot * stateSlotStride + c0,
                        stX[b][srcStartRow * curC],
                        writeRows,
                        dim,
                        curC,
                        curBlockLen,
                        dim2dFits,
                        dimStrideBlk);
                    SetFlag<HardEvent::MTE3_MTE2>(ev);
                    stMte3InFlight[b] = true;
                }

                // Single merged Cast for 3 history + seqLen x tokens into winF[0..2+seqLen]
                WaitFlag<HardEvent::MTE2_V>(ev);
                Cast(winF, stX[b], RoundMode::CAST_NONE, static_cast<int32_t>((kHistLen + cur.seqLen) * curC));
                SetFlag<HardEvent::V_MTE2>(ev);
                stVecInFlight[b] = true;
                PipeBarrier<PIPE_V>();

                // 4-tap depthwise convolution in exact stock left-to-right FP32 order:
                // (((t0*w0 + t1*w1) + t2*w2) + t3*w3)
                for (int64_t t = 0; t < cur.seqLen; ++t) {
                    Mul(accF[t * curC],  winF[(t + 0) * curC], wf0, curC);
                    Mul(tmp1F[t * curC], winF[(t + 1) * curC], wf1, curC);
                    Mul(tmp2F[t * curC], winF[(t + 2) * curC], wf2, curC);
                    Mul(tmp3F[t * curC], winF[(t + 3) * curC], wf3, curC);
                }
                PipeBarrier<PIPE_V>();

                const int32_t tot = static_cast<int32_t>(cur.seqLen * curC);
                Add(accF, accF, tmp1F, tot);
                PipeBarrier<PIPE_V>();
                Add(accF, accF, tmp2F, tot);
                PipeBarrier<PIPE_V>();
                Add(accF, accF, tmp3F, tot);
                PipeBarrier<PIPE_V>();

                // Batched SiLU across all seqLen * curC elements: y / (1 + exp(-y))
                Muls(tmp1F, accF, -1.0f, tot);
                PipeBarrier<PIPE_V>();
                Exp(tmp1F, tmp1F, tot);
                PipeBarrier<PIPE_V>();
                Adds(tmp1F, tmp1F, 1.0f, tot);
                PipeBarrier<PIPE_V>();
                Div(accF, accF, tmp1F, tot);
                PipeBarrier<PIPE_V>();

                wait_out_reusable(b, outMte3InFlight);
                Cast(outB[b], accF, RoundMode::CAST_RINT, tot);
                sync_event_id<HardEvent::V_MTE3>(ev);

                copy_rows_to_dim(
                    outGm,
                    cur.qStart * dim + c0,
                    outB[b],
                    cur.seqLen,
                    dim,
                    curC,
                    curBlockLen,
                    dim2dFits,
                    dimStrideBlk);
                SetFlag<HardEvent::MTE3_V>(ev);
                outMte3InFlight[b] = true;

                if (cur.qEnd > nextZeroRow) {
                    nextZeroRow = cur.qEnd;
                }
                if (hasNxt) {
                    cur = nxt;
                    curBuf = nextBuf;
                }
            } else {
                // =============================================================
                // General sliding fallback for seqLen > 4
                // =============================================================
                wait_st_reusable(0, stMte3InFlight, stVecInFlight);
                wait_st_reusable(1, stMte3InFlight, stVecInFlight);
                wait_out_reusable(0, outMte3InFlight);
                wait_out_reusable(1, outMte3InFlight);

                LocalTensor<bfloat16_t> stateB = stX[0];
                LocalTensor<bfloat16_t> xSingle = stX[1];
                LocalTensor<bfloat16_t> outSingle = outB[0];

                copy_rows_from_dim(
                    stateB,
                    stateGm,
                    cur.slot * stateSlotStride + cur.initOff * dim + c0,
                    kHistLen,
                    dim,
                    curC,
                    curBlockLen,
                    dim2dFits,
                    dimStrideBlk);
                sync_event_id<HardEvent::MTE2_V>(EVENT_ID0);

                LocalTensor<float> hf0 = winF[0 * curC];
                LocalTensor<float> hf1 = winF[1 * curC];
                LocalTensor<float> hf2 = winF[2 * curC];
                LocalTensor<float> xf  = winF[3 * curC];
                LocalTensor<float> a0  = accF[0 * curC];
                LocalTensor<float> t1  = tmp1F[0 * curC];
                LocalTensor<float> t2  = tmp2F[0 * curC];
                LocalTensor<float> t3  = tmp3F[0 * curC];

                Cast(hf0, stateB[0], RoundMode::CAST_NONE, kHistLen * curC);
                PipeBarrier<PIPE_V>();

                const int64_t saveStart = cur.seqLen - kHistLen;
                const DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, 0};
                const DataCopyExtParams cpOneX{1, static_cast<uint32_t>(curC * 2), 0, 0, 0};
                for (int64_t t = 0; t < cur.seqLen; ++t) {
                    const int64_t rowIdx = cur.qStart + t;
                    sync_event_id<HardEvent::V_MTE2>(EVENT_ID0);
                    GlobalTensor<bfloat16_t> gXRow;
                    gXRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGm) + rowIdx * xRowStride + c0);
                    if (xAligned32 != 0) {
                        DataCopy(xSingle[0], gXRow, curC);
                    } else {
                        DataCopyPad(xSingle[0], gXRow, cpOneX, noPad);
                    }
                    sync_event_id<HardEvent::MTE2_V>(EVENT_ID0);

                    // Match stock fla_npu seqLen > 4 writeback: store only the last 3 inputs
                    // into state rows 0..2 and preserve trailing rows unchanged.
                    if (cur.writeState && t >= saveStart) {
                        const int64_t dstSlotRow = t - saveStart;
                        Adds(newStB[dstSlotRow * curC].ReinterpretCast<int16_t>(),
                             xSingle[0].ReinterpretCast<int16_t>(), static_cast<int16_t>(0), curC);
                    }

                    Cast(xf, xSingle[0], RoundMode::CAST_NONE, curC);
                    PipeBarrier<PIPE_V>();

                    Mul(a0, hf0, wf0, curC);
                    Mul(t1, hf1, wf1, curC);
                    Mul(t2, hf2, wf2, curC);
                    Mul(t3, xf,  wf3, curC);
                    PipeBarrier<PIPE_V>();
                    Add(a0, a0, t1, curC);
                    PipeBarrier<PIPE_V>();
                    Add(a0, a0, t2, curC);
                    PipeBarrier<PIPE_V>();
                    Add(a0, a0, t3, curC);
                    PipeBarrier<PIPE_V>();

                    Muls(t1, a0, -1.0f, curC);
                    PipeBarrier<PIPE_V>();
                    Exp(t1, t1, curC);
                    PipeBarrier<PIPE_V>();
                    Adds(t1, t1, 1.0f, curC);
                    PipeBarrier<PIPE_V>();
                    Div(a0, a0, t1, curC);
                    PipeBarrier<PIPE_V>();

                    if (t > 0) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    Cast(outSingle[0], a0, RoundMode::CAST_RINT, curC);
                    sync_event_id<HardEvent::V_MTE3>(EVENT_ID0);
                    GlobalTensor<bfloat16_t> gOutRow;
                    gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGm) + rowIdx * dim + c0);
                    DataCopy(gOutRow, outSingle[0], curC);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

                    Adds(hf0, hf1, 0.0f, curC);
                    PipeBarrier<PIPE_V>();
                    Adds(hf1, hf2, 0.0f, curC);
                    PipeBarrier<PIPE_V>();
                    Adds(hf2, xf, 0.0f, curC);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

                if (cur.writeState) {
                    sync_event_id<HardEvent::V_MTE3>(EVENT_ID0);
                    copy_rows_to_dim(
                        stateGm,
                        cur.slot * stateSlotStride + c0,
                        newStB,
                        kHistLen,
                        dim,
                        curC,
                        curBlockLen,
                        dim2dFits,
                        dimStrideBlk);
                    sync_event_id<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }

                if (cur.qEnd > nextZeroRow) {
                    nextZeroRow = cur.qEnd;
                }
                if (r + 1 < numReqs) {
                    cur = decode_req_for_exec(
                        r + 1, writeStateBits, rows, stateLen, numReqs, numSlots, idxStride0, qslIsI64, idxIsI64, accIsI64,
                        hasAcc, mode2d, bulkIds, chunkedIds, qslGm, idxGm, accGm, chunkStart, chunkEnd,
                        mRaw, qslUb32, qslUb64, accUb32, accUb64, idsUb32, idsUb64);
                    curBuf = 0;
                }
            }
        }

        // Zero any trailing padded rows [nextZeroRow .. rows)
        if (nextZeroRow < rows) {
            ensure_zero_ready(zeroU16, curC, zeroReadyForMte3);
            for (int64_t zr = nextZeroRow; zr < rows; ++zr) {
                GlobalTensor<bfloat16_t> gOutRow;
                gOutRow.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outGm) + zr * dim + c0);
                DataCopy(gOutRow, zeroB, curC);
            }
        }

        // Drain any outstanding ping-pong event flags cleanly before next tile or kernel exit.
        wait_st_reusable(0, stMte3InFlight, stVecInFlight);
        wait_st_reusable(1, stMte3InFlight, stVecInFlight);
        wait_out_reusable(0, outMte3InFlight);
        wait_out_reusable(1, outMte3InFlight);
        if (tile + blockNum < numTiles) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

namespace glm53_direct_conv1d {

void launch_direct_conv1d_update(
    uint32_t numBlocks,
    void* stream,
    void* x,
    void* weight,
    void* convState,
    void* queryStartLoc,
    void* cacheIndices,
    void* numAcceptedTokens,
    void* out,
    int64_t rows,
    int64_t dim,
    int64_t stateLen,
    int64_t tileC,
    int64_t numReqs,
    int64_t numSlots,
    int64_t xRowStride,
    int64_t stateSlotStride,
    int64_t idxStride0,
    int32_t xAligned32,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    int32_t mode2d)
{
    glm5next_direct_conv1d_update_kernel<<<numBlocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(convState),
        reinterpret_cast<uint8_t*>(queryStartLoc),
        reinterpret_cast<uint8_t*>(cacheIndices),
        reinterpret_cast<uint8_t*>(numAcceptedTokens),
        reinterpret_cast<uint8_t*>(out),
        rows,
        dim,
        stateLen,
        tileC,
        numReqs,
        numSlots,
        xRowStride,
        stateSlotStride,
        idxStride0,
        xAligned32,
        qslIsI64,
        idxIsI64,
        accIsI64,
        hasAcc,
        mode2d);
}

}  // namespace glm53_direct_conv1d
