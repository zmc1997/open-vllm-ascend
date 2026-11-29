# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the direct Ascend 910C causal conv1d bridge and host_stub patcher."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import torch

from vllm_ascend.models.glm5next.ops import direct_conv1d_a3


def test_tensor_byte_span_allows_disjoint_views_in_shared_storage_and_catches_overlap():
    slab = torch.empty(4096, dtype=torch.bfloat16)
    view_a = slab[:1024].view(16, 64)
    view_b = slab[1024:2048].view(16, 64)
    view_overlap = slab[512:1536].view(16, 64)

    assert not direct_conv1d_a3._tensors_overlap_bytes(view_a, view_b)
    assert direct_conv1d_a3._tensors_overlap_bytes(view_a, view_overlap)
    assert direct_conv1d_a3._tensors_overlap_bytes(view_a, view_a)


def test_direct_conv1d_returns_none_when_disabled():
    from types import SimpleNamespace

    fake_dev = SimpleNamespace(type="npu", index=0)
    calls = []

    def _fake_op(*args):
        calls.append(args)
        return torch.zeros_like(args[0])

    dim = 3072
    x = torch.zeros((4, 3336), dtype=torch.bfloat16)[:, :dim]
    w_raw = torch.zeros((4 * dim + 32,), dtype=torch.bfloat16)
    w_off = ((32 - (w_raw.data_ptr() & 31)) & 31) // 2
    w = w_raw[w_off : w_off + 4 * dim].view(4, dim)
    slot_stride = 7 * dim
    st_raw = torch.zeros((2 * slot_stride + 32,), dtype=torch.bfloat16)
    st_off = ((32 - (st_raw.data_ptr() & 31)) & 31) // 2
    st = torch.as_strided(st_raw[st_off:], size=(2, 6, dim), stride=(slot_stride, dim, 1))
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    idx = torch.tensor([0], dtype=torch.int32)
    acc = torch.tensor([1], dtype=torch.int32)
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(direct_conv1d_a3, "_is_capturing", return_value=False),
        patch.object(direct_conv1d_a3, "_get_a3_dev_info", return_value=(True, 40)),
        patch.object(direct_conv1d_a3, "_get_registered_op", return_value=_fake_op),
    ):
        with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
            assert (
                direct_conv1d_a3.try_direct_causal_conv1d_update(
                    x, w, st, qsl, idx, run_mode=1, num_accepted_tokens=acc
                )
                is not None
            )
            assert len(calls) == 1
        with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
            assert (
                direct_conv1d_a3.try_direct_causal_conv1d_update(
                    x, w, st, qsl, idx, run_mode=1, num_accepted_tokens=acc
                )
                is None
            )
            assert len(calls) == 1


def test_direct_conv1d_accepts_general_tp_dims_packed_strides_state_lens_and_large_batches():
    from types import SimpleNamespace

    fake_dev = SimpleNamespace(type="npu", index=0)
    calls = []

    def _fake_op(*args):
        calls.append(args)
        return torch.zeros_like(args[0])

    # Cover TP=16 (dim=1536, packed stride=1796), TP=8 (dim=3072, packed stride=3336),
    # TP=4 (dim=6144, packed stride=6416), TP=2 (dim=12288, packed stride=12576),
    # plus state_len in 3..10 (MTP=0..7), plain MTP=0 decode (num_accepted_tokens=None, rows==num_reqs),
    # and large batch B=96, rows=384 (> old 32 cap).
    cases = [
        (4, 1, 1536, 1796, 3, True),    # TP=16, spec varlen (T>B), non-32B-aligned packed stride
        (8, 2, 3072, 3336, 4, True),    # TP=8,  MTP=1, non-32B-aligned packed stride
        (12, 4, 6144, 6416, 5, True),   # TP=4,  MTP=2
        (384, 96, 3072, 3336, 6, True), # TP=8,  B=96, rows=384 (> old 32/32 cap)
        (10, 2, 6144, 6416, 7, True),   # TP=4,  MTP=4 (state_len=7)
        (12, 2, 6144, 6416, 8, True),   # TP=4,  MTP=5 (state_len=8)
        (14, 2, 3072, 3336, 9, True),   # TP=8,  MTP=6 (state_len=9)
        (16, 2, 6144, 6416, 10, True),  # TP=4,  MTP=7 (state_len=10)
        (2048, 2048, 1536, 1796, 3, False),  # TP=16, B=2048 plain decode at exact 2048-req cap
        (8, 2, 12288, 12576, 6, True),  # TP=2,  MTP=3
        (4, 4, 3072, 3336, 3, False),   # TP=8,  plain MTP=0 decode (num_accepted=None, T==B)
    ]
    with (
        patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True),
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(direct_conv1d_a3, "_is_capturing", return_value=False),
        patch.object(direct_conv1d_a3, "_get_a3_dev_info", return_value=(True, 40)),
        patch.object(direct_conv1d_a3, "_get_registered_op", return_value=_fake_op),
    ):
        for rows, num_reqs, dim, packed_stride, state_len, use_acc in cases:
            packed = torch.zeros((rows, packed_stride), dtype=torch.bfloat16)
            x = packed[:, :dim]
            w_raw = torch.zeros((4 * dim + 32,), dtype=torch.bfloat16)
            w_off = ((32 - (w_raw.data_ptr() & 31)) & 31) // 2
            w = w_raw[w_off : w_off + 4 * dim].view(4, dim)
            slot_stride = (state_len + 1) * dim  # non-contiguous paged conv_state
            st_raw = torch.zeros((2 * slot_stride + 32,), dtype=torch.bfloat16)
            st_off = ((32 - (st_raw.data_ptr() & 31)) & 31) // 2
            st = torch.as_strided(st_raw[st_off:], size=(2, state_len, dim), stride=(slot_stride, dim, 1))
            qsl = torch.arange(0, rows + 1, rows // num_reqs, dtype=torch.int32)
            idx = torch.zeros((num_reqs,), dtype=torch.int32)
            acc = torch.ones((num_reqs,), dtype=torch.int32) if use_acc else None
            out = direct_conv1d_a3.try_direct_causal_conv1d_update(
                x, w, st, qsl, idx, run_mode=1, num_accepted_tokens=acc
            )
            assert out is not None, f"Unexpected fallback for case {(rows, num_reqs, dim, packed_stride, state_len, use_acc)}"

        # Regression guard: speculative T == B with num_accepted_tokens (e.g. qsl=[0,2,2]) must fall back
        # because stock fla_npu switches to 2D single-token decode at equality.
        dim_eq = 3072
        x_eq = torch.zeros((2, 3336), dtype=torch.bfloat16)[:, :dim_eq]
        w_eq_raw = torch.zeros((4 * dim_eq + 32,), dtype=torch.bfloat16)
        w_eq_off = ((32 - (w_eq_raw.data_ptr() & 31)) & 31) // 2
        w_eq = w_eq_raw[w_eq_off : w_eq_off + 4 * dim_eq].view(4, dim_eq)
        st_eq_stride = 7 * dim_eq
        st_eq_raw = torch.zeros((3 * st_eq_stride + 32,), dtype=torch.bfloat16)
        st_eq_off = ((32 - (st_eq_raw.data_ptr() & 31)) & 31) // 2
        st_eq = torch.as_strided(st_eq_raw[st_eq_off:], size=(3, 6, dim_eq), stride=(st_eq_stride, dim_eq, 1))
        qsl_eq = torch.tensor([0, 2, 2], dtype=torch.int32)
        idx_eq = torch.tensor([1, 2], dtype=torch.int32)
        acc_eq = torch.tensor([1, 1], dtype=torch.int32)
        assert (
            direct_conv1d_a3.try_direct_causal_conv1d_update(
                x_eq, w_eq, st_eq, qsl_eq, idx_eq, run_mode=1, num_accepted_tokens=acc_eq
            )
            is None
        ), "Speculative T == B must fall back to preserve stock 2D parity"

        # Plain decode (num_accepted_tokens=None) with T > B must also fall back.
        x_gt = torch.zeros((4, 3336), dtype=torch.bfloat16)[:, :dim_eq]
        qsl_gt = torch.tensor([0, 2, 4], dtype=torch.int32)
        assert (
            direct_conv1d_a3.try_direct_causal_conv1d_update(
                x_gt, w_eq, st_eq, qsl_gt, idx_eq, run_mode=1, num_accepted_tokens=None
            )
            is None
        ), "Plain decode (num_accepted_tokens=None) must require rows == num_reqs"

        # Batches exceeding the 2048-request last-writer table cap must cleanly fall back.
        x_over = torch.zeros((2049, 1796), dtype=torch.bfloat16)[:, :1536]
        w_over_raw = torch.zeros((4 * 1536 + 32,), dtype=torch.bfloat16)
        w_over_off = ((32 - (w_over_raw.data_ptr() & 31)) & 31) // 2
        w_over = w_over_raw[w_over_off : w_over_off + 4 * 1536].view(4, 1536)
        st_over_stride = 4 * 1536
        st_over_raw = torch.zeros((2 * st_over_stride + 32,), dtype=torch.bfloat16)
        st_over_off = ((32 - (st_over_raw.data_ptr() & 31)) & 31) // 2
        st_over = torch.as_strided(
            st_over_raw[st_over_off:], size=(2, 3, 1536), stride=(st_over_stride, 1536, 1)
        )
        assert (
            direct_conv1d_a3.try_direct_causal_conv1d_update(
                x_over,
                w_over,
                st_over,
                torch.arange(2050, dtype=torch.int32),
                torch.zeros((2049,), dtype=torch.int32),
                run_mode=1,
                num_accepted_tokens=None,
            )
            is None
        ), "num_reqs > 2048 must cleanly fall back to stock"

        # state_len > 10 (MTP > 7) must cleanly fall back.
        st_11_stride = 12 * dim_eq
        st_11_raw = torch.zeros((2 * st_11_stride + 32,), dtype=torch.bfloat16)
        st_11_off = ((32 - (st_11_raw.data_ptr() & 31)) & 31) // 2
        st_11 = torch.as_strided(
            st_11_raw[st_11_off:], size=(2, 11, dim_eq), stride=(st_11_stride, dim_eq, 1)
        )
        assert (
            direct_conv1d_a3.try_direct_causal_conv1d_update(
                x_gt,
                w_eq,
                st_11,
                qsl_gt,
                idx_eq,
                run_mode=1,
                num_accepted_tokens=acc_eq,
            )
            is None
        ), "state_len > 10 must cleanly fall back to stock"
    assert len(calls) == len(cases)


def test_direct_conv1d_device_general_tp_multitile_and_mtp0_parity(monkeypatch):
    """Device parity vs stock causal_conv1d for multi-tile dim=12288 (5-token req), TP=16 packed stride, and MTP=0."""
    import pytest

    from vllm_ascend.models.glm5next.ops import causal_conv1d as conv_mod

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    dev_name = str(getattr(npu_mod.get_device_properties(0), "name", ""))
    if not dev_name.startswith("Ascend910_93"):
        pytest.skip(f"Ascend 910C A3 device required (got {dev_name!r})")

    monkeypatch.setenv("VLLM_ASCEND_DIRECT_CONV1D_AIV", "1")
    dev = torch.device("npu:0")
    assert direct_conv1d_a3.preload_direct_conv1d_a3(dev) is True

    torch.manual_seed(23)
    # 1) Multi-tile TP=2 (dim=12288, 64 tiles > 40 AIV) with a 5-token request (seqLen > 4 sliding fallback!)
    dim = 12288
    packed = torch.randn((9, 12576), dtype=torch.bfloat16, device=dev) * 0.2
    x = packed[:, :dim]
    w = torch.randn((4, dim), dtype=torch.bfloat16, device=dev) * 0.2
    backing_init = torch.randn((4, 8, dim), dtype=torch.bfloat16, device=dev) * 0.2
    backing_stock = backing_init.clone()
    backing_direct = backing_init.clone()
    st_stock = backing_stock[:, :6, :]
    st_direct = backing_direct[:, :6, :]
    qsl = torch.tensor([0, 5, 9], dtype=torch.int32, device=dev)
    idx = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    acc = torch.tensor([2, 1], dtype=torch.int32, device=dev)

    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out_stock = conv_mod.causal_conv1d(x, w, st_stock, qsl, idx, run_mode=1, num_accepted_tokens=acc)
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x, w, st_direct, qsl, idx, run_mode=1, num_accepted_tokens=acc
        )
    assert out_direct is not None, "Expected direct Conv1d AIV hit for multi-tile TP=2 5-token request"
    torch.npu.synchronize()
    torch.testing.assert_close(out_direct.cpu().float(), out_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(backing_direct.cpu(), backing_stock.cpu())

    # 2) Plain MTP=0 decode (num_accepted_tokens=None, T == B == 6, state_len=3, TP=16 stride=1796)
    #    Requests 2 & 5 are inactive (qsl[r+1] == qsl[r]) despite valid slots 2 & 5; request 3 has slot -1.
    dim16 = 1536
    packed16 = torch.randn((6, 1796), dtype=torch.bfloat16, device=dev) * 0.2
    x16 = packed16[:, :dim16]
    w16 = torch.randn((4, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    backing16_init = torch.randn((8, 5, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    backing16_stock = backing16_init.clone()
    backing16_direct = backing16_init.clone()
    st16_stock = backing16_stock[:, :3, :]
    st16_direct = backing16_direct[:, :3, :]
    qsl16 = torch.tensor([0, 1, 2, 2, 3, 4, 4], dtype=torch.int32, device=dev)
    idx16 = torch.tensor([0, 1, 2, -1, 4, 5], dtype=torch.int32, device=dev)

    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out16_stock = conv_mod.causal_conv1d(x16, w16, st16_stock, qsl16, idx16, run_mode=1, num_accepted_tokens=None)
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out16_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x16, w16, st16_direct, qsl16, idx16, run_mode=1, num_accepted_tokens=None
        )
    assert out16_direct is not None, "Expected direct Conv1d AIV hit for plain MTP=0 decode"
    torch.npu.synchronize()
    torch.testing.assert_close(out16_direct.cpu().float(), out16_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(backing16_direct.cpu(), backing16_stock.cpu())
    # Explicitly verify inactive valid slots (2 and 5) retain their initial values and output rows are zeroed.
    assert torch.equal(backing16_direct[2].cpu(), backing16_init[2].cpu())
    assert torch.equal(backing16_direct[5].cpu(), backing16_init[5].cpu())
    assert torch.equal(out16_direct[2].cpu(), torch.zeros_like(out16_direct[2].cpu()))
    assert torch.equal(out16_direct[5].cpu(), torch.zeros_like(out16_direct[5].cpu()))

    # 3) Repeated live Conv1d slots: both requests must read original pre-step conv_state[1]
    #    matching stock copy_conv_state gather semantics, and final conv_state[1] reflects last writer.
    x_dup = torch.randn((2, 1796), dtype=torch.bfloat16, device=dev)[:, :dim16] * 0.2
    back_dup_init = torch.randn((3, 5, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    back_dup_stock = back_dup_init.clone()
    back_dup_direct = back_dup_init.clone()
    qsl_dup = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    idx_dup = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out_dup_stock = conv_mod.causal_conv1d(
            x_dup, w16, back_dup_stock[:, :3, :], qsl_dup, idx_dup, run_mode=1, num_accepted_tokens=None
        )
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out_dup_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x_dup, w16, back_dup_direct[:, :3, :], qsl_dup, idx_dup, run_mode=1, num_accepted_tokens=None
        )
    assert out_dup_direct is not None, "Expected direct Conv1d AIV hit for repeated-slot plain decode"
    torch.npu.synchronize()
    torch.testing.assert_close(out_dup_direct.cpu().float(), out_dup_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    expected_slot1 = torch.cat([back_dup_init[1, 1:3, :], x_dup[1:2, :]], dim=0)
    assert torch.equal(back_dup_direct[1, :3, :].cpu(), expected_slot1.cpu())

    # 4) Speculative repeated live Conv1d slots (seqLen=4 then seqLen=2 on slot 1):
    #    req 0 must NOT overwrite conv_state[1] before req 1 reads original pre-step history.
    x_sdup = torch.randn((6, 1796), dtype=torch.bfloat16, device=dev)[:, :dim16] * 0.2
    back_sdup_init = torch.randn((3, 8, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    back_sdup_stock = back_sdup_init.clone()
    back_sdup_direct = back_sdup_init.clone()
    qsl_sdup = torch.tensor([0, 4, 6], dtype=torch.int32, device=dev)
    idx_sdup = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    acc_sdup = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out_sdup_stock = conv_mod.causal_conv1d(
            x_sdup, w16, back_sdup_stock[:, :6, :], qsl_sdup, idx_sdup, run_mode=1, num_accepted_tokens=acc_sdup
        )
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out_sdup_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x_sdup, w16, back_sdup_direct[:, :6, :], qsl_sdup, idx_sdup, run_mode=1, num_accepted_tokens=acc_sdup
        )
    assert out_sdup_direct is not None, "Expected direct Conv1d AIV hit for repeated-slot speculative decode"
    torch.npu.synchronize()
    torch.testing.assert_close(out_sdup_direct.cpu().float(), out_sdup_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    expected_sdup_slot1 = torch.cat([back_sdup_init[1, 1:3, :], x_sdup[4:6, :]], dim=0)
    assert torch.equal(back_sdup_direct[1, :4, :].cpu(), expected_sdup_slot1.cpu())
    assert torch.equal(back_sdup_direct[1, 4:, :].cpu(), back_sdup_init[1, 4:, :].cpu())

    # 5) Large batch at the 2048-req cap (B=2048 distinct slots 0..2047) verifying bulkIds
    #    8 KiB load + 4096-entry open-addressed hash table on device.
    x_2k = torch.randn((2048, 1796), dtype=torch.bfloat16, device=dev)[:, :dim16] * 0.2
    back_2k_init = torch.randn((2048, 4, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    back_2k_stock = back_2k_init.clone()
    back_2k_direct = back_2k_init.clone()
    qsl_2k = torch.arange(2049, dtype=torch.int32, device=dev)
    idx_2k = torch.arange(2048, dtype=torch.int32, device=dev)
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out_2k_stock = conv_mod.causal_conv1d(
            x_2k, w16, back_2k_stock[:, :3, :], qsl_2k, idx_2k, run_mode=1, num_accepted_tokens=None
        )
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out_2k_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x_2k, w16, back_2k_direct[:, :3, :], qsl_2k, idx_2k, run_mode=1, num_accepted_tokens=None
        )
    assert out_2k_direct is not None, "Expected direct Conv1d AIV hit at B=2048 cap"
    torch.npu.synchronize()
    torch.testing.assert_close(out_2k_direct.cpu().float(), out_2k_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(back_2k_direct.cpu(), back_2k_stock.cpu())

    # 6) Chunked-ID DMA path (65-req int64 view with row stride 16 -> 8,200B > 8,192B bulk window),
    #    crossing the 64-req chunk boundary between requests 63 and 64 with sentinel -99 off-stride cols.
    x_chk = torch.randn((65, 1796), dtype=torch.bfloat16, device=dev)[:, :dim16] * 0.2
    back_chk_init = torch.randn((65, 4, dim16), dtype=torch.bfloat16, device=dev) * 0.2
    back_chk_stock = back_chk_init.clone()
    back_chk_direct = back_chk_init.clone()
    qsl_chk = torch.arange(66, dtype=torch.int32, device=dev)
    idx_chk_backing = torch.full((65, 16), -99, dtype=torch.int64, device=dev)
    idx_chk_backing[:, 0] = torch.arange(65, dtype=torch.int64, device=dev)
    idx_chk = idx_chk_backing[:, 0]
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        out_chk_stock = conv_mod.causal_conv1d(
            x_chk, w16, back_chk_stock[:, :3, :], qsl_chk, idx_chk, run_mode=1, num_accepted_tokens=None
        )
    with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        out_chk_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
            x_chk, w16, back_chk_direct[:, :3, :], qsl_chk, idx_chk, run_mode=1, num_accepted_tokens=None
        )
    assert out_chk_direct is not None, "Expected direct Conv1d AIV hit for 65-req strided int64 chunked IDs"
    torch.npu.synchronize()
    torch.testing.assert_close(out_chk_direct.cpu().float(), out_chk_stock.cpu().float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(back_chk_direct.cpu(), back_chk_stock.cpu())

    # 7) MTP=5 (state_len=8, seqLen=6) and MTP=7 (state_len=10, seqLen=8/5/1 + repeated live slot)
    #    device parity vs stock causal_conv1d on TP=4 (dim=6144, packed stride=6416, tileC=192 -> 94.7 KiB UB).
    #    For repeated slot 1 (requests 0 and 2), give stock distinct pre-step slots (1 and 4) initialized
    #    identically so stock scatter has no cross-request race, then assert direct slot 1 equals req 2's state.
    dim4 = 6144
    w4 = torch.randn((4, dim4), dtype=torch.bfloat16, device=dev) * 0.2
    for state_len_mtp, qsl_list, idx_list, stock_idx_list, acc_list in [
        (8, [0, 6, 12, 15], [0, 2, 1], [0, 2, 1], [5, 1, 6]),
        (10, [0, 8, 13, 21, 22], [1, 3, 1, 2], [1, 3, 4, 2], [8, 4, 2, 7]),
    ]:
        rows_mtp = qsl_list[-1]
        packed_mtp = torch.randn((rows_mtp, 6416), dtype=torch.bfloat16, device=dev) * 0.2
        x_mtp = packed_mtp[:, :dim4]
        assert x_mtp.stride(0) == 6416
        back_mtp_init = torch.randn((5, state_len_mtp + 2, dim4), dtype=torch.bfloat16, device=dev) * 0.2
        back_mtp_stock = back_mtp_init.clone()
        if stock_idx_list != idx_list:
            back_mtp_stock[4].copy_(back_mtp_init[1])
        back_mtp_direct = back_mtp_init.clone()
        qsl_mtp = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
        idx_mtp_stock = torch.tensor(stock_idx_list, dtype=torch.int32, device=dev)
        idx_mtp_direct = torch.tensor(idx_list, dtype=torch.int32, device=dev)
        acc_mtp = torch.tensor(acc_list, dtype=torch.int32, device=dev)
        with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
            out_mtp_stock = conv_mod.causal_conv1d(
                x_mtp, w4, back_mtp_stock[:, :state_len_mtp, :], qsl_mtp, idx_mtp_stock, run_mode=1, num_accepted_tokens=acc_mtp
            )
        with patch.object(direct_conv1d_a3.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
            out_mtp_direct = direct_conv1d_a3.try_direct_causal_conv1d_update(
                x_mtp, w4, back_mtp_direct[:, :state_len_mtp, :], qsl_mtp, idx_mtp_direct, run_mode=1, num_accepted_tokens=acc_mtp
            )
        assert out_mtp_direct is not None, f"Expected direct Conv1d AIV hit for state_len={state_len_mtp}"
        torch.npu.synchronize()
        torch.testing.assert_close(out_mtp_direct.cpu().float(), out_mtp_stock.cpu().float(), atol=2e-2, rtol=2e-2)
        expected_back = back_mtp_stock.clone()
        if stock_idx_list != idx_list:
            expected_back[1].copy_(back_mtp_stock[4])
            expected_back[4].copy_(back_mtp_init[4])
        assert torch.equal(back_mtp_direct.cpu(), expected_back.cpu())


def test_patch_ascendc_host_stub_idempotent_and_fail_closed(tmp_path: Path):
    script_path = Path(__file__).resolve().parents[3] / "cmake" / "patch_ascendc_host_stub.py"
    spec = spec_from_file_location("patch_ascendc_host_stub", script_path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    stub = tmp_path / "host_stub.cpp"
    stub.write_text(
        'extern "C" {\n'
        "uint32_t AllocAscendMemDevice(void **devMem, uint64_t size);\n"
        "uint32_t FreeAscendMemDevice(void *devMem);\n"
        "uint32_t LaunchAscendKernel(void *handle, const uint64_t key, const uint32_t numBlocks, "
        "void **args, uint32_t size, const void *stream);\n"
        "}\n"
        "uint32_t launch_and_profiling_k(uint64_t func_key, uint32_t numBlocks, void *stream, void **args, uint32_t size) {\n"
        "    if (g_kernel_handle == nullptr) {\n"
        '        printf("[ERROR] %s\\n", ascendcErrMsg);\n'
        "        return 0;\n"
        "    }\n"
        "    uint32_t ret = LaunchAscendKernel(g_kernel_handle, func_key, numBlocks, args, size, stream);\n"
        "    return ret;\n"
        "}\n"
        "void aclrtlaunch_k() {\n"
        "    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);\n"
        "    FreeAscendMemDevice(__ascendc_args.__ascendc_overflow);\n"
        "}\n",
        encoding="utf-8",
    )

    mod.patch_host_stub(stub, schem_mode_1=True)
    first = stub.read_text(encoding="utf-8")
    assert "AllocAscendMemDevice" not in first
    assert "FreeAscendMemDevice" not in first
    assert "LaunchAscendKernel(" not in first
    assert "__ascendc_args.__ascendc_overflow = nullptr;" in first
    assert "return 1;" in first
    assert "ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE" in first

    # Re-running on an already-patched stub is idempotent.
    mod.patch_host_stub(stub, schem_mode_1=True)
    assert stub.read_text(encoding="utf-8") == first

    # A comment before return 0; must still be patched to return 1;.
    commented = tmp_path / "host_stub_commented.cpp"
    commented.write_text(
        "uint32_t launch_k() {\n"
        "    if (g_kernel_handle == nullptr) {\n"
        '        printf("[ERROR] %s\\n", ascendcErrMsg);\n'
        "        // comment before return\n"
        "        return 0;\n"
        "    }\n"
        "    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);\n"
        "}\n",
        encoding="utf-8",
    )
    mod.patch_host_stub(commented, schem_mode_1=False)
    patched_commented = commented.read_text(encoding="utf-8")
    assert "return 1;" in patched_commented
    assert "return 0;" not in patched_commented

    # Unrecognized null-handle block without a non-zero return must fail closed.
    bad = tmp_path / "host_stub_bad.cpp"
    bad.write_text(
        "uint32_t launch_k() {\n"
        "    if (g_kernel_handle == nullptr) {\n"
        '        printf("[ERROR] %s\\n", ascendcErrMsg);\n'
        "    }\n"
        "    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);\n"
        "}\n",
        encoding="utf-8",
    )
    try:
        mod.patch_host_stub(bad, schem_mode_1=False)
        raise AssertionError("Expected RuntimeError for unrecognized null-handle guard")
    except RuntimeError:
        pass

    # A second guard whose comment contains braces (e.g. {status}) must fail closed, never leave return 0;.
    braced_comment = tmp_path / "host_stub_braced_comment.cpp"
    braced_comment.write_text(
        "uint32_t launch_a() {\n"
        "    if (g_kernel_handle == nullptr) {\n"
        "        return 0;\n"
        "    }\n"
        "    if (g_kernel_handle_aiv == nullptr) {\n"
        "        // {status}\n"
        "        return 0;\n"
        "    }\n"
        "    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);\n"
        "}\n",
        encoding="utf-8",
    )
    try:
        mod.patch_host_stub(braced_comment, schem_mode_1=False)
        raise AssertionError("Expected RuntimeError for unverified braced-comment guard")
    except RuntimeError:
        pass
