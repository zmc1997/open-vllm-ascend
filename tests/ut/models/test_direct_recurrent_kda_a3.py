# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Ascend 910C direct recurrent KDA bridge."""

from __future__ import annotations

from unittest.mock import patch

import torch

from vllm_ascend.models.glm5next.ops import direct_recurrent_kda_a3


def test_direct_recurrent_kda_byte_span_allows_disjoint_shared_storage():
    slab = torch.empty(4096, dtype=torch.float32)
    a = slab[:1024].view(1, 16, 64)
    b = slab[1024:2048].view(1, 16, 64)
    c = slab[512:1536].view(1, 16, 64)

    assert not direct_recurrent_kda_a3._tensors_overlap_bytes(a, b)
    assert direct_recurrent_kda_a3._tensors_overlap_bytes(a, c)


def test_direct_recurrent_kda_rejects_unbounded_per_req_length_and_invalid_bounds():
    # Directly verify the per-request length predicate without short-circuiting on CPU device.
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(16, None, 2, 4) is False
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(16, 4, 2, 4) is True
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(16, 5, 2, 4) is False
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(16, 9, 1, 0) is False
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(16, 0, 1, 0) is False
    assert direct_recurrent_kda_a3._is_valid_max_seq_len_per_req(4, None, 2, 4) is True

    from types import SimpleNamespace

    fake_dev = SimpleNamespace(type="npu", index=0)
    calls = []

    def _fake_op(*args):
        calls.append(args)
        return torch.zeros_like(args[0])

    q = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    g = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    beta = torch.zeros((1, 16, 16), dtype=torch.bfloat16)
    st_raw = torch.zeros((4 * 16 * 128 * 128 + 16,), dtype=torch.float32)
    st_off = ((32 - (st_raw.data_ptr() & 31)) & 31) // 4
    state = st_raw[st_off : st_off + 4 * 16 * 128 * 128].view(4, 16, 128, 128)
    cu = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    idx = torch.zeros((4, 4), dtype=torch.int32)
    a_log = torch.zeros(16, dtype=torch.float32)
    dt_bias = torch.zeros(16 * 128, dtype=torch.float32)

    with (
        patch.object(direct_recurrent_kda_a3.ascend_envs, "VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", True),
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(direct_recurrent_kda_a3, "_is_capturing", return_value=False),
        patch.object(direct_recurrent_kda_a3, "_get_a3_dev_info", return_value=(True, 40)),
        patch.object(direct_recurrent_kda_a3, "_get_registered_op", return_value=_fake_op),
    ):
        # Baseline valid inputs must actually dispatch so the rejection checks below are falsifiable.
        assert (
            direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q, k, v, g, beta, state, cu, idx, a_log, dt_bias, lower_bound=-1.0, max_seq_len_per_req=4
            )
            is not None
        )
        assert len(calls) == 1
        # Without CPU-proven max_seq_len_per_req, tokens=16 > 8 must reject cleanly.
        assert (
            direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q, k, v, g, beta, state, cu, idx, a_log, dt_bias, lower_bound=-1.0, max_seq_len_per_req=None
            )
            is None
        )
        # Out-of-range lower_bound or bool must reject cleanly.
        assert (
            direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q, k, v, g, beta, state, cu, idx, a_log, dt_bias, lower_bound=True, max_seq_len_per_req=4
            )
            is None
        )
        assert (
            direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q, k, v, g, beta, state, cu, idx, a_log, dt_bias, lower_bound=0.0, max_seq_len_per_req=4
            )
            is None
        )
        assert len(calls) == 1


def test_direct_recurrent_kda_general_heads_packed_strides_and_streaming_batches():
    from types import SimpleNamespace

    fake_dev = SimpleNamespace(type="npu", index=0)
    calls = []

    def _fake_op(*args):
        calls.append(args)
        q_arg = args[0]
        return torch.zeros_like(q_arg)

    # Test TP=16 (H=4, packed beta stride=1796), TP=8 (H=8, packed beta stride=3336),
    # odd H=5, TP=1 (H=64), and large streaming batch B=96, T=384 (> old 32/256 cap).
    cases = [
        (4, 2, 8, 1796, 4, 2),      # H=4  (TP=16), non-32B-aligned packed beta stride
        (8, 2, 8, 3336, 4, 2),      # H=8  (TP=8),  non-32B-aligned packed beta stride
        (5, 2, 8, 2181, 4, 2),      # H=5  (odd H), partial UB beta pitch P=16
        (64, 2, 8, 24896, 4, 2),    # H=64 (TP=1), B=2 -> 4 waves(1) vs 7 half-waves(2) -> v_stripes=2
        (64, 5, 20, 24896, 4, 1),   # H=64 (TP=1), B=5 -> 8 waves(1) vs 16 half-waves(2) -> v_stripes=1
        (16, 96, 384, 6416, 4, 2),  # B=96, T=384 (A2 streaming path -> v_stripes=2 on 40 AIV)
        (8, 64, 256, 3336, 4, 4),   # H=8, B=64 (A2 streaming path -> v_stripes=4 on 40 AIV)
    ]
    with (
        patch.object(direct_recurrent_kda_a3.ascend_envs, "VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", True),
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(direct_recurrent_kda_a3, "_is_capturing", return_value=False),
        patch.object(direct_recurrent_kda_a3, "_get_a3_dev_info", return_value=(True, 40)),
        patch.object(direct_recurrent_kda_a3, "_get_registered_op", return_value=_fake_op),
    ):
        for h, b, t, packed_stride, seq_len, expected_vs in cases:
            q = torch.zeros((1, t, h, 128), dtype=torch.bfloat16)
            k = torch.zeros((1, t, h, 128), dtype=torch.bfloat16)
            v = torch.zeros((1, t, h, 128), dtype=torch.bfloat16)
            g = torch.zeros((1, t, h, 128), dtype=torch.bfloat16)
            packed = torch.zeros((t, packed_stride), dtype=torch.bfloat16)
            beta = packed[:, 3 * 128 * h : 3 * 128 * h + h].unsqueeze(0)
            st_raw = torch.zeros((2 * h * 128 * 128 + 16,), dtype=torch.float32)
            st_off = ((32 - (st_raw.data_ptr() & 31)) & 31) // 4
            st = st_raw[st_off : st_off + 2 * h * 128 * 128].view(2, h, 128, 128)
            cu = torch.arange(0, t + 1, seq_len, dtype=torch.int32)
            idx = torch.zeros((b, seq_len), dtype=torch.int32)
            a_log = torch.zeros(h, dtype=torch.float32)
            dt_bias = torch.zeros(h * 128, dtype=torch.float32)
            out = direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q, k, v, g, beta, st, cu, idx, a_log, dt_bias,
                lower_bound=-5.0, max_seq_len_per_req=seq_len,
            )
            assert out is not None, f"Unexpected fallback for case {(h, b, t, packed_stride)}"
            assert calls[-1][-2] == expected_vs, f"Expected v_stripes={expected_vs}, got {calls[-1][-2]}"
    assert len(calls) == len(cases)


def test_direct_recurrent_kda_device_alias_mask_collision_and_invalid_cutoff(monkeypatch):
    import pytest

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")

    monkeypatch.setenv("VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", "1")
    dev = torch.device("npu:0")
    dev_name = str(getattr(npu_mod.get_device_properties(0), "name", ""))
    if not dev_name.startswith("Ascend910_93"):
        pytest.skip(f"Ascend 910C A3 device required (got {dev_name!r})")
    assert direct_recurrent_kda_a3.preload_direct_recurrent_kda_a3(dev) is True

    torch.manual_seed(7)
    B, L, H, K, V = 6, 4, 16, 128, 128
    T = B * L
    state_cap = 160
    q = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=dev) * 0.2
    k = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=dev) * 0.2
    v = torch.randn((1, T, H, V), dtype=torch.bfloat16, device=dev) * 0.2
    g = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=dev) * 0.2
    beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=dev) * 0.2
    a_log = torch.randn((H,), dtype=torch.float32, device=dev) * 0.1
    dt_bias = torch.randn((H * K,), dtype=torch.float32, device=dev) * 0.1
    cu = torch.arange(0, T + 1, L, dtype=torch.int32, device=dev)
    acc = torch.full((B,), 2, dtype=torch.int32, device=dev)

    def _run_seq_ref(state_init: torch.Tensor, idx2d: torch.Tensor, valid_batches: int):
        st = state_init.clone()
        outs = []
        for b in range(valid_batches):
            s0, s1 = b * L, (b + 1) * L
            res = direct_recurrent_kda_a3.try_direct_recurrent_kda(
                q[:, s0:s1],
                k[:, s0:s1],
                v[:, s0:s1],
                g[:, s0:s1],
                beta[:, s0:s1],
                st,
                torch.tensor([0, L], dtype=torch.int32, device=dev),
                idx2d[b : b + 1].contiguous(),
                a_log,
                dt_bias,
                num_accepted_tokens=acc[b : b + 1].contiguous(),
                lower_bound=-5.0,
                max_seq_len_per_req=L,
            )
            assert res is not None
            outs.append(res)
        if valid_batches < B:
            outs.append(torch.zeros((1, (B - valid_batches) * L, H, V), dtype=torch.bfloat16, device=dev))
        return torch.cat(outs, dim=1), st

    cases = [
        # 1) Real cross-request alias (b=0 and b=4 share slot 14)
        (
            "cross_req_alias",
            torch.tensor(
                [
                    [5, 92, 14, 71],
                    [12, 88, 3, 64],
                    [19, 80, 27, 99],
                    [2, 77, 33, 105],
                    [41, 14, 18, 90],
                    [55, 11, 29, 102],
                ],
                dtype=torch.int32,
                device=dev,
            ),
            B,
        ),
        # 2) Overlapping [min, max] AND 64-bit Bloom mask collision (14 vs 78 = 14+64) with NO actual alias
        (
            "mask_collision_no_alias",
            torch.tensor(
                [
                    [5, 92, 14, 71],
                    [12, 88, 78, 135],
                    [19, 80, 27, 99],
                    [2, 77, 33, 105],
                    [41, 142, 18, 90],
                    [55, 11, 29, 102],
                ],
                dtype=torch.int32,
                device=dev,
            ),
            B,
        ),
        # 3) Invalid-batch cutoff at b=3 (negative slot -> stops at validBatchLimit=3, zeros tail rows)
        (
            "invalid_batch_cutoff",
            torch.tensor(
                [
                    [5, 92, 14, 71],
                    [12, 88, 14, 64],
                    [19, 80, 27, 99],
                    [2, -1, 33, 105],
                    [41, 14, 18, 90],
                    [55, 11, 29, 102],
                ],
                dtype=torch.int32,
                device=dev,
            ),
            3,
        ),
    ]
    for name, idx2d, valid_batches in cases:
        st_init = torch.randn((state_cap, H, V, K), dtype=torch.float32, device=dev) * 0.05
        ref_out, ref_st = _run_seq_ref(st_init, idx2d, valid_batches)
        st_got = st_init.clone()
        got_out = direct_recurrent_kda_a3.try_direct_recurrent_kda(
            q,
            k,
            v,
            g,
            beta,
            st_got,
            cu,
            idx2d,
            a_log,
            dt_bias,
            num_accepted_tokens=acc,
            lower_bound=-5.0,
            max_seq_len_per_req=L,
        )
        assert got_out is not None, f"{name} unexpectedly fell back"
        torch.npu.synchronize()
        assert torch.equal(got_out.cpu(), ref_out.cpu()), f"{name} output mismatch"
        assert torch.equal(st_got.cpu(), ref_st.cpu()), f"{name} state mismatch"

    # Verify Bloom-mask collision (14 vs 78) stays on the parallel path rather than falsely
    # falling into the serialized cross-request alias path.
    def _measure_graph_ms(idx2d: torch.Tensor) -> float:
        st_b = torch.randn((state_cap, H, V, K), dtype=torch.float32, device=dev) * 0.05
        out_b = torch.empty((1, T, H, V), dtype=torch.bfloat16, device=dev)
        for _ in range(3):
            assert (
                direct_recurrent_kda_a3.try_direct_recurrent_kda(
                    q, k, v, g, beta, st_b, cu, idx2d, a_log, dt_bias,
                    num_accepted_tokens=acc, output_buffer=out_b,
                    lower_bound=-5.0, max_seq_len_per_req=L,
                )
                is not None
            )
        torch.npu.synchronize()
        g_kda = torch.npu.NPUGraph()
        with torch.npu.graph(g_kda):
            for _ in range(34):
                assert (
                    direct_recurrent_kda_a3.try_direct_recurrent_kda(
                        q, k, v, g, beta, st_b, cu, idx2d, a_log, dt_bias,
                        num_accepted_tokens=acc, output_buffer=out_b,
                        lower_bound=-5.0, max_seq_len_per_req=L,
                    )
                    is not None
                )
        torch.npu.synchronize()
        for _ in range(3):
            g_kda.replay()
        torch.npu.synchronize()
        ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        ev0.record()
        for _ in range(10):
            g_kda.replay()
        ev1.record()
        torch.npu.synchronize()
        return ev0.elapsed_time(ev1) / 10.0

    disjoint_idx = torch.arange(T, dtype=torch.int32, device=dev).view(B, L)
    disjoint_ms = _measure_graph_ms(disjoint_idx)
    alias_ms = _measure_graph_ms(cases[0][1])
    collision_ms = _measure_graph_ms(cases[1][1])
    assert collision_ms < 0.93 * alias_ms and collision_ms < 1.10 * disjoint_ms, (
        f"mask_collision_no_alias ({collision_ms:.3f} ms) should match parallel disjoint "
        f"({disjoint_ms:.3f} ms) and stay faster than serialized cross_req_alias ({alias_ms:.3f} ms)"
    )


def test_direct_recurrent_kda_device_general_heads_and_streaming_alias_parity(monkeypatch):
    """Device parity for general H (4/5/8/64), packed strides, and streaming B>32 cross-chunk alias (req 31 & 32)."""
    import pytest

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    dev_name = str(getattr(npu_mod.get_device_properties(0), "name", ""))
    if not dev_name.startswith("Ascend910_93"):
        pytest.skip(f"Ascend 910C A3 device required (got {dev_name!r})")

    monkeypatch.setenv("VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", "1")
    dev = torch.device("npu:0")
    assert direct_recurrent_kda_a3.preload_direct_recurrent_kda_a3(dev) is True

    def _ref_recurrent_step(q, k, v, g, beta, state, cu, idx2d, acc, a_log, dt_bias, lb):
        st = state.clone().float()
        H = q.shape[2]
        out = torch.zeros_like(v)
        scale = 128.0**-0.5
        exp_a = torch.exp(a_log.float())
        dt = dt_bias.float().view(H, 128)
        B = cu.numel() - 1
        for b in range(B):
            s0, s1 = int(cu[b]), int(cu[b + 1])
            seq_len = s1 - s0
            if seq_len <= 0:
                continue
            init_slot = int(idx2d[b, int(acc[b]) - 1])
            cur = st[init_slot].clone()  # [H, 128, 128]
            for step in range(seq_len):
                tok = s0 + step
                qv = q[0, tok].float()
                kv = k[0, tok].float()
                vv = v[0, tok].float()
                gv = g[0, tok].float()
                bv = torch.sigmoid(beta[0, tok].float())[:, None]  # [H, 1]
                qn = qv.norm(dim=-1, keepdim=True)
                kn = kv.norm(dim=-1, keepdim=True)
                qv = torch.where(qn > 0, qv * (scale / qn), qv * scale)
                kv = torch.where(kn > 0, kv / kn, kv)
                decay = torch.exp(lb * torch.sigmoid(exp_a[:, None] * (gv + dt)))  # [H, 128]
                decayed = cur * decay[:, None, :]
                pred = (decayed * kv[:, None, :]).sum(dim=-1)  # [H, 128]
                delta = (vv - pred) * bv  # [H, 128]
                cur = decayed + delta[:, :, None] * kv[:, None, :]
                st[int(idx2d[b, step])] = cur
                out[0, tok] = (cur * qv[:, None, :]).sum(dim=-1).to(torch.bfloat16)
        return out, st

    torch.manual_seed(17)
    # 1) General H + non-32B-aligned packed strides (TP=16, odd H=5, TP=8, TP=1)
    for h, packed_stride, b, seq_len in ((4, 1796, 3, 4), (5, 2181, 2, 3), (8, 3336, 4, 4), (64, 24896, 2, 2)):
        t = b * seq_len
        packed = torch.randn((t, packed_stride), dtype=torch.bfloat16, device=dev) * 0.2
        q = packed[:, : h * 128].view(1, t, h, 128)
        k = packed[:, h * 128 : 2 * h * 128].view(1, t, h, 128)
        v = packed[:, 2 * h * 128 : 3 * h * 128].view(1, t, h, 128)
        beta = packed[:, 3 * h * 128 : 3 * h * 128 + h].unsqueeze(0)
        g = torch.randn((1, t, h, 128), dtype=torch.bfloat16, device=dev) * 0.2
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.1
        dt_bias = torch.randn((h * 128,), dtype=torch.float32, device=dev) * 0.1
        st_init = torch.randn((t + 4, h, 128, 128), dtype=torch.float32, device=dev) * 0.05
        cu = torch.arange(0, t + 1, seq_len, dtype=torch.int32, device=dev)
        idx2d = torch.arange(t, dtype=torch.int32, device=dev).view(b, seq_len)
        acc = torch.ones((b,), dtype=torch.int32, device=dev)
        st_got = st_init.clone()
        out_got = direct_recurrent_kda_a3.try_direct_recurrent_kda(
            q, k, v, g, beta, st_got, cu, idx2d, a_log, dt_bias,
            num_accepted_tokens=acc, lower_bound=-5.0, max_seq_len_per_req=seq_len,
        )
        assert out_got is not None
        torch.npu.synchronize()
        out_ref, st_ref = _ref_recurrent_step(
            q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), st_init.cpu(),
            cu.cpu(), idx2d.cpu(), acc.cpu(), a_log.cpu(), dt_bias.cpu(), -5.0,
        )
        torch.testing.assert_close(out_got.cpu().float(), out_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(st_got.cpu(), st_ref, atol=2e-3, rtol=2e-3)

    # 2) Streaming path (B=40 > 32) with cross-chunk slot alias shared between req 31 and req 32!
    B, L, H = 40, 4, 8
    T = B * L
    packed = torch.randn((T, 3336), dtype=torch.bfloat16, device=dev) * 0.2
    q = packed[:, : H * 128].view(1, T, H, 128)
    k = packed[:, H * 128 : 2 * H * 128].view(1, T, H, 128)
    v = packed[:, 2 * H * 128 : 3 * H * 128].view(1, T, H, 128)
    beta = packed[:, 3 * H * 128 : 3 * H * 128 + H].unsqueeze(0)
    g = torch.randn((1, T, H, 128), dtype=torch.bfloat16, device=dev) * 0.2
    a_log = torch.randn((H,), dtype=torch.float32, device=dev) * 0.1
    dt_bias = torch.randn((H * 128,), dtype=torch.float32, device=dev) * 0.1
    cu = torch.arange(0, T + 1, L, dtype=torch.int32, device=dev)
    idx2d = torch.arange(T, dtype=torch.int32, device=dev).view(B, L)
    # Force chunk boundary (req 31 -> chunk 0, req 32 -> chunk 1) to share live slot 7
    idx2d[31, 0] = 7
    idx2d[32, 0] = 7
    idx2d[32, 1] = 7
    acc = torch.ones((B,), dtype=torch.int32, device=dev)
    st_init = torch.randn((T + 4, H, 128, 128), dtype=torch.float32, device=dev) * 0.05
    st_got = st_init.clone()
    out_got = direct_recurrent_kda_a3.try_direct_recurrent_kda(
        q, k, v, g, beta, st_got, cu, idx2d, a_log, dt_bias,
        num_accepted_tokens=acc, lower_bound=-5.0, max_seq_len_per_req=L,
    )
    assert out_got is not None
    torch.npu.synchronize()
    out_ref, st_ref = _ref_recurrent_step(
        q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), st_init.cpu(),
        cu.cpu(), idx2d.cpu(), acc.cpu(), a_log.cpu(), dt_bias.cpu(), -5.0,
    )
    torch.testing.assert_close(out_got.cpu().float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(st_got.cpu(), st_ref, atol=2e-3, rtol=2e-3)
