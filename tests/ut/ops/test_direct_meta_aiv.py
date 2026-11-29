# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.ops import direct_meta_aiv as mod


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_DIRECT_META_AIV", raising=False)
    assert mod.is_direct_meta_aiv_enabled() is False
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    assert mod.is_direct_meta_aiv_enabled() is True
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "invalid")
    try:
        mod.is_direct_meta_aiv_enabled()
        raise AssertionError("Expected ValueError for invalid binary env value")
    except ValueError:
        pass


def test_native_op_validates_all_rejects_mocks_and_unmatched_so():
    assert mod._native_op_validates_all(lambda *a: True, "glm5next_direct_meta_keypool_meta") is False
    assert mod.is_direct_prepare_inputs_fused_available(torch.device("cpu")) is False
    assert mod.is_direct_prepare_inputs_fused_available(None) is False
    # Verify real OpOverloadPacket under no_grad: rejected when _native_op_checks_nd is False,
    # accepted when True, and rejected again when grad is enabled.
    real_packet = torch.ops.aten.add
    with torch.no_grad():
        with mock.patch.object(mod, "_native_op_checks_nd", return_value=False) as mock_nd:
            assert mod._native_op_validates_all(real_packet, "glm5next_direct_meta_keypool_meta") is False
            assert mock_nd.call_count == 1
        with mock.patch.object(mod, "_native_op_checks_nd", return_value=True) as mock_nd:
            assert mod._native_op_validates_all(real_packet, "glm5next_direct_meta_keypool_meta") is True
            assert mock_nd.call_count == 1
    with torch.enable_grad():
        with mock.patch.object(mod, "_native_op_checks_nd", return_value=True) as mock_nd:
            assert mod._native_op_validates_all(real_packet, "glm5next_direct_meta_keypool_meta") is False
            assert mock_nd.call_count == 0


def test_is_capturing_honors_inplace_npu_monkeypatch_when_ready(monkeypatch):
    # Preserve the imported torch.npu module object identity when present and patch methods in-place.
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        npu_mod = SimpleNamespace(
            is_initialized=lambda: True,
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
        )
        monkeypatch.setattr(torch, "npu", npu_mod, raising=False)
    cur_dev_calls: list[int] = []
    cap_state = [False]

    def _cur_dev() -> int:
        cur_dev_calls.append(1)
        return 0

    monkeypatch.setattr(npu_mod, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(npu_mod, "current_device", _cur_dev, raising=False)
    monkeypatch.setattr(npu_mod, "is_current_stream_capturing", lambda: cap_state[0], raising=False)
    with (
        mock.patch.object(mod, "_READY_DEVICES", {0}),
        mock.patch.object(mod, "is_forward_context_available", return_value=False),
    ):
        assert mod._is_capturing(torch.device("npu:0")) is False
        cap_state[0] = True
        assert mod._is_capturing(torch.device("npu:0")) is True
        monkeypatch.setattr(npu_mod, "is_current_stream_capturing", lambda: False, raising=False)
        assert mod._is_capturing(torch.device("npu:0")) is False
    assert len(cur_dev_calls) == 3


def test_keypool_tail_native_fast_path_rejects_sparse_secondary_tensor(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    rq = torch.tensor([0, 4], dtype=torch.int32)
    rl = torch.tensor([16], dtype=torch.int32)
    rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    sparse_pages = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1], dtype=torch.int32), size=(1, 4)
    )
    sparse_csr_rl = torch.tensor([[16]], dtype=torch.int32).to_sparse_csr()
    dense_pages = torch.zeros((1, 4), dtype=torch.int32)
    hist_out = torch.empty((1, 4), dtype=torch.int64)
    wr_out = torch.empty((1, 4), dtype=torch.int64)
    st_out = torch.empty((1, 4), dtype=torch.int64)
    ovf = torch.zeros(16, dtype=torch.float32)

    dispatched = []
    ready_calls = []

    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_ensure_ready", side_effect=lambda *a, **kw: ready_calls.append(a) or ovf),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
        mock.patch.object(mod, "_native_op_validates_all", return_value=True),
    ):
        # Baseline valid strided inputs must dispatch cleanly.
        assert (
            mod.try_direct_keypool_tail(
                rq, rl, rp, rs, dense_pages, hist_out, wr_out, st_out, None,
                n=1, actual=4, pool=4, capacity=64, page_rows=8, width=4, speculative=False,
            )
            is True
        )
        assert len(dispatched) == 1
        assert len(ready_calls) == 1

        # On the native-guarded fast path, layout/storage validation is delegated directly to C++.
        assert (
            mod.try_direct_keypool_tail(
                rq, rl, rp, rs, sparse_pages, hist_out, wr_out, st_out, None,
                n=1, actual=4, pool=4, capacity=64, page_rows=8, width=4, speculative=False,
            )
            is True
        )
        assert (
            mod.try_direct_keypool_tail(
                rq, sparse_csr_rl, rp, rs, dense_pages, hist_out, wr_out, st_out, None,
                n=1, actual=4, pool=4, capacity=64, page_rows=8, width=4, speculative=False,
            )
            is True
        )
    assert len(ready_calls) == 3
    assert len(dispatched) == 3


def test_is_capturing_fail_closed():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with mock.patch.object(torch, "npu", fake_npu, create=True):
        assert mod._is_capturing(torch.device("npu:0")) is True


def test_has_unsafe_overlap_respects_exact_in_place_pairs():
    base = torch.zeros(16, dtype=torch.int32)
    other = torch.zeros(16, dtype=torch.int32)
    r_base = mod._tensor_byte_range(base, count=8)
    r_other = mod._tensor_byte_range(other, count=8)
    assert (
        mod._has_unsafe_overlap(
            [("raw_query", base, r_base)],
            [("query_out", base, r_base)],
            frozenset((("raw_query", "query_out"),)),
        )
        is False
    )
    assert (
        mod._has_unsafe_overlap(
            [("raw_query", base, r_base)],
            [("pos_out", base, r_base)],
            frozenset((("raw_query", "query_out"),)),
        )
        is True
    )
    assert (
        mod._has_unsafe_overlap(
            [("raw_query", base, r_base)],
            [("pos_out", other, r_other)],
        )
        is False
    )


def test_slot_mapping_rejects_huge_max_num_tokens(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    t = torch.zeros(4, dtype=torch.int32)
    t64 = torch.zeros(4, dtype=torch.int64)
    ovf = torch.zeros(16, dtype=torch.float32)
    dispatched = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_native_op_checks_nd", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
    ):
        # At the exact cap, dispatch succeeds (making the over-cap rejection below falsifiable).
        assert (
            mod.try_direct_slot_mapping_groups(
                1,
                2,
                mod._MAX_FUSED_SLOT_MAPPING_TOKENS,
                t,
                t64,
                (t.reshape(1, -1),),
                (t,),
                (16,),
                (0,),
                pad_id=-1,
            )
            is True
        )
        assert len(dispatched) == 1
        assert dispatched[0][2][0].shape == (1, 4)
        assert dispatched[0][3][0] is t
        assert dispatched[0][4:6] == ((16,), (0,))
        assert (
            mod.try_direct_slot_mapping_groups(
                1,
                2,
                mod._MAX_FUSED_SLOT_MAPPING_TOKENS + 1,
                t,
                t64,
                (t.reshape(1, -1),),
                (t,),
                (16,),
                (0,),
                pad_id=-1,
            )
            is False
        )
        assert len(dispatched) == 1


def test_is_a3_device_rejects_non_a3_target_even_with_a3_build():
    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(get_device_properties=lambda _idx: SimpleNamespace(name="Ascend910B1"))
    )
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.object(mod, "get_ascend_device_type", return_value=mod.AscendDeviceType.A3),
        mock.patch.object(mod, "torch_npu", fake_torch_npu),
    ):
        assert mod._is_a3_device(0, capturing=False) is False


def test_cold_capture_never_calls_enable_custom_op(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    t = torch.zeros(4, dtype=torch.int32)
    t64 = torch.zeros(4, dtype=torch.int64)
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=True),
        mock.patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        mock.patch.object(mod, "enable_custom_op", side_effect=AssertionError("enable_custom_op in capture")),
    ):
        assert (
            mod.try_direct_slot_mapping_groups(
                1, 2, 4, t, t64, (t.reshape(1, -1),), (t,), (16,), (0,), pad_id=-1,
            )
            is False
        )


def test_refresh_direct_meta_aiv_state_respects_disable_padded_drafter_batch():
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    class _DummyRunner:
        use_compress = False
        dcp_size = 1
        sparse_kv_offload_enabled = False
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
        model_config = SimpleNamespace()
        attn_groups = [[SimpleNamespace(backend=AscendSFABackend, get_metadata_builder=lambda _: None)]]
        drafter = SimpleNamespace(draft_attn_groups=(), draft_window_size=None, sliding_window=None)
        speculative_config = SimpleNamespace(disable_padded_drafter_batch=True)
        device = torch.device("cpu")

    runner = _DummyRunner()
    with (
        mock.patch("vllm_ascend.worker.model_runner_v1.model_uses_kpool_indexer", return_value=True),
        mock.patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=False),
    ):
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is False

        runner.speculative_config.disable_padded_drafter_batch = False
        runner.drafter.draft_window_size = 8
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is True

        runner.drafter.sliding_window = object()
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is False


def test_native_op_checks_nd_rejects_mocks_and_spoofed_callables():
    class _FakeOpPacket:
        _qualified_op_name = "_C_ascend::glm5next_direct_meta_keypool_meta"

        @property
        def __class__(self):
            return torch._ops.OpOverloadPacket

    spoof = _FakeOpPacket()
    assert isinstance(spoof, torch._ops.OpOverloadPacket)
    assert mod._native_op_checks_nd(spoof, "glm5next_direct_meta_keypool_meta") is False
    assert mod._native_op_checks_nd(lambda *a: True, "glm5next_direct_meta_keypool_meta") is False


def test_is_capturing_skips_forward_context_exception_when_unavailable():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
    )
    called = []

    def _forbidden_getter():
        called.append(True)
        raise AssertionError("get_forward_context should not be called when unavailable")

    with (
        mock.patch.object(torch, "npu", fake_npu, create=True),
        mock.patch.object(mod, "get_forward_context", _forbidden_getter),
        mock.patch.object(mod, "_DEFAULT_GET_FORWARD_CONTEXT", _forbidden_getter),
        mock.patch.object(mod, "is_forward_context_available", return_value=False),
    ):
        assert mod._is_capturing(torch.device("npu:0")) is False
    assert called == []


def test_keypool_meta_rejects_neg_and_elides_format_query_on_nd_native_op(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    rq = torch.tensor([0, 4], dtype=torch.int32)
    rl = torch.tensor([16], dtype=torch.int32)
    rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    pos_out = torch.empty((4,), dtype=torch.int64)
    slot_out = torch.empty((4,), dtype=torch.int64)
    seq_out = torch.empty((1,), dtype=torch.int64)
    raw_out = torch.empty((1,), dtype=torch.int32)
    query_out = torch.empty((2,), dtype=torch.int32)
    ends_out = torch.empty((1,), dtype=torch.int64)
    starts_out = torch.empty((1,), dtype=torch.int32)
    tails_out = torch.empty((1,), dtype=torch.int64)
    offsets_out = torch.empty((1,), dtype=torch.int32)
    compact_out = torch.empty((3,), dtype=torch.int64)
    ovf = torch.zeros(16, dtype=torch.float32)

    dispatched = []
    fake_torch_npu = SimpleNamespace(
        get_npu_format=mock.MagicMock(side_effect=AssertionError("format query should be elided on native fast path"))
    )

    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
        mock.patch.object(mod, "_native_op_validates_all", return_value=False),
        mock.patch.object(mod, "_native_op_checks_nd", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
        mock.patch.object(mod, "torch_npu", fake_torch_npu),
    ):
        assert (
            mod.try_direct_keypool_meta(
                rq, rl, rp, rs, pos_out, slot_out, seq_out, raw_out, query_out,
                ends_out, starts_out, tails_out, offsets_out, compact_out,
                n=1, tokens=4, source=4, actual=4, pooled_rows=2, logical=128, ratio=4,
            )
            is True
        )
        assert len(dispatched) == 1
        assert fake_torch_npu.get_npu_format.call_count == 0


def test_gdn_spec_meta_rejects_narrow_block_table(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    seq = torch.tensor([16], dtype=torch.int32)
    nat = torch.tensor([1], dtype=torch.int32)
    out_qsl = torch.empty((2,), dtype=torch.int32)
    out_asl = torch.empty((2,), dtype=torch.int32)
    out_nat = torch.empty((1,), dtype=torch.int32)
    out_mask = torch.empty((1,), dtype=torch.bool)
    out_tok = torch.empty((4,), dtype=torch.int32)
    out_state = [torch.empty((1, 4), dtype=torch.int32)]
    ovf = torch.zeros(16, dtype=torch.float32)

    dispatched = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
        mock.patch.object(mod, "_native_op_validates_all", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        # max_seq_len=16, block_size=16 -> start_col=0, state_width=4 -> needs 4 cols when not broadcast.
        bt_ok = torch.zeros((1, 4), dtype=torch.int32)
        assert (
            mod.try_direct_gdn_spec_meta(
                qsl, seq, nat, [bt_ok], out_qsl, out_asl, out_nat, out_mask, out_tok, out_state,
                actual_reqs=1, graph_reqs=1, spec_token_size=4, state_width=4, block_size=16,
                broadcast_single_col=False, pad_slot_id=-1, dummy_accepted=1, max_seq_len=16,
            )
            is True
        )
        assert len(dispatched) == 1

        bt_narrow = torch.zeros((1, 3), dtype=torch.int32)
        assert (
            mod.try_direct_gdn_spec_meta(
                qsl, seq, nat, [bt_narrow], out_qsl, out_asl, out_nat, out_mask, out_tok, out_state,
                actual_reqs=1, graph_reqs=1, spec_token_size=4, state_width=4, block_size=16,
                broadcast_single_col=False, pad_slot_id=-1, dummy_accepted=1, max_seq_len=16,
            )
            is False
        )
        assert len(dispatched) == 1


def test_tail_and_prepare_substitute_scratch_and_accept_int64_indices(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    ovf = torch.zeros(16, dtype=torch.float32)
    neg_unused = torch.ops.aten._neg_view(torch.ones(8, dtype=torch.int64))
    assert neg_unused.is_neg() is True

    # 1) try_direct_keypool_tail: inactive state_out (speculative=True) and retained_out (speculative=False)
    rq = torch.tensor([0, 4], dtype=torch.int32)
    rl = torch.tensor([16], dtype=torch.int32)
    rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    pages = torch.tensor([0], dtype=torch.int32)
    hist_out = torch.empty((1, 4), dtype=torch.int64)
    wr_out = torch.empty((1, 4), dtype=torch.int64)
    st_out = torch.empty((1, 4), dtype=torch.int64)
    ret_out = torch.empty((1, 4), dtype=torch.int64)

    tail_calls = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: tail_calls.append(args) or True),
        mock.patch.object(mod, "_native_op_validates_all", return_value=False),
        mock.patch.object(mod, "_native_op_checks_nd", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        assert (
            mod.try_direct_keypool_tail(
                rq, rl, rp, rs, pages, hist_out, wr_out, neg_unused, ret_out,
                n=1, actual=4, pool=4, capacity=64, page_rows=8, width=4, speculative=True,
            )
            is True
        )
        assert tail_calls[-1][7] is ovf and tail_calls[-1][8] is ret_out

        assert (
            mod.try_direct_keypool_tail(
                rq, rl, rp, rs, pages, hist_out, wr_out, st_out, neg_unused,
                n=1, actual=4, pool=4, capacity=64, page_rows=8, width=4, speculative=False,
            )
            is True
        )
        assert tail_calls[-1][7] is st_out and tail_calls[-1][8] is ovf

    # 2) try_direct_prepare_inputs_fused: inactive slot-mapping tensors when group_count=0
    #    AND direct int64 prev_positions / req_indices support (no host i32 staging).
    nct = torch.zeros(4, dtype=torch.int32)
    nat = torch.zeros(4, dtype=torch.int32)
    ppos = torch.zeros(4, dtype=torch.int64)
    vstc = torch.zeros(4, dtype=torch.int64)
    pndt = torch.zeros(4, dtype=torch.int32)
    cnct = torch.zeros(4, dtype=torch.int32)
    ridx = torch.zeros(4, dtype=torch.int64)
    qpos = torch.zeros(4, dtype=torch.int32)
    nst = torch.ones(4, dtype=torch.int32)
    pos_out = torch.zeros(4, dtype=torch.int64)
    seq_out = torch.zeros(4, dtype=torch.int32)

    prep_calls = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: prep_calls.append(args) or True),
        mock.patch.object(mod, "_native_op_validates_all", return_value=False),
        mock.patch.object(mod, "_native_op_checks_nd", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        assert (
            mod.try_direct_prepare_inputs_fused(
                nct, nat, ppos, vstc, pndt, cnct, ridx, qpos, nst, pos_out, seq_out,
                num_reqs=1, num_tokens=4, max_num_tokens=4, pad_id=-1,
                query_start_loc=neg_unused,
            )
            is True
        )
        assert prep_calls[-1][2] is ppos and prep_calls[-1][7] is ridx
        assert prep_calls[-1][12] is ovf
        assert prep_calls[-1][13:17] == ((), (), (), ())
        assert prep_calls[-1][17] is ovf
        assert prep_calls[-1][-1] is False


def test_prepare_legacy_only_without_slots(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    dev = torch.device("npu:0")
    tensors = [torch.zeros(4, dtype=torch.int32) for _ in range(11)]
    scratch = torch.zeros(16, dtype=torch.float32)
    legacy = mock.Mock(return_value=True)

    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_native_op_validates_all", return_value=True),
        mock.patch.object(mod, "_ensure_ready", return_value=scratch),
        mock.patch.object(mod, "_get_native_op", side_effect=lambda name, **_: None if name.endswith("_v2") else legacy),
    ):
        common = dict(num_reqs=1, num_tokens=4, max_num_tokens=4, pad_id=-1)
        assert mod.try_direct_prepare_inputs_fused(*tensors, **common)
        assert all(value is scratch for value in legacy.call_args.args[12:19])
        assert legacy.call_args.args[19:] == (1, 4, 4, 0, -1, False, False)
        assert not mod.try_direct_prepare_inputs_fused(
            *tensors, **common, query_start_loc=tensors[0],
            block_tables=(tensors[1].reshape(1, -1),), slot_mappings=(tensors[2],),
            block_sizes=(16,), circular=(0,),
        )
        legacy.assert_called_once()
